#include "tokspur/weight_lease.hpp"
#include "tokspur/mtp_anchor_state.hpp"

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <future>

using namespace std::chrono_literals;
using tokspur::residency_trial::Clock;
using tokspur::residency_trial::Lease;
using tokspur::residency_trial::PromptWindow;
using tokspur::residency_trial::Worker;

void transition_cases() {
    Lease lease;
    const Clock::time_point start{};
    const auto stale = lease.epoch();
    lease.sample(true, start);
    lease.sample(true, start + 999ms);
    assert(!lease.complete(stale, start + 999ms));
    lease.sample(false, start + 1s);
    lease.sample(true, start + 2s);
    lease.sample(true, start + 3s);
    const auto current = lease.epoch();
    assert(lease.phase() == Lease::Phase::idle && current != stale);
    assert(!lease.complete(stale, start + 3s));
    assert(lease.complete(current, start + 3s));
    assert(lease.phase() == Lease::Phase::pending && lease.next_poll(start + 3s) == start + 3150ms);
    lease.sample(true, start + 3149ms);
    lease.begin();
    lease.sample(true, start + 3150ms);
    assert(lease.phase() == Lease::Phase::idle);
    assert(lease.complete(current, start + 4s));
    lease.sample(true, start + 4150ms);
    lease.begin();
    assert(lease.phase() == Lease::Phase::leased);
    lease.sample(true, start + 10s);
    assert(lease.phase() == Lease::Phase::leased);
    lease.sample(true, start + 12s);
    assert(lease.phase() == Lease::Phase::idle);
    assert(lease.complete(current, start + 34s));
    lease.inhibit();
    assert(!lease.complete(current, start + 34s));
    lease.sample(true, start + 35s);
    lease.sample(true, start + 36s);
    assert(!lease.complete(current, start + 36s));
    assert(lease.complete(lease.epoch(), start + 36s));
}

void suspend_during_driver_request() {
    std::promise<void> entered, finish;
    auto started = entered.get_future();
    auto permit = finish.get_future().share();
    std::atomic_uint holds{}, ends{};
    Worker worker([] { return tokspur::residency_trial::Sample{true}; }, [&](bool hold) {
        if (hold) {
            if (++holds == 1) entered.set_value();
            permit.wait();
        } else {
            ++ends;
        }
    });
    const auto ready_by = Clock::now() + 5s;
    while (worker.epoch() == 0 && Clock::now() < ready_by) std::this_thread::sleep_for(10ms);
    const auto before = worker.epoch();
    assert(before != 0);
    worker.complete(before);
    assert(started.wait_for(5s) == std::future_status::ready);
    auto suspended = std::async(std::launch::async, [&] { return worker.suspend(); });
    const auto suspend_starts_by = Clock::now() + 5s;
    while (worker.epoch() == before && Clock::now() < suspend_starts_by) std::this_thread::sleep_for(1ms);
    assert(worker.epoch() != before && suspended.wait_for(0ms) == std::future_status::timeout);
    finish.set_value();
    assert(suspended.wait_for(5s) == std::future_status::ready && suspended.get());
    assert(holds == 1 && ends == 1);
}

void limits() {
    using namespace tokspur::residency_trial;
    Samples measurements;
    measurements.add({true, 20 * gib, 5 * gib, 19 * gib, 8 * gib, 0, 1});
    measurements.add({false, 20 * gib, 7 * gib, 15 * gib, 9 * gib, 1, 2});
    assert(measurements.count == 2 && measurements.max_footprint == 7 * gib && measurements.max_charged == 27 * gib);
    assert(measurements.min_file == 15 * gib && measurements.min_inactive == 8 * gib);
    assert(measurements.min_pressure == 1 && measurements.max_pressure == 2 && measurements.max_swap == 1);
    measurements.add({false, 20 * gib, UINT64_MAX, 0, 0, 0, 0});
    assert(measurements.max_charged == UINT64_MAX && !measurements.min_pressure);
    for (const auto policy : {Limits{48 * gib, 20 * gib}, Limits{96 * gib, 80 * gib}}) {
        const uint64_t room = policy.limit - policy.imported - 2 * gib;
        assert(policy.permits(1, room, 16 * gib, 8 * gib, 0));
        for (auto pressure : {0u, 2u, 4u, 0xffffffffu})
            assert(!policy.permits(pressure, room, 16 * gib, 8 * gib, 0));
        assert(!policy.permits(1, room + 1, 16 * gib, 8 * gib, 0));
        assert(!policy.permits(1, room, 16 * gib - 1, 8 * gib, 0));
        assert(!policy.permits(1, room, 16 * gib, 8 * gib - 1, 0));
        assert(!policy.permits(1, room, 16 * gib, 8 * gib, 1));
        assert(!policy.permits(1, UINT64_MAX, 16 * gib, 8 * gib, 0));
    }
    for (const auto policy : {Limits{0,0}, Limits{96 * gib, UINT64_MAX}, Limits{2 * gib, 1}})
        assert(!policy.permits(1, 0, 16 * gib, 8 * gib, 0));
}

void expiry_and_failed_sample() {
    std::atomic<bool> failed{};
    std::atomic_uint holds{}, ends{};
    Worker worker([&] {
        if (failed) throw 1;
        return tokspur::residency_trial::Sample{true};
    }, [&](bool hold) { if (hold) ++holds; else ++ends; });
    const auto wait = [](auto fn, std::chrono::seconds timeout) {
        const auto until = Clock::now() + timeout;
        while (!fn() && Clock::now() < until) std::this_thread::sleep_for(10ms);
        assert(fn());
    };
    wait([&] { return worker.status().admitted; }, 5s);
    const auto epoch = worker.epoch();
    worker.complete(epoch);
    // A matched custom stop sends a zero-work abort while the idle request is pending.
    PromptWindow window;
    assert(!window.update(false, 2049, 0, 0, 0, 4096) && !window.packet_work);
    assert(worker.status(window.packet_work).epoch == epoch);
    wait([&] { return worker.status().held; }, 3s);
    wait([&] { return worker.status().expiries && !worker.status().held; }, 12s);
    assert(holds > 0 && ends == 1 && !worker.suspend());
    wait([&] { return worker.status().admitted; }, 5s);
    worker.complete(worker.epoch());
    wait([&] { return worker.status().held; }, 3s);
    failed = true;
    wait([&] { return worker.status().denials && !worker.status().held; }, 3s);
    assert(ends == 2 && !worker.status().admitted);
}

void speculative_window() {
    constexpr uint32_t cap = 4096;
    const std::array<uint32_t, 3> ids{2, 3, 4};
    const std::array<float, 3> scores{};
    const std::array<uint32_t, 1> stops{4};
    for (const uint32_t prompt : {4088u, 4093u, 4095u}) {
        PromptWindow window;
        tokspur::MtpGenerationCarry carry;
        assert(!window.update(true, 0, prompt, prompt, 0, cap) && window.packet_work);
        assert(!window.update(false, prompt, 0, 0, 1, cap) && window.packet_work);
        carry.admit({.id = 1, .remaining = 8, .begin = true, .remaining_compute = 8, .total_budget = 8, .v2 = true},
                    1, prompt, stops);
        const bool stopped = prompt == 4093;
        const uint32_t count = stopped ? 3 : 2;
        const auto position = prompt + count;
        carry.commit_round(count, ids, scores, prompt, position, 1, stopped);
        (void)carry.finish(1, position, false);
        assert(window.committed(position, cap) == (prompt == 4095));
        assert(!window.update(false, position, 0, 0, 7, cap, carry.pending_overflow(), carry.stop_queued()));
        assert(window.packet_work == !stopped);
        assert(window.excluded == (prompt == 4095));
        assert(!window.committed(prompt + (stopped ? count : 8), cap));
    }
    PromptWindow window;
    assert(!window.update(false, cap, 0, 0, 1, cap, 3) && !window.packet_work);
    assert(window.update(false, cap, 0, 0, 4, cap, 3) && window.packet_work);
    assert(!window.update(true, cap, 1, 1, 0, cap, 3, true) && window.packet_work && !window.excluded);
}

void prompt_window() {
    using tokspur::residency_trial::single_session;
    assert(single_session("auto", std::nullopt));
    assert(!single_session("auto", 0) && !single_session("auto", 17));
    assert(!single_session("share", 17) && !single_session("share", std::nullopt));
    PromptWindow window;
    assert(!window.update(true, 9000, 2048, 4096, 0, 4096) && !window.excluded);
    assert(!window.update(false, 2048, 2048, 0, 0, 4096));
    assert(window.update(false, 4096, 0, 0, 1, 4096));
    assert(!window.update(false, 1, 0, 0, 1, 4096) && window.excluded);
    assert(!window.update(true, 8192, 2048, 25680, 0, 4096) && window.excluded);
    assert(!window.update(true, 8192, 2294, 2294, 192, 4096) && !window.excluded);
    assert(window.update(false, 2048, 2049, 0, 0, 4096));
    assert(!window.update(true, 0, 0, 0, 0, 4096) && !window.excluded);
    assert(window.update(false, UINT64_MAX, UINT64_MAX, 0, UINT64_MAX, 4096));
}

int main() {
    prompt_window();
    speculative_window();
    limits();
    transition_cases();
    expiry_and_failed_sample();
    suspend_during_driver_request();
}
