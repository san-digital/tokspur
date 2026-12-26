#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <utility>

namespace tokspur::residency_trial {

using Clock = std::chrono::steady_clock;

inline constexpr auto duration = std::chrono::seconds(8);
inline constexpr uint64_t gib = 1ull << 30;

struct Sample {
    bool admitted{};
    uint64_t imported{}, footprint{}, free_file{}, free_inactive{}, swap{};
    uint32_t pressure{};
};

struct Samples {
    uint64_t count{}, imported{}, max_footprint{}, max_charged{}, min_file{}, min_inactive{}, max_swap{};
    uint32_t min_pressure{}, max_pressure{};

    void add(const Sample& m) {
        imported = m.imported;
        max_footprint = std::max(max_footprint, m.footprint);
        const uint64_t charged = m.footprint > UINT64_MAX - imported ? UINT64_MAX : m.footprint + imported;
        max_charged = std::max(max_charged, charged);
        min_file = count ? std::min(min_file, m.free_file) : m.free_file;
        min_inactive = count ? std::min(min_inactive, m.free_inactive) : m.free_inactive;
        min_pressure = count ? std::min(min_pressure, m.pressure) : m.pressure;
        max_pressure = std::max(max_pressure, m.pressure);
        max_swap = std::max(max_swap, m.swap);
        ++count;
    }
};

// Direct native clients can request live lanes even with automatic KV.
inline constexpr bool single_session(std::string_view kv_mode, std::optional<uint32_t> live_prompt_marker) {
    return kv_mode == "auto" && !live_prompt_marker;
}

// With split weights, limit the lease to one prefill chunk even when a prompt spans several packets.
struct PromptWindow {
    bool excluded = false;
    bool packet_work = false;

    bool update(bool reset, uint64_t position, uint64_t incoming, uint64_t prompt,
                uint64_t generation, uint64_t capacity, uint32_t pending = 0, bool stop_queued = false) {
        // Queued output is already in the stack. A queued stop ends the packet as soon as it drains.
        if (!reset && !incoming)
            generation = stop_queued ? 0 : generation - std::min<uint64_t>(generation, pending);
        packet_work = incoming || generation;
        const bool previous = excluded;
        if (reset) excluded = false;
        const auto base = reset ? 0 : position;
        if (prompt > capacity || base > capacity || incoming > capacity - base ||
            generation > capacity - base - incoming) {
            excluded = true;
        }
        return excluded && !previous;
    }

    // A speculative round can commit more rows than the current packet publishes.
    bool committed(uint64_t position, uint64_t capacity) {
        if (excluded || position <= capacity) return false;
        excluded = true;
        return true;
    }
};

struct Limits {
    uint64_t limit, imported;

    bool permits(uint32_t pressure, uint64_t footprint, uint64_t free_file,
                 uint64_t free_inactive, uint64_t swap) const noexcept {
        // The trial charges the mapped bytes even for split Flash weights.
        // This is a separate admission screen, not a change to the normal guard.
        return pressure == 1u && !swap && free_file >= 16 * gib && free_inactive >= 8 * gib &&
            imported && imported < limit && limit - imported >= 2 * gib &&
            footprint <= limit - imported - 2 * gib;
    }
};

struct Status {
    uint64_t epoch{}, requests{}, releases{}, denials{}, expiries{};
    bool admitted{}, held{};
    Samples samples{};
};

class Lease {
public:
    enum class Phase { inhibited, idle, pending, leased };
    static constexpr auto quiet = std::chrono::milliseconds(150);

    // A busy stream needs no background residency work. Cancel an unissued
    // request as soon as the next input or generation packet arrives.
    void begin() {
        if (phase_ == Phase::pending) phase_ = Phase::idle;
    }

    void inhibit() {
        if (phase_ != Phase::inhibited) ++epoch_;
        phase_ = Phase::inhibited;
        first_normal_.reset();
    }

    void sample(bool admitted, Clock::time_point now) {
        if (!admitted) {
            inhibit();
        } else if (phase_ == Phase::inhibited) {
            if (!first_normal_) first_normal_ = now;
            else if (now - *first_normal_ >= std::chrono::seconds(1)) {
                phase_ = Phase::idle;
                ++epoch_;
            }
        } else if (phase_ == Phase::pending || phase_ == Phase::leased) {
            if (now >= deadline_) phase_ = Phase::idle;
            else if (now >= start_) phase_ = Phase::leased;
        }
    }

    bool complete(uint64_t packet_epoch, Clock::time_point now) {
        if (phase_ == Phase::inhibited || packet_epoch != epoch_) return false;
        if (phase_ != Phase::leased) {
            phase_ = Phase::pending;
            start_ = now + quiet;
        }
        deadline_ = now + duration;
        return true;
    }

    uint64_t epoch() const { return epoch_; }
    Phase phase() const { return phase_; }
    Clock::time_point next_poll(Clock::time_point now) const {
        const auto next = now + std::chrono::seconds(1);
        if (phase_ == Phase::pending) return std::min(next, start_);
        return phase_ == Phase::leased ? std::min(next, deadline_) : next;
    }

private:
    Phase phase_ = Phase::inhibited;
    uint64_t epoch_ = 0;
    std::optional<Clock::time_point> first_normal_;
    Clock::time_point start_{}, deadline_{};
};

class Worker {
public:
    Worker(std::function<Sample()> read, std::function<void(bool)> residency)
        : read_(std::move(read)), residency_(std::move(residency)), thread_([this] { run(); }) {}

    ~Worker() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        changed_.notify_all();
        thread_.join();
    }

    Status status(bool begin = false) {
        std::lock_guard lock(mutex_);
        if (begin) lease_.begin();
        return {lease_.epoch(), requests_, releases_, denials_, expiries_,
                lease_.phase() != Lease::Phase::inhibited, resident_, samples_};
    }

    uint64_t epoch() { return status().epoch; }

    void complete(uint64_t packet_epoch) {
        std::lock_guard lock(mutex_);
        const bool was_idle = lease_.phase() == Lease::Phase::idle;
        if (lease_.complete(packet_epoch, Clock::now()) && was_idle) {
            ++wakes_;
            changed_.notify_all();
        }
    }

    bool suspend() {
        std::unique_lock lock(mutex_);
        const bool had_work = resident_ || requesting_ || lease_.phase() == Lease::Phase::leased ||
            lease_.phase() == Lease::Phase::pending;
        lease_.inhibit();
        const auto ticket = ++release_requests_;
        changed_.notify_all();
        changed_.wait(lock, [&] { return releases_done_ >= ticket; });
        return had_work;
    }

private:
    void run() {
        std::unique_lock lock(mutex_);
        for (;;) {
            if (stop_ || release_requests_ != releases_done_) {
                if (resident_) {
                    lock.unlock();
                    residency_(false);
                    lock.lock();
                    resident_ = false;
                    ++releases_;
                }
                releases_done_ = release_requests_;
                changed_.notify_all();
                if (stop_) return;
            }

            const auto sampled_ticket = release_requests_;
            lock.unlock();
            std::optional<Sample> sample;
            try { sample = read_(); } catch (...) { /* Remain inhibited on a failed sample. */ }
            const bool admitted = sample && sample->admitted;
            lock.lock();
            if (stop_ || release_requests_ != sampled_ticket) continue;
            const auto now = Clock::now();
            if (sample) samples_.add(*sample);
            const bool had_lease = lease_.phase() == Lease::Phase::leased;
            lease_.sample(admitted, now);
            if (!admitted) ++denials_;
            if (had_lease && lease_.phase() == Lease::Phase::idle) ++expiries_;
            const auto until = lease_.next_poll(now);
            const auto wake = wakes_;
            const bool hold = lease_.phase() == Lease::Phase::leased;
            if (hold || resident_) {
                requesting_ = hold;
                lock.unlock();
                residency_(hold);
                lock.lock();
                resident_ = hold;
                if (hold) ++requests_;
                else ++releases_;
                requesting_ = false;
            }
            changed_.wait_until(lock, until, [&] {
                return stop_ || release_requests_ != releases_done_ || wake != wakes_;
            });
        }
    }

    std::function<Sample()> read_;
    std::function<void(bool)> residency_;
    std::mutex mutex_;
    std::condition_variable changed_;
    Lease lease_;
    Samples samples_;
    uint64_t requests_ = 0, releases_ = 0, denials_ = 0, expiries_ = 0;
    uint64_t wakes_ = 0, release_requests_ = 0, releases_done_ = 0;
    bool resident_ = false, requesting_ = false, stop_ = false;
    std::thread thread_;
};

} // namespace tokspur::residency_trial
