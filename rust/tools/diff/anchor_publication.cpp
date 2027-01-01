#include "tokspur/mtp_anchor_state.hpp"
#include <bit>
#include <iostream>

using namespace tokspur;

void run(uint32_t base, uint32_t rows, uint32_t proposed, uint32_t accepted, bool stop, unsigned mutation) {
    const uint32_t context = mutation == 8 ? 8193 : 8192;
    SampledPathDecision d{SamplingRng{}};
    d.identity.prefix = base + (mutation == 1 ? 2 : 1);
    d.identity.vocabulary = 128;
    d.active_proposals = proposed;
    d.accepted = accepted;
    d.stopped = mutation == 2 ? !stop : stop;
    d.terminal = stop ? SampledPathTerminal::accepted_stop :
        (accepted == proposed ? SampledPathTerminal::target_bonus : SampledPathTerminal::correction);
    d.count = accepted + unsigned(!stop);
    if (mutation == 3) d.count = 0;
    if (mutation == 4) ++d.count;
    if (d.count > d.tokens.size()) return;
    for (uint32_t i = 0; i < d.count; ++i) d.tokens[i] = {64+i, -float(i)*0.25f, i<accepted};
    if (d.count) {
        if (mutation == 5) d.tokens[d.count-1].accepted_proposal = !d.tokens[d.count-1].accepted_proposal;
        if (mutation == 6) d.tokens[d.count/2].id = d.identity.vocabulary;
        if (mutation == 7) d.tokens[0].source_logit = std::numeric_limits<float>::infinity();
    }
    std::cout << base << ' ' << rows << ' ' << context << ' ' << d.identity.prefix << ' ' << d.identity.vocabulary
              << ' ' << proposed << ' ' << accepted << ' ' << stop << ' ' << d.stopped << ' ' << d.count;
    for (uint32_t i = 0; i < d.count; ++i) {
        const auto& t = d.tokens[i];
        std::cout << ' ' << t.id << ' ' << std::bit_cast<uint32_t>(t.source_logit) << ' ' << t.accepted_proposal;
    }
    MtpAnchorPublication result;
    try {
        result = rows == 4 ? prepare_mtp_anchor_publication2(base, d, context) :
                 rows == 8 ? prepare_mtp_anchor_publication8(base, d, context) :
                             prepare_mtp_anchor_publication16(base, d, context);
    } catch (const FormatError&) {
        std::cout << '\n';
        return;
    }
    MtpAnchorCarry carry;
    carry.publish(result);
    std::cout << ' ' << result.prefix << ' ' << result.emitted << ' ' << result.stopped;
    if (const auto* token = carry.peek(result.prefix))
        std::cout << ' ' << token->id << ' ' << std::bit_cast<uint32_t>(token->source_logit);
    bool stale = false;
    try { (void)carry.peek(result.prefix - 1); } catch (const FormatError&) { stale = true; }
    std::cout << ' ' << stale << ' ' << carry.clear() << ' ' << carry.clear() << '\n';
}

int main() {
    std::ios::sync_with_stdio(false);
    for (unsigned rows : {4,8,16}) for (unsigned n = 0; n <= rows; ++n)
        for (unsigned k = 0; k <= n+1; ++k) for (bool stop : {false,true})
            for (unsigned base : {0,8176,8189,8191,8192}) for (unsigned mutation = 0; mutation <= 8; ++mutation)
                run(base,rows,n,k,stop,mutation);
    return std::cout.flush() ? 0 : 1;
}
