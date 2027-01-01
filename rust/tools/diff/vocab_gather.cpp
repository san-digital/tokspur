// Resolve rows through the worker's own code using a synthetic tokenizer table.
#include "tokspur/speculative_controls.hpp"

#include <iostream>

using namespace tokspur;

int main() {
    const std::vector<std::string_view> tokens(248320, "a");
    const auto compare = [&](uint32_t vocabulary, std::string_view value) {
        std::cout << vocabulary << '\t' << value << '\t';
        try {
            std::cout << resolve_dflash2_vocab_gather(value, vocabulary, tokens).size();
        } catch (const FormatError&) {
            std::cout << "refused";
        }
        std::cout << '\n';
    };
    for (auto name : {"control32k", "qwen4-32k", "qwen4-98k", "fr48k", "fr48k-prompt", "cjk48k", "cjk64k", "cjk80k"}) {
        for (uint32_t vocab : {248076u, 248077u, 248320u}) compare(vocab, name);
    }
    for (uint32_t last = 0; last < 1024; ++last) {
        compare(248320, "0-" + std::to_string(last));
        compare(248320, "0-" + std::to_string(last) + ",248044-248076");
    }
    for (auto ranges : {"", "00-255", "0-255,", "0-255,255", "0-254,248319", "0-254,248320",
                        "0-255,257-256", "0-255,4294967296", "0-248319", "0-32734,248044-248076"}) {
        compare(248320, ranges);
    }
}
