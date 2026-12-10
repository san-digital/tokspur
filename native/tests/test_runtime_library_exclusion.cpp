#include "tokspur/graph.hpp"
#include "tokspur/gguf.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>

#ifdef TOKSPUR_PRIVATE_CARRIER_DIAGNOSTIC
#error "library exclusion must exercise the production graph"
#endif

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("expected production, diagnostic and probe libraries");
        bool host_metal4 = false;
        {
            tokspur::MetalGraph production(argv[1], 64ull << 20);
            host_metal4 = production.supports_metal4();
        }
        for (int i = 2; i < 4; ++i) {
            bool refused = false;
            try { tokspur::MetalGraph forbidden(argv[i], 64ull << 20); }
            catch (const tokspur::FormatError& error) {
                const std::string_view expected = i == 2 ? "diagnostic metallib is refused by serving graphs"
                    : "probe-only metallib is refused by serving graphs";
                refused = error.what() == expected;
            }
            if (!refused) throw std::runtime_error("production graph did not reject the isolated library");
        }
        if (host_metal4) {
            const auto tmp_dir = std::filesystem::temp_directory_path() /
                ("tokspur-nax-exclusion-" + std::to_string(static_cast<unsigned long>(::getpid())));
            std::filesystem::remove_all(tmp_dir);
            std::filesystem::create_directories(tmp_dir);
            struct Cleanup {
                std::filesystem::path dir;
                ~Cleanup() {
                    std::error_code ec;
                    std::filesystem::remove_all(dir, ec);
                }
            } cleanup{tmp_dir};
            const auto clean_owned = tmp_dir / "tokspur-owned.metallib";
            const auto sibling_nax = tmp_dir / "tokspur-nax.metallib";
            std::filesystem::copy_file(argv[1], clean_owned);
            for (int i = 2; i < 4; ++i) {
                std::filesystem::remove(sibling_nax);
                std::filesystem::copy_file(argv[i], sibling_nax);
                bool refused = false;
                try { tokspur::MetalGraph forbidden(clean_owned, 64ull << 20); }
                catch (const tokspur::FormatError& error) {
                    const std::string_view expected = i == 2 ? "diagnostic metallib is refused by serving graphs"
                        : "probe-only metallib is refused by serving graphs";
                    refused = error.what() == expected;
                }
                if (!refused) throw std::runtime_error("production graph did not reject contaminated sibling tokspur-nax.metallib");
            }
        }
        std::cout << "production graph accepted its library and refused diagnostic and unchecked libraries\n";
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
