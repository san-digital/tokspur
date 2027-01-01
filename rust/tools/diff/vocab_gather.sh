#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -Inative/include \
    rust/tools/diff/vocab_gather.cpp -o "$tmp/native"
cd rust
TOKSPUR_GATHER_REFERENCE="$tmp/native" cargo test --frozen -p tokspur-wire --lib vocab_gather_matches_native -- --ignored --nocapture
