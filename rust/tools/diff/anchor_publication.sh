#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -Inative/include \
    -DTOKSPUR_PRIVATE_NATIVE_MTP_DEPTH2 -DTOKSPUR_PRIVATE_VERIFY_EIGHT \
    rust/tools/diff/anchor_publication.cpp -o "$tmp/native"
cd rust
TOKSPUR_ANCHOR_REFERENCE="$tmp/native" cargo test --frozen -p tokspur-wire --test anchor_publication -- --include-ignored --nocapture
