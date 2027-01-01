#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -Inative/include rust/tools/diff/retention.cpp -o "$tmp/native"
cd rust
TOKSPUR_RETENTION_REFERENCE="$tmp/native" cargo test --frozen -p tokspur-wire --test retention -- --include-ignored
