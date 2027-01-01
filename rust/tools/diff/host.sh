#!/bin/sh
# Use the worker's packing loop and the native test stores without linking Metal.
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
awk '
    /std::array<uint32_t, 4> verify_order/ { active = 1; parts++ }
    /const bool trace_group_draft =/ { active = 0 }
    /struct PackedVerifyGroup/ { active = 1; parts++ }
    active && /if \(s0_timing\)/ { active = 0 }
    active { print }
    END { if (active || parts != 2) exit 1 }
' native/src/live_lanes.inc > "$tmp/packing.inc"
awk '/^enum class Fault / { active = 1 } /^void failed_restore\(/ { exit } active' \
    native/tests/test_shared_prefix_restore.cpp > "$tmp/stores.inc"
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -Inative/include -I"$tmp" \
    -DTOKSPUR_PRIVATE_VERIFY_EIGHT -DTOKSPUR_PRIVATE_NATIVE_MTP_DEPTH2 \
    -DTOKSPUR_PRIVATE_CHUNKED_PREFILL -DTOKSPUR_PRIVATE_HTTP_PREFILL512 \
    rust/tools/diff/host.cpp -o "$tmp/native"
if [ "$#" -gt 1 ]; then
    echo "Usage: $0 [receipt-directory]" >&2
    exit 2
fi
if [ "$#" -eq 1 ]; then
    TOKSPUR_HOST_RECEIPTS=$(cd "$1" && pwd)
    export TOKSPUR_HOST_RECEIPTS
    set --
else
    set -- --skip reference::recorded_groups
fi
cd rust
TOKSPUR_HOST_REFERENCE="$tmp/native" cargo test --locked --offline -p tokspur-wire --test host -- --include-ignored --nocapture "$@"
