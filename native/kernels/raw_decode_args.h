#pragma once

// Shared with raw_decode::Args on the host.
struct DecodeArgs {
    uint columns, rows, experts, selected;
    uint row_bytes, broadcast, reserved0, reserved1;
    ulong input_stride, output_stride, expert_stride, matrix_bytes;
};
static_assert(sizeof(DecodeArgs) == 64, "decode argument ABI");
