// Raw-FP32 projection tile follows Tokspur qsa_prefill_bf16_project, adapted from llama.cpp 6050b467.
// Copyright (c) 2023-2026 The ggml authors. MIT notice: ../third_party/llama-cpp/LICENSE.
#include <metal_stdlib>
#include "simdgroup_gemm_m32.h"
using namespace metal;
struct MoeRouterF32Args {
    uint columns,experts,tokens,reserved;
    ulong input_stride_bytes,output_stride_bytes;
};
static_assert(sizeof(MoeRouterF32Args)==32,"router FP32 argument ABI");
kernel void graph_moe_router_f32_batch(device const float* weights [[buffer(0)]],device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],constant MoeRouterF32Args& p [[buffer(3)]],device atomic_uint* error [[buffer(7)]],
    uint2 block [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    if(p.columns!=2560 || p.experts!=512 || !p.tokens || p.tokens>512 || p.reserved || p.input_stride_bytes<10240 || p.output_stride_bytes<2048 || p.input_stride_bytes%16 || p.output_stride_bytes%16) {
        if(!tid)atomic_fetch_or_explicit(error,4u,memory_order_relaxed);
        return;
    }
    threadgroup float l[1024],r[1024];
    tokspur_m32::Acc16x16 acc = tokspur_m32::zero_16x16();
    for(uint at=0;at<p.columns;at+=32) {
        for(uint i=tid;i<1024;i+=128) {
            const uint expert=block.x*32+i/32,channel=at+i%32;
            const float a=expert<p.experts?weights[ulong(expert)*p.columns+channel]:0;
            const uint token=block.y*32+i%32,k=at+i/32;
            const float b=token<p.tokens?input[ulong(token)*(p.input_stride_bytes/4)+k]:0;
            if(!isfinite(a)||!isfinite(b))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
            l[i]=a;r[i]=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tokspur_m32::mma_32x32x32_tt_f32(acc, r, l, sg, 32, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tokspur_m32::store_32x32_f32(acc, l, sg, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<1024;i+=128) {
        const uint tok_local=i/32,exp_local=i%32;
        const uint expert=block.x*32+exp_local,token=block.y*32+tok_local;
        if(expert<p.experts && token<p.tokens) {
            const float value=l[i];
            if(!isfinite(value))atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
            output[ulong(token)*(p.output_stride_bytes/4)+expert]=value;
        }
    }
}
