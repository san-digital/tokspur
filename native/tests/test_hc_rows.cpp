#include "tokspur/graph.hpp"
#include "tokspur/gguf.hpp"
#include "tokspur/gdn_chunk.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace tokspur;
void need(bool value, const char* why) { if (!value) throw FormatError(why); }
struct Assets {
    MetalGraph& g;
    std::vector<GpuView> owned;
    ~Assets() { for (auto view : owned) g.release(view); }
    GpuView upload(std::span<const float> values, bool immutable = true) { auto view=g.upload(std::as_bytes(values),"generated HC row fixture",immutable);owned.push_back(view);return view; }
};
struct Guarded {
    GpuView storage, view;
    std::vector<std::byte> initial;
};
Guarded guarded(Assets& a, uint64_t count) {
    std::vector<float> values(count+32,12345.75f);auto storage=a.upload(values,false);
    return {storage,a.g.slice(storage,64,count*4),a.g.read(storage)};
}
void guard(MetalGraph& g, const Guarded& view) {
    const auto now=g.read(view.storage);
    need(std::equal(now.begin(),now.begin()+64,view.initial.begin())&&std::equal(now.end()-64,now.end(),view.initial.end()-64),"HC row output guard changed");
}
std::vector<float> floats(MetalGraph& g, GpuView view) {
    const auto bytes=g.read(view);std::vector<float> out(bytes.size()/4);std::memcpy(out.data(),bytes.data(),bytes.size());return out;
}
double sigmoid(double x) { return x>=0 ? 1/(1+std::exp(-x)) : std::exp(x)/(1+std::exp(x)); }
void reference_check(std::span<const float> actual, std::span<const double> expected) {
    need(actual.size()==expected.size(),"HC row independent reference extent");double error=0,signal=0;
    for(size_t i=0;i<actual.size();++i){need(std::isfinite(actual[i])&&std::isfinite(expected[i]),"HC row nonfinite reference/output");const double d=actual[i]-expected[i];error+=d*d;signal+=expected[i]*expected[i];}
    need(error/std::max(signal,1e-30)<=1e-7,"HC row independent FP64 NMSE gate");
}
template<class F> void refuses(MetalGraph& g,F&& operation) {
    bool rejected=false;try{operation();}catch(const FormatError&){rejected=true;}try{g.abort();}catch(const FormatError&){}need(rejected,"HC row invalid operation accepted");
}
enum class SharedCase { projection, rms, rms_gate, hc_inject, hc_write_rms };
std::vector<std::vector<std::byte>> shared_case(MetalGraph& g, SharedCase kind, uint32_t n, uint32_t width, int poison = -1) {
    Assets a{g,{}};
    std::vector<std::vector<float>> inputs;
    std::vector<uint64_t> output_sizes;
    const auto values = [](uint64_t count, uint32_t salt) {
        std::vector<float> result(count);
        for (size_t i = 0; i < result.size(); ++i) result[i] = float(int((i * 29 + salt * 17) % 131) - 65) / 97.0f;
        return result;
    };
    const uint32_t columns = width * 2, stride = columns + 3;
    if (kind == SharedCase::projection) {
        inputs = {values(37 * 9, 1), values(uint64_t(n + 1) * 43, 2)};
        output_sizes = {uint64_t(n + 1) * 15};
    } else if (kind == SharedCase::rms || kind == SharedCase::rms_gate) {
        inputs = {values(uint64_t(n + 1) * stride, 3), values(kind == SharedCase::rms ? columns : width, 4)};
        if (kind == SharedCase::rms_gate) inputs.push_back(values(uint64_t(n + 1) * stride, 5));
        output_sizes = {uint64_t(n + 1) * stride};
    } else if (kind == SharedCase::hc_inject) {
        inputs = {values(4 * 10240, 6), values(uint64_t(n) * 10240, 7)};
        output_sizes = {uint64_t(n) * 4 * 16, uint64_t(n) * 4};
    } else {
        inputs = {values(uint64_t(n) * 10240, 8), values(uint64_t(n) * 2560, 9), values(uint64_t(n) * 4, 10), values(10240, 11)};
        output_sizes = {uint64_t(n) * 10240, uint64_t(n) * 10240};
    }
    if (poison >= 0) inputs.at(size_t(poison))[0] = std::numeric_limits<float>::infinity();
    std::vector<GpuView> uploaded;
    for (const auto& input : inputs) uploaded.push_back(a.upload(input));
    std::vector<Guarded> outputs;
    for (const auto count : output_sizes) outputs.push_back(guarded(a, count));
    const auto baseline = g.memory();
    const auto run = [&] {
        g.begin();
        if (kind == SharedCase::projection || kind == SharedCase::rms_gate) {
            GdnChunkDispatch d{};
            d.params.rows = n;
            d.buffers[0] = uploaded[0];
            d.buffers[1] = uploaded[1];
            if (kind == SharedCase::projection) {
                d.op = GdnChunkOp::projection_f32;
                d.params.columns = 37; d.params.outputs = 9;
                d.params.input_stride = 43 * 4; d.params.output_stride = 15 * 4;
                d.buffers[2] = outputs[0].view;
            } else {
                d.op = GdnChunkOp::rms_gate;
                d.params.heads = 2; d.params.key_width = 128; d.params.value_width = width;
                d.params.input_stride = d.params.auxiliary_stride = d.params.output_stride = uint64_t(stride) * 4;
                d.params.rms_epsilon = 1e-6f;
                d.buffers[2] = uploaded[2]; d.buffers[3] = outputs[0].view;
            }
            g.gdn_chunk(d);
        } else if (kind == SharedCase::rms) {
            g.rms_rows({uploaded[0], n, columns, uint64_t(stride) * 4}, uploaded[1],
                {outputs[0].view, n, columns, uint64_t(stride) * 4}, width, 1e-6f, false);
        } else if (kind == SharedCase::hc_inject) {
            g.hc_inject_rows(uploaded[0], uploaded[1], outputs[0].view, outputs[1].view, n);
        } else {
            g.hc_write_rms_rows(uploaded[0], uploaded[1], uploaded[2], uploaded[3], outputs[0].view, outputs[1].view, n, 1e-6f);
        }
        const auto batch = g.submit();
        need(batch.dispatches == (kind == SharedCase::hc_inject ? 2u : 1u), "shared kernel dispatch count changed");
    };
    if (poison >= 0) refuses(g, run); else run();
    need(g.memory().allocations == baseline.allocations && g.memory().live_bytes == baseline.live_bytes, "shared kernel encode allocated storage");
    std::vector<std::vector<std::byte>> result;
    for (const auto& output : outputs) { guard(g, output); if (poison < 0) result.push_back(g.read(output.view)); }
    for (size_t i = 0; i < inputs.size(); ++i) need(g.read(uploaded[i]) == std::vector<std::byte>(std::as_bytes(std::span(inputs[i])).begin(), std::as_bytes(std::span(inputs[i])).end()), "shared kernel mutated input");
    return result;
}
void shared_kernels(const char* library) {
    MetalGraph baseline(library, 128ull << 20), candidate(library, 128ull << 20);
    candidate.configure_prefill_dense_f32(true);
    if (candidate.supports_metal4()) candidate.configure_prefill_dense_nax(true);
    for (auto* graph : {&baseline, &candidate}) {
        graph->configure_small_gemv(16); graph->configure_block_gemv(3);
        graph->prepare_hc_rows(); graph->prepare_gdn_chunk();
    }
    const auto check = [&](SharedCase kind, uint32_t n, uint32_t width, int input_count) {
        const auto expected = shared_case(baseline, kind, n, width);
        need(expected == shared_case(candidate, kind, n, width), "NAX shared kernel differs from preserved main output bytes");
        for (int input = 0; input < input_count; ++input) {
            static_cast<void>(shared_case(baseline, kind, n, width, input));
            static_cast<void>(shared_case(candidate, kind, n, width, input));
        }
        need(expected == shared_case(baseline, kind, n, width) && expected == shared_case(candidate, kind, n, width), "shared kernels failed recovery after nonfinite input");
    };
    for (const uint32_t n : {1u, 4u, 5u, 8u, 9u, 17u}) check(SharedCase::projection, n, 0, 2);
    for (const uint32_t width : {3u, 128u, 256u, 512u, 2560u}) {
        check(SharedCase::rms, 3, width, 2);
        check(SharedCase::rms, 193, width, 0);
    }
    check(SharedCase::rms_gate, 3, 7, 3); check(SharedCase::rms_gate, 3, 128, 3);
    for (const uint32_t n : {2u, 3u, 17u}) {
        check(SharedCase::hc_inject, n, 0, 2); check(SharedCase::hc_write_rms, n, 0, 4);
    }
    MetalGraph router(library, 128ull << 20);
    bool refused_router = false;
    try {
        router.configure_prefill_router_window(true);
    } catch (const FormatError& error) {
        refused_router = std::string_view(error.what()) == "this optimisation was removed because its source could not be verified";
    }
    need(refused_router, "retired router window must refuse selection");
    std::cout << "shared default/NAX kernels: exact output bytes, input guards, nonfinite refusal and recovery pass; no model or speed qualification\n";
}
void test_case(MetalGraph& g,uint32_t n) {
    constexpr uint32_t width=10240,channels=2560,branches=4;Assets a{g,{}};
    std::vector<float> weight(width*branches),normalized(uint64_t(n)*width),scores(normalized.size()),streams(normalized.size()),values(uint64_t(n)*channels);
    for(size_t i=0;i<weight.size();++i)weight[i]=float(int((i*13)%37)-18)/1021;
    for(size_t i=0;i<normalized.size();++i){normalized[i]=float(int((i*29)%131)-65)/997;scores[i]=float(int((i*17)%127)-63)/32;streams[i]=float(int((i*7)%107)-53)/809;}
    for(size_t i=0;i<values.size();++i)values[i]=float(int((i*19)%113)-56)/991;
    const auto w=a.upload(weight,false),x=a.upload(normalized),s=a.upload(scores),r=a.upload(streams),v=a.upload(values);
    const std::array inputs{w,x,s,r,v};std::array<std::vector<std::byte>,5> originals;for(size_t i=0;i<inputs.size();++i)originals[i]=g.read(inputs[i]);
    auto partial=guarded(a,uint64_t(n)*branches*16);
    std::array<Guarded,4> old{guarded(a,n*branches),guarded(a,n*channels),guarded(a,n*branches),guarded(a,uint64_t(n)*width)};
    std::array<Guarded,4> batch{guarded(a,n*branches),guarded(a,n*channels),guarded(a,n*branches),guarded(a,uint64_t(n)*width)};
    const auto baseline_allocations=g.memory().allocations;
    const auto row=[&](GpuView view,uint32_t token,uint32_t columns){return g.slice(view,uint64_t(token)*columns*4,uint64_t(columns)*4);};
    const auto run=[&](bool selected){
        g.begin();
        if(selected){g.hc_inject_rows(w,x,partial.view,batch[0].view,n);g.hc_read_rows(x,s,batch[0].view,batch[1].view,batch[2].view,n);g.hc_write_rows(r,v,batch[2].view,batch[3].view,n);}
        else for(uint32_t t=0;t<n;++t){g.gemv(0,w,row(x,t,width),row(old[0].view,t,branches),width,branches);g.residual_read(row(x,t,width),row(s,t,width),row(old[0].view,t,branches),row(old[1].view,t,channels),row(old[2].view,t,branches),branches,channels);g.residual_write(row(r,t,width),row(v,t,channels),row(old[2].view,t,branches),row(old[3].view,t,width));}
        const auto result=g.submit();need(result.dispatches==(selected?4u:n*4u),"HC row dispatch count differs");need(g.memory().allocations==baseline_allocations,"HC row encode allocated graph storage");return result;
    };
    static_cast<void>(run(false));static_cast<void>(run(true));
    for(size_t i=0;i<old.size();++i)need(g.read(old[i].view)==g.read(batch[i].view),"HC batching changed exact represented FP32 output bytes");
    std::vector<double> inject(uint64_t(n)*branches),read(uint64_t(n)*channels),scales(inject.size()),write(uint64_t(n)*width);
    for(uint32_t t=0;t<n;++t){
        for(uint32_t b=0;b<branches;++b){double sum=0;for(uint32_t c=0;c<width;++c)sum+=double(weight[uint64_t(b)*width+c])*normalized[uint64_t(t)*width+c];inject[t*branches+b]=sum;scales[t*branches+b]=2*sigmoid(sum/branches);}
        for(uint32_t c=0;c<channels;++c){double sum=0;for(uint32_t b=0;b<branches;++b){const auto at=(uint64_t(t)*branches+b)*channels+c;sum+=double(normalized[at])*sigmoid(scores[at]);}read[uint64_t(t)*channels+c]=sum/branches;}
        for(uint32_t b=0;b<branches;++b)for(uint32_t c=0;c<channels;++c){const auto at=(uint64_t(t)*branches+b)*channels+c;write[at]=double(streams[at])+scales[t*branches+b]*values[uint64_t(t)*channels+c];}
    }
    for(size_t i=0;i<4;++i){const std::array<std::span<const double>,4> expected{inject,read,scales,write};reference_check(floats(g,batch[i].view),expected[i]);}
    if(n==512){
        for(uint32_t pair=0;pair<8;++pair)for(uint32_t order=0;order<2;++order){const bool selected=(pair+order)%2;const auto z=run(selected);std::cout<<"{\"event\":\"hc_rows_trial\",\"tokens\":"<<n<<",\"arm\":\""<<(selected?"batched-four":"legacy-per-token")<<"\",\"phase\":\""<<(pair<2?"warmup":"measured")<<"\",\"pair\":"<<pair<<",\"order\":"<<order<<",\"dispatches\":"<<z.dispatches<<",\"batch_gpu_ms\":"<<z.gpu_ms<<",\"batch_wall_ms\":"<<z.wall_ms<<"}\n";}
    }
    for(const auto& view:old)guard(g,view);for(const auto& view:batch)guard(g,view);guard(g,partial);
    for(size_t i=0;i<inputs.size();++i)need(g.read(inputs[i])==originals[i],"HC row input or represented weight bytes changed");
    refuses(g,[&]{g.begin();g.hc_inject_rows(w,x,partial.view,batch[0].view,1);});
    refuses(g,[&]{g.begin();g.hc_inject_rows(w,x,partial.view,batch[0].view,513);});
    refuses(g,[&]{g.begin();g.hc_read_rows(x,s,batch[0].view,x,batch[2].view,n);});
    refuses(g,[&]{g.begin();g.hc_write_rows(r,v,batch[2].view,r,n);});
    auto invalid=weight;invalid[17]=std::numeric_limits<float>::infinity();g.write(w,std::as_bytes(std::span(invalid)));
    refuses(g,[&]{static_cast<void>(run(false));});refuses(g,[&]{static_cast<void>(run(true));});g.write(w,std::as_bytes(std::span(weight)));
    static_cast<void>(run(false));static_cast<void>(run(true));
    for(size_t i=0;i<old.size();++i){need(g.read(old[i].view)==g.read(batch[i].view),"HC rows did not recover after refused nonfinite work");guard(g,old[i]);guard(g,batch[i]);}guard(g,partial);
    std::cout<<"{\"event\":\"hc_rows_case\",\"tokens\":"<<n<<",\"byte_exact\":true,\"fp64_nmse_limit\":1e-7,\"guards_and_inputs_unchanged\":true,\"nonfinite_refused_both\":true,\"no_encode_allocations\":true,\"graph_peak_bytes\":"<<g.memory().peak_bytes<<",\"performance_qualified\":false}\n";
}

uint16_t cpu_rne_bf16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    need((bits & 0x7f800000u) != 0x7f800000u, "unexpected nonfinite input in cpu_rne_bf16");
    const uint16_t rounded = uint16_t((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
    need((rounded & 0x7f80u) != 0x7f80u, "unexpected BF16 overflow in cpu_rne_bf16");
    return rounded;
}

float bf16_bits_to_f32(uint16_t b) {
    const uint32_t bits = uint32_t(b) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

void qwen4_mixture_hc_write_rms_2048_controls(const char* library) {
    constexpr uint32_t channels = 2048u, branches = 4u, width = 8192u;
    constexpr float eps = 1e-6f;

    // 1. 0-ULP byte-exact parity across 2..4096 rows (including 1023..1025, 1116 tail, 4096 chunk),
    //    both FP32 and BF16 expert inputs, selected in {8, 10}, and cancellation pairs in residual streams.
    {
        MetalGraph g(library, 2048ull << 20);
        g.configure_small_gemv(16);
        g.configure_block_gemv(3);
        g.configure_prefill_dense_f32(true);
        g.configure_prefill_grouped_f32(true);
        g.configure_prefill_dense_staged_f32(true);
        g.configure_prefill_hc_rows(true);
        g.prepare_prefill_top10_mixture();
        g.prepare_gdn_chunk();
        const auto initial_live = g.memory().live_bytes;

        for (const uint32_t selected : {8u, 10u}) {
            for (const bool bf16_exp : {false, true}) {
                const std::vector<uint32_t> row_cases = (selected == 8u && !bf16_exp)
                    ? std::vector<uint32_t>{2u, 3u, 17u, 31u, 32u, 33u, 511u, 512u, 1023u, 1024u, 1025u, 1116u, 4096u}
                    : std::vector<uint32_t>{33u, 1025u};
                for (const uint32_t n : row_cases) {
                    Assets a{g, {}};
                    const uint32_t padded = ((n + 31u) / 32u) * 32u;
                    std::vector<float> exp_f32(uint64_t(n) * selected * channels);
                    std::vector<uint16_t> exp_bf16;
                    if (bf16_exp) exp_bf16.resize(exp_f32.size());
                    for (size_t i = 0; i < exp_f32.size(); ++i) {
                        const float raw = float(int((i * 37 + 11) % 251) - 125) / 512.0f;
                        if (bf16_exp) {
                            const uint16_t b = cpu_rne_bf16(raw);
                            exp_bf16[i] = b;
                            exp_f32[i] = bf16_bits_to_f32(b);
                        } else {
                            exp_f32[i] = raw;
                        }
                    }
                    std::vector<float> w_host(uint64_t(n) * selected);
                    for (uint32_t t = 0; t < n; ++t) {
                        float wsum = 0.0f;
                        for (uint32_t r = 0; r < selected; ++r) {
                            const float v = float(((t * 13u + r * 7u) % 19u) + 1u);
                            w_host[uint64_t(t) * selected + r] = v;
                            wsum += v;
                        }
                        for (uint32_t r = 0; r < selected; ++r) w_host[uint64_t(t) * selected + r] /= wsum;
                    }
                    std::vector<float> shared_host(uint64_t(n) * channels), slogit_host(n), streams_host(uint64_t(n) * width), scales_host(uint64_t(n) * branches), gains_host(width);
                    for (size_t i = 0; i < shared_host.size(); ++i) shared_host[i] = float(int((i * 19 + 5) % 199) - 99) / 503.0f;
                    for (uint32_t t = 0; t < n; ++t) slogit_host[t] = float(int((t * 23) % 41) - 20) / 16.0f;
                    for (size_t i = 0; i < scales_host.size(); ++i) scales_host[i] = float(int((i * 17 + 3) % 31) + 1) / 32.0f;
                    for (size_t i = 0; i < gains_host.size(); ++i) gains_host[i] = 0.75f + float(i % 29) / 64.0f;

                    // Inject opposing cancellation pairs in rows 0..min(n,4)-1 across c0 and c1 so any non-canonical
                    // 32-lane sum-of-squares reassociation immediately diverges in FP32 bits.
                    for (uint32_t t = 0; t < n; ++t) {
                        for (uint32_t b = 0; b < branches; ++b) {
                            float* br = streams_host.data() + (uint64_t(t) * branches + b) * channels;
                            if (t < 4u) {
                                for (uint32_t lane = 0; lane < 32u; ++lane) {
                                    for (uint32_t m = 0; m < 64u; ++m) {
                                        const float big = (m % 2u == 0u) ? 16.0f : 0.000244140625f;
                                        const float sign = ((m + lane + b) & 1u) ? -1.0f : 1.0f;
                                        br[m * 32u + lane] = sign * big + float(int((t * 7 + m * 3 + lane) % 17) - 8) / 4096.0f;
                                    }
                                }
                            } else {
                                for (uint32_t c = 0; c < channels; ++c) {
                                    br[c] = float(int(((uint64_t(t) * 4 + b) * 31 + c * 13) % 257) - 128) / 251.0f;
                                }
                            }
                        }
                    }

                    const GpuView v_exp = bf16_exp
                        ? g.upload(std::as_bytes(std::span(exp_bf16)), "qwen4 bf16 experts", true)
                        : a.upload(exp_f32);
                    if (bf16_exp) a.owned.push_back(v_exp);
                    const auto v_w = a.upload(w_host);
                    const auto v_sh = a.upload(shared_host);
                    const auto v_sl = a.upload(slogit_host);
                    const auto v_st = a.upload(streams_host);
                    const auto v_sc = a.upload(scales_host);
                    const auto v_gn = a.upload(gains_host);

                    auto ref_out = guarded(a, uint64_t(n) * width);
                    auto ref_norm = guarded(a, uint64_t(n) * width);
                    auto cand_out = guarded(a, uint64_t(n) * width);
                    auto cand_norm = guarded(a, uint64_t(n) * width);
                    auto cand_bf16_f32 = guarded(a, (uint64_t(padded) * width) / 2u); // 2 ushorts per float slot

                    // Reference GPU execution: tiled <=512 prefill_mixture_hc_write_batch + rms_rows (with scalar tail for 1025).
                    const auto v_exp_f32_ref = bf16_exp ? a.upload(exp_f32) : v_exp;
                    auto mix_tmp = a.upload(std::vector<float>(channels, 0.0f), false);
                    g.begin();
                    for (uint32_t off = 0; off < n; off += 512u) {
                        const uint32_t chunk = std::min(512u, n - off);
                        const auto sl_exp = g.slice(v_exp_f32_ref, uint64_t(off) * selected * channels * 4ull, uint64_t(chunk) * selected * channels * 4ull);
                        const auto sl_w = g.slice(v_w, uint64_t(off) * selected * 4ull, uint64_t(chunk) * selected * 4ull);
                        const auto sl_sh = g.slice(v_sh, uint64_t(off) * channels * 4ull, uint64_t(chunk) * channels * 4ull);
                        const auto sl_sl = g.slice(v_sl, uint64_t(off) * 4ull, uint64_t(chunk) * 4ull);
                        const auto sl_st = g.slice(v_st, uint64_t(off) * width * 4ull, uint64_t(chunk) * width * 4ull);
                        const auto sl_sc = g.slice(v_sc, uint64_t(off) * branches * 4ull, uint64_t(chunk) * branches * 4ull);
                        const auto sl_out = g.slice(ref_out.view, uint64_t(off) * width * 4ull, uint64_t(chunk) * width * 4ull);
                        const auto sl_norm = g.slice(ref_norm.view, uint64_t(off) * width * 4ull, uint64_t(chunk) * width * 4ull);
                        if (chunk >= 2u) {
                            g.prefill_mixture_hc_write_batch(sl_exp, sl_w, sl_sh, sl_sl, sl_st, sl_sc, sl_out, channels, selected, chunk, false);
                        } else {
                            g.mixture(sl_exp, sl_w, sl_sh, sl_sl, mix_tmp);
                            g.residual_write(sl_st, mix_tmp, sl_sc, sl_out);
                        }
                        g.rms_rows({sl_out, chunk, width, uint64_t(width) * 4ull}, v_gn,
                                   {sl_norm, chunk, width, uint64_t(width) * 4ull}, channels, eps, false);
                    }
                    static_cast<void>(g.submit());

                    if (bf16_exp && n == 33u) {
                        // Both slices are valid graph views, but ushort4 loads and stores need eight-byte alignment.
                        const auto shifted_experts = g.slice(v_exp_f32_ref, 4, v_exp.bytes);
                        const auto shifted_output = g.slice(cand_bf16_f32.storage, 4, cand_bf16_f32.view.bytes);
                        const auto encode = [&](GpuView experts, GpuView output) {
                            g.begin();
                            g.prefill_mixture_hc_write_rms_2048_batch(
                                experts, v_w, v_sh, v_sl, v_st, v_sc, cand_out.view,
                                v_gn, cand_norm.view, selected, n, eps, true, output);
                        };
                        refuses(g, [&] { encode(shifted_experts, cand_bf16_f32.view); });
                        refuses(g, [&] { encode(v_exp, shifted_output); });
                    }

                    // Fused single-dispatch execution emitting FP32 output, FP32 next_normalized, AND RNE BF16 next_norm_bf16.
                    const auto allocs_before = g.memory().allocations;
                    const auto hc_before = g.hc_rows_encoded();
                    g.begin();
                    g.prefill_mixture_hc_write_rms_2048_batch(
                        v_exp, v_w, v_sh, v_sl, v_st, v_sc, cand_out.view,
                        v_gn, cand_norm.view, selected, n, eps, bf16_exp, cand_bf16_f32.view);
                    need(g.can_reuse_hc_norm_bf16({cand_norm.view, n, width, uint64_t(width) * 4ull}, cand_bf16_f32.view),
                         "emitted Qwen4 BF16 view was not marked reusable before submit");
                    const auto batch = g.submit();
                    need(batch.dispatches == 1u && g.memory().allocations == allocs_before,
                         "Qwen4 fused mixture+HC+RMS must use 1 dispatch and 0 allocations");
                    const auto hc_after = g.hc_rows_encoded();
                    need(hc_after[0] == hc_before[0] && hc_after[1] == hc_before[1] && hc_after[2] == hc_before[2] + 1u,
                         "Qwen4 fused mixture+HC+RMS must increment only HC write encoded counter");

                    guard(g, ref_out); guard(g, ref_norm);
                    guard(g, cand_out); guard(g, cand_norm); guard(g, cand_bf16_f32);
                    const auto ref_out_bytes = g.read(ref_out.view);
                    const auto cand_out_bytes = g.read(cand_out.view);
                    const auto ref_norm_bytes = g.read(ref_norm.view);
                    const auto cand_norm_bytes = g.read(cand_norm.view);
                    need(ref_out_bytes == cand_out_bytes, "0-ULP mismatch on Qwen4 residual streams output");
                    need(ref_norm_bytes == cand_norm_bytes, "0-ULP mismatch on Qwen4 next_normalized FP32 output");

                    // Verify every emitted BF16 ushort matches cpu_rne_bf16(cand_norm) and padded rows [n..padded) are zero.
                    const auto norm_f32 = floats(g, cand_norm.view);
                    const auto bf16_bytes = g.read(cand_bf16_f32.view);
                    std::vector<uint16_t> bf16_u16(uint64_t(padded) * width);
                    std::memcpy(bf16_u16.data(), bf16_bytes.data(), bf16_bytes.size());
                    for (uint64_t idx = 0; idx < uint64_t(n) * width; ++idx) {
                        need(bf16_u16[idx] == cpu_rne_bf16(norm_f32[idx]), "0-ULP BF16 RNE mismatch vs FP32 normalized");
                    }
                    for (uint64_t idx = uint64_t(n) * width; idx < uint64_t(padded) * width; ++idx) {
                        need(bf16_u16[idx] == 0u, "Qwen4 BF16 padded tail row was not zeroed");
                    }
                }
            }
        }
        need(g.memory().live_bytes == initial_live, "Qwen4 2048 mixture+HC+RMS parity test leaked GPU memory");
    }

    // 2. Exact BF16 midpoint round-to-nearest-even (even/odd LSB midpoints, +/-1 ULP, subnormals, overflow refusal),
    //    two consumers (one reading FP32 normalized, one reading BF16), shorter-chunk / offset scratch reuse,
    //    stale-view rejection after overwrite, and non-finite input recovery.
    {
        MetalGraph g(library, 256ull << 20);
        g.configure_small_gemv(16);
        g.configure_block_gemv(3);
        g.configure_prefill_dense_f32(true);
        g.configure_prefill_grouped_f32(true);
        g.configure_prefill_dense_staged_f32(true);
        g.configure_prefill_hc_rows(true);
        g.prepare_prefill_top10_mixture();
        g.prepare_gdn_chunk();
        Assets a{g, {}};

        // Craft exact unit-RMS streams: streams = 1.0f everywhere, mix = 0.0f (weights=0, shared=0), eps = 0 ->
        // with positive finite eps = 2^-23 (1.1920929e-7f), rsqrt(1.0f + 2^-23) == 1.0f in IEEE-754 FP32!
        // Let's verify inv == 1.0f by choosing eps = 1e-12f so 1.0f + eps == 1.0f in FP32, giving inv == 1.0f
        // and n_val == (1.0f * 1.0f) * gain == gain bit-for-bit!
        constexpr float tiny_eps = 1e-12f;
        need(1.0f + tiny_eps == 1.0f && tiny_eps > 0.0f, "tiny_eps must round 1+eps to exact 1.0f");
        constexpr uint32_t n_mid = 2u, sel = 8u, pad_mid = 32u;
        std::vector<float> zero_exp(uint64_t(n_mid) * sel * channels, 0.0f);
        std::vector<float> zero_w(uint64_t(n_mid) * sel, 0.0f);
        std::vector<float> zero_sh(uint64_t(n_mid) * channels, 0.0f);
        std::vector<float> zero_sl(n_mid, 0.0f);
        std::vector<float> unit_st(uint64_t(n_mid) * width, 1.0f);
        std::vector<float> zero_sc(uint64_t(n_mid) * branches, 0.0f);

        const auto u32_to_f32 = [](uint32_t bits) {
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            return f;
        };
        const std::array<std::pair<uint32_t, uint16_t>, 14> rne_vectors{{
            {0x3f808000u, 0x3f80u}, // +midpoint with even BF16 LSB -> round down to even
            {0x3f808001u, 0x3f81u}, // +1 FP32 ULP above even midpoint -> round up
            {0x3f817fffu, 0x3f81u}, // -1 FP32 ULP below odd midpoint -> round down
            {0x3f818000u, 0x3f82u}, // +midpoint with odd BF16 LSB -> round up to even
            {0xbf808000u, 0xbf80u}, // -midpoint with even BF16 LSB -> round to even
            {0xbf818000u, 0xbf82u}, // -midpoint with odd BF16 LSB -> round away to even
            {0x40008000u, 0x4000u}, // 2.0 midpoint even -> 0x4000
            {0x40018000u, 0x4002u}, // 2.0+ midpoint odd -> 0x4002
            {0x00000000u, 0x0000u}, // +0.0f
            {0x80000000u, 0x8000u}, // -0.0f sign preserved
            {0x00808000u, 0x0080u}, // FLT_MIN even midpoint -> 0x0080
            {0x00818000u, 0x0082u}, // FLT_MIN odd midpoint -> 0x0082
            {0x7f7e8000u, 0x7f7eu}, // near-FLT_MAX even midpoint -> 0x7f7e (finite)
            {0x7f7f7fffu, 0x7f7fu}, // 1 FP32 ULP below BF16 overflow midpoint -> max finite BF16 0x7f7f
        }};
        std::vector<float> mid_gains(width, 1.0f);
        for (size_t i = 0; i < rne_vectors.size(); ++i) {
            mid_gains[i] = u32_to_f32(rne_vectors[i].first);
            mid_gains[1024u + i] = u32_to_f32(rne_vectors[i].first); // also exercise c1 half
        }

        const auto v_ze = a.upload(zero_exp), v_zw = a.upload(zero_w), v_zsh = a.upload(zero_sh), v_zsl = a.upload(zero_sl);
        const auto v_ust = a.upload(unit_st), v_zsc = a.upload(zero_sc), v_mgn = a.upload(mid_gains, false);
        auto out_mid = guarded(a, uint64_t(n_mid) * width);
        auto norm_mid = guarded(a, uint64_t(n_mid) * width);
        auto bf16_mid = guarded(a, (uint64_t(pad_mid) * width) / 2u);

        g.begin();
        g.prefill_mixture_hc_write_rms_2048_batch(
            v_ze, v_zw, v_zsh, v_zsl, v_ust, v_zsc, out_mid.view,
            v_mgn, norm_mid.view, sel, n_mid, tiny_eps, false, bf16_mid.view);
        static_cast<void>(g.submit());

        const auto got_mid_f32 = floats(g, norm_mid.view);
        const auto got_mid_bf16_b = g.read(bf16_mid.view);
        std::vector<uint16_t> got_mid_u16(uint64_t(pad_mid) * width);
        std::memcpy(got_mid_u16.data(), got_mid_bf16_b.data(), got_mid_bf16_b.size());
        for (size_t i = 0; i < rne_vectors.size(); ++i) {
            uint32_t fbits0 = 0, fbits1 = 0;
            std::memcpy(&fbits0, &got_mid_f32[i], 4);
            std::memcpy(&fbits1, &got_mid_f32[1024u + i], 4);
            need(fbits0 == rne_vectors[i].first && fbits1 == rne_vectors[i].first, "exact FP32 midpoint test vector perturbed");
            need(got_mid_u16[i] == rne_vectors[i].second && got_mid_u16[1024u + i] == rne_vectors[i].second,
                 "BF16 midpoint round-to-nearest-even failed");
        }

        // Finite FP32 gain that rounds to BF16 Inf (0x7f7f8000 -> 0x7f80) must trigger sticky error flag & refuse submit.
        auto overflow_gains = mid_gains;
        overflow_gains[7] = u32_to_f32(0x7f7f8000u);
        g.write(v_mgn, std::as_bytes(std::span(overflow_gains)));
        refuses(g, [&] {
            g.begin();
            g.prefill_mixture_hc_write_rms_2048_batch(
                v_ze, v_zw, v_zsh, v_zsl, v_ust, v_zsc, out_mid.view,
                v_mgn, norm_mid.view, sel, n_mid, tiny_eps, false, bf16_mid.view);
            static_cast<void>(g.submit());
        });
        g.write(v_mgn, std::as_bytes(std::span(mid_gains)));

        // Two consumers (FP32 hc_read_rows + BF16 view) + shorter-chunk & offset scratch reuse + stale-view invalidation.
        std::vector<float> normal_gains(width, 1.0f);
        for (uint32_t c = 0; c < width; ++c) normal_gains[c] = 0.75f + float(c % 19u) * 0.03125f;
        const auto v_ngn = a.upload(normal_gains, false);
        constexpr uint32_t cap_rows = 160u;
        constexpr uint32_t cap_pad = 160u;
        std::vector<float> big_exp(uint64_t(cap_rows) * sel * channels, 0.125f);
        std::vector<float> big_w(uint64_t(cap_rows) * sel, 0.125f);
        std::vector<float> big_sh(uint64_t(cap_rows) * channels, -0.0625f);
        std::vector<float> big_sl(cap_rows, 0.25f);
        std::vector<float> big_st(uint64_t(cap_rows) * width, 0.5f);
        std::vector<float> big_sc(uint64_t(cap_rows) * branches, 0.25f);
        std::vector<float> big_scores(uint64_t(cap_rows) * width, 0.125f);
        std::vector<float> big_inj(uint64_t(cap_rows) * branches, 0.0f);
        for (size_t i = 0; i < big_st.size(); ++i) big_st[i] = float(int((i * 17 + 3) % 127) - 63) / 128.0f;

        const auto vb_exp = a.upload(big_exp, false), vb_w = a.upload(big_w, false), vb_sh = a.upload(big_sh, false);
        const auto vb_sl = a.upload(big_sl, false), vb_st = a.upload(big_st, false), vb_sc = a.upload(big_sc, false);
        const auto vb_scores = a.upload(big_scores), vb_inj = a.upload(big_inj);
        auto scratch_out = a.upload(std::vector<float>(uint64_t(cap_rows) * width, 0.0f), false);
        auto scratch_norm = a.upload(std::vector<float>(uint64_t(cap_rows) * width, 0.0f), false);
        auto scratch_bf16 = a.upload(std::vector<float>((uint64_t(cap_pad) * width) / 2u, 0.0f), false);
        auto hc_read_fused = a.upload(std::vector<float>(uint64_t(cap_rows) * channels, 0.0f), false);
        auto hc_scales_fused = a.upload(std::vector<float>(uint64_t(cap_rows) * branches, 0.0f), false);
        auto hc_read_ref = a.upload(std::vector<float>(uint64_t(cap_rows) * channels, 0.0f), false);
        auto hc_scales_ref = a.upload(std::vector<float>(uint64_t(cap_rows) * branches, 0.0f), false);

        // Long chunk n1 = 129 (padded = 160) followed in same batch by FP32 consumer hc_read_rows; BF16 view stays valid!
        constexpr uint32_t n1 = 129u, pad1 = 160u;
        const auto norm_n1 = g.slice(scratch_norm, 0, uint64_t(n1) * width * 4ull);
        const auto bf16_n1 = g.slice(scratch_bf16, 0, uint64_t(pad1) * width * 2ull);
        g.begin();
        g.prefill_mixture_hc_write_rms_2048_batch(
            g.slice(vb_exp, 0, uint64_t(n1) * sel * channels * 4ull),
            g.slice(vb_w, 0, uint64_t(n1) * sel * 4ull),
            g.slice(vb_sh, 0, uint64_t(n1) * channels * 4ull),
            g.slice(vb_sl, 0, uint64_t(n1) * 4ull),
            g.slice(vb_st, 0, uint64_t(n1) * width * 4ull),
            g.slice(vb_sc, 0, uint64_t(n1) * branches * 4ull),
            g.slice(scratch_out, 0, uint64_t(n1) * width * 4ull),
            v_ngn, norm_n1, sel, n1, eps, false, bf16_n1);
        // Consumer 1 reads FP32 norm_n1 without mutating it; Consumer 2 checks BF16 view remains valid!
        g.hc_read_rows(norm_n1, g.slice(vb_scores, 0, uint64_t(n1) * width * 4ull),
                       g.slice(vb_inj, 0, uint64_t(n1) * branches * 4ull),
                       g.slice(hc_read_fused, 0, uint64_t(n1) * channels * 4ull),
                       g.slice(hc_scales_fused, 0, uint64_t(n1) * branches * 4ull), n1);
        need(g.can_reuse_hc_norm_bf16({norm_n1, n1, width, uint64_t(width) * 4ull}, bf16_n1),
             "read-only FP32 consumer must leave BF16 view valid for second consumer");

        // Now reuse the same scratch for a SHORTER chunk n2 = 37 (padded = 64) at a NON-ZERO row offset (row_off = 16)!
        constexpr uint32_t row_off = 16u, n2 = 37u, pad2 = 64u;
        const auto norm_n2 = g.slice(scratch_norm, uint64_t(row_off) * width * 4ull, uint64_t(n2) * width * 4ull);
        const auto bf16_n2 = g.slice(scratch_bf16, uint64_t(row_off) * width * 2ull, uint64_t(pad2) * width * 2ull);
        g.prefill_mixture_hc_write_rms_2048_batch(
            g.slice(vb_exp, 0, uint64_t(n2) * sel * channels * 4ull),
            g.slice(vb_w, 0, uint64_t(n2) * sel * 4ull),
            g.slice(vb_sh, 0, uint64_t(n2) * channels * 4ull),
            g.slice(vb_sl, 0, uint64_t(n2) * 4ull),
            g.slice(vb_st, 0, uint64_t(n2) * width * 4ull),
            g.slice(vb_sc, 0, uint64_t(n2) * branches * 4ull),
            g.slice(scratch_out, uint64_t(row_off) * width * 4ull, uint64_t(n2) * width * 4ull),
            v_ngn, norm_n2, sel, n2, eps, false, bf16_n2);
        // Querying the old offset 0 or the longer row count n1 MUST be rejected!
        need(!g.can_reuse_hc_norm_bf16({norm_n1, n1, width, uint64_t(width) * 4ull}, bf16_n1),
             "stale longer/offset-0 BF16 view was not rejected after shorter offset chunk");
        need(!g.can_reuse_hc_norm_bf16({g.slice(scratch_norm, 0, uint64_t(n2) * width * 4ull), n2, width, uint64_t(width) * 4ull}, bf16_n2),
             "mismatched FP32 offset was not rejected");
        need(g.can_reuse_hc_norm_bf16({norm_n2, n2, width, uint64_t(width) * 4ull}, bf16_n2),
             "valid shorter-chunk offset BF16 view was unexpectedly rejected");

        // Overwriting FP32 norm_n2 in-place MUST immediately invalidate the cached BF16 view!
        g.activate(norm_n2, norm_n2, Activation::identity, 1.0f);
        need(!g.can_reuse_hc_norm_bf16({norm_n2, n2, width, uint64_t(width) * 4ull}, bf16_n2),
             "stale BF16 view survived an in-place FP32 overwrite");

        // Re-emit norm_n2/bf16_n2, then overwrite bf16_n2 directly -> MUST also invalidate!
        g.prefill_mixture_hc_write_rms_2048_batch(
            g.slice(vb_exp, 0, uint64_t(n2) * sel * channels * 4ull),
            g.slice(vb_w, 0, uint64_t(n2) * sel * 4ull),
            g.slice(vb_sh, 0, uint64_t(n2) * channels * 4ull),
            g.slice(vb_sl, 0, uint64_t(n2) * 4ull),
            g.slice(vb_st, 0, uint64_t(n2) * width * 4ull),
            g.slice(vb_sc, 0, uint64_t(n2) * branches * 4ull),
            g.slice(scratch_out, uint64_t(row_off) * width * 4ull, uint64_t(n2) * width * 4ull),
            v_ngn, norm_n2, sel, n2, eps, false, bf16_n2);
        need(g.can_reuse_hc_norm_bf16({norm_n2, n2, width, uint64_t(width) * 4ull}, bf16_n2),
             "re-emitted BF16 view was not valid");
        g.activate(bf16_n2, bf16_n2, Activation::identity, 1.0f);
        need(!g.can_reuse_hc_norm_bf16({norm_n2, n2, width, uint64_t(width) * 4ull}, bf16_n2),
             "stale BF16 view survived a BF16 scratch overwrite");
        static_cast<void>(g.submit());

        // Compare Consumer 1 (hc_read_rows on norm_n1 before norm_n2 overwrote rows 16..52) by re-running clean n1 vs unfused ref!
        g.begin();
        g.prefill_mixture_hc_write_rms_2048_batch(
            g.slice(vb_exp, 0, uint64_t(n1) * sel * channels * 4ull),
            g.slice(vb_w, 0, uint64_t(n1) * sel * 4ull),
            g.slice(vb_sh, 0, uint64_t(n1) * channels * 4ull),
            g.slice(vb_sl, 0, uint64_t(n1) * 4ull),
            g.slice(vb_st, 0, uint64_t(n1) * width * 4ull),
            g.slice(vb_sc, 0, uint64_t(n1) * branches * 4ull),
            g.slice(scratch_out, 0, uint64_t(n1) * width * 4ull),
            v_ngn, norm_n1, sel, n1, eps, false, bf16_n1);
        g.hc_read_rows(norm_n1, g.slice(vb_scores, 0, uint64_t(n1) * width * 4ull),
                       g.slice(vb_inj, 0, uint64_t(n1) * branches * 4ull),
                       g.slice(hc_read_fused, 0, uint64_t(n1) * channels * 4ull),
                       g.slice(hc_scales_fused, 0, uint64_t(n1) * branches * 4ull), n1);
        static_cast<void>(g.submit());

        auto ref_n1_out = a.upload(std::vector<float>(uint64_t(n1) * width, 0.0f), false);
        auto ref_n1_norm = a.upload(std::vector<float>(uint64_t(n1) * width, 0.0f), false);
        g.begin();
        g.prefill_mixture_hc_write_batch(
            g.slice(vb_exp, 0, uint64_t(n1) * sel * channels * 4ull),
            g.slice(vb_w, 0, uint64_t(n1) * sel * 4ull),
            g.slice(vb_sh, 0, uint64_t(n1) * channels * 4ull),
            g.slice(vb_sl, 0, uint64_t(n1) * 4ull),
            g.slice(vb_st, 0, uint64_t(n1) * width * 4ull),
            g.slice(vb_sc, 0, uint64_t(n1) * branches * 4ull),
            ref_n1_out, channels, sel, n1, false);
        g.rms_rows({ref_n1_out, n1, width, uint64_t(width) * 4ull}, v_ngn,
                   {ref_n1_norm, n1, width, uint64_t(width) * 4ull}, channels, eps, false);
        g.hc_read_rows(ref_n1_norm, g.slice(vb_scores, 0, uint64_t(n1) * width * 4ull),
                       g.slice(vb_inj, 0, uint64_t(n1) * branches * 4ull),
                       g.slice(hc_read_ref, 0, uint64_t(n1) * channels * 4ull),
                       g.slice(hc_scales_ref, 0, uint64_t(n1) * branches * 4ull), n1);
        static_cast<void>(g.submit());
        need(g.read(g.slice(hc_read_fused, 0, uint64_t(n1) * channels * 4ull)) ==
             g.read(g.slice(hc_read_ref, 0, uint64_t(n1) * channels * 4ull)),
             "downstream FP32 hc_read_rows consumer diverged from unfused reference");

        // Non-finite / negative-weight refusal across all 7 input buffers and clean recovery.
        const auto saved_fused_read = g.read(g.slice(hc_read_fused, 0, uint64_t(n2) * channels * 4ull));
        static_cast<void>(saved_fused_read);
        const auto run_n2_poison = [&](const std::function<void()>& mutate, const std::function<void()>& restore) {
            mutate();
            refuses(g, [&] {
                g.begin();
                g.prefill_mixture_hc_write_rms_2048_batch(
                    g.slice(vb_exp, 0, uint64_t(n2) * sel * channels * 4ull),
                    g.slice(vb_w, 0, uint64_t(n2) * sel * 4ull),
                    g.slice(vb_sh, 0, uint64_t(n2) * channels * 4ull),
                    g.slice(vb_sl, 0, uint64_t(n2) * 4ull),
                    g.slice(vb_st, 0, uint64_t(n2) * width * 4ull),
                    g.slice(vb_sc, 0, uint64_t(n2) * branches * 4ull),
                    g.slice(scratch_out, 0, uint64_t(n2) * width * 4ull),
                    v_ngn, g.slice(scratch_norm, 0, uint64_t(n2) * width * 4ull),
                    sel, n2, eps, false, g.slice(scratch_bf16, 0, uint64_t(pad2) * width * 2ull));
                static_cast<void>(g.submit());
            });
            restore();
        };
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float neg_w = -0.25f;
        run_n2_poison([&] { g.write_bytes(vb_exp, 12, std::as_bytes(std::span(&qnan, 1))); },
                      [&] { g.write(vb_exp, std::as_bytes(std::span(big_exp))); });
        run_n2_poison([&] { g.write_bytes(vb_w, 8, std::as_bytes(std::span(&neg_w, 1))); },
                      [&] { g.write(vb_w, std::as_bytes(std::span(big_w))); });
        run_n2_poison([&] { g.write_bytes(vb_sh, 4096, std::as_bytes(std::span(&pinf, 1))); },
                      [&] { g.write(vb_sh, std::as_bytes(std::span(big_sh))); });
        run_n2_poison([&] { g.write_bytes(vb_sl, 4, std::as_bytes(std::span(&qnan, 1))); },
                      [&] { g.write(vb_sl, std::as_bytes(std::span(big_sl))); });
        run_n2_poison([&] { g.write_bytes(vb_st, 20, std::as_bytes(std::span(&qnan, 1))); },
                      [&] { g.write(vb_st, std::as_bytes(std::span(big_st))); });
        run_n2_poison([&] { g.write_bytes(vb_sc, 4, std::as_bytes(std::span(&pinf, 1))); },
                      [&] { g.write(vb_sc, std::as_bytes(std::span(big_sc))); });
        run_n2_poison([&] { g.write_bytes(v_ngn, 16, std::as_bytes(std::span(&qnan, 1))); },
                      [&] { g.write(v_ngn, std::as_bytes(std::span(normal_gains))); });

        // Recovery check after all 7 poisoned submissions.
        g.begin();
        g.prefill_mixture_hc_write_rms_2048_batch(
            g.slice(vb_exp, 0, uint64_t(n1) * sel * channels * 4ull),
            g.slice(vb_w, 0, uint64_t(n1) * sel * 4ull),
            g.slice(vb_sh, 0, uint64_t(n1) * channels * 4ull),
            g.slice(vb_sl, 0, uint64_t(n1) * 4ull),
            g.slice(vb_st, 0, uint64_t(n1) * width * 4ull),
            g.slice(vb_sc, 0, uint64_t(n1) * branches * 4ull),
            g.slice(scratch_out, 0, uint64_t(n1) * width * 4ull),
            v_ngn, norm_n1, sel, n1, eps, false, bf16_n1);
        static_cast<void>(g.submit());
        need(g.read(g.slice(scratch_out, 0, uint64_t(n1) * width * 4ull)) == g.read(ref_n1_out) &&
             g.read(norm_n1) == g.read(ref_n1_norm),
             "Qwen4 fused mixture+HC+RMS failed 0-ULP recovery after poisoned batches");
    }
    std::cout << "{\"event\":\"qwen4_mixture_hc_write_rms_2048_controls\",\"passed\":true,\"max_rows\":4096,\"bf16_rne_midpoints\":true,\"dual_consumer_and_stale_view_rejection\":true}\n";
}

void bench_qwen4_mixture_hc_rms_254(const char* library) {
    constexpr uint32_t branches = 4u, channels = 2048u, width = branches * channels, sel = 8u, boundaries = 39u;
    constexpr float eps = 1e-6f;
    for (const uint32_t rows : {512u, 4096u}) {
        const uint32_t pad_rows = ((rows + 31u) / 32u) * 32u;
        MetalGraph g(library, 2048ull << 20);
        g.configure_small_gemv(16);
        g.configure_block_gemv(3);
        g.configure_prefill_dense_f32(true);
        g.configure_prefill_grouped_f32(true);
        g.configure_prefill_dense_staged_f32(true);
        g.configure_prefill_hc_rows(true);
        g.prepare_hc_rows();
        g.prepare_prefill_top10_mixture();
        g.prepare_gdn_chunk();
        Assets a{g, {}};

        std::vector<float> exp_h(uint64_t(rows) * sel * channels, 0.0625f);
        std::vector<float> w_h(uint64_t(rows) * sel, 0.125f);
        std::vector<float> sh_h(uint64_t(rows) * channels, -0.03125f);
        std::vector<float> sl_h(rows, 0.25f);
        std::vector<float> st_h(uint64_t(rows) * width, 0.5f);
        std::vector<float> sc_h(uint64_t(rows) * branches, 0.25f);
        std::vector<float> gn_h(width, 1.0f);
        for (size_t i = 0; i < st_h.size(); i += 17) st_h[i] = float(int(i % 127) - 63) / 128.0f;

        const auto v_exp = a.upload(exp_h), v_w = a.upload(w_h), v_sh = a.upload(sh_h), v_sl = a.upload(sl_h);
        const auto v_st = a.upload(st_h), v_sc = a.upload(sc_h), v_gn = a.upload(gn_h);
        const auto v_out = a.upload(std::vector<float>(uint64_t(rows) * width, 0.0f), false);
        const auto v_norm = a.upload(std::vector<float>(uint64_t(rows) * width, 0.0f), false);
        const auto v_bf16 = a.upload(std::vector<float>((uint64_t(pad_rows) * width) / 2u, 0.0f), false);

        const auto run_stock = [&] {
            std::optional<CommandTiming> tm;
            g.begin();
            try {
                for (uint32_t b = 0; b < boundaries; ++b) {
                    for (uint32_t off = 0; off < rows; off += 512u) {
                        const uint32_t sub = std::min(512u, rows - off);
                        g.prefill_mixture_hc_write_batch(
                            g.slice(v_exp, uint64_t(off) * sel * channels * 4ull, uint64_t(sub) * sel * channels * 4ull),
                            g.slice(v_w, uint64_t(off) * sel * 4ull, uint64_t(sub) * sel * 4ull),
                            g.slice(v_sh, uint64_t(off) * channels * 4ull, uint64_t(sub) * channels * 4ull),
                            g.slice(v_sl, uint64_t(off) * 4ull, uint64_t(sub) * 4ull),
                            g.slice(v_st, uint64_t(off) * width * 4ull, uint64_t(sub) * width * 4ull),
                            g.slice(v_sc, uint64_t(off) * branches * 4ull, uint64_t(sub) * branches * 4ull),
                            g.slice(v_out, uint64_t(off) * width * 4ull, uint64_t(sub) * width * 4ull),
                            channels, sel, sub, false);
                    }
                    for (uint32_t off = 0; off < rows; off += 512u) {
                        const uint32_t sub = std::min(512u, rows - off);
                        g.rms_rows({g.slice(v_out, uint64_t(off) * width * 4ull, uint64_t(sub) * width * 4ull), sub, width, uint64_t(width) * 4ull},
                                   v_gn,
                                   {g.slice(v_norm, uint64_t(off) * width * 4ull, uint64_t(sub) * width * 4ull), sub, width, uint64_t(width) * 4ull},
                                   channels, eps, false);
                    }
                }
                return g.submit(&tm);
            } catch (...) {
                try { g.abort(); } catch (...) {}
                throw;
            }
        };
        const auto run_fused = [&](bool emit_bf16) {
            std::optional<CommandTiming> tm;
            g.begin();
            for (uint32_t b = 0; b < boundaries; ++b) {
                g.prefill_mixture_hc_write_rms_2048_batch(
                    v_exp, v_w, v_sh, v_sl, v_st, v_sc, v_out, v_gn, v_norm,
                    sel, rows, eps, false, emit_bf16 ? v_bf16 : GpuView{});
            }
            return g.submit(&tm);
        };

        for (const bool emit_bf16 : {false, true}) {
            double stock_gpu_sum = 0.0, fused_gpu_sum = 0.0, stock_wall_sum = 0.0, fused_wall_sum = 0.0;
            uint64_t stock_disp = 0, fused_disp = 0;
            constexpr int warmup_pairs = 2, measured_pairs = 6;
            for (int p = 0; p < warmup_pairs + measured_pairs; ++p) {
                BatchResult bs{}, bf{};
                if (p % 2 == 0) {
                    bs = run_stock();
                    bf = run_fused(emit_bf16);
                } else {
                    bf = run_fused(emit_bf16);
                    bs = run_stock();
                }
                stock_disp = bs.dispatches;
                fused_disp = bf.dispatches;
                if (p >= warmup_pairs) {
                    stock_gpu_sum += bs.gpu_ms;
                    fused_gpu_sum += bf.gpu_ms;
                    stock_wall_sum += bs.wall_ms;
                    fused_wall_sum += bf.wall_ms;
                }
            }
            std::cout << "{\"event\":\"qwen4_254_boundary_bench\",\"rows\":" << rows
                      << ",\"boundaries\":" << boundaries
                      << ",\"emit_bf16\":" << (emit_bf16 ? "true" : "false")
                      << ",\"stock_dispatches\":" << stock_disp
                      << ",\"fused_dispatches\":" << fused_disp
                      << ",\"stock_gpu_ms\":" << (stock_gpu_sum / measured_pairs)
                      << ",\"fused_gpu_ms\":" << (fused_gpu_sum / measured_pairs)
                      << ",\"stock_wall_ms\":" << (stock_wall_sum / measured_pairs)
                      << ",\"fused_wall_ms\":" << (fused_wall_sum / measured_pairs)
                      << "}\n";
        }
    }
}
}
int main(int argc,char** argv){try{
    need(argc==2||(argc==3&&(std::string(argv[2])=="serial"||std::string(argv[2])=="shared-kernels"||std::string(argv[2])=="qwen4-mixture-hc-rms"||std::string(argv[2])=="bench-qwen4-254")),"usage: test-hc_rows OWNED_METALLIB [serial|shared-kernels|qwen4-mixture-hc-rms|bench-qwen4-254]");std::cout<<std::setprecision(17);
    if(argc==3&&std::string(argv[2])=="shared-kernels"){shared_kernels(argv[1]);return 0;}
    if(argc==3&&std::string(argv[2])=="qwen4-mixture-hc-rms"){qwen4_mixture_hc_write_rms_2048_controls(argv[1]);return 0;}
    if(argc==3&&std::string(argv[2])=="bench-qwen4-254"){bench_qwen4_mixture_hc_rms_254(argv[1]);return 0;}
    MetalGraph g(argv[1],512ull<<20);g.configure_small_gemv(16);g.configure_block_gemv(3);g.configure_concurrent_dispatch(argc==2);g.prepare_hc_rows();
    std::cout<<"{\"event\":\"hc_rows_settings\",\"concurrent\":"<<(argc==2?"true":"false")<<",\"split_columns\":16,\"branches\":4,\"channels\":2560,\"warmup_pairs\":2,\"measured_pairs\":6,\"scope\":\"generated HC injection and residual read/write only, no down/up, normalisation, target state or serving\",\"performance_qualified\":false}\n";
    const auto initial=g.memory().live_bytes;for(uint32_t n:{2u,3u,17u,32u,511u,512u}){test_case(g,n);need(g.memory().live_bytes==initial,"HC row fixture leaked graph storage");}
    if(argc==2)shared_kernels(argv[1]);
    qwen4_mixture_hc_write_rms_2048_controls(argv[1]);
    std::cout<<"{\"event\":\"hc_rows_complete\",\"passed\":true,\"model_loaded\":false,\"performance_qualified\":false}\n";return 0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
