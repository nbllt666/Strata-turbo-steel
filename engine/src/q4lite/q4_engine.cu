// src/q4lite/q4_engine.cu - see q4_engine.hpp
#include "q4_engine.hpp"

#include "q4_glue.hpp"
#include "q4_mixers.hpp"
#include "q4_loop.hpp"
#include "q4_hc.hpp"
#include "q4_moe.hpp"
#include "q4_router.hpp"
#include "q4_spec.hpp"
#include "ling32_kernels.hpp"
#include "strata/kernels/ngram.hpp"
// `STEER` v1：协议解析 + 方向表（`engine/src/steer/`，两个 host 源编进 q4lite_core）与 path-B 注入核（q4lite_gpu）。
#include "../steer/steer_tables.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {
bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
template <class T>
bool dalloc(T** p, size_t n, const char* what, std::string& err) {
    return cu_ok(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(T)), what, err);
}

// the routed-expert math of one layer (KEXP's kernels: per-expert codes 1..8; xr is the FWHT-128 rotated input)
struct MoeScratch {
    gpu::GroupWork gw;
    int* ctr = nullptr;
    bool tc = false;          // tensor-core grouped kernels for batches of >= tc_min_n tokens
    int tc_min_n = 64, tc_mode = 0;
    unsigned tc_mask = 0;     // the expert codes of the model
};
// the codes of the loaded experts: the tensor-core kernels have codes 1 and 3..8 (code 2, or no experts loaded yet: the scalar grouped kernels)
bool tc_codes_ok(const GpuModel& m, MoeScratch& ms) {
    unsigned mask = 0;
    for (int code = 0; code < 16; ++code) if (m.has_code[code]) mask |= 1u << code;
    ms.tc_mask = mask;
    return mask != 0 && (mask & ~((1u << 1) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8))) == 0;
}
void moe_routed(const GpuModel& m, MoeScratch& ms, int grouped_min_n, int il, int N, const int* d_idx, const float* d_xr, float* d_gu, float* d_act, float* d_ye, cudaStream_t s) {
    const Q4Cfg& c = m.cfg;
    const int lb = il * c.n_exp;
    const int P = N * c.top_k;
    static const bool use_fused = std::getenv("STRATA_Q4_FUSED") != nullptr;   // the three-kernel chain is faster at N = 1 (KEXP: 33-43 us vs 52-58 us)
    if (use_fused && N == 1 && gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)) {
        gpu::moe_experts_fused(m.d_sec4, m.d_experts, lb, d_idx, c.top_k, c.D, c.I_moe, d_xr, 0.0f, false, d_gu, d_ye, ms.ctr, m.d_slab_ptrs, s);
    } else if (ms.tc && N >= ms.tc_min_n && ms.gw.perm && tc_codes_ok(m, ms)) {
        gpu::grouped_tc_route(ms.gw, d_idx, P, s);
        gpu::grouped_tc_gu(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, ms.tc_mode, ms.tc_mask, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, m.d_slab_ptrs);
        gpu::grouped_tc_dn(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, d_act, d_ye, ms.tc_mode, ms.tc_mask, s);
    } else if (grouped_min_n > 0 && N >= grouped_min_n && ms.gw.perm) {
        gpu::grouped_route(ms.gw, d_idx, P, s);
        gpu::grouped_gu(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, m.d_slab_ptrs);
        gpu::grouped_dn(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, d_act, d_ye, s);
    } else {
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_xr, false, d_gu, s, m.d_slab_ptrs);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, m.d_slab_ptrs);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act, false, d_ye, s, m.d_slab_ptrs);
    }
}
}  // namespace

// `STEER` v1 的引擎侧运行状态（文档 §7 协议 / §8 固定 GPU 表 / §9 数值契约；`engine_patch/STEER_PROTOCOL.md` §10 / §14）。
// COLD 期一次：方向表（host 全表 + 一份 device 副本）、缺省 ω̃ / τ、固定审计账本、path-B 的 host 残差暂存。
// 每请求：一套 flat unit（≤ 64，按 layer 分组）+ 可选的三表行 + 审计行容量。
struct SteerRun {
    static constexpr int kAuditRows = 8192;   // 审计账本的 token 容量（COLD 期固定 cudaMallocHost，§9 每 unit 每 token 8B）
    strata::steer::SteerTables tables;        // dirs[slot][layer][hidden] + axis[layer][hidden]
    bool tables_ok = false;                   // load + replicate_to_device + upload_omega_tau 都成功
    std::string tables_err;                   // COLD 期失败原因（启动时 `ERR steer_tables: ...`）
    bool enabled = false;                     // `STEER` 行的 enabled：唯一权威开关（sticky，false 显式清除）
    unsigned long long request_id = 0;
    int n_units = 0, loaded_dirs = 0;
    strata::steer::SteerUnit units[strata::steer::kMaxUnits];   // 按 layer 升序分组（层内保持请求顺序）
    int unit_base[strata::steer::kLayerMax + 1] = {};           // 该 layer 的 unit 在 units[] 里的起点
    int unit_count[strata::steer::kLayerMax + 1] = {};          // 该 layer 的 unit 数（0 = 该层不注入）
    float epsilon[strata::steer::kGroupCount] = {0.0f, 0.0f};
    int hidden = 0, n_streams = 1;            // 引擎几何（q4_lite：2048 / hc = 4）
    std::vector<float> omega, tau;            // [num_layers][n_streams] / [num_layers]；请求给了就覆盖 COLD 固定表
    strata::steer::SteerAuditSlot* audit_host = nullptr;   // pinned 账本 [kAuditRows][kMaxUnits]（path-B launcher 直接写 host）
    long long audit_rows = 0;                 // 本请求已写的 token 行
    int audit_tokens = 0;                     // 本请求容量 = min(audit.max_tokens, kAuditRows)
    float* res_host = nullptr;                // path-B launcher 的 host 残差暂存 [max_tokens][hc*D]
    long long injected_layers = 0, failures = 0;
};

struct Q4Engine::Impl {
    cudaStream_t s = nullptr, s2 = nullptr;   // s2: the shared expert runs beside the router and the routed experts
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    std::unique_ptr<Mixers> mix;
    std::unique_ptr<LoopAdapter> loop;   // opt.loop_passes >= 2
    bool loop_bypass = false;            // set_loop_bypass: the stock single pass
    float *loop_anchor = nullptr, *loop_mprev = nullptr;   // [max_tokens, hc*D]: the core's input state, the previous pass's exit state
    strata::kernels::PleTable* ple = nullptr;
    PleHash hash;
    int32_t ple_ctx[2];
    std::vector<int32_t> ids_hist;     // all tokens fed so far (PLE needs only the last two; kept for debugging)
    // device buffers
    int* d_ids = nullptr;
    float *h = nullptr, *hn = nullptr, *u = nullptr, *x = nullptr, *y = nullptr, *t = nullptr, *raw = nullptr;
    float *xr = nullptr, *rlog = nullptr, *rw = nullptr, *sh_a = nullptr, *sh_y = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr;
    int* ridx = nullptr;
    float *ple_emb = nullptr, *ple_key = nullptr, *ple_kn = nullptr, *ple_qn = nullptr, *ple_val = nullptr, *ple_gv = nullptr, *ple_gvn = nullptr, *ple_hist = nullptr, *ple_tmp = nullptr;
    float *lg = nullptr, *xlast = nullptr;
    int* d_argmax = nullptr;
    float* ple_snap = nullptr;         // speculative window: PLE conv history before the window
    int32_t ple_ctx_save[2] = {0, 0};
    int spec_pos0 = 0, spec_n = 0;
    bool spec_open = false;
    std::vector<int> spec_ids;
    // graph-based speculative windows (spec_launch): one verify graph and one commit graph per window size n = 2..16
    int* d_keep = nullptr;             // device: the accepted count of the last window
    int* d_p0 = nullptr;               // device: the position of the window's first token
    int h_p0 = 0;
    bool win_req = false, win_mode = false;
    int win_state[17] = {0};           // per n: 0 fresh, 1 warmed up (one eager window), 2 graphs captured
    cudaGraphExec_t gwin[17] = {nullptr}, gcom[17] = {nullptr};
    int win_start_ctx[2] = {0, 0};
    // sampling windows (host accept): the verify graph without the accept kernel, the commit launched later with the host's keep
    bool win_sample = false;
    int win_n = 0;
    int win_stateS[17] = {0}, win_stateCS[17] = {0};
    cudaGraphExec_t gwinS[17] = {nullptr}, gcomS[17] = {nullptr};
    float *rot = nullptr, *trot = nullptr, *shr = nullptr, *ple_embr = nullptr;   // FWHT-128 domain copies (all dense S_K weights live in that domain)
    // embed_tokens on the host (12 GB cards): the S8_K rows of the N tokens are copied to d_embrows, embed_s8k then reads them with the ids 0..N-1 (d_iota)
    uint8_t *d_embrows = nullptr, *h_embstage = nullptr;
    int* d_iota = nullptr;
    size_t embrow_bytes = 0;
    MoeScratch moe;
    unsigned int* rctr = nullptr;   // the fused router's ticket counter
    bool graphs = true, graph_ready = false, gdn_pos_dirty = false, has_ple = false;
    std::vector<cudaGraphExec_t> gexec;   // decode graphs: one per segment between two eager points
    std::vector<float> ple_host;
    std::vector<uint32_t> ple_rows;
    // the PLE rows of the NEXT prefill chunk, gathered on the host while the GPU runs this one (hint_next): valid for exactly these ids and this context
    std::vector<int32_t> hint, pre_ids;
    std::vector<float> pre_host;
    std::vector<uint32_t> pre_rows;
    int32_t pre_ctx[2] = {0, 0};
    bool pre_valid = false;
    std::unique_ptr<SteerRun> steer;   // `STEER` v1：COLD 期 steer_load() 才分配（未给 --steer-vectors 时为 null → 恒等）
    int V = 0;
};

Q4Engine::Q4Engine() : p_(new Impl) {}
Q4Engine::~Q4Engine() { destroy(); }

bool Q4Engine::init(GpuModel& model, const EngineOptions& o, strata::kernels::PleTable* ple, std::string& err) {
    destroy();
    m_ = &model;
    opt = o;
    if (opt.logits_rows <= 0) opt.logits_rows = opt.max_tokens;
    auto env_int = [](const char* name, int dflt) { const char* e = std::getenv(name); return e && e[0] ? std::atoi(e) : dflt; };
#if defined(STRATA_USE_HIP)
    constexpr int kTcDefault = 0;   // the HIP tensor-core paths are Ling's (gemv_sk g_tc_min_n), not these kernels
#else
    constexpr int kTcDefault = 1;   // CUDA sm_70+: tensor-core prefill is the default (STRATA_Q4_TC_MIN_N=0 / STRATA_Q4_MOE_TC=0 turn it off)
#endif
    if (opt.tc_min_n < 0) opt.tc_min_n = kTcDefault ? env_int("STRATA_Q4_TC_MIN_N", 32) : 0;
    if (opt.tc_mode < 0) opt.tc_mode = env_int("STRATA_Q4_TC_MODE", 0);
#if defined(STRATA_USE_HIP)
    if (opt.moe_tc < 0) opt.moe_tc = env_int("STRATA_Q4_MOE_TC", 1);   // HIP: the WMMA grouped experts are on by default (gfx11 / gfx12, golden unchanged); STRATA_Q4_MOE_TC=0 turns them off
#else
    if (opt.moe_tc < 0) opt.moe_tc = env_int("STRATA_Q4_MOE_TC", kTcDefault);
#endif
    gpu::g_dense_tc_min_n = opt.tc_min_n;   // process-wide switch of the dense projections (q4_model.hpp gemv_dense): batches with N >= tc_min_n go to the tensor-core GEMM
    gpu::g_dense_tc_mode = opt.tc_mode;
    const Q4Cfg& c = model.cfg;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
#if defined(STRATA_USE_HIP)
    {   // AMD wave32 WMMA (gfx11 / gfx12): the trunk projections of prompt batches go through Ling's WMMA GEMM (exact integer weights, group-scaled hi/lo activations, tc mode 2), as the Ling engine's defaults do;
        // other AMD targets (RDNA2) keep the dp4a / float GEMV.  STRATA_Q4_TC_MIN_N=0 turns it off, n > 0 sets the batch size from which it is used.
        cudaDeviceProp dp{};
        if (cudaGetDeviceProperties(&dp, opt.device) == cudaSuccess && (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0 || std::strncmp(dp.gcnArchName, "gfx12", 5) == 0)) {
            const char* e = std::getenv("STRATA_Q4_TC_MIN_N");
            ling32::gpu::g_tc_min_n = e ? std::atoi(e) : 16;
            ling32::gpu::g_tc_mode = 2;
            if (std::strncmp(dp.gcnArchName, "gfx12", 5) == 0) {
                if (ling32::gpu::g_w2_nt == 0) ling32::gpu::g_w2_nt = 4;
                if (ling32::gpu::g_w2_etn == 0) ling32::gpu::g_w2_etn = 2;
                if (ling32::gpu::g_w2_pack < 0) ling32::gpu::g_w2_pack = 1;
            } else {
                ling32::gpu::g_w2_pack = 0;
            }
        }
    }
#endif
    Impl& I = *p_;
    I.V = c.V;
    I.ple = ple;
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s, cudaStreamNonBlocking), "stream", err)) return false;
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s2, cudaStreamNonBlocking), "stream 2", err) || !cu_ok(cudaEventCreateWithFlags(&I.ev_fork, cudaEventDisableTiming), "event", err) ||
        !cu_ok(cudaEventCreateWithFlags(&I.ev_join, cudaEventDisableTiming), "event", err))
        return false;
    const size_t M = opt.max_tokens, D = c.D, HD = c.hcD();
    bool ok = dalloc(&I.d_ids, M, "ids", err) && dalloc(&I.h, M * HD, "h", err) && dalloc(&I.hn, M * HD, "hn", err) && dalloc(&I.u, M * HD, "u", err) &&
              dalloc(&I.x, M * D, "x", err) && dalloc(&I.y, M * D, "y", err) && dalloc(&I.t, M * c.hc_rank, "t", err) && dalloc(&I.raw, M * c.hc, "raw", err) &&
              dalloc(&I.xr, M * D, "xr", err) && dalloc(&I.rlog, M * c.n_exp, "rlog", err) && dalloc(&I.rw, M * c.top_k, "rw", err) && dalloc(&I.ridx, M * c.top_k, "ridx", err) &&
              dalloc(&I.sh_a, M * c.I_shared, "sh_a", err) && dalloc(&I.sh_y, M * D, "sh_y", err) && dalloc(&I.sg, M, "sg", err) &&
              dalloc(&I.gu, M * c.top_k * 2 * c.I_moe, "gu", err) && dalloc(&I.act, M * c.top_k * c.I_moe, "act", err) && dalloc(&I.ye, M * c.top_k * D, "ye", err) &&
              dalloc(&I.lg, static_cast<size_t>(opt.logits_rows) * c.V, "logits", err) && dalloc(&I.xlast, static_cast<size_t>(opt.logits_rows) * D, "xlast", err) &&
              dalloc(&I.rot, M * HD, "rot", err) && dalloc(&I.trot, M * c.hc_rank, "trot", err) && dalloc(&I.shr, M * c.I_shared, "shr", err);
    if (!ok) return false;
    if (model.h_embed) {
        I.embrow_bytes = static_cast<size_t>(D / 256) * 262;
        std::vector<int> iota(M);
        for (size_t i = 0; i < M; ++i) iota[i] = static_cast<int>(i);
        ok = cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_embrows), M * I.embrow_bytes), "embed rows", err) && cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_embstage), M * I.embrow_bytes), "embed stage", err) &&
             dalloc(&I.d_iota, M, "iota", err) && cu_ok(cudaMemcpy(I.d_iota, iota.data(), M * sizeof(int), cudaMemcpyHostToDevice), "iota H2D", err);
        if (!ok) return false;
    }
    bool has_ple = false;
    for (const Layer& l : model.layers) has_ple = has_ple || l.ple.present;
    I.has_ple = has_ple;
#if defined(STRATA_USE_HIP)
    // HIP graphs cost more than they save on RDNA (R9700, Compact: 46 tok/s with, 68 without): off unless STRATA_Q4_GRAPH=1
    I.graphs = std::getenv("STRATA_Q4_GRAPH") != nullptr && std::getenv("STRATA_Q4_GRAPH")[0] == '1';
#else
    I.graphs = std::getenv("STRATA_Q4_GRAPH") == nullptr || std::getenv("STRATA_Q4_GRAPH")[0] != '0';
#endif
    if (has_ple) {
        const size_t pe = static_cast<size_t>(c.ple_dim);
        ok = dalloc(&I.ple_emb, M * pe, "ple_emb", err) && dalloc(&I.ple_embr, M * pe, "ple_embr", err) && dalloc(&I.ple_key, M * HD, "ple_key", err) && dalloc(&I.ple_kn, M * HD, "ple_kn", err) && dalloc(&I.ple_qn, M * HD, "ple_qn", err) &&
             dalloc(&I.ple_val, M * D, "ple_val", err) && dalloc(&I.ple_gv, M * HD, "ple_gv", err) && dalloc(&I.ple_gvn, M * HD, "ple_gvn", err) &&
             dalloc(&I.ple_hist, HD * (c.ple_conv_k - 1) * c.ngram, "ple_hist", err) && dalloc(&I.ple_tmp, HD * (c.ple_conv_k - 1) * c.ngram, "ple_tmp", err) &&
             dalloc(&I.ple_snap, HD * (c.ple_conv_k - 1) * c.ngram, "ple_snap", err);
        if (!ok) return false;
        I.ple_host.resize(M * pe);
        I.ple_rows.resize(M * c.ngram_heads * (c.ngram - 1));
        I.pre_rows.resize(I.ple_rows.size());
        I.hash.init(c.ngram, c.ngram_heads, c.ngram_vocab_base, c.V, c.ngram_seed, 0, c.eos_id);
    }
    if (!dalloc(&I.d_argmax, static_cast<size_t>(opt.logits_rows), "argmax", err) || !dalloc(&I.d_keep, 8, "keep", err) || !dalloc(&I.d_p0, 8, "p0", err)) return false;
    if (!gpu::moe_init(opt.device)) { err = "moe_init failed"; return false; }
    if (!dalloc(&I.moe.ctr, 32, "moe ctr", err)) return false;
    cudaMemset(I.moe.ctr, 0, 32 * sizeof(int));
    if (!dalloc(&I.rctr, 8, "router ctr", err)) return false;
    cudaMemset(I.rctr, 0, 8 * sizeof(unsigned int));
    if (!gpu::grouped_alloc(I.moe.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed"; return false; }
    if (opt.moe_tc_min_tokens < 0) opt.moe_tc_min_tokens = env_int("STRATA_Q4_MOE_TC_MIN_N", 64);
    if (opt.moe_tc_mode < 0) opt.moe_tc_mode = env_int("STRATA_Q4_MOE_TC_MODE", 0);
    I.moe.tc_min_n = opt.moe_tc_min_tokens;
    I.moe.tc_mode = opt.moe_tc_mode;
    I.moe.tc = opt.moe_tc > 0 && gpu::grouped_tc_available(opt.device);   // the expert codes are read per call (the experts may be loaded after init)
    if (opt.loop_passes >= 2) {   // the owner's Loop: loaded before the mixers so that they know the core range
        I.loop.reset(new LoopAdapter);
        if (!I.loop->load(opt.loop_file, opt.loop_coda, opt.loop_passes, c.D, c.hc, c.n_layers, opt.max_tokens, opt.device, err)) return false;
        opt.loop_core_start = I.loop->core_start();
        opt.loop_core_end = I.loop->core_end();
        if (!dalloc(&I.loop_anchor, M * HD, "loop anchor", err) || !dalloc(&I.loop_mprev, M * HD, "loop mprev", err)) return false;
        I.graphs = false;   // the decode graphs know nothing of the extra passes
        std::fprintf(stderr, "q4lite: %s\n", I.loop->summary().c_str());
    }
    I.mix = make_mixers();
    if (!I.mix || !I.mix->init(model, opt, err)) {
        if (err.empty()) err = "the token mixers failed to initialise";
        return false;
    }
    reset();
    return true;
}

void Q4Engine::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    if (I.steer) {   // `STEER` v1：pinned 暂存 / 审计账本 / 方向表副本
        if (I.steer->res_host) { cudaFreeHost(I.steer->res_host); I.steer->res_host = nullptr; }
        if (I.steer->audit_host) { cudaFreeHost(I.steer->audit_host); I.steer->audit_host = nullptr; }
        I.steer->tables.free();
        I.steer.reset();
    }
    for (cudaGraphExec_t g : I.gexec) if (g) cudaGraphExecDestroy(g);
    I.gexec.clear();
    for (int n = 0; n < 17; ++n) {
        if (I.gwin[n]) { cudaGraphExecDestroy(I.gwin[n]); I.gwin[n] = nullptr; }
        if (I.gcom[n]) { cudaGraphExecDestroy(I.gcom[n]); I.gcom[n] = nullptr; }
        if (I.gwinS[n]) { cudaGraphExecDestroy(I.gwinS[n]); I.gwinS[n] = nullptr; }
        if (I.gcomS[n]) { cudaGraphExecDestroy(I.gcomS[n]); I.gcomS[n] = nullptr; }
        I.win_state[n] = I.win_stateS[n] = I.win_stateCS[n] = 0;
    }
    if (I.d_keep) { cudaFree(I.d_keep); I.d_keep = nullptr; }
    if (I.d_p0) { cudaFree(I.d_p0); I.d_p0 = nullptr; }
    I.graph_ready = false;
    if (I.mix) { I.mix->destroy(); I.mix.reset(); }
    if (I.loop) { I.loop->destroy(); I.loop.reset(); }
    if (I.loop_anchor) { cudaFree(I.loop_anchor); I.loop_anchor = nullptr; }
    if (I.loop_mprev) { cudaFree(I.loop_mprev); I.loop_mprev = nullptr; }
    gpu::grouped_free(I.moe.gw);
    gpu::dense_release();
    if (I.moe.ctr) { cudaFree(I.moe.ctr); I.moe.ctr = nullptr; }
    if (I.rctr) { cudaFree(I.rctr); I.rctr = nullptr; }
    float** fp[] = {&I.h, &I.hn, &I.u, &I.x, &I.y, &I.t, &I.raw, &I.xr, &I.rlog, &I.rw, &I.sh_a, &I.sh_y, &I.sg, &I.gu, &I.act, &I.ye, &I.ple_emb, &I.ple_key, &I.ple_kn, &I.ple_qn, &I.ple_val,
                    &I.ple_gv, &I.ple_gvn, &I.ple_hist, &I.ple_tmp, &I.lg, &I.xlast, &I.rot, &I.trot, &I.shr, &I.ple_embr, &I.ple_snap};
    for (float** p : fp) if (*p) { cudaFree(*p); *p = nullptr; }
    if (I.d_ids) { cudaFree(I.d_ids); I.d_ids = nullptr; }
    if (I.d_embrows) { cudaFree(I.d_embrows); I.d_embrows = nullptr; }
    if (I.d_iota) { cudaFree(I.d_iota); I.d_iota = nullptr; }
    if (I.h_embstage) { cudaFreeHost(I.h_embstage); I.h_embstage = nullptr; }
    if (I.d_argmax) { cudaFree(I.d_argmax); I.d_argmax = nullptr; }
    I.spec_open = false;
    if (I.ridx) { cudaFree(I.ridx); I.ridx = nullptr; }
    if (I.s) { cudaStreamDestroy(I.s); I.s = nullptr; }
    if (I.s2) { cudaStreamDestroy(I.s2); I.s2 = nullptr; }
    if (I.ev_fork) { cudaEventDestroy(I.ev_fork); I.ev_fork = nullptr; }
    if (I.ev_join) { cudaEventDestroy(I.ev_join); I.ev_join = nullptr; }
    m_ = nullptr;
}

void Q4Engine::set_loop_bypass(bool b) { p_->loop_bypass = b; }
bool Q4Engine::loop_loaded() const { return p_->loop != nullptr; }

void Q4Engine::set_graphs(bool on) { if (p_) p_->graphs = on && p_->graphs; }

void Q4Engine::reset() {
    Impl& I = *p_;
    pos_ = 0;
    I.ids_hist.clear();
    I.ple_ctx[0] = I.ple_ctx[1] = m_ ? m_->cfg.eos_id : 248044;
    I.pre_valid = false;
    I.hint.clear();
    if (I.ple_hist) cudaMemsetAsync(I.ple_hist, 0, sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram, I.s);
    if (I.mix) I.mix->reset();
    cudaStreamSynchronize(I.s);
}

void Q4Engine::hint_next(const int* ids, int n) {
    if (!p_) return;
    if (ids && n > 0) p_->hint.assign(ids, ids + n);
    else p_->hint.clear();
}

std::string Q4Engine::profile_report(bool reset) {
    std::string r;
    double tot = 0;
    for (auto& kv : prof_ms_) tot += kv.second;
    char b[160];
    for (auto& kv : prof_ms_) {
        std::snprintf(b, sizeof b, "  %-18s %8.3f ms/call  %5.1f %%\n", kv.first.c_str(), kv.second / std::max(1, prof_calls_), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %d calls\n", tot / std::max(1, prof_calls_), prof_calls_);
    r += b;
    if (reset) { prof_ms_.clear(); prof_calls_ = 0; }
    return r;
}

bool Q4Engine::last_streams(std::vector<float>& out, int rows, std::string& err) {
    const size_t HD = m_->cfg.hcD();
    out.resize(static_cast<size_t>(rows) * HD);
    return cu_ok(cudaMemcpy(out.data(), p_->h, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "streams D2H", err);
}

// --------------------------------------------------------------------------------------------------- `STEER` v1
// 契约：独立推理服务_Strata双引擎_工程实现文档_v4.0.md §7（协议）/ §8（改造清单）/ §9（数值契约）与
// engine_patch/STEER_PROTOCOL.md §10（集成调用点）/ §13（方向表）/ §14（路径 B）。本文件只做接线：协议解析在
// steer_protocol.cpp、方向表在 steer_tables.cpp、Step 1-9 在 steer_apply.cu（compose_step 的唯一调用点），
// 这里不出现任何数值公式。

bool Q4Engine::steer_active() const {
    return p_ && p_->steer && p_->steer->enabled && p_->steer->tables_ok && p_->steer->n_units > 0;
}

Q4Engine::SteerInfo Q4Engine::steer_info() const {
    SteerInfo out;
    if (!p_ || !p_->steer) return out;
    const SteerRun& s = *p_->steer;
    out.tables_ok = s.tables_ok;
    out.enabled = s.enabled;
    out.n_units = s.n_units;
    out.loaded_dirs = s.loaded_dirs;
    out.n_streams = s.n_streams;
    out.hidden = s.hidden;
    out.request_id = s.request_id;
    out.injected_layers = s.injected_layers;
    out.audit_rows = s.audit_rows;
    out.failures = s.failures;
    return out;
}

/// COLD 期一次：读方向表 → 上卡 → 缺省 ω̃ / τ → 固定审计账本与 host 残差暂存。几何全部取自模型（`Q4Cfg`：D = 2048、
/// n_layers = 40、hc = 4），不写死。失败只打印 `ERR steer_tables: ...` 并让注入恒等（服务照常 READY）。
void Q4Engine::steer_load(const std::string& path) {
    if (!m_) return;
    p_->steer.reset(new SteerRun());
    SteerRun& s = *p_->steer;
    const Q4Cfg& c = m_->cfg;
    const int N = c.D;                 // hidden：方向行的宽度
    const int n_layers = c.n_layers;   // 全局层数（layer 0 无方向）
    s.hidden = N;
    s.n_streams = c.hc;                // q4_lite 的四条 hyper-connection 残差流
    auto fail = [&](const std::string& why) {
        s.tables_err = why;
        std::fprintf(stderr, "ERR steer_tables: %s\n", why.c_str());
        if (s.res_host) { cudaFreeHost(s.res_host); s.res_host = nullptr; }
        if (s.audit_host) { cudaFreeHost(s.audit_host); s.audit_host = nullptr; }
        s.tables.free();
        s.tables_ok = false;
    };
    std::string err;
    int rc = s.tables.load(path, N, n_layers, strata::steer::kMaxDirs, err);
    if (rc == strata::steer::kSteerTableErrDirs) {
        // 旧产物兼容（max_dirs=16）：加载器要求文件声明值 == 期望值，这里按 v1 冻结的 16 槽上界重读一次。
        std::string legacy_err;
        rc = s.tables.load(path, N, n_layers, strata::steer::kLegacyMaxDirs, legacy_err);
        if (rc != strata::steer::kSteerTableOk) {
            err = legacy_err;
        }
    }
    if (rc != strata::steer::kSteerTableOk) { fail(err); return; }
    rc = s.tables.replicate_to_device(1, err);   // 单卡引擎：一份完整副本（§13.4）
    if (rc != strata::steer::kSteerTableOk) { fail(err); return; }
    // 缺省的 ω̃ / τ（§8 的 COLD 固定表）：没有标定产物时 ω̃ 每流均分（Σ ≡ 1）、τ = 0，都是契约允许的取值。
    s.omega.assign(static_cast<size_t>(n_layers) * static_cast<size_t>(s.n_streams), 1.0f / static_cast<float>(s.n_streams));
    s.tau.assign(static_cast<size_t>(n_layers), 0.0f);
    rc = s.tables.upload_omega_tau(s.omega.data(), s.n_streams, s.tau.data(), err);
    if (rc != strata::steer::kSteerTableOk) { fail(err); return; }
    const size_t audit_bytes =
        static_cast<size_t>(SteerRun::kAuditRows) * static_cast<size_t>(strata::steer::kMaxUnits) * sizeof(strata::steer::SteerAuditSlot);
    if (cudaMallocHost(reinterpret_cast<void**>(&s.audit_host), audit_bytes) != cudaSuccess) {
        fail(std::string("audit buffer: ") + cudaGetErrorString(cudaGetLastError()));
        return;
    }
    std::memset(s.audit_host, 0, audit_bytes);
    const size_t res_bytes = static_cast<size_t>(opt.max_tokens) * c.hcD() * sizeof(float);
    if (cudaMallocHost(reinterpret_cast<void**>(&s.res_host), res_bytes) != cudaSuccess) {
        fail(std::string("host residual staging: ") + cudaGetErrorString(cudaGetLastError()));
        return;
    }
    s.tables_ok = true;
    std::fprintf(stderr,
                 "strata-q4-lite: steer tables %s (%s): %d dirs x %d layers x %d hidden, %d streams; audit %d x %d slots\n",
                 path.c_str(), s.tables.format.c_str(), s.tables.max_dirs, n_layers, N, s.n_streams,
                 SteerRun::kAuditRows, strata::steer::kMaxUnits);
}

/// `STEER` 行绑定（单槽位）：把 units 按 layer 分组进固定槽位；失败返回 false 并给出 `STEER_ERR` 的 code。
/// `enabled=false` 只写开关并显式清空当前单元（§7.3）。
bool Q4Engine::steer_bind(const strata::steer::SteerRequest& req, int& code, std::string& err) {
    code = strata::steer::kSteerOk;
    err.clear();
    if (!p_->steer || !p_->steer->tables_ok) {
        code = strata::steer::kSteerErrUnits;
        err = "steer_tables: no direction table loaded (start the engine with --steer-vectors PATH)";
        return false;
    }
    SteerRun& s = *p_->steer;
    const Q4Cfg& c = m_->cfg;
    s.enabled = false;   // 任何一条被拒的 `STEER` 都回到恒等（§7.3）；成功路径在最后重新置位
    if (req.hidden != c.D) {
        code = strata::steer::kSteerErrHidden;
        err = "hidden: " + std::to_string(req.hidden) + " != the engine's hidden " + std::to_string(c.D);
        return false;
    }
    if (req.n_streams != c.hc) {
        code = strata::steer::kSteerErrStreams;
        err = "n_streams: " + std::to_string(req.n_streams) + " != " + std::to_string(c.hc) +
              " (q4_lite has hc residual streams)";
        return false;
    }
    s.request_id = req.request_id;
    s.epsilon[0] = req.epsilon[0];
    s.epsilon[1] = req.epsilon[1];
    std::memset(s.unit_base, 0, sizeof s.unit_base);
    std::memset(s.unit_count, 0, sizeof s.unit_count);
    s.n_units = 0;
    s.loaded_dirs = 0;
    s.audit_rows = 0;
    s.injected_layers = 0;
    s.failures = 0;
    if (!req.enabled) {
        s.audit_tokens = 0;   // 显式清空 sticky：本轮与之后都按恒等跑，直到下一条 enabled=true
        return true;
    }
    const int max_layer = std::min(c.n_layers, strata::steer::kLayerMax + 1);
    std::vector<int> per_layer(static_cast<size_t>(max_layer), 0);
    std::vector<bool> slot_seen(static_cast<size_t>(s.tables.max_dirs), false);
    int used_slots = 0;
    for (size_t j = 0; j < req.units.size(); ++j) {
        const strata::steer::SteerUnit& u = req.units[j];
        if (u.layer < strata::steer::kLayerMin || u.layer >= max_layer) {
            code = strata::steer::kSteerErrLayer;
            err = "units[" + std::to_string(j) + "].layer: " + std::to_string(u.layer) + " outside [" +
                  std::to_string(strata::steer::kLayerMin) + "," + std::to_string(max_layer) + ")";
            return false;
        }
        if (u.dir_slot < 0 || u.dir_slot >= s.tables.max_dirs ||
            static_cast<size_t>(u.dir_slot) >= s.tables.has_slot.size() || s.tables.has_slot[static_cast<size_t>(u.dir_slot)] == 0) {
            code = strata::steer::kSteerErrDirSlot;
            err = "units[" + std::to_string(j) + "].dir_slot: slot " + std::to_string(u.dir_slot) +
                  " is empty in the loaded direction table";
            return false;
        }
        if (!slot_seen[static_cast<size_t>(u.dir_slot)]) {
            slot_seen[static_cast<size_t>(u.dir_slot)] = true;
            ++used_slots;
        }
        ++per_layer[static_cast<size_t>(u.layer)];
    }
    int at = 0;
    for (int l = strata::steer::kLayerMin; l < max_layer; ++l) {
        s.unit_base[l] = at;
        s.unit_count[l] = per_layer[static_cast<size_t>(l)];
        at += per_layer[static_cast<size_t>(l)];
    }
    for (int l = strata::steer::kLayerMin; l < max_layer; ++l) {
        int dst = s.unit_base[l];
        for (const strata::steer::SteerUnit& u : req.units)
            if (u.layer == l) s.units[dst++] = u;
    }
    s.n_units = at;
    s.loaded_dirs = used_slots;
    // 缺省 → COLD 固定表；请求给了就按行覆盖（行宽 = n_streams，行数 ≤ num_layers）
    std::fill(s.omega.begin(), s.omega.end(), 1.0f / static_cast<float>(s.n_streams));
    std::fill(s.tau.begin(), s.tau.end(), 0.0f);
    if (req.has_omega && req.omega_rows() > 0) {
        const int rows = std::min(req.omega_rows(), c.n_layers);
        for (int l = 0; l < rows; ++l)
            for (int st = 0; st < s.n_streams; ++st)
                s.omega[static_cast<size_t>(l) * static_cast<size_t>(s.n_streams) + static_cast<size_t>(st)] =
                    req.omega_tilde_layer[static_cast<size_t>(l) * static_cast<size_t>(s.n_streams) + static_cast<size_t>(st)];
    }
    if (req.has_tau) {
        const int rows = std::min(static_cast<int>(req.tau_layer.size()), c.n_layers);
        for (int l = 0; l < rows; ++l) s.tau[static_cast<size_t>(l)] = req.tau_layer[static_cast<size_t>(l)];
    }
    s.audit_tokens = req.audit.enabled ? std::min(req.audit.max_tokens, SteerRun::kAuditRows) : 0;
    if (s.audit_tokens > 0 && s.audit_host != nullptr) {
        std::memset(s.audit_host, 0,
                    static_cast<size_t>(s.audit_tokens) * static_cast<size_t>(strata::steer::kMaxUnits) *
                        sizeof(strata::steer::SteerAuditSlot));
    }
    s.enabled = true;
    return true;
}

/// 一个请求开始：审计账本从 0 行起（绑定的 request_id / 单元保持不变）。
void Q4Engine::steer_begin() {
    if (!p_->steer) return;
    SteerRun& s = *p_->steer;
    s.audit_rows = 0;
    s.injected_layers = 0;
    s.failures = 0;
    if (s.audit_tokens > 0 && s.audit_host != nullptr) {
        std::memset(s.audit_host, 0,
                    static_cast<size_t>(s.audit_tokens) * static_cast<size_t>(strata::steer::kMaxUnits) *
                        sizeof(strata::steer::SteerAuditSlot));
    }
}

/// 一层注入（generation 相位）：本层残差写回 `h` 之后、下一层的 hc 读取之前调用。
/// 残差布局 `h[t][c*D + d]` 与 path-B launcher 的 `[tokens][n_streams][hidden]` 逐元素相同，因此只需一次 D2H 暂存、
/// 一次 launcher、一次 H2D 写回；注入后的 `h` 直接被下一层的 hc_read 读到（本引擎不缓存 cross-layer 的 normed 残差）。
bool Q4Engine::steer_inject_layer(int layer, int T, cudaStream_t st) {
    if (!p_->steer) return false;
    SteerRun& s = *p_->steer;
    if (!s.enabled || !s.tables_ok) return false;                                 // 恒等闸 1：未启用
    if (layer < strata::steer::kLayerMin || layer > strata::steer::kLayerMax) return false;
    const int n = s.unit_count[layer];
    if (n <= 0) return false;                                                     // 恒等闸 2：本层无单元
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    const int N = c.D, S = c.hc;
    if (s.hidden != N || s.n_streams != S || T <= 0 || T > opt.max_tokens || s.res_host == nullptr) {
        ++s.failures;
        return false;
    }
    const size_t nb = static_cast<size_t>(T) * c.hcD() * sizeof(float);
    if (cudaMemcpyAsync(s.res_host, I.h, nb, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        ++s.failures;
        return false;
    }
    // 审计列偏移 = 该 layer 的 unit 在请求级 flat 数组里的起点；行 = 本次 forward 的 token 行（容量不足则本层不采集）
    const long long row = s.audit_rows;
    strata::steer::SteerAuditSlot* audit = nullptr;
    long long audit_cap = 0;
    if (s.audit_tokens > 0 && s.audit_host != nullptr && row + T <= s.audit_tokens) {
        audit = s.audit_host + static_cast<size_t>(row) * static_cast<size_t>(strata::steer::kMaxUnits) +
                static_cast<size_t>(s.unit_base[layer]);
        audit_cap = s.audit_tokens - row;
    }
    const float eps[strata::steer::kGroupCount] = {s.epsilon[0], s.epsilon[1]};
    std::string err;
    int dir_stride = 0;
    const float* dir_table = s.tables.layer_dirs_host(layer, dir_stride);  // 仅活跃层常驻；非活跃层走共享零表
    const int rc = strata::steer::steer_apply_layer_launch_pathb(
        s.res_host, T, S, N, s.units + s.unit_base[layer], n,
        dir_table, dir_stride, s.tables.assistant_axis(layer),
        s.omega.data() + static_cast<size_t>(layer) * static_cast<size_t>(S), s.tau[static_cast<size_t>(layer)], eps,
        audit, audit_cap, nullptr, err, nullptr);
    if (rc != 0) {
        ++s.failures;
        if (s.failures <= 4) std::fprintf(stderr, "ERR steer_apply: layer %d: %s\n", layer, err.c_str());
        return false;
    }
    if (cudaMemcpyAsync(I.h, s.res_host, nb, cudaMemcpyHostToDevice, st) != cudaSuccess) {
        ++s.failures;
        return false;
    }
    ++s.injected_layers;
    return true;
}

/// `INFO steer_audit {...}` 的正文（DONE 之前一行）：§6 的五个计数 + `p_pre` 样本数 + 两条恒等式。
/// 未启用时返回空串——恒等轮的 stdout 与未改造引擎逐 byte 相同。
std::string Q4Engine::steer_audit_json() {
    if (!p_ || !p_->steer || !p_->steer->enabled) return std::string();
    SteerRun& s = *p_->steer;
    strata::steer::SteerAuditSummary sum;
    bool have = false;
    if (s.audit_tokens > 0 && s.audit_host != nullptr) {
        sum = strata::steer::aggregate_audit(s.units, s.n_units, s.audit_host, s.audit_rows, strata::steer::kMaxUnits,
                                             s.audit_tokens);
        have = true;
    }
    std::string msg = have ? sum.message : std::string("audit disabled");
    for (char& ch : msg)
        if (ch == '"' || ch == '\\' || static_cast<unsigned char>(ch) < 0x20) ch = ' ';
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "{\"request_id\":%llu,\"enabled\":true,\"units\":%d,\"loaded_dirs\":%d,\"injected_layers\":%lld,"
                  "\"tokens\":%lld,\"samples\":%lld,\"clamp_hit_neg\":%lld,\"clamp_hit_pos\":%lld,"
                  "\"clamp_hit_both\":%lld,\"clamp_hit_sat\":%lld,\"clamp_hit_pos_upper\":%lld,"
                  "\"audit_truncated\":%s,\"audit_overflow_tokens\":%lld,\"identity_ok\":%s,\"message\":\"%s\","
                  "\"inject_failures\":%lld}",
                  static_cast<unsigned long long>(s.request_id), s.n_units, s.loaded_dirs, s.injected_layers,
                  s.audit_rows, sum.samples, sum.clamp_hit_neg, sum.clamp_hit_pos, sum.clamp_hit_both,
                  sum.clamp_hit_sat, sum.clamp_hit_pos_upper, sum.audit_truncated ? "true" : "false",
                  sum.audit_overflow_tokens, sum.identity_ok ? "true" : "false", msg.c_str(), s.failures);
    return std::string(buf);
}

bool Q4Engine::forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err, int* argmax_out,
                       bool steer_phase) {
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    // `STEER` v1：只有 generation 相位的调用点（serve 的 decode）才传 steer_phase=true；prefill / verify 窗口不注入。
    const bool steer_now = steer_phase && steer_active();
    if (N < 1 || N > opt.max_tokens) { err = "forward: N must be 1.." + std::to_string(opt.max_tokens); return false; }
    if (pos_ + N > opt.max_ctx) { err = "forward: context full (" + std::to_string(opt.max_ctx) + ")"; return false; }
    if (opt.kv_elastic && !I.mix->ensure_ctx(pos_ + N, err)) return false;   // Q4-ELASTIC: map the KV chunks this call needs (the expert tier gives them up)
    if (n_logits > N || n_logits > opt.logits_rows) { err = "forward: n_logits too large"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int D = c.D, HD = c.hcD();
    cudaStream_t s = I.s;
    cap_.clear();
    auto capture = [&](int il, const char* tag, const float* d, int width) {
        if (!opt.capture) return;
        cudaStreamSynchronize(s);
        std::vector<float> v(static_cast<size_t>(N) * width);
        cudaMemcpy(v.data(), d, v.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cap_["L" + std::to_string(il) + "." + tag] = std::move(v);
    };
    auto tprev = std::chrono::steady_clock::now();
    auto sec = [&](const char* name) {
        if (!opt.profile) return;
        cudaStreamSynchronize(s);
        const auto t = std::chrono::steady_clock::now();
        prof_ms_[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    ++prof_calls_;
    if (!m_->embed.p && !m_->h_embed) { err = "embed_tokens is neither on the device nor on the host"; return false; }
    if (!cu_ok(cudaMemcpyAsync(I.d_ids, ids, N * sizeof(int), cudaMemcpyHostToDevice, s), "ids H2D", err)) return false;
    if (!m_->embed.p) {   // host-resident embedding table: gather the rows of the N tokens
        for (int i = 0; i < N; ++i) {
            if (ids[i] < 0 || ids[i] >= c.V) { err = "forward: token id out of range"; return false; }
            std::memcpy(I.h_embstage + static_cast<size_t>(i) * I.embrow_bytes, m_->h_embed + static_cast<size_t>(ids[i]) * I.embrow_bytes, I.embrow_bytes);
        }
        if (!cu_ok(cudaMemcpyAsync(I.d_embrows, I.h_embstage, static_cast<size_t>(N) * I.embrow_bytes, cudaMemcpyHostToDevice, s), "embed rows H2D", err)) return false;
    }

    // ---- the pieces of a forward pass: every one is plain kernel launches (no host work, no sync), so a run of them can be captured into a CUDA graph
    auto f_embed = [&](cudaStream_t st) {
        if (m_->embed.p) L::embed_s8k(m_->embed.p, D, I.d_ids, N, I.x, st);
        else L::embed_s8k(I.d_embrows, D, I.d_iota, N, I.x, st);
        L::fwht128(I.x, I.xr, N, D, st);   // the embedding rows are stored in the FWHT-128 domain
        gpu::hc_repeat(I.xr, N, c.hc, D, I.h, st);
    };
    // hyper-connection read: h -> x (the mixed input of the sub-layer) and raw (the inject weights); optionally xr = fwht128(x)
    static const bool no_fuse = std::getenv("STRATA_Q4_NOFUSE") != nullptr;
    auto f_hc_read = [&](const HcWeights& hw, bool want_xr, cudaStream_t st) {
        if (!no_fuse && hw.down.qp && hw.up.qp && (!hw.inject.p || hw.inject.qp) && gpu::hc_fused_ok(c.hc, D, c.hc_rank, HD, N)) {
            gpu::hc_read_fused(I.h, hw.norm, hw.down.qp, hw.down.ep, hw.up.qp, hw.up.ep, hw.inject.p ? hw.inject.qp : nullptr, hw.inject.p ? hw.inject.ep : nullptr, c.hc, D, c.hc_rank, c.eps, N, I.hn,
                               I.rot, I.t, I.raw, I.x, st);
        } else {
            gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, st);
            L::fwht128(I.hn, I.rot, N, HD, st);
            gemv_dense(hw.down, I.rot, N, I.t, c.hc_rank, st);
            gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, st);
            L::fwht128(I.t, I.trot, N, c.hc_rank, st);
            gemv_dense(hw.up, I.trot, N, I.u, HD, st);
            gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, st);
            if (hw.inject.p) gemv_dense(hw.inject, I.rot, N, I.raw, c.hc, st);
        }
        if (want_xr) L::fwht128(I.x, I.xr, N, D, st);
    };
    auto f_inject = [&](cudaStream_t st) { gpu::hc_inject(I.h, I.y, I.raw, N, c.hc, D, st); };
    std::string stage_err;   // the SSD tier's failure (f_moe cannot return one)
    auto f_moe = [&](int il, cudaStream_t st) {
        const MoeLayer& e = m_->layers[il].moe;
        L::fwht128(I.x, I.xr, N, D, st);   // x in the FWHT-128 domain: the shared expert's dense weights and the routed experts read it
        // the shared expert on a second stream (fork / join with events: also inside a captured graph) beside the router and the routed experts
        const bool two = !opt.profile && I.s2 && !std::getenv("STRATA_Q4_ONE_STREAM");
        cudaStream_t s2 = two ? I.s2 : st;
        if (two) { cudaEventRecord(I.ev_fork, st); cudaStreamWaitEvent(s2, I.ev_fork, 0); }
        const bool sh_tc = N > 1 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n && gpu::dense_gemm(e.sh_gate.p, e.sh_gate.code, e.sh_gate.rows, e.sh_gate.cols, e.sh_gate.qp, e.sh_gate.ep, I.xr, N, I.sh_a, c.I_shared, s2) &&
                           gpu::dense_gemm(e.sh_up.p, e.sh_up.code, e.sh_up.rows, e.sh_up.cols, e.sh_up.qp, e.sh_up.ep, I.xr, N, I.shr, c.I_shared, s2);
        if (sh_tc) gpu::swiglu_mul(I.sh_a, I.shr, I.sh_a, static_cast<size_t>(N) * c.I_shared, s2);   // prefill batches: two tensor-core GEMMs + the SwiGLU
        else L::gemv2_swiglu_s8(e.sh_gate.p, e.sh_up.p, c.I_shared, D, I.xr, N, 0.0f, false, I.sh_a, c.I_shared, s2);
        L::fwht128(I.sh_a, I.shr, N, c.I_shared, s2);
        gemv_dense(e.sh_down, I.shr, N, I.sh_y, D, s2);
        const bool fused_router = !std::getenv("STRATA_Q4_NOFUSE") && gpu::router_fused_ok(c.n_exp, D, c.top_k, N);
        if (!fused_router) L::gemv_f32(e.sh_gate_w, 1, D, I.x, N, I.sg, s2);   // BF16 tensors are plain (unrotated x)
        if (two) cudaEventRecord(I.ev_join, s2);
        if (fused_router) {
            gpu::router_fused(e.gate, I.x, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, N, I.rlog, I.sg, I.ridx, I.rw, I.rctr, st);   // router + shared-expert gate dot + softmax/top-k in one launch
        } else {
            L::gemv_f32(e.gate, c.n_exp, D, I.x, N, I.rlog, st);
            gpu::route_topk(I.rlog, N, c.n_exp, c.top_k, c.norm_topk, I.ridx, I.rw, st);
        }
        if (opt.profile) sec("router_shared");
        if (m_->stager && !m_->stager->stage(il, N * c.top_k, I.ridx, st, stage_err) && stage_err.empty()) stage_err = "expert staging failed";   // the SSD tier: the selected experts become addressable
        moe_routed(*m_, I.moe, opt.moe_tc_min_n, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, st);
        if (opt.profile) sec("moe_routed");
        if (two) cudaStreamWaitEvent(st, I.ev_join, 0);
        gpu::moe_merge(I.ye, I.rw, I.sh_y, I.sg, N, c.top_k, D, I.y, st);
    };
    auto f_final = [&](cudaStream_t st) {
        f_hc_read(m_->mixer, false, st);
        if (n_logits > 0) {
            const float* xl = I.x + static_cast<size_t>(N - n_logits) * D;
            L::fwht128(xl, I.xlast, n_logits, D, st);
            gemv_dense(m_->head, I.xlast, n_logits, I.lg, c.V, st);
        }
    };
    // PLE: host hash + SSD gather + upload (eager), then kernels
    auto e_ple_gather = [&](bool& ok) {
        if (I.pre_valid && static_cast<int>(I.pre_ids.size()) == N && std::equal(I.pre_ids.begin(), I.pre_ids.end(), ids) && I.pre_ctx[0] == I.ple_ctx[0] && I.pre_ctx[1] == I.ple_ctx[1]) {
            I.ple_host.swap(I.pre_host);   // gathered during the previous chunk
        } else {
            I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
            if (!I.ple->gather_batch(I.ple_rows.data(), static_cast<size_t>(N), I.ple_host.data(), err)) { err = "PLE gather: " + err; ok = false; return; }
        }
        I.pre_valid = false;
        if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_host.data(), static_cast<size_t>(N) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err)) { ok = false; return; }
    };
    auto f_ple = [&](int il, cudaStream_t st) {
        const Layer& Ly = m_->layers[il];
        L::fwht128(I.ple_emb, I.ple_embr, N, c.ple_dim, st);
        gemv_dense(Ly.ple.key, I.ple_embr, N, I.ple_key, HD, st);
        gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, st);
        gemv_dense(Ly.ple.value, I.ple_embr, N, I.ple_val, D, st);
        gpu::hc_norm(I.h, Ly.ple.norm_query, N, c.hc, D, c.eps, I.ple_qn, st);
        gpu::ple_gate(I.ple_kn, I.ple_qn, I.ple_val, N, c.hc, D, I.ple_gv, st);
        gpu::hc_norm(I.ple_gv, Ly.ple.norm_conv, N, c.hc, D, c.eps, I.ple_gvn, st);
        if (I.win_mode) gpu::ple_conv_only(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, N, HD, c.ple_conv_k, c.ngram, st);   // a verify window leaves the history to ple_hist_commit
        else gpu::ple_conv_add(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, N, HD, c.ple_conv_k, c.ngram, st);
    };

    if (I.ple && I.has_ple) {
        bool pok = true;
        e_ple_gather(pok);
        if (!pok) return false;
    }
    if (I.win_req) {
        // ---- graph-based verify window (spec_launch): embed -> layers (window mixers: state untouched) -> head -> argmax -> accept (device keep), then the commit graph.
        // The first window of each size runs eagerly (kernel warm-up), the second one captures the two graphs, later ones launch them.  No host sync here.
        I.win_req = false;
        if (!I.mix->window_graph_ok(N)) { err = "window graphs are not available for N = " + std::to_string(N); return false; }
        if (N < 2 || N > 16 || n_logits != N) { err = "window: N must be 2..16 with logits for every row"; return false; }
        I.h_p0 = pos_;
        if (!cu_ok(cudaMemcpyAsync(I.d_p0, &I.h_p0, sizeof(int), cudaMemcpyHostToDevice, s), "p0 H2D", err)) return false;
        if (!I.mix->set_window_pos(pos_, N, s, err)) return false;
        I.win_mode = true;
        auto body_verify = [&](cudaStream_t st) -> bool {
            f_embed(st);
            for (int il = 0; il < c.n_layers; ++il) {
                const Layer& Ly = m_->layers[il];
                if (Ly.ple.present && I.ple) f_ple(il, st);
                f_hc_read(Ly.hc_attn, true, st);
                if (Ly.is_full ? !I.mix->attn_window(il, I.x, I.xr, N, I.y, st, err) : !I.mix->gdn_window(il, I.x, I.xr, N, I.y, st, err)) return false;
                f_inject(st);
                f_hc_read(Ly.hc_mlp, false, st);
                f_moe(il, st);
                if (!stage_err.empty()) { err = stage_err; return false; }
                f_inject(st);
            }
            f_final(st);
            if (!I.win_sample) {   // greedy window: the argmax of every row and the accepted count on the device; a sampling window leaves the logits to the host
                L::argmax_rows(I.lg, N, c.V, I.d_argmax, st);
                gpu::spec_accept(I.d_argmax, I.d_ids, N, I.d_keep, st);
            }
            return true;
        };
        auto body_commit = [&](cudaStream_t st) -> bool {
            if (!I.mix->commit_window(N, I.d_keep, st, err)) return false;
            if (I.ple && I.has_ple) gpu::ple_hist_commit(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_keep, HD, c.ple_conv_k, c.ngram, st);
            return true;
        };
        auto capture_graph = [&](cudaGraphExec_t& ge, const std::function<bool(cudaStream_t)>& body) -> bool {
            if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "window graph begin", err)) return false;
            const bool bok = body(s);
            cudaGraph_t g = nullptr;
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("window graph end: ") + cudaGetErrorString(e); return false; }
            e = cudaGraphInstantiate(&ge, g, 0);
            cudaGraphDestroy(g);
            if (e != cudaSuccess) { err = std::string("window graph instantiate: ") + cudaGetErrorString(e); return false; }
            return true;
        };
        bool ok = true;
        if (I.win_sample) {
            if (I.win_stateS[N] == 0 || !I.graphs) {
                ok = body_verify(s);
                if (ok && I.graphs) I.win_stateS[N] = 1;
            } else {
                if (I.win_stateS[N] == 1) {
                    ok = capture_graph(I.gwinS[N], body_verify);
                    if (ok) I.win_stateS[N] = 2;
                }
                ok = ok && cu_ok(cudaGraphLaunch(I.gwinS[N], s), "window graph launch", err);
            }
        } else if (I.win_state[N] == 0 || !I.graphs) {
            ok = body_verify(s) && body_commit(s);
            if (ok && I.graphs) I.win_state[N] = 1;
        } else {
            if (I.win_state[N] == 1) {
                ok = capture_graph(I.gwin[N], body_verify) && capture_graph(I.gcom[N], body_commit);
                if (ok) I.win_state[N] = 2;
            }
            ok = ok && cu_ok(cudaGraphLaunch(I.gwin[N], s), "window graph launch", err) && cu_ok(cudaGraphLaunch(I.gcom[N], s), "commit graph launch", err);
        }
        I.win_mode = false;
        return ok;
    }
    const bool graphs = I.graphs && N == 1 && n_logits <= 1 && !opt.capture && !opt.profile && !m_->stager &&
                        !steer_now;   // 注入是 host 侧 launcher（含 D2H/H2D 与同步），不能进 CUDA 图：steer 激活时走 eager 路径
    if (graphs) {
        // ---- decode with CUDA graphs: the GDN / MoE / hyper-connection work between two eager points (the PLE gather, an attention mixer) is one captured graph
        if (I.gdn_pos_dirty || !I.graph_ready) { I.mix->sync_gdn_pos(pos_); I.gdn_pos_dirty = false; }
        int seg = 0;
        bool ok = true;
        auto run_seg = [&](const std::function<bool(cudaStream_t)>& body) -> bool {
            if (static_cast<int>(I.gexec.size()) <= seg) I.gexec.resize(seg + 1, nullptr);
            if (!I.gexec[seg]) {
                if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "graph begin", err)) return false;
                const bool bok = body(s);
                cudaGraph_t g = nullptr;
                cudaError_t e = cudaStreamEndCapture(s, &g);
                if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("graph end: ") + cudaGetErrorString(e); return false; }
                e = cudaGraphInstantiate(&I.gexec[seg], g, 0);
                cudaGraphDestroy(g);
                if (e != cudaSuccess) { err = std::string("graph instantiate: ") + cudaGetErrorString(e); return false; }
            }
            ++seg;
            return cu_ok(cudaGraphLaunch(I.gexec[seg - 1], s), "graph launch", err);
        };
        // the sequence of segments is the same for every token: each begins where the previous eager point ended
        bool first = true;   // the first segment starts with the embedding
        auto seg_begin_layer = [&](int il) {};
        (void)seg_begin_layer;
        // attention layers inside the graph (device-side position, constant-grid kernels) when the mixers support it: the only eager point left is the PLE gather
        const bool attn_in_graph = I.mix->decode_graph_ok() && !std::getenv("STRATA_Q4_ATTN_EAGER");
        if (attn_in_graph && !I.mix->set_decode_pos(pos_, s, err)) return false;
        int il = 0;
        bool carry_sub1 = false;   // layer il's attention mixer has just run eagerly: its inject and the mlp half come first in the next segment
        while (il < c.n_layers && ok) {
            const bool is_ple = m_->layers[il].ple.present && I.ple && !(il == 0 && false);
            // one segment: [embed] [ple] ... layers ... up to (and including) the hc read of the next attention layer, or the end
            const int il0 = il;
            const bool carry = carry_sub1;
            const bool first_here = first;
            int stop_attn = -1;   // the attention layer that ends this segment
            std::vector<int> layers_here;
            for (int l = il; l < c.n_layers; ++l) {
                layers_here.push_back(l);
                if (!attn_in_graph && m_->layers[l].is_full && !(l == il && carry)) { stop_attn = l; break; }
                if (l + 1 < c.n_layers && m_->layers[l + 1].ple.present && I.ple) break;   // the next layer needs a PLE gather first
            }
            ok = run_seg([&](cudaStream_t st) -> bool {
                if (first_here) f_embed(st);
                if (is_ple) f_ple(il0, st);
                for (size_t k = 0; k < layers_here.size(); ++k) {
                    const int l = layers_here[k];
                    const Layer& Ly = m_->layers[l];
                    if (!(k == 0 && carry)) {
                        f_hc_read(Ly.hc_attn, true, st);
                        if (Ly.is_full) {
                            if (!attn_in_graph) break;   // the segment ends before the attention mixer
                            if (!I.mix->attn_decode(l, I.x, I.xr, I.y, st, err)) return false;
                        } else if (!I.mix->gdn(l, I.x, I.xr, N, pos_, I.y, st, err)) {
                            return false;
                        }
                    }
                    f_inject(st);
                    f_hc_read(Ly.hc_mlp, false, st);
                    f_moe(l, st);
                    f_inject(st);
                }
                if (stop_attn < 0 && layers_here.back() + 1 == c.n_layers) f_final(st);
                return true;
            });
            first = false;
            if (!ok) return false;
            if (stop_attn >= 0) {
                // eager attention mixer (position-dependent host arguments), then the next segment carries on with its inject
                if (!I.mix->attn(stop_attn, I.x, I.xr, N, pos_, I.y, s, err)) return false;
                carry_sub1 = true;
                il = stop_attn;
            } else {
                carry_sub1 = false;
                il = layers_here.back() + 1;
            }
        }
        if (!ok) return false;
        if (n_logits > 0 && logits) {
            logits->resize(static_cast<size_t>(n_logits) * c.V);
            if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
        }
        if (n_logits > 0 && argmax_out) {
            L::argmax_rows(I.lg, n_logits, c.V, I.d_argmax, s);
            if (!cu_ok(cudaMemcpyAsync(argmax_out, I.d_argmax, n_logits * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
        }
        if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
        I.graph_ready = true;
        I.gdn_pos_dirty = true;
        for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
        pos_ += N;
        last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // ---- generic path (prefill, verify batches, capture, profile)
    if (I.gdn_pos_dirty) { I.mix->sync_gdn_pos(pos_); I.gdn_pos_dirty = false; }
    f_embed(s);
    capture(-1, "embed", I.x, D);
    sec("embed");
    const bool loop_run = I.loop != nullptr && !I.loop_bypass;
    int loop_pass = 0;   // the core pass the layer body runs for (0 = stock; the owner's Loop adds LoRAs on the passes >= 1 and on the coda)
    int steer_layers = 0;   // `STEER` v1：本次 forward 真的注入了的层数（0 = 一条 kernel 都没发）
    auto run_layer = [&](int il) -> bool {
        const Layer& Ly = m_->layers[il];
        if (opt.capture) capture(il, "h_in", I.h, HD);
        if (Ly.ple.present && I.ple) {
            f_ple(il, s);
            capture(il, "after_ple", I.h, HD);
        }
        sec("ple");
        f_hc_read(Ly.hc_attn, true, s);
        sec("hc_pre");
        capture(il, "attn_x", I.x, D);
        const bool okm = Ly.is_full ? I.mix->attn(il, I.x, I.xr, N, pos_, I.y, s, err) : I.mix->gdn(il, I.x, I.xr, N, pos_, I.y, s, err);
        if (!okm) return false;
        if (loop_run) I.loop->lora_add(0, loop_pass, il, I.x, I.y, N, s);   // the owner's Loop: attn LoRA on the token mixer's output
        capture(il, "mixer_y", I.y, D);
        sec(Ly.is_full ? "attn" : "gdn");
        f_inject(s);
        capture(il, "h_attn", I.h, HD);
        f_hc_read(Ly.hc_mlp, false, s);
        sec("hc_pre");
        capture(il, "mlp_x", I.x, D);
        f_moe(il, s);
        if (!stage_err.empty()) { err = stage_err; return false; }
        if (loop_run) I.loop->lora_add(1, loop_pass, il, I.x, I.y, N, s);   // mlp LoRA on the MoE block's output
        if (opt.capture) {
            capture(il, "moe_y", I.y, D);
            cudaStreamSynchronize(s);
            std::vector<int> ri(static_cast<size_t>(N) * c.top_k);
            std::vector<float> rwv(ri.size());
            cudaMemcpy(ri.data(), I.ridx, ri.size() * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(rwv.data(), I.rw, rwv.size() * sizeof(float), cudaMemcpyDeviceToHost);
            std::vector<float> rf(ri.begin(), ri.end());
            cap_["L" + std::to_string(il) + ".route_idx"] = std::move(rf);
            cap_["L" + std::to_string(il) + ".route_w"] = std::move(rwv);
        }
        f_inject(s);
        // `STEER` v1（§9 Step 1-9）：本层残差写回 `h` 之后、下一层的 hc 读取之前注入。layer 0 没有方向，不注入；
        // 只在 generation 相位（steer_phase=true）且已绑定单元时启动，否则这条分支不进入、一条 kernel 都不发。
        // 注入后 `h` 立即被下一层的 hc_read 读到（本引擎不缓存 cross-layer 的 normed 残差），所以不需要重算任何下游缓冲。
        if (steer_now && !loop_run && il >= strata::steer::kLayerMin && steer_inject_layer(il, N, s)) ++steer_layers;
        capture(il, "h_out", I.h, HD);
        return true;
    };
    if (!loop_run) {
        for (int il = 0; il < c.n_layers; ++il)
            if (!run_layer(il)) return false;
    } else {
        // the owner's Loop (q4_loop.hpp): the stock pass over the prelude and the core, T - 1 extra core passes from the core's input state, then the coda
        LoopAdapter& LA = *I.loop;
        const size_t hb = static_cast<size_t>(N) * HD * sizeof(float);
        LA.set_flags(ids, N, pos_, s);
        for (int il = 0; il < LA.core_end(); ++il) {
            if (!run_layer(il)) return false;
            if (il == LA.core_start() - 1) cudaMemcpyAsync(I.loop_anchor, I.h, hb, cudaMemcpyDeviceToDevice, s);
        }
        cudaMemcpyAsync(I.loop_mprev, I.h, hb, cudaMemcpyDeviceToDevice, s);
        for (int p = 1; p < LA.passes(); ++p) {
            loop_pass = p;
            I.mix->set_pass(p);
            cudaMemcpyAsync(I.h, I.loop_anchor, hb, cudaMemcpyDeviceToDevice, s);
            for (int il = LA.core_start(); il < LA.core_end(); ++il) {
                LA.mixer(il, I.h, I.loop_mprev, N, s);
                if (!run_layer(il)) { I.mix->set_pass(0); return false; }
            }
            cudaMemcpyAsync(I.loop_mprev, I.h, hb, cudaMemcpyDeviceToDevice, s);
        }
        loop_pass = 0;
        I.mix->set_pass(0);
        for (int il = LA.core_end(); il < c.n_layers; ++il)
            if (!run_layer(il)) return false;
    }
    if (steer_layers > 0) p_->steer->audit_rows += N;   // 审计账本按 token 行推进（同一次 forward 的每层共用这些行）
    f_final(s);
    if (I.ple && I.has_ple && !I.hint.empty() && !opt.profile) {
        // the whole chunk is queued: gather the PLE rows of the next chunk (host hash + table reads) while the GPU works
        const int n2 = static_cast<int>(I.hint.size());
        if (n2 <= opt.max_tokens) {
            int32_t ctx[2] = {N >= 2 ? ids[N - 2] : I.ple_ctx[1], ids[N - 1]};
            I.pre_host.resize(I.ple_host.size());
            I.hash.rows(I.hint.data(), n2, ctx, I.pre_rows.data());
            std::string gerr;
            I.pre_valid = I.ple->gather_batch(I.pre_rows.data(), static_cast<size_t>(n2), I.pre_host.data(), gerr);
            I.pre_ids = I.hint;
            I.pre_ctx[0] = ctx[0];
            I.pre_ctx[1] = ctx[1];
        }
        I.hint.clear();
    }
    capture(c.n_layers, "mixer_out", I.x, D);
    sec("hc_final");
    if (n_logits > 0 && logits) {
        logits->resize(static_cast<size_t>(n_logits) * c.V);
        if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
    }
    if (n_logits > 0 && argmax_out) {
        L::argmax_rows(I.lg, n_logits, c.V, I.d_argmax, s);
        if (!cu_ok(cudaMemcpyAsync(argmax_out, I.d_argmax, n_logits * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
    }
    if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
    sec("head_sync");
    // PLE context: the last ngram - 1 tokens of the sequence
    for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
    pos_ += N;
    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Engine::window_ok(int N) const { return m_ && p_->mix && p_->graphs && N >= 2 && N <= 16 && N <= opt.max_tokens && N <= opt.logits_rows && p_->mix->window_graph_ok(N); }

bool Q4Engine::spec_launch(const int* ids, int N, std::string& err, bool sample) {
    Impl& I = *p_;
    if (!window_ok(N)) { err = "spec_launch: no window graphs for N = " + std::to_string(N); return false; }
    if (I.spec_open) { err = "spec_launch: the eager window was not committed"; return false; }
    I.spec_pos0 = pos_;
    I.spec_ids.assign(ids, ids + N);
    I.win_req = true;
    I.win_sample = sample;
    const bool ok = forward(ids, N, N, nullptr, err, nullptr);
    I.win_sample = false;
    I.win_n = N;
    return ok;
}

bool Q4Engine::spec_logits(float* host, int N, std::string& err) {
    Impl& I = *p_;
    return cu_ok(cudaMemcpyAsync(host, I.lg, static_cast<size_t>(N) * m_->cfg.V * sizeof(float), cudaMemcpyDeviceToHost, I.s), "window logits D2H", err) && cu_ok(cudaStreamSynchronize(I.s), "window logits", err);
}

// the commit of a sampling window with the host's accepted count: d_keep and the token that follows the kept rows (the drafter's refresh reads it from the argmax slots) go in
bool Q4Engine::spec_commit_keep(int keep, int next_tok, std::string& err) {
    Impl& I = *p_;
    const int N = I.win_n;
    const Q4Cfg& c = m_->cfg;
    if (keep < 1 || keep > N) { err = "spec_commit_keep: keep out of range"; return false; }
    cudaStream_t s = I.s;
    if (!cu_ok(cudaMemcpyAsync(I.d_keep, &keep, sizeof(int), cudaMemcpyHostToDevice, s), "keep H2D", err) ||
        !cu_ok(cudaMemcpyAsync(I.d_argmax + (keep - 1), &next_tok, sizeof(int), cudaMemcpyHostToDevice, s), "next token H2D", err))
        return false;
    auto body = [&](cudaStream_t st) -> bool {
        if (!I.mix->commit_window(N, I.d_keep, st, err)) return false;
        if (I.ple && I.has_ple) gpu::ple_hist_commit(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_keep, c.hcD(), c.ple_conv_k, c.ngram, st);
        return true;
    };
    if (I.win_stateCS[N] == 0 || !I.graphs) {
        const bool ok = body(s);
        if (ok && I.graphs) I.win_stateCS[N] = 1;
        return ok;
    }
    if (I.win_stateCS[N] == 1) {
        if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "commit graph begin", err)) return false;
        const bool bok = body(s);
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &g);
        if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("commit graph end: ") + cudaGetErrorString(e); return false; }
        e = cudaGraphInstantiate(&I.gcomS[N], g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { err = std::string("commit graph instantiate: ") + cudaGetErrorString(e); return false; }
        I.win_stateCS[N] = 2;
    }
    return cu_ok(cudaGraphLaunch(I.gcomS[N], s), "commit graph launch", err);
}

void Q4Engine::spec_finish(int keep) {
    Impl& I = *p_;
    for (int i = 0; i < keep && i < static_cast<int>(I.spec_ids.size()); ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = I.spec_ids[i]; }
    I.mix->window_committed(I.spec_pos0, keep);
    pos_ = I.spec_pos0 + keep;
    I.gdn_pos_dirty = false;
}

Q4Engine::SpecDev Q4Engine::spec_dev() const { return SpecDev{p_->d_ids, p_->d_argmax, p_->d_keep, p_->d_p0, p_->h}; }

const float* Q4Engine::streams_dev() const { return p_->h; }
cudaStream_t Q4Engine::stream() const { return p_->s; }

bool Q4Engine::forward_spec(const int* ids, int N, int* argmax_out, std::string& err) {
    Impl& I = *p_;
    if (N < 2 || N > 16 || N > opt.max_tokens || N > opt.logits_rows) { err = "forward_spec: N must be 2..16 and within max_tokens / logits_rows"; return false; }
    if (I.spec_open) { err = "forward_spec: the previous window was not committed"; return false; }
    I.spec_pos0 = pos_;
    I.spec_n = N;
    I.spec_ids.assign(ids, ids + N);
    I.ple_ctx_save[0] = I.ple_ctx[0];
    I.ple_ctx_save[1] = I.ple_ctx[1];
    const size_t hist_bytes = I.ple_hist ? sizeof(float) * static_cast<size_t>(m_->cfg.hcD()) * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram : 0;
    if (hist_bytes && !cu_ok(cudaMemcpyAsync(I.ple_snap, I.ple_hist, hist_bytes, cudaMemcpyDeviceToDevice, I.s), "ple snapshot", err)) return false;
    I.mix->checkpoint();
    if (!forward(ids, N, N, nullptr, err, argmax_out)) return false;
    I.spec_open = true;
    return true;
}

bool Q4Engine::spec_commit(int n_keep, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    if (!I.spec_open) { err = "spec_commit: no open window"; return false; }
    if (n_keep < 1 || n_keep > I.spec_n) { err = "spec_commit: n_keep out of range"; return false; }
    I.spec_open = false;
    if (!I.mix->rollback(I.spec_pos0, n_keep, err)) return false;
    if (n_keep < I.spec_n) {
        // PLE: the conv history back to before the window, then advanced by the kept tokens' normed gates (still in ple_gvn from the window); the context = the last two tokens
        if (I.ple_hist) {
            const size_t hist_bytes = sizeof(float) * static_cast<size_t>(c.hcD()) * (c.ple_conv_k - 1) * c.ngram;
            if (!cu_ok(cudaMemcpyAsync(I.ple_hist, I.ple_snap, hist_bytes, cudaMemcpyDeviceToDevice, I.s), "ple restore", err)) return false;
            for (const Layer& Ly : m_->layers)
                if (Ly.ple.present) {
                    gpu::ple_conv_add(I.hn, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, n_keep, c.hcD(), c.ple_conv_k, c.ngram, I.s);   // h = scratch (hn): only the history matters
                    break;
                }
            if (!cu_ok(cudaStreamSynchronize(I.s), "spec_commit", err)) return false;
        }
        I.ple_ctx[0] = I.ple_ctx_save[0];
        I.ple_ctx[1] = I.ple_ctx_save[1];
        for (int i = 0; i < n_keep; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = I.spec_ids[i]; }
    }
    pos_ = I.spec_pos0 + n_keep;
    I.gdn_pos_dirty = true;   // the next graph decode re-syncs the mixers' host position counters
    return true;
}

}  // namespace strata::q4lite
