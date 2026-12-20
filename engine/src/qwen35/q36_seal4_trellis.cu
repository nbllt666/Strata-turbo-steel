// src/qwen35/q36_seal4_trellis.cu - SealKV-style 4-bit sealed-block trellis K4V4 CUDA kernels (T3).
//
// New standalone T3 translation unit. It does NOT modify q36_engine.cu, strata_gpu_engine.cmake or any
// existing vendor file; engine wiring is deferred to T4. See kv_seal4_trellis.hpp for the full format and
// algorithm contract (frame P/W/B/delta, RHT/BMS/per-token scale, CPTC L=10 b=4 trellis, block layout).
//
// Correct-first implementation:
//   encode: fp16 -> RHT(FWHT256) [kernel 1] -> block mean fp16 [kernel 2] -> per-row BMS + scale + Viterbi
//           [kernel 3, one thread per (token, kv_head) row, shared 4 KiB codebook, back-pointers in workspace];
//   decode: trellis expand to rotated fp32 [kernel 4] -> inverse FWHT -> fp16 scratch [kernel 5].
// Numeric conventions match build/seal4/sealkv_ref.py: float32 arithmetic in the same operation order,
// fp16 scale/mean via __float2half_rn (round-to-nearest-even), x_hat = s_eff * z_hat + mu_eff (separate
// multiply and add; the standalone test compiles with --fmad=false for closest parity with numpy).

#include "strata/kernels/kv_seal4_trellis.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int kHeadDim = KV_SEAL4_TR_HEAD_DIM;               // 256
constexpr int kStates = KV_SEAL4_TR_STATES;                 // 64
constexpr int kTableSize = KV_SEAL4_TR_TABLE_SIZE;          // 1024
constexpr int kBranchBits = KV_SEAL4_TR_B;                  // 4
constexpr int kBranchCount = 1 << kBranchBits;              // 16
constexpr int kEngineThreads = 256;

__device__ __forceinline__ float h2f(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }
__device__ __forceinline__ uint16_t f2h_bits(float v) { return __half_as_ushort(__float2half_rn(v)); }

__host__ __device__ inline size_t align_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

// ---- 1) RHT: fp16 raw -> float32 FWHT256 (scale 1/16, natural-order butterfly, self-inverse) ----
__global__ void seal4_tr_rht_kernel(const uint16_t* __restrict__ in_fp16, float* __restrict__ rot,
                                    int n_rows) {
    __shared__ float s[kHeadDim];
    const int tid = (int) threadIdx.x;
    const int row = (int) blockIdx.x;
    if (row >= n_rows) return;
    s[tid] = h2f(in_fp16[(size_t) row * kHeadDim + tid]);
    for (int h = 1; h < kHeadDim; h <<= 1) {
        __syncthreads();
        if ((tid & h) == 0) {
            const float a = s[tid];
            const float b = s[tid + h];
            s[tid] = a + b;
            s[tid + h] = a - b;
        }
    }
    __syncthreads();
    rot[(size_t) row * kHeadDim + tid] = s[tid] * (1.0f / 16.0f);
}

// ---- 2) BMS: per (kv_head, dim) fp32 sequential mean over block tokens, stored as fp16 ----
__global__ void seal4_tr_mean_kernel(const float* __restrict__ rot, uint16_t* __restrict__ mean16,
                                     int n_tokens, int n_kv_heads, int* __restrict__ errors) {
    const int kvh = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    const size_t row0 = (size_t) kvh * kHeadDim + d;
    const size_t stride = (size_t) n_kv_heads * kHeadDim;
    float acc = 0.0f;
    for (int t = 0; t < n_tokens; ++t) acc += rot[(size_t) t * stride + row0];
    const float mean = acc / (float) n_tokens;
    __half mh = __float2half_rn(mean);
    const float mf = __half2float(mh);
    if (!isfinite(mf) || !isfinite(mean)) {
        errors[0] = 1;
        mh = __float2half_rn(1.0f);
    }
    mean16[(size_t) kvh * kHeadDim + d] = __half_as_ushort(mh);
}

// ---- 3) per-row BMS + per-token scale + Viterbi trellis encode ----
__global__ void seal4_tr_encode_kernel(const float* __restrict__ rot, const uint16_t* __restrict__ mean16,
                                       uint8_t* __restrict__ out_codes, uint16_t* __restrict__ out_scale16,
                                       int n_tokens, int n_kv_heads, const float* __restrict__ d_table,
                                       uint8_t* __restrict__ backptr, int* __restrict__ errors) {
    __shared__ float tab[kTableSize];
    for (int i = (int) threadIdx.x; i < kTableSize; i += (int) blockDim.x) tab[i] = d_table[i];
    __syncthreads();

    const int n_rows = n_tokens * n_kv_heads;
    const int row = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (row >= n_rows) return;
    const int kvh = row % n_kv_heads;

    float z[kHeadDim];
    uint8_t br[kHeadDim];
    float dp[kStates];
    float ndp[kStates];
    uint8_t bpre[kStates];

    const float* rot_row = rot + (size_t) row * kHeadDim;
    const uint16_t* mean_row = mean16 + (size_t) kvh * kHeadDim;
    float amax = 0.0f;
    bool row_bad = false;
    for (int d = 0; d < kHeadDim; ++d) {
        const float mu = h2f(mean_row[d]);
        const float y = rot_row[d] - mu;
        if (!isfinite(y)) row_bad = true;
        z[d] = y;
        const float ay = fabsf(y);
        if (ay > amax) amax = ay;
    }
    if (row_bad || !isfinite(amax)) errors[0] = 1;

    float s32 = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
    if (!isfinite(s32)) {
        errors[0] = 1;
        s32 = 1.0f;
    }
    __half sh = __float2half_rn(s32);
    float s_eff = __half2float(sh);
    if (!isfinite(s_eff)) {
        errors[0] = 1;
        sh = __float2half_rn(1.0f);
        s_eff = 1.0f;
    } else if (s_eff == 0.0f) {
        // fp16 underflow of a tiny positive scale: encoder/decoder agree on 1.0 (documented rule)
        sh = __float2half_rn(1.0f);
        s_eff = 1.0f;
    }
    out_scale16[row] = __half_as_ushort(sh);

    for (int d = 0; d < kHeadDim; ++d) z[d] = z[d] / s_eff;

    dp[0] = 0.0f;
    for (int s = 1; s < kStates; ++s) dp[s] = INFINITY;

    uint8_t* bp_row = backptr + (size_t) row * kHeadDim * kStates;
    for (int d = 0; d < kHeadDim; ++d) {
        const float zd = z[d];
        for (int h = 0; h < 4; ++h) {
            for (int b = 0; b < kBranchCount; ++b) {
                const int snext = (h << kBranchBits) | b;
                float best = INFINITY;
                uint8_t best_pre = 0;
                for (int p = 0; p < 16; ++p) {
                    const int pre = (p << 2) | h;
                    const int idx = (pre << kBranchBits) | b;
                    const float diff = zd - tab[idx];
                    const float val = dp[pre] + diff * diff;
                    if (val < best) {
                        best = val;
                        best_pre = (uint8_t) pre;
                    }
                }
                ndp[snext] = best;
                bpre[snext] = best_pre;
            }
        }
        for (int s = 0; s < kStates; ++s) {
            bp_row[(size_t) d * kStates + s] = bpre[s];
            dp[s] = ndp[s];
        }
    }

    // final state free: argmin over states, smallest state on ties
    int s_final = 0;
    float best_final = dp[0];
    for (int s = 1; s < kStates; ++s) {
        if (dp[s] < best_final) {
            best_final = dp[s];
            s_final = s;
        }
    }
    int s_cur = s_final;
    for (int d = kHeadDim - 1; d >= 0; --d) {
        const uint8_t pre = bp_row[(size_t) d * kStates + s_cur];
        br[d] = (uint8_t) (s_cur & (kBranchCount - 1));
        s_cur = (int) pre;
    }
    uint8_t* codes_row = out_codes + (size_t) row * (kHeadDim / 2);
    for (int i = 0; i < kHeadDim / 2; ++i) {
        codes_row[i] = (uint8_t) (br[2 * i] | (br[2 * i + 1] << 4));
    }
}

// ---- 4) decode: expand trellis branch stream to rotated fp32 (y_hat + mu_eff) ----
__global__ void seal4_tr_decode_expand_kernel(const uint8_t* __restrict__ codes,
                                              const uint16_t* __restrict__ scale16,
                                              const uint16_t* __restrict__ mean16, int n_tokens,
                                              int n_kv_heads, const float* __restrict__ d_table,
                                              float* __restrict__ rot, int* __restrict__ errors) {
    __shared__ float tab[kTableSize];
    for (int i = (int) threadIdx.x; i < kTableSize; i += (int) blockDim.x) tab[i] = d_table[i];
    __syncthreads();

    const int n_rows = n_tokens * n_kv_heads;
    const int row = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (row >= n_rows) return;
    const int kvh = row % n_kv_heads;

    float s_eff = h2f(scale16[row]);
    if (!isfinite(s_eff)) {
        errors[0] = 1;
        s_eff = 1.0f;
    }
    const uint8_t* codes_row = codes + (size_t) row * (kHeadDim / 2);
    const uint16_t* mean_row = mean16 + (size_t) kvh * kHeadDim;
    float* rot_row = rot + (size_t) row * kHeadDim;
    int state = 0;
    for (int d = 0; d < kHeadDim; ++d) {
        const uint8_t byte = codes_row[d >> 1];
        const int q = (d & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
        const int idx = (state << kBranchBits) | q;
        const float zhat = tab[idx];
        state = idx & (kStates - 1);
        const float mu = h2f(mean_row[d]);
        const float yhat = zhat * s_eff;
        const float val = yhat + mu;
        if (!isfinite(mu) || !isfinite(val)) errors[0] = 1;
        rot_row[d] = val;
    }
}

// ---- 5) inverse RHT (same normalized FWHT256) -> fp16 output ----
__global__ void seal4_tr_inv_fwht_kernel(const float* __restrict__ rot, uint16_t* __restrict__ out_fp16,
                                         int n_rows) {
    __shared__ float s[kHeadDim];
    const int tid = (int) threadIdx.x;
    const int row = (int) blockIdx.x;
    if (row >= n_rows) return;
    s[tid] = rot[(size_t) row * kHeadDim + tid];
    for (int h = 1; h < kHeadDim; h <<= 1) {
        __syncthreads();
        if ((tid & h) == 0) {
            const float a = s[tid];
            const float b = s[tid + h];
            s[tid] = a + b;
            s[tid + h] = a - b;
        }
    }
    __syncthreads();
    const float val = s[tid] * (1.0f / 16.0f);
    out_fp16[(size_t) row * kHeadDim + tid] = f2h_bits(val);
}

inline bool cuda_ok(cudaError_t e) { return e == cudaSuccess; }

}  // namespace

// ------------------------------------------------------------------------------------------------ host helpers

kv_seal4_tr_status kv_seal4_tr_validate_frame(int P, int W, int B, int delta, const char** reason) {
    auto fail = [&](const char* msg) {
        if (reason) *reason = msg;
        return kv_seal4_tr_status::invalid_argument;
    };
    if (P < KV_SEAL4_TR_MIN_P || P > KV_SEAL4_TR_MAX_P) return fail("P out of range [0,64]");
    if (B < KV_SEAL4_TR_MIN_B || B > KV_SEAL4_TR_MAX_B || (B % 32) != 0)
        return fail("B must be in [32,256] and multiple of 32");
    if (W < B || W > KV_SEAL4_TR_MAX_W) return fail("W must be in [B,1024]");
    if (!(B < delta && delta <= W)) return fail("delta must satisfy B < delta <= W");
    if (!(P < W)) return fail("P must be < W");
    if (reason) *reason = nullptr;
    return kv_seal4_tr_status::ok;
}

int64_t kv_seal4_tr_sealed_block_count(int64_t T, int P, int B, int delta) {
    if (T <= 0 || B <= 0) return 0;
    const int64_t num = T - (int64_t) P - (int64_t) delta;
    if (num <= 0) return 0;
    return num / (int64_t) B;
}

kv_seal4_tr_status kv_seal4_tr_frame_plan_make(int64_t T, int P, int W, int B, int delta,
                                               kv_seal4_tr_frame_plan* out) {
    if (!out) return kv_seal4_tr_status::invalid_argument;
    const char* reason = nullptr;
    kv_seal4_tr_status st = kv_seal4_tr_validate_frame(P, W, B, delta, &reason);
    if (st != kv_seal4_tr_status::ok) return st;
    if (T <= 0) return kv_seal4_tr_status::invalid_argument;
    const int64_t k = kv_seal4_tr_sealed_block_count(T, P, B, delta);
    int64_t b_seal_end = (int64_t) P + k * (int64_t) B;
    if (k == 0 && b_seal_end > T) b_seal_end = T;  // T < P: sink covers all tokens, sealed region empty
    out->T = T;
    out->P = P;
    out->W = W;
    out->B = B;
    out->delta = delta;
    out->first_seal_T = (int64_t) P + (int64_t) B + (int64_t) delta;
    out->sealed_blocks = k;
    out->sealed_token_start = (k > 0) ? (int64_t) P : (int64_t) -1;
    out->sealed_token_end = b_seal_end;
    out->sealed_tokens = k * (int64_t) B;
    out->raw_tokens = T - k * (int64_t) B;
    out->tail_tokens = T - b_seal_end;
    out->sealed_fraction = (double) (k * (int64_t) B) / (double) T;
    return kv_seal4_tr_status::ok;
}

kv_seal4_tr_block_bytes kv_seal4_tr_block_bytes_for(int n_tokens, int n_kv_heads, int head_dim) {
    kv_seal4_tr_block_bytes b{};
    if (n_tokens <= 0 || n_kv_heads <= 0 || head_dim <= 0) return b;
    b.codes = (int64_t) n_tokens * (int64_t) n_kv_heads * (int64_t) head_dim / 2;
    b.block_mean = (int64_t) n_kv_heads * (int64_t) head_dim * 2;
    b.per_token_scale = (int64_t) n_tokens * (int64_t) n_kv_heads * 2;
    b.header = (int64_t) KV_SEAL4_TR_HEADER_BYTES;
    b.total = b.codes + b.block_mean + b.per_token_scale + b.header;
    return b;
}

kv_seal4_tr_status kv_seal4_tr_frame_bytes_make(int64_t T, int P, int W, int B, int delta,
                                                int n_kv_heads, int head_dim,
                                                kv_seal4_tr_frame_bytes* out) {
    if (!out || n_kv_heads <= 0 || head_dim <= 0) return kv_seal4_tr_status::invalid_argument;
    kv_seal4_tr_frame_plan plan{};
    kv_seal4_tr_status st = kv_seal4_tr_frame_plan_make(T, P, W, B, delta, &plan);
    if (st != kv_seal4_tr_status::ok) return st;
    const int64_t ref_bpt = (int64_t) n_kv_heads * (int64_t) head_dim * 2 * 2;  // 16-bit K+V per token
    const int64_t one_block = kv_seal4_tr_block_bytes_for(B, n_kv_heads, head_dim).total;
    out->T = T;
    out->sealed_blocks = plan.sealed_blocks;
    out->raw_tokens = plan.raw_tokens;
    out->sealed_tokens = plan.sealed_tokens;
    out->bytes_ref_per_token_kv = (double) ref_bpt;
    out->raw_bytes = plan.raw_tokens * ref_bpt;
    out->block_bytes_per_block_per_kv = one_block;
    out->block_bytes_total = plan.sealed_blocks * 2 * one_block;
    out->total_bytes = out->raw_bytes + out->block_bytes_total;
    out->bytes_per_token = (double) out->total_bytes / (double) T;
    out->compression_ratio = out->bytes_per_token > 0.0 ? (double) ref_bpt / out->bytes_per_token : 0.0;
    out->steady_state_bytes_per_token = 2.0 * (double) one_block / (double) B;
    out->steady_state_ratio =
        out->steady_state_bytes_per_token > 0.0 ? (double) ref_bpt / out->steady_state_bytes_per_token : 0.0;
    return kv_seal4_tr_status::ok;
}

kv_seal4_tr_status kv_seal4_tr_pack_header(const kv_seal4_tr_block_header* h, uint8_t out[16]) {
    if (!h || !out) return kv_seal4_tr_status::invalid_argument;
    if (h->magic != KV_SEAL4_TR_MAGIC || h->version != KV_SEAL4_TR_VERSION) return kv_seal4_tr_status::invalid_argument;
    if ((h->flags & ~KV_SEAL4_TR_FLAG_KV) != 0) return kv_seal4_tr_status::invalid_argument;
    if (h->n_tokens == 0) return kv_seal4_tr_status::invalid_argument;
    out[0] = (uint8_t) (h->magic & 0xFF);
    out[1] = (uint8_t) ((h->magic >> 8) & 0xFF);
    out[2] = h->version;
    out[3] = h->flags;
    out[4] = (uint8_t) (h->layer & 0xFF);
    out[5] = (uint8_t) ((h->layer >> 8) & 0xFF);
    out[6] = (uint8_t) (h->block_idx & 0xFF);
    out[7] = (uint8_t) ((h->block_idx >> 8) & 0xFF);
    out[8] = (uint8_t) ((h->block_idx >> 16) & 0xFF);
    out[9] = (uint8_t) ((h->block_idx >> 24) & 0xFF);
    out[10] = (uint8_t) (h->token_start & 0xFF);
    out[11] = (uint8_t) ((h->token_start >> 8) & 0xFF);
    out[12] = (uint8_t) ((h->token_start >> 16) & 0xFF);
    out[13] = (uint8_t) ((h->token_start >> 24) & 0xFF);
    out[14] = (uint8_t) (h->n_tokens & 0xFF);
    out[15] = (uint8_t) ((h->n_tokens >> 8) & 0xFF);
    return kv_seal4_tr_status::ok;
}

kv_seal4_tr_status kv_seal4_tr_unpack_header(const uint8_t in[16], kv_seal4_tr_block_header* out) {
    if (!in || !out) return kv_seal4_tr_status::invalid_argument;
    kv_seal4_tr_block_header h{};
    h.magic = (uint16_t) (in[0] | ((uint16_t) in[1] << 8));
    h.version = in[2];
    h.flags = in[3];
    h.layer = (uint16_t) (in[4] | ((uint16_t) in[5] << 8));
    h.block_idx = (uint32_t) in[6] | ((uint32_t) in[7] << 8) | ((uint32_t) in[8] << 16) | ((uint32_t) in[9] << 24);
    h.token_start = (uint32_t) in[10] | ((uint32_t) in[11] << 8) | ((uint32_t) in[12] << 16) | ((uint32_t) in[13] << 24);
    h.n_tokens = (uint16_t) (in[14] | ((uint16_t) in[15] << 8));
    if (h.magic != KV_SEAL4_TR_MAGIC || h.version != KV_SEAL4_TR_VERSION) return kv_seal4_tr_status::invalid_argument;
    if ((h.flags & ~KV_SEAL4_TR_FLAG_KV) != 0) return kv_seal4_tr_status::invalid_argument;
    if (h.n_tokens == 0) return kv_seal4_tr_status::invalid_argument;
    *out = h;
    return kv_seal4_tr_status::ok;
}

kv_seal4_tr_status kv_seal4_tr_load_table_file(const char* path, float* host_table) {
    if (!path || !host_table) return kv_seal4_tr_status::invalid_argument;
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return kv_seal4_tr_status::io_error;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz != (long) (kTableSize * sizeof(float))) {
        std::fclose(f);
        return kv_seal4_tr_status::invalid_argument;
    }
    const size_t got = std::fread(host_table, sizeof(float), (size_t) kTableSize, f);
    std::fclose(f);
    if (got != (size_t) kTableSize) return kv_seal4_tr_status::io_error;
    for (int i = 0; i < kTableSize; ++i) {
        if (!std::isfinite(host_table[i])) return kv_seal4_tr_status::invalid_argument;
    }
    return kv_seal4_tr_status::ok;
}

// ------------------------------------------------------------------------------------------------ CUDA API

kv_seal4_tr_status kv_seal4_tr_upload_table(const float* host_table, float* d_table, void* stream) {
    if (!host_table || !d_table) return kv_seal4_tr_status::invalid_argument;
    cudaError_t e = cudaMemcpyAsync(d_table, host_table, (size_t) kTableSize * sizeof(float),
                                    cudaMemcpyHostToDevice, (cudaStream_t) stream);
    return cuda_ok(e) ? kv_seal4_tr_status::ok : kv_seal4_tr_status::cuda_error;
}

size_t kv_seal4_tr_encode_workspace_bytes(int n_tokens, int n_kv_heads, int head_dim) {
    if (n_tokens <= 0 || n_kv_heads <= 0 || head_dim != kHeadDim) return 0;
    const size_t n_rows = (size_t) n_tokens * (size_t) n_kv_heads;
    size_t off = align_up(n_rows * (size_t) head_dim * sizeof(float), 256);
    off = align_up(off + n_rows * (size_t) head_dim * (size_t) kStates, 256);
    off = align_up(off + sizeof(int), 256);
    return off;
}

size_t kv_seal4_tr_decode_workspace_bytes(int n_tokens, int n_kv_heads, int head_dim) {
    if (n_tokens <= 0 || n_kv_heads <= 0 || head_dim != kHeadDim) return 0;
    const size_t n_rows = (size_t) n_tokens * (size_t) n_kv_heads;
    size_t off = align_up(n_rows * (size_t) head_dim * sizeof(float), 256);
    off = align_up(off + sizeof(int), 256);
    return off;
}

kv_seal4_tr_status kv_seal4_tr_encode_workspace_init(kv_seal4_tr_encode_workspace* ws, void* base,
                                                     size_t base_bytes, int n_tokens, int n_kv_heads,
                                                     int head_dim) {
    if (!ws || !base) return kv_seal4_tr_status::invalid_argument;
    if (n_tokens <= 0 || n_kv_heads <= 0 || head_dim != kHeadDim) return kv_seal4_tr_status::invalid_argument;
    const size_t need = kv_seal4_tr_encode_workspace_bytes(n_tokens, n_kv_heads, head_dim);
    if (need == 0 || base_bytes < need) return kv_seal4_tr_status::invalid_argument;
    const size_t n_rows = (size_t) n_tokens * (size_t) n_kv_heads;
    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    ws->rot = reinterpret_cast<float*>(p);
    size_t off = align_up(n_rows * (size_t) head_dim * sizeof(float), 256);
    ws->backptr = p + off;
    off = align_up(off + n_rows * (size_t) head_dim * (size_t) kStates, 256);
    ws->errors = reinterpret_cast<int*>(p + off);
    ws->n_rows = (int) n_rows;
    ws->n_tokens = n_tokens;
    ws->n_kv_heads = n_kv_heads;
    ws->head_dim = head_dim;
    ws->bytes = need;
    return kv_seal4_tr_status::ok;
}

kv_seal4_tr_status kv_seal4_tr_decode_workspace_init(kv_seal4_tr_decode_workspace* ws, void* base,
                                                     size_t base_bytes, int n_tokens, int n_kv_heads,
                                                     int head_dim) {
    if (!ws || !base) return kv_seal4_tr_status::invalid_argument;
    if (n_tokens <= 0 || n_kv_heads <= 0 || head_dim != kHeadDim) return kv_seal4_tr_status::invalid_argument;
    const size_t need = kv_seal4_tr_decode_workspace_bytes(n_tokens, n_kv_heads, head_dim);
    if (need == 0 || base_bytes < need) return kv_seal4_tr_status::invalid_argument;
    const size_t n_rows = (size_t) n_tokens * (size_t) n_kv_heads;
    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    ws->rot = reinterpret_cast<float*>(p);
    size_t off = align_up(n_rows * (size_t) head_dim * sizeof(float), 256);
    ws->errors = reinterpret_cast<int*>(p + off);
    ws->n_rows = (int) n_rows;
    ws->n_tokens = n_tokens;
    ws->n_kv_heads = n_kv_heads;
    ws->head_dim = head_dim;
    ws->bytes = need;
    return kv_seal4_tr_status::ok;
}

kv_seal4_tr_status kv_seal4_tr_encode_block_cuda(const uint16_t* kv_fp16, int n_tokens, int n_kv_heads,
                                                 int head_dim, const float* d_table, uint8_t* out_codes,
                                                 uint16_t* out_scale16, uint16_t* out_mean16,
                                                 const kv_seal4_tr_encode_workspace* ws, void* stream) {
    if (!kv_fp16 || !d_table || !out_codes || !out_scale16 || !out_mean16 || !ws) {
        return kv_seal4_tr_status::invalid_argument;
    }
    if (n_tokens <= 0 || n_kv_heads <= 0 || head_dim != kHeadDim) return kv_seal4_tr_status::invalid_argument;
    if (ws->n_tokens != n_tokens || ws->n_kv_heads != n_kv_heads || ws->head_dim != head_dim || !ws->rot ||
        !ws->backptr || !ws->errors) {
        return kv_seal4_tr_status::invalid_argument;
    }
    const int n_rows = n_tokens * n_kv_heads;
    cudaStream_t cs = (cudaStream_t) stream;
    cudaError_t e = cudaMemsetAsync(ws->errors, 0, sizeof(int), cs);
    if (!cuda_ok(e)) return kv_seal4_tr_status::cuda_error;

    seal4_tr_rht_kernel<<<n_rows, kEngineThreads, 0, cs>>>(kv_fp16, ws->rot, n_rows);
    seal4_tr_mean_kernel<<<n_kv_heads, kEngineThreads, 0, cs>>>(ws->rot, out_mean16, n_tokens, n_kv_heads,
                                                                ws->errors);
    const int threads = 128;
    const int grid = (n_rows + threads - 1) / threads;
    seal4_tr_encode_kernel<<<grid, threads, 0, cs>>>(ws->rot, out_mean16, out_codes, out_scale16, n_tokens,
                                                     n_kv_heads, d_table, ws->backptr, ws->errors);
    e = cudaGetLastError();
    if (!cuda_ok(e)) return kv_seal4_tr_status::cuda_error;
    int host_err = 0;
    e = cudaMemcpyAsync(&host_err, ws->errors, sizeof(int), cudaMemcpyDeviceToHost, cs);
    if (!cuda_ok(e)) return kv_seal4_tr_status::cuda_error;
    e = cudaStreamSynchronize(cs);
    if (!cuda_ok(e)) return kv_seal4_tr_status::cuda_error;
    if (host_err != 0) return kv_seal4_tr_status::input_range_error;
    return kv_seal4_tr_status::ok;
}

kv_seal4_tr_status kv_seal4_tr_decode_block_cuda(const uint8_t* codes, const uint16_t* scale16,
                                                 const uint16_t* mean16, int n_tokens, int n_kv_heads,
                                                 int head_dim, const float* d_table, uint16_t* out_fp16,
                                                 const kv_seal4_tr_decode_workspace* ws, void* stream) {
    if (!codes || !scale16 || !mean16 || !d_table || !out_fp16 || !ws) {
        return kv_seal4_tr_status::invalid_argument;
    }
    if (n_tokens <= 0 || n_kv_heads <= 0 || head_dim != kHeadDim) return kv_seal4_tr_status::invalid_argument;
    if (ws->n_tokens != n_tokens || ws->n_kv_heads != n_kv_heads || ws->head_dim != head_dim || !ws->rot ||
        !ws->errors) {
        return kv_seal4_tr_status::invalid_argument;
    }
    const int n_rows = n_tokens * n_kv_heads;
    cudaStream_t cs = (cudaStream_t) stream;
    cudaError_t e = cudaMemsetAsync(ws->errors, 0, sizeof(int), cs);
    if (!cuda_ok(e)) return kv_seal4_tr_status::cuda_error;

    const int threads = 128;
    const int grid = (n_rows + threads - 1) / threads;
    seal4_tr_decode_expand_kernel<<<grid, threads, 0, cs>>>(codes, scale16, mean16, n_tokens, n_kv_heads,
                                                            d_table, ws->rot, ws->errors);
    seal4_tr_inv_fwht_kernel<<<n_rows, kEngineThreads, 0, cs>>>(ws->rot, out_fp16, n_rows);
    e = cudaGetLastError();
    if (!cuda_ok(e)) return kv_seal4_tr_status::cuda_error;
    int host_err = 0;
    e = cudaMemcpyAsync(&host_err, ws->errors, sizeof(int), cudaMemcpyDeviceToHost, cs);
    if (!cuda_ok(e)) return kv_seal4_tr_status::cuda_error;
    e = cudaStreamSynchronize(cs);
    if (!cuda_ok(e)) return kv_seal4_tr_status::cuda_error;
    if (host_err != 0) return kv_seal4_tr_status::input_range_error;
    return kv_seal4_tr_status::ok;
}

}  // namespace strata::kernels
