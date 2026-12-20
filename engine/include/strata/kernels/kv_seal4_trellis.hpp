// include/strata/kernels/kv_seal4_trellis.hpp - SealKV-style 4-bit sealed-block trellis K4V4 (T3).
//
// New standalone T3 header. It does NOT modify q36_engine.cu, kv_q4.hpp, CMake or any existing vendor file;
// engine wiring (pool/store/read/CLI/banner/cmake registration) is deferred to T4.
//
// Algorithm (aligned with .trae/documents/20261220_模块0_seal4_KV压缩设计.md §2.1.2 / §2.2 / §2.3):
//   frame: sink [0,P) kept 16-bit; sealed block j covers tokens [P+jB, P+(j+1)B); block j is sealed iff
//          T >= P + (j+1)B + delta; sealed block count k = max(0, floor((T - P - delta) / B));
//          b_seal_end = min(P + k*B, T); unsealed tail [b_seal_end, T) kept 16-bit.
//          defaults: P=16, W=256, B=128, delta=192 (B < delta <= W, 0<=P<=64, 32<=B<=256, B%32==0, P<W).
//   per block, per K/V (input [B][n_kv_heads][head_dim=256], fp16 bits, token-major):
//     1) RHT: orthonormal 256-point FWHT (scale 1/16, self-inverse) per (token, kv_head) row;
//     2) BMS: per (kv_head, dim) mean over block tokens in fp32 (sequential token order), stored as fp16;
//        y = rot(x) - float32(fp16(mean));
//     3) per-token scale: a = max_d |y|; s = a/7 (a==0 -> 1); s16 = fp16(s) (fp16 underflow 0 -> 1.0;
//        fp16 overflow -> error status); z = y / float32(s16);
//     4) CPTC trellis L=10, payload b=4: 64 states x 16 branches, index = (state << 4) | branch (10 bits),
//        next_state = index & 63; Viterbi starts at state 0, free final state, minimizes
//        sum_d (z_d - table[index_d])^2. 4-bit branch codes packed: even dim -> low nibble, odd dim -> high
//        nibble. Table: 1024 fp32 levels loaded from build/seal4/cptc_L10_b4_table.bin (fixed, model-
//        independent, reproducible; sha256 recorded in the T3 report).
//     5) decode: state=0; for d: branch -> index=(state<<4)|branch -> z_hat=table[index]; next state;
//        x_hat = FWHT(float32(s16) * z_hat + float32(fp16(mean))), written to FP16 scratch (correct-first
//        implementation; vectorized/fused variants are future work).
//   block layout (per block per K/V): header 16 B + block_mean fp16 [HKV][HD] + per_token_scale fp16
//     [T][HKV] + codes [T][HKV][HD/2] = 34320 B for B=128, HKV=2, HD=256.
//   header (16 B little-endian): magic u16=0x3453 ('S4'), version u8=1, flags u8 (bit0: 0=K, 1=V),
//     layer u16, block_idx u32, token_start u32, n_tokens u16. (T1 design field list summed to 21 B while
//     accounting fixes the header at 16 B; T3 resolves to this 16 B compact header, keeping the design's
//     34320 B/block accounting and compression formula unchanged.)
//
// CUDA functions return kv_seal4_tr_status; encode/decode wrappers synchronize the stream once to report
// input-range errors (fp16 overflow) and otherwise leave results on the given stream.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// ---- CPTC trellis constants (L=10, b=4) ----
inline constexpr int KV_SEAL4_TR_L = 10;
inline constexpr int KV_SEAL4_TR_B = 4;
inline constexpr int KV_SEAL4_TR_STATES = 1 << (KV_SEAL4_TR_L - KV_SEAL4_TR_B);  // 64
inline constexpr int KV_SEAL4_TR_TABLE_SIZE = 1 << KV_SEAL4_TR_L;                // 1024
inline constexpr int KV_SEAL4_TR_HEAD_DIM = 256;
inline constexpr int KV_SEAL4_TR_KV_HEADS_DEFAULT = 2;
inline constexpr uint32_t KV_SEAL4_TR_TABLE_VERSION = 1u;

// ---- frame defaults (T1 design §2.3) ----
inline constexpr int KV_SEAL4_TR_DEFAULT_P = 16;
inline constexpr int KV_SEAL4_TR_DEFAULT_W = 256;
inline constexpr int KV_SEAL4_TR_DEFAULT_B = 128;
inline constexpr int KV_SEAL4_TR_DEFAULT_DELTA = 192;
inline constexpr int KV_SEAL4_TR_MIN_P = 0;
inline constexpr int KV_SEAL4_TR_MAX_P = 64;
inline constexpr int KV_SEAL4_TR_MIN_B = 32;
inline constexpr int KV_SEAL4_TR_MAX_B = 256;
inline constexpr int KV_SEAL4_TR_MIN_W = 32;
inline constexpr int KV_SEAL4_TR_MAX_W = 1024;

// ---- block header / layout constants ----
inline constexpr uint16_t KV_SEAL4_TR_MAGIC = 0x3453u;  // little-endian bytes 'S4'
inline constexpr uint8_t KV_SEAL4_TR_VERSION = 1u;
inline constexpr uint8_t KV_SEAL4_TR_FLAG_KV = 0x01u;   // bit0: 0=K, 1=V; bits1-7 reserved 0
inline constexpr size_t KV_SEAL4_TR_HEADER_BYTES = 16;

#pragma pack(push, 1)
/// 16-byte block header (little-endian on disk / in serialized block bytes).
struct kv_seal4_tr_block_header {
    uint16_t magic;        // 0x3453
    uint8_t version;       // 1
    uint8_t flags;         // bit0 kv (0=K, 1=V), bits1-7 reserved must be 0
    uint16_t layer;        // attention layer id
    uint32_t block_idx;    // sealed block index j (block j covers [P+jB, P+(j+1)B))
    uint32_t token_start;  // P + j*B
    uint16_t n_tokens;     // block token count (B for a full sealed block)
};
#pragma pack(pop)
static_assert(sizeof(kv_seal4_tr_block_header) == KV_SEAL4_TR_HEADER_BYTES,
              "kv_seal4_tr_block_header must be 16 bytes");

/// Status codes shared by host helpers and CUDA wrappers (no exceptions across the engine boundary).
enum class kv_seal4_tr_status : int {
    ok = 0,
    invalid_argument = 1,
    io_error = 2,
    cuda_error = 3,
    input_range_error = 4,  // fp16 overflow / non-finite input or intermediate in encode/decode
};

// ---- host frame helpers ----

/// Validate frame parameters against the T1 design constraints:
/// 0<=P<=64, 32<=B<=256, B%32==0, B<=W<=1024, B<delta<=W, P<W.
/// Returns ok or invalid_argument; `reason` (optional) receives a static message on failure.
kv_seal4_tr_status kv_seal4_tr_validate_frame(int P, int W, int B, int delta, const char** reason);

/// k = max(0, floor((T - P - delta) / B)) (T<=0 -> 0).
int64_t kv_seal4_tr_sealed_block_count(int64_t T, int P, int B, int delta);

struct kv_seal4_tr_frame_plan {
    int64_t T;
    int P, W, B, delta;
    int64_t first_seal_T;        // P + B + delta
    int64_t sealed_blocks;       // k
    int64_t sealed_token_start;  // P when k>0, -1 when k==0
    int64_t sealed_token_end;    // b_seal_end = min(P + k*B, T)
    int64_t sealed_tokens;       // k*B
    int64_t raw_tokens;          // T - k*B (sink + unsealed tail)
    int64_t tail_tokens;         // T - b_seal_end
    double sealed_fraction;      // k*B / T
};

/// Frame plan; validates parameters and T>0 (invalid_argument otherwise).
kv_seal4_tr_status kv_seal4_tr_frame_plan_make(int64_t T, int P, int W, int B, int delta,
                                               kv_seal4_tr_frame_plan* out);

struct kv_seal4_tr_block_bytes {
    int64_t codes;            // n_tokens*n_kv_heads*head_dim/2 (4-bit packed)
    int64_t block_mean;       // n_kv_heads*head_dim*2 (fp16)
    int64_t per_token_scale;  // n_tokens*n_kv_heads*2 (fp16)
    int64_t header;           // 16
    int64_t total;
};

/// Bytes per block per K/V (header + mean + scale + codes).
kv_seal4_tr_block_bytes kv_seal4_tr_block_bytes_for(int n_tokens, int n_kv_heads, int head_dim);

struct kv_seal4_tr_frame_bytes {
    int64_t T;
    int64_t sealed_blocks;
    int64_t raw_tokens;
    int64_t sealed_tokens;
    double bytes_ref_per_token_kv;   // HKV*HD*2*2 (16-bit K+V), 2048 for q36 geometry
    int64_t raw_bytes;
    int64_t block_bytes_per_block_per_kv;
    int64_t block_bytes_total;       // k * 2 * block_bytes_per_block_per_kv
    int64_t total_bytes;             // raw_bytes + block_bytes_total (K+V, one layer)
    double bytes_per_token;          // total_bytes / T (K+V, one layer)
    double compression_ratio;        // bytes_ref_per_token_kv / bytes_per_token
    double steady_state_bytes_per_token;  // 2 * block_bytes_per_block_per_kv / B
    double steady_state_ratio;
};

/// Frame bytes / compression ratio (one layer, K+V); validates params and T>0.
kv_seal4_tr_status kv_seal4_tr_frame_bytes_make(int64_t T, int P, int W, int B, int delta,
                                                int n_kv_heads, int head_dim,
                                                kv_seal4_tr_frame_bytes* out);

/// Serialize / parse the 16-byte block header (host, little-endian; validates magic/version/flags/n_tokens).
kv_seal4_tr_status kv_seal4_tr_pack_header(const kv_seal4_tr_block_header* h, uint8_t out[16]);
kv_seal4_tr_status kv_seal4_tr_unpack_header(const uint8_t in[16], kv_seal4_tr_block_header* out);

/// Load the 1024-entry fp32 codebook from file (e.g. build/seal4/cptc_L10_b4_table.bin); rejects size mismatch
/// or non-finite entries. host_table must hold KV_SEAL4_TR_TABLE_SIZE floats.
kv_seal4_tr_status kv_seal4_tr_load_table_file(const char* path, float* host_table);

// ---- CUDA API ----

/// Copy host table [1024] to device table [1024] (device pointer d_table).
kv_seal4_tr_status kv_seal4_tr_upload_table(const float* host_table, float* d_table, void* stream);

struct kv_seal4_tr_encode_workspace {
    float* rot;          // [n_rows * head_dim] rotated fp32 (n_rows = n_tokens * n_kv_heads)
    uint8_t* backptr;    // [n_rows * head_dim * STATES] Viterbi back-pointers (pre-state per step/state)
    int* errors;         // device int flag (0 ok, 1 input range/non-finite error)
    int n_rows;
    int n_tokens;
    int n_kv_heads;
    int head_dim;
    size_t bytes;
};

struct kv_seal4_tr_decode_workspace {
    float* rot;          // [n_rows * head_dim] reconstructed rotated fp32 scratch
    int* errors;         // device int flag (0 ok, 1 non-finite scale/mean error)
    int n_rows;
    int n_tokens;
    int n_kv_heads;
    int head_dim;
    size_t bytes;
};

/// Total device scratch bytes needed for encode/decode of a block (n_tokens x n_kv_heads x 256).
size_t kv_seal4_tr_encode_workspace_bytes(int n_tokens, int n_kv_heads, int head_dim);
size_t kv_seal4_tr_decode_workspace_bytes(int n_tokens, int n_kv_heads, int head_dim);

/// Bind a workspace onto caller-owned device memory (base must be >= required bytes; 256-byte alignment
/// recommended). Returns invalid_argument on bad sizes/parameters.
kv_seal4_tr_status kv_seal4_tr_encode_workspace_init(kv_seal4_tr_encode_workspace* ws, void* base,
                                                     size_t base_bytes, int n_tokens, int n_kv_heads,
                                                     int head_dim);
kv_seal4_tr_status kv_seal4_tr_decode_workspace_init(kv_seal4_tr_decode_workspace* ws, void* base,
                                                     size_t base_bytes, int n_tokens, int n_kv_heads,
                                                     int head_dim);

/// Encode one sealed block on the GPU:
///   kv_fp16      device [n_tokens][n_kv_heads][head_dim] fp16 bits (token-major, little-endian half bits)
///   d_table      device [1024] fp32 codebook (KV_SEAL4_TR_TABLE_SIZE)
///   out_codes    device [n_tokens][n_kv_heads][head_dim/2] uint8 (low nibble even dim, high nibble odd dim)
///   out_scale16  device [n_tokens][n_kv_heads] fp16 bits (per-token scale)
///   out_mean16   device [n_kv_heads][head_dim] fp16 bits (block mean)
/// Performs RHT(FWHT256) -> BMS -> per-token scale -> Viterbi encode; synchronizes the stream to report
/// input-range errors (returns input_range_error if any row overflows fp16 / is non-finite).
kv_seal4_tr_status kv_seal4_tr_encode_block_cuda(const uint16_t* kv_fp16, int n_tokens, int n_kv_heads,
                                                 int head_dim, const float* d_table, uint8_t* out_codes,
                                                 uint16_t* out_scale16, uint16_t* out_mean16,
                                                 const kv_seal4_tr_encode_workspace* ws, void* stream);

/// Decode one sealed block on the GPU (correct-first version writing FP16 scratch):
///   codes       device [n_tokens][n_kv_heads][head_dim/2] uint8
///   scale16     device [n_tokens][n_kv_heads] fp16 bits
///   mean16      device [n_kv_heads][head_dim] fp16 bits
///   d_table     device [1024] fp32
///   out_fp16    device [n_tokens][n_kv_heads][head_dim] fp16 bits (token-major)
/// Synchronizes the stream to report non-finite scale/mean inputs (returns input_range_error).
kv_seal4_tr_status kv_seal4_tr_decode_block_cuda(const uint8_t* codes, const uint16_t* scale16,
                                                 const uint16_t* mean16, int n_tokens, int n_kv_heads,
                                                 int head_dim, const float* d_table, uint16_t* out_fp16,
                                                 const kv_seal4_tr_decode_workspace* ws, void* stream);

}  // namespace strata::kernels
