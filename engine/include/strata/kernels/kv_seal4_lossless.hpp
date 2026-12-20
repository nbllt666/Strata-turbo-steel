// include/strata/kernels/kv_seal4_lossless.hpp - KVSeal-style lossless BF16 KV page format (`--kv seal4_lossless`, T2).
//
// New, standalone T2 header. It does NOT modify q36_engine.cu / kv_q4.hpp or any existing vendor file; engine
// wiring (pool/store/read/CLI/banner/cmake source registration) is deferred to T4.
//
// Page format v1 (q36 geometry: HKV=2, HD=256; BF16 bit patterns):
//   * page = 16 token cells, K and V are separate pages; 8192 values in [kvh][cell_in_page][head_dim] order;
//   * 12-bit main code per value: code12 = (sign << 11) | (mantissa << 4) | exp_code; packed LSB-first into a
//     little-endian bitstream (3 bytes per pair of codes); exp_code 0..14 maps to EXP_TABLE=[120..134],
//     15 is the escape code (full BF16 stored in the per-page bounded escape table, in order of appearance);
//   * ESC_CAP = 512; n_esc > 512, n_cells < 16 or force_raw -> whole page RAW (n_values u16 little-endian);
//   * header 32 B little-endian: magic 'S4L1' / version / flags / layer / kv / reserved0 / token_start /
//     n_cells / n_esc / payload_len / crc32(payload) / pad / reserved1. Fields sum to 30 B in the T1 design
//     document while the header is declared 32 B; v1 adds reserved1 (u16=0) at the end (must decode as 0).
//   * pages are self-contained (no cross-page dependency); CRC32 is IEEE 802.3 (zlib) over payload bytes.
//
// Lossless scope: the codec is bit-exact for BF16 bit patterns. fp16->bf16 / fp32->bf16 input conversion is
// lossy and is reported separately (Python reference `build/seal4/kvseal_ref.py`).
//
// All functions are host-callable; the `*_cuda` variants run page encode/decode on the GPU via device kernels
// in `src/qwen35/q36_seal4_lossless.cu` and return the same bit-exact bytes as the host reference.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

inline constexpr uint32_t KV_SEAL4_MAGIC = 0x314C3453u;  // little-endian u32 of b"S4L1"
inline constexpr uint8_t KV_SEAL4_VERSION = 1u;
inline constexpr uint8_t KV_SEAL4_FLAG_RAW = 0x01u;

inline constexpr int KV_SEAL4_KV_HEADS = 2;
inline constexpr int KV_SEAL4_HEAD_DIM = 256;
inline constexpr int KV_SEAL4_VALUES_PER_CELL = KV_SEAL4_KV_HEADS * KV_SEAL4_HEAD_DIM;  // 512
inline constexpr int KV_SEAL4_PAGE_CELLS = 16;
inline constexpr int KV_SEAL4_N_VALUES = KV_SEAL4_PAGE_CELLS * KV_SEAL4_VALUES_PER_CELL;  // 8192
inline constexpr int KV_SEAL4_ESC_CAP = 512;
inline constexpr int KV_SEAL4_EXP_TABLE[15] = {120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134};
inline constexpr uint8_t KV_SEAL4_ESCAPE_CODE = 15;

inline constexpr size_t KV_SEAL4_HEADER_BYTES = 32;
inline constexpr size_t KV_SEAL4_MAIN_STREAM_BYTES = (12u * KV_SEAL4_N_VALUES) / 8u;  // 12288
inline constexpr size_t KV_SEAL4_RAW_FULL_PAYLOAD_BYTES = KV_SEAL4_N_VALUES * 2u;  // 16384
inline constexpr size_t KV_SEAL4_RAW_FULL_PAGE_BYTES = KV_SEAL4_HEADER_BYTES + KV_SEAL4_RAW_FULL_PAYLOAD_BYTES;  // 16416
inline constexpr size_t KV_SEAL4_COMPRESSED_MAX_PAGE_BYTES =
    KV_SEAL4_HEADER_BYTES + KV_SEAL4_MAIN_STREAM_BYTES + 2u * KV_SEAL4_ESC_CAP;  // 13344
inline constexpr size_t KV_SEAL4_MAX_PAGE_BYTES = KV_SEAL4_RAW_FULL_PAGE_BYTES;  // 16416

#pragma pack(push, 1)
/// 32-byte KVSeal lossless page header (little-endian on disk).
struct kv_seal4_page_header {
    uint32_t magic;        // 0x314C3453 ('S4L1')
    uint8_t version;       // 1
    uint8_t flags;         // bit0 RAW, bits1-7 must be 0
    uint16_t layer;        // attention layer id
    uint8_t kv;            // 0=K, 1=V
    uint8_t reserved0;     // 0
    uint32_t token_start;  // first token cell index
    uint16_t n_cells;      // 1..16 (full page 16)
    uint16_t n_esc;        // escape count, 0 for RAW
    uint32_t payload_len;  // payload bytes
    uint32_t crc32;        // IEEE CRC32 of payload bytes
    uint32_t pad;          // 0
    uint16_t reserved1;    // 0 (pads the design's 30-byte field list to the declared 32-byte header)
};
#pragma pack(pop)

static_assert(sizeof(kv_seal4_page_header) == KV_SEAL4_HEADER_BYTES, "kv_seal4_page_header must be 32 bytes");
static_assert(offsetof(kv_seal4_page_header, magic) == 0, "bad header offset");
static_assert(offsetof(kv_seal4_page_header, token_start) == 10, "bad header offset");
static_assert(offsetof(kv_seal4_page_header, payload_len) == 18, "bad header offset");
static_assert(offsetof(kv_seal4_page_header, crc32) == 22, "bad header offset");
static_assert(offsetof(kv_seal4_page_header, reserved1) == 30, "bad header offset");

/// Status codes shared by host and CUDA page functions (no exceptions across the engine boundary).
enum class kv_seal4_status : int {
    ok = 0,
    invalid_argument = 1,
    truncated_page = 2,
    trailing_bytes = 3,
    bad_magic = 4,
    bad_version = 5,
    bad_flags = 6,
    bad_reserved = 7,
    bad_header_field = 8,
    bad_padding = 9,
    payload_len_mismatch = 10,
    crc_mismatch = 11,
    escape_count_mismatch = 12,
    output_too_small = 13,
    out_of_bounds = 14,
    cuda_error = 15,
};

/// Human-readable status name (for tests/logs; never null).
const char* kv_seal4_status_name(kv_seal4_status s);

// ------------------------------------------------------------------ sizing / byte billing helpers
/// Values in a page of n_cells cells: n_cells * 512 (0 when n_cells invalid).
size_t kv_seal4_values_count(uint16_t n_cells);
/// Zero pad bytes to 4-byte align the compressed payload: align4(12288 + 2*n_esc) - (12288 + 2*n_esc).
size_t kv_seal4_compressed_pad_bytes(uint16_t n_esc);
/// Compressed payload bytes = 12288 + 2*n_esc + pad.
size_t kv_seal4_compressed_payload_bytes(uint16_t n_esc);
/// Compressed page bytes = 32 + compressed payload.
size_t kv_seal4_compressed_page_bytes(uint16_t n_esc);
/// RAW payload bytes = n_cells * 512 * 2.
size_t kv_seal4_raw_payload_bytes(uint16_t n_cells);
/// RAW page bytes = 32 + RAW payload.
size_t kv_seal4_raw_page_bytes(uint16_t n_cells);
/// Worst-case page bytes (full RAW page = 16416).
size_t kv_seal4_max_page_bytes();
/// BF16 baseline bytes/token for K or V alone: HKV*HD*2 = 1024.
double kv_seal4_bf16_bytes_per_token_part();
/// BF16 baseline bytes/token/layer for K+V combined: 2048.
double kv_seal4_bf16_bytes_per_token_layer();
/// Serialized page bytes / token count (n_tokens must be > 0; returns 0 when invalid).
double kv_seal4_bytes_per_token(uint64_t total_page_bytes, uint64_t n_tokens);
/// Compression ratio = ref_bytes_per_token / bytes_per_token (default ref = 1024, i.e. single K or V part).
double kv_seal4_compression_ratio(uint64_t total_page_bytes, uint64_t n_tokens,
                                  double ref_bytes_per_token = 1024.0);
/// IEEE 802.3 (zlib) CRC32 over len bytes.
uint32_t kv_seal4_crc32(const void* data, size_t len);

// ------------------------------------------------------------------ header / reader helpers
/// Parse + statically validate the 32-byte header only (does not require payload bytes / CRC).
/// `out_total_bytes` receives header + payload_len when available. `available` must be >= 32.
kv_seal4_status kv_seal4_peek_header(const uint8_t* page, size_t available, kv_seal4_page_header* out_header,
                                     size_t* out_total_bytes);

/// Validate a complete single page (exact length, header fields, zero padding, CRC32).
kv_seal4_status kv_seal4_validate_page(const uint8_t* page, size_t available, kv_seal4_page_header* out_header,
                                       size_t* out_total_bytes);

// ------------------------------------------------------------------ host CPU reference page codec
/// Encode one page of BF16 bit patterns (uint16, canonical [kvh][cell][head_dim] order) into `out`.
/// `out_capacity` must hold the actual page (max 16416). Writes bytes to `*out_written`.
/// RAW is selected when n_cells < 16, force_raw, or n_esc > ESC_CAP.
kv_seal4_status kv_seal4_encode_page(const uint16_t* bf16_values, uint16_t layer, uint8_t kv, uint32_t token_start,
                                     uint16_t n_cells, bool force_raw, uint8_t* out, size_t out_capacity,
                                     size_t* out_written);

/// Decode one complete single page (available must equal page total bytes; trailing bytes rejected).
/// `out_count` is the capacity of `out_values` in uint16 elements (>= n_cells*512).
kv_seal4_status kv_seal4_decode_page(const uint8_t* page, size_t available, uint16_t* out_values, size_t out_count,
                                     kv_seal4_page_header* out_header, size_t* out_consumed = nullptr);

/// Reader helper: decode a page starting at `offset` in a buffer that may contain following pages.
kv_seal4_status kv_seal4_decode_page_at(const uint8_t* buffer, size_t buffer_len, size_t offset,
                                        uint16_t* out_values, size_t out_count, kv_seal4_page_header* out_header,
                                        size_t* out_consumed);

// ------------------------------------------------------------------ CUDA page codec (device kernels)
/// CUDA encode: same output as kv_seal4_encode_page. Requires out_capacity >= KV_SEAL4_MAX_PAGE_BYTES (16416),
/// because the RAW fallback decision is made on the device.
kv_seal4_status kv_seal4_encode_page_cuda(const uint16_t* bf16_values, uint16_t layer, uint8_t kv,
                                          uint32_t token_start, uint16_t n_cells, bool force_raw, uint8_t* out,
                                          size_t out_capacity, size_t* out_written);

/// CUDA decode: validates header + CRC + decodes payload on the GPU. `available` must equal page total bytes.
kv_seal4_status kv_seal4_decode_page_cuda(const uint8_t* page, size_t available, uint16_t* out_values,
                                          size_t out_count, kv_seal4_page_header* out_header,
                                          size_t* out_consumed);

// ------------------------------------------------------------------ device-resident async wrappers (T4 wiring)
// These two wrappers launch the same page kernels on device-resident buffers with no host copies and no internal
// synchronization (the caller orders them on `stream` and reads the result/status afterwards). Added by T4; the
// existing host/CUDA API above is unchanged.
/// Launch encode on device buffers. out_capacity must be >= KV_SEAL4_MAX_PAGE_BYTES (RAW fallback is decided on the
/// device). Writes the page bytes to d_out and the byte count / status to *d_out_total / *d_status on success.
kv_seal4_status kv_seal4_encode_page_async_cuda(const uint16_t* d_bf16_values, uint16_t layer, uint8_t kv,
                                                uint32_t token_start, uint16_t n_cells, bool force_raw, uint8_t* d_out,
                                                size_t out_capacity, uint32_t* d_out_total, int* d_status, void* stream);
/// Launch decode on device buffers. `available` must equal the page's total bytes; d_out_values holds
/// n_cells*512 u16 BF16 bit patterns in canonical [kvh][cell][head_dim] order. Writes *d_consumed / *d_status.
kv_seal4_status kv_seal4_decode_page_async_cuda(const uint8_t* d_page, size_t available, uint16_t* d_out_values,
                                                size_t out_count, uint32_t* d_consumed, int* d_status, void* stream);

}  // namespace strata::kernels
