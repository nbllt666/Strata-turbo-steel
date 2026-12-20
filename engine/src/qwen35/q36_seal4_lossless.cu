// src/qwen35/q36_seal4_lossless.cu - KVSeal-style lossless BF16 page codec (T2, standalone implementation).
//
// New file; engine wiring is deferred to T4. Provides:
//   * host CPU reference encode/decode/validate/reader helpers + byte/token billing;
//   * CUDA device kernels for page encode/decode (one 256-thread block per 16-cell page), bit-exact with the
//     host reference and with build/seal4/kvseal_ref.py;
//   * CRC32 (IEEE 802.3 / zlib) in host and device code.
//
// Format and status codes are declared in include/strata/kernels/kv_seal4_lossless.hpp. No existing vendor file
// is modified by this T2 change.
#include "strata/kernels/kv_seal4_lossless.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::kernels {
namespace {

// ------------------------------------------------------------------ little-endian byte helpers (host)
inline void st_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void st_u32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint16_t ld_u16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t ld_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline size_t align4(size_t n) { return (n + 3u) & ~static_cast<size_t>(3u); }

inline size_t compressed_payload_bytes_impl(size_t n_esc) {
    return align4(KV_SEAL4_MAIN_STREAM_BYTES + 2u * n_esc);
}

inline size_t compressed_pad_bytes_impl(size_t n_esc) {
    return compressed_payload_bytes_impl(n_esc) - (KV_SEAL4_MAIN_STREAM_BYTES + 2u * n_esc);
}

inline uint16_t make_code12(uint16_t bf16, bool* is_escape) {
    const uint8_t exp = static_cast<uint8_t>((bf16 >> 7) & 0xFFu);
    const uint16_t sign = static_cast<uint16_t>((bf16 >> 15) & 0x01u);
    const uint16_t mant = static_cast<uint16_t>(bf16 & 0x7Fu);
    uint16_t exp_code = KV_SEAL4_ESCAPE_CODE;
    for (int i = 0; i < 15; ++i) {
        if (static_cast<uint8_t>(KV_SEAL4_EXP_TABLE[i]) == exp) {
            exp_code = static_cast<uint16_t>(i);
            break;
        }
    }
    if (is_escape != nullptr) {
        *is_escape = (exp_code == KV_SEAL4_ESCAPE_CODE);
    }
    return static_cast<uint16_t>((sign << 11) | (mant << 4) | exp_code);
}

inline uint16_t decode_code12(uint16_t code, uint16_t* escape_value_io, bool* uses_escape) {
    const uint16_t exp_code = static_cast<uint16_t>(code & 0x0Fu);
    if (exp_code == KV_SEAL4_ESCAPE_CODE) {
        *uses_escape = true;
        if (escape_value_io != nullptr) {
            return *escape_value_io;
        }
        return 0;
    }
    const uint16_t sign = static_cast<uint16_t>((code >> 11) & 0x01u);
    const uint16_t mant = static_cast<uint16_t>((code >> 4) & 0x7Fu);
    const uint16_t exp = static_cast<uint16_t>(KV_SEAL4_EXP_TABLE[exp_code]);
    if (uses_escape != nullptr) {
        *uses_escape = false;
    }
    return static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
}

inline void pack_header_bytes(uint8_t* dst, const kv_seal4_page_header& h) {
    st_u32(dst + 0, h.magic);
    dst[4] = h.version;
    dst[5] = h.flags;
    st_u16(dst + 6, h.layer);
    dst[8] = h.kv;
    dst[9] = h.reserved0;
    st_u32(dst + 10, h.token_start);
    st_u16(dst + 14, h.n_cells);
    st_u16(dst + 16, h.n_esc);
    st_u32(dst + 18, h.payload_len);
    st_u32(dst + 22, h.crc32);
    st_u32(dst + 26, h.pad);
    st_u16(dst + 30, h.reserved1);
}

inline void unpack_header_bytes(const uint8_t* src, kv_seal4_page_header* h) {
    h->magic = ld_u32(src + 0);
    h->version = src[4];
    h->flags = src[5];
    h->layer = ld_u16(src + 6);
    h->kv = src[8];
    h->reserved0 = src[9];
    h->token_start = ld_u32(src + 10);
    h->n_cells = ld_u16(src + 14);
    h->n_esc = ld_u16(src + 16);
    h->payload_len = ld_u32(src + 18);
    h->crc32 = ld_u32(src + 22);
    h->pad = ld_u32(src + 26);
    h->reserved1 = ld_u16(src + 30);
}

inline kv_seal4_status validate_header_fields(const kv_seal4_page_header& h) {
    if (h.magic != KV_SEAL4_MAGIC) return kv_seal4_status::bad_magic;
    if (h.version != KV_SEAL4_VERSION) return kv_seal4_status::bad_version;
    if ((h.flags & ~KV_SEAL4_FLAG_RAW) != 0u) return kv_seal4_status::bad_flags;
    if (h.reserved0 != 0u || h.pad != 0u || h.reserved1 != 0u) return kv_seal4_status::bad_reserved;
    if (h.kv > 1u) return kv_seal4_status::bad_header_field;
    if (h.n_cells < 1u || h.n_cells > KV_SEAL4_PAGE_CELLS) return kv_seal4_status::bad_header_field;
    const bool raw = (h.flags & KV_SEAL4_FLAG_RAW) != 0u;
    if (raw) {
        if (h.n_esc != 0u) return kv_seal4_status::bad_header_field;
        const size_t expected = static_cast<size_t>(h.n_cells) * KV_SEAL4_VALUES_PER_CELL * 2u;
        if (h.payload_len != expected) return kv_seal4_status::payload_len_mismatch;
    } else {
        if (h.n_cells != KV_SEAL4_PAGE_CELLS) return kv_seal4_status::bad_header_field;
        if (h.n_esc > KV_SEAL4_ESC_CAP) return kv_seal4_status::bad_header_field;
        const size_t expected = compressed_payload_bytes_impl(h.n_esc);
        if (h.payload_len != expected) return kv_seal4_status::payload_len_mismatch;
    }
    return kv_seal4_status::ok;
}

inline kv_seal4_status peek_header_impl(const uint8_t* page, size_t available, kv_seal4_page_header* out_header,
                                        size_t* out_total_bytes) {
    if (page == nullptr) return kv_seal4_status::invalid_argument;
    if (available < KV_SEAL4_HEADER_BYTES) return kv_seal4_status::truncated_page;
    kv_seal4_page_header h{};
    unpack_header_bytes(page, &h);
    const kv_seal4_status st = validate_header_fields(h);
    if (st != kv_seal4_status::ok) return st;
    if (out_header != nullptr) *out_header = h;
    if (out_total_bytes != nullptr) *out_total_bytes = KV_SEAL4_HEADER_BYTES + h.payload_len;
    return kv_seal4_status::ok;
}

inline kv_seal4_status validate_core(const uint8_t* page, size_t available, bool require_exact,
                                     kv_seal4_page_header* out_header, size_t* out_total_bytes) {
    kv_seal4_page_header h{};
    size_t total = 0;
    kv_seal4_status st = peek_header_impl(page, available, &h, &total);
    if (st != kv_seal4_status::ok) return st;
    if (available < total) return kv_seal4_status::truncated_page;
    if (require_exact && available > total) return kv_seal4_status::trailing_bytes;
    const bool raw = (h.flags & KV_SEAL4_FLAG_RAW) != 0u;
    const uint8_t* payload = page + KV_SEAL4_HEADER_BYTES;
    if (!raw) {
        const size_t pad_n = compressed_pad_bytes_impl(h.n_esc);
        for (size_t i = 0; i < pad_n; ++i) {
            if (payload[h.payload_len - pad_n + i] != 0u) return kv_seal4_status::bad_padding;
        }
    }
    const uint32_t crc = kv_seal4_crc32(payload, h.payload_len);
    if (crc != h.crc32) return kv_seal4_status::crc_mismatch;
    if (out_header != nullptr) *out_header = h;
    if (out_total_bytes != nullptr) *out_total_bytes = total;
    return kv_seal4_status::ok;
}

inline kv_seal4_status decode_core(const uint8_t* page, size_t available, bool require_exact, uint16_t* out_values,
                                   size_t out_count, kv_seal4_page_header* out_header, size_t* out_consumed) {
    if (page == nullptr || out_values == nullptr) return kv_seal4_status::invalid_argument;
    kv_seal4_page_header h{};
    size_t total = 0;
    kv_seal4_status st = validate_core(page, available, require_exact, &h, &total);
    if (st != kv_seal4_status::ok) return st;
    const size_t n_values = static_cast<size_t>(h.n_cells) * KV_SEAL4_VALUES_PER_CELL;
    if (out_count < n_values) return kv_seal4_status::output_too_small;
    const uint8_t* payload = page + KV_SEAL4_HEADER_BYTES;
    const bool raw = (h.flags & KV_SEAL4_FLAG_RAW) != 0u;
    if (raw) {
        for (size_t i = 0; i < n_values; ++i) out_values[i] = ld_u16(payload + 2u * i);
    } else {
        const uint8_t* main = payload;
        const uint8_t* escapes = payload + KV_SEAL4_MAIN_STREAM_BYTES;
        const size_t n_pairs = static_cast<size_t>(KV_SEAL4_N_VALUES) / 2u;
        size_t esc_i = 0;
        size_t out_i = 0;
        for (size_t p = 0; p < n_pairs; ++p) {
            const uint8_t* q = main + 3u * p;
            const uint16_t c0 = static_cast<uint16_t>(q[0]) |
                                static_cast<uint16_t>((static_cast<uint16_t>(q[1]) & 0x0Fu) << 8);
            const uint16_t c1 = static_cast<uint16_t>(static_cast<uint16_t>(q[1]) >> 4) |
                                static_cast<uint16_t>(static_cast<uint16_t>(q[2]) << 4);
            const uint16_t codes[2] = {c0, c1};
            for (int k = 0; k < 2; ++k) {
                const uint16_t code = codes[k];
                const uint16_t exp_code = static_cast<uint16_t>(code & 0x0Fu);
                uint16_t value = 0;
                if (exp_code == KV_SEAL4_ESCAPE_CODE) {
                    if (esc_i >= static_cast<size_t>(h.n_esc)) return kv_seal4_status::escape_count_mismatch;
                    value = ld_u16(escapes + 2u * esc_i);
                    ++esc_i;
                } else {
                    value = decode_code12(code, nullptr, nullptr);
                }
                out_values[out_i++] = value;
            }
        }
        if (esc_i != static_cast<size_t>(h.n_esc)) return kv_seal4_status::escape_count_mismatch;
    }
    if (out_header != nullptr) *out_header = h;
    if (out_consumed != nullptr) *out_consumed = total;
    return kv_seal4_status::ok;
}

// ------------------------------------------------------------------ little-endian helpers (device)
__device__ __forceinline__ void d_st_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

__device__ __forceinline__ void d_st_u32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

__device__ __forceinline__ uint16_t d_ld_u16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

__device__ __forceinline__ uint32_t d_ld_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

// v1 EXP_TABLE is contiguous 120..134; keep in sync with KV_SEAL4_EXP_TABLE (checked by the C++ test).
__device__ __forceinline__ int d_exp_code(uint8_t exp) {
    const int c = static_cast<int>(exp) - 120;
    return (c >= 0 && c < 15) ? c : 15;
}

__device__ __forceinline__ uint16_t d_make_code12(uint16_t bf16, bool* is_escape) {
    const uint8_t exp = static_cast<uint8_t>((bf16 >> 7) & 0xFFu);
    const uint16_t sign = static_cast<uint16_t>((bf16 >> 15) & 0x01u);
    const uint16_t mant = static_cast<uint16_t>(bf16 & 0x7Fu);
    const int code = d_exp_code(exp);
    if (is_escape != nullptr) *is_escape = (code == 15);
    return static_cast<uint16_t>((sign << 11) | (mant << 4) | static_cast<uint16_t>(code));
}

__device__ __forceinline__ size_t d_compressed_pad_bytes(size_t n_esc) {
    const size_t n = KV_SEAL4_MAIN_STREAM_BYTES + 2u * n_esc;
    return ((n + 3u) & ~static_cast<size_t>(3u)) - n;
}

__device__ __forceinline__ uint32_t d_crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xEDB88320u : 0u);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

__device__ __forceinline__ void d_store_header(uint8_t* dst, uint16_t layer, uint8_t kv, uint32_t token_start,
                                               uint16_t n_cells, uint16_t n_esc, uint32_t payload_len,
                                               uint32_t crc, bool raw) {
    d_st_u32(dst + 0, KV_SEAL4_MAGIC);
    dst[4] = KV_SEAL4_VERSION;
    dst[5] = raw ? KV_SEAL4_FLAG_RAW : 0u;
    d_st_u16(dst + 6, layer);
    dst[8] = kv;
    dst[9] = 0u;
    d_st_u32(dst + 10, token_start);
    d_st_u16(dst + 14, n_cells);
    d_st_u16(dst + 16, n_esc);
    d_st_u32(dst + 18, payload_len);
    d_st_u32(dst + 22, crc);
    d_st_u32(dst + 26, 0u);
    d_st_u16(dst + 30, 0u);
}

__device__ __forceinline__ int d_validate_header_fields(const uint8_t* page) {
    if (d_ld_u32(page + 0) != KV_SEAL4_MAGIC) return static_cast<int>(kv_seal4_status::bad_magic);
    if (page[4] != KV_SEAL4_VERSION) return static_cast<int>(kv_seal4_status::bad_version);
    if ((page[5] & ~KV_SEAL4_FLAG_RAW) != 0u) return static_cast<int>(kv_seal4_status::bad_flags);
    if (page[9] != 0u || d_ld_u32(page + 26) != 0u || d_ld_u16(page + 30) != 0u) {
        return static_cast<int>(kv_seal4_status::bad_reserved);
    }
    if (page[8] > 1u) return static_cast<int>(kv_seal4_status::bad_header_field);
    const uint16_t n_cells = d_ld_u16(page + 14);
    if (n_cells < 1u || n_cells > KV_SEAL4_PAGE_CELLS) return static_cast<int>(kv_seal4_status::bad_header_field);
    const uint16_t n_esc = d_ld_u16(page + 16);
    const uint32_t payload_len = d_ld_u32(page + 18);
    const bool raw = (page[5] & KV_SEAL4_FLAG_RAW) != 0u;
    if (raw) {
        if (n_esc != 0u) return static_cast<int>(kv_seal4_status::bad_header_field);
        const uint32_t expected = static_cast<uint32_t>(n_cells) * KV_SEAL4_VALUES_PER_CELL * 2u;
        if (payload_len != expected) return static_cast<int>(kv_seal4_status::payload_len_mismatch);
    } else {
        if (n_cells != KV_SEAL4_PAGE_CELLS) return static_cast<int>(kv_seal4_status::bad_header_field);
        if (n_esc > KV_SEAL4_ESC_CAP) return static_cast<int>(kv_seal4_status::bad_header_field);
        const uint32_t base = static_cast<uint32_t>(KV_SEAL4_MAIN_STREAM_BYTES) + 2u * static_cast<uint32_t>(n_esc);
        const uint32_t expected = (base + 3u) & ~3u;
        if (payload_len != expected) return static_cast<int>(kv_seal4_status::payload_len_mismatch);
    }
    return static_cast<int>(kv_seal4_status::ok);
}

// ------------------------------------------------------------------ CUDA kernels
__global__ void kv_seal4_encode_page_kernel(const uint16_t* __restrict__ values, uint16_t layer, uint8_t kv,
                                            uint32_t token_start, uint16_t n_cells, bool force_raw,
                                            uint8_t* __restrict__ out, uint32_t* __restrict__ out_total,
                                            int* __restrict__ out_status) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const size_t n_values = static_cast<size_t>(n_cells) * KV_SEAL4_VALUES_PER_CELL;
    uint8_t* payload = out + KV_SEAL4_HEADER_BYTES;

    // Uniform RAW path: partial page (n_cells < 16) or forced raw.
    if (force_raw || n_cells < KV_SEAL4_PAGE_CELLS) {
        for (size_t i = static_cast<size_t>(tid); i < n_values; i += static_cast<size_t>(nthreads)) {
            d_st_u16(payload + 2u * i, values[i]);
        }
        __syncthreads();
        if (tid == 0) {
            const size_t payload_len = n_values * 2u;
            const uint32_t crc = d_crc32(payload, payload_len);
            d_store_header(out, layer, kv, token_start, n_cells, 0u, static_cast<uint32_t>(payload_len), crc, true);
            out_total[0] = static_cast<uint32_t>(KV_SEAL4_HEADER_BYTES + payload_len);
            out_status[0] = static_cast<int>(kv_seal4_status::ok);
        }
        return;
    }

    // Full page: 8192 values, 256 threads, 32 values (16 pairs) per thread -> 48 main-stream bytes per thread.
    __shared__ uint16_t s_counts[256];
    __shared__ uint32_t s_offsets[256];
    __shared__ uint32_t s_total_esc;
    __shared__ uint8_t s_raw;

    const size_t vpt = n_values / static_cast<size_t>(nthreads);  // 32
    const size_t base_idx = static_cast<size_t>(tid) * vpt;
    uint16_t local_esc[32];
    int local_esc_n = 0;
    for (size_t pair = 0; pair < vpt / 2u; ++pair) {
        const uint16_t v0 = values[base_idx + 2u * pair];
        const uint16_t v1 = values[base_idx + 2u * pair + 1u];
        bool esc0 = false;
        bool esc1 = false;
        const uint16_t c0 = d_make_code12(v0, &esc0);
        const uint16_t c1 = d_make_code12(v1, &esc1);
        if (esc0) local_esc[local_esc_n++] = v0;
        if (esc1) local_esc[local_esc_n++] = v1;
        uint8_t* q = payload + 3u * (base_idx / 2u + pair);
        q[0] = static_cast<uint8_t>(c0 & 0xFFu);
        q[1] = static_cast<uint8_t>(((c0 >> 8) & 0x0Fu) | ((c1 & 0x0Fu) << 4));
        q[2] = static_cast<uint8_t>((c1 >> 4) & 0xFFu);
    }
    s_counts[tid] = static_cast<uint16_t>(local_esc_n);
    __syncthreads();
    if (tid == 0) {
        uint32_t off = 0;
        for (int i = 0; i < 256; ++i) {
            s_offsets[i] = off;
            off += static_cast<uint32_t>(s_counts[i]);
        }
        s_total_esc = off;
        s_raw = (off > static_cast<uint32_t>(KV_SEAL4_ESC_CAP)) ? 1u : 0u;
    }
    __syncthreads();

    if (s_raw != 0u) {
        for (size_t i = static_cast<size_t>(tid); i < n_values; i += static_cast<size_t>(nthreads)) {
            d_st_u16(payload + 2u * i, values[i]);
        }
        __syncthreads();
        if (tid == 0) {
            const size_t payload_len = n_values * 2u;
            const uint32_t crc = d_crc32(payload, payload_len);
            d_store_header(out, layer, kv, token_start, n_cells, 0u, static_cast<uint32_t>(payload_len), crc, true);
            out_total[0] = static_cast<uint32_t>(KV_SEAL4_HEADER_BYTES + payload_len);
            out_status[0] = static_cast<int>(kv_seal4_status::ok);
        }
        return;
    }

    const uint32_t esc_base = s_offsets[tid];
    for (int j = 0; j < local_esc_n; ++j) {
        d_st_u16(payload + KV_SEAL4_MAIN_STREAM_BYTES + 2u * (esc_base + static_cast<uint32_t>(j)), local_esc[j]);
    }
    __syncthreads();
    if (tid == 0) {
        const uint16_t n_esc = static_cast<uint16_t>(s_total_esc);
        const size_t payload_len =
            KV_SEAL4_MAIN_STREAM_BYTES + 2u * static_cast<size_t>(n_esc) + d_compressed_pad_bytes(n_esc);
        for (size_t k = KV_SEAL4_MAIN_STREAM_BYTES + 2u * static_cast<size_t>(n_esc); k < payload_len; ++k) {
            payload[k] = 0u;
        }
        const uint32_t crc = d_crc32(payload, payload_len);
        d_store_header(out, layer, kv, token_start, n_cells, n_esc, static_cast<uint32_t>(payload_len), crc, false);
        out_total[0] = static_cast<uint32_t>(KV_SEAL4_HEADER_BYTES + payload_len);
        out_status[0] = static_cast<int>(kv_seal4_status::ok);
    }
}

__global__ void kv_seal4_decode_page_kernel(const uint8_t* __restrict__ page, size_t available, bool require_exact,
                                            uint16_t* __restrict__ out_values, size_t out_count,
                                            uint32_t* __restrict__ out_consumed, int* __restrict__ out_status) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    __shared__ uint16_t s_counts[256];
    __shared__ uint32_t s_offsets[256];
    __shared__ uint32_t s_total_esc;
    __shared__ int s_err;

    if (tid == 0) {
        int st = d_validate_header_fields(page);
        uint32_t payload_len = d_ld_u32(page + 18);
        size_t total = KV_SEAL4_HEADER_BYTES + static_cast<size_t>(payload_len);
        if (st == static_cast<int>(kv_seal4_status::ok)) {
            if (available < total) {
                st = static_cast<int>(kv_seal4_status::truncated_page);
            } else if (require_exact && available > total) {
                st = static_cast<int>(kv_seal4_status::trailing_bytes);
            }
        }
        if (st == static_cast<int>(kv_seal4_status::ok)) {
            const bool raw = (page[5] & KV_SEAL4_FLAG_RAW) != 0u;
            if (!raw) {
                const uint16_t n_esc = d_ld_u16(page + 16);
                const size_t pad_n = d_compressed_pad_bytes(n_esc);
                const uint8_t* payload = page + KV_SEAL4_HEADER_BYTES;
                for (size_t i = 0; i < pad_n; ++i) {
                    if (payload[payload_len - pad_n + i] != 0u) {
                        st = static_cast<int>(kv_seal4_status::bad_padding);
                        break;
                    }
                }
            }
        }
        if (st == static_cast<int>(kv_seal4_status::ok)) {
            const uint32_t crc = d_crc32(page + KV_SEAL4_HEADER_BYTES, static_cast<size_t>(payload_len));
            if (crc != d_ld_u32(page + 22)) st = static_cast<int>(kv_seal4_status::crc_mismatch);
        }
        if (st == static_cast<int>(kv_seal4_status::ok)) {
            const uint16_t n_cells = d_ld_u16(page + 14);
            const size_t n_values = static_cast<size_t>(n_cells) * KV_SEAL4_VALUES_PER_CELL;
            if (out_count < n_values) st = static_cast<int>(kv_seal4_status::output_too_small);
        }
        s_err = st;
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            out_status[0] = s_err;
            out_consumed[0] = 0u;
        }
        return;
    }

    const uint16_t n_cells = d_ld_u16(page + 14);
    const uint16_t n_esc = d_ld_u16(page + 16);
    const size_t n_values = static_cast<size_t>(n_cells) * KV_SEAL4_VALUES_PER_CELL;
    const uint8_t* payload = page + KV_SEAL4_HEADER_BYTES;
    const bool raw = (page[5] & KV_SEAL4_FLAG_RAW) != 0u;
    if (raw) {
        for (size_t i = static_cast<size_t>(tid); i < n_values; i += static_cast<size_t>(nthreads)) {
            out_values[i] = d_ld_u16(payload + 2u * i);
        }
        __syncthreads();
        if (tid == 0) {
            out_status[0] = static_cast<int>(kv_seal4_status::ok);
            out_consumed[0] = static_cast<uint32_t>(KV_SEAL4_HEADER_BYTES + static_cast<size_t>(d_ld_u32(page + 18)));
        }
        return;
    }

    // Compressed full page: 8192 values, 256 threads * 32 values.
    const size_t vpt = n_values / static_cast<size_t>(nthreads);  // 32
    const size_t base_idx = static_cast<size_t>(tid) * vpt;
    uint16_t codes[32];
    int local_esc_n = 0;
    for (size_t pair = 0; pair < vpt / 2u; ++pair) {
        const uint8_t* q = payload + 3u * (base_idx / 2u + pair);
        const uint16_t c0 = static_cast<uint16_t>(q[0]) |
                            static_cast<uint16_t>((static_cast<uint16_t>(q[1]) & 0x0Fu) << 8);
        const uint16_t c1 = static_cast<uint16_t>(static_cast<uint16_t>(q[1]) >> 4) |
                            static_cast<uint16_t>(static_cast<uint16_t>(q[2]) << 4);
        codes[2u * pair] = c0;
        codes[2u * pair + 1u] = c1;
        if ((c0 & 0x0Fu) == KV_SEAL4_ESCAPE_CODE) ++local_esc_n;
        if ((c1 & 0x0Fu) == KV_SEAL4_ESCAPE_CODE) ++local_esc_n;
    }
    s_counts[tid] = static_cast<uint16_t>(local_esc_n);
    __syncthreads();
    if (tid == 0) {
        uint32_t off = 0;
        for (int i = 0; i < 256; ++i) {
            s_offsets[i] = off;
            off += static_cast<uint32_t>(s_counts[i]);
        }
        s_total_esc = off;
    }
    __syncthreads();
    if (s_total_esc != static_cast<uint32_t>(n_esc)) {
        if (tid == 0) {
            out_status[0] = static_cast<int>(kv_seal4_status::escape_count_mismatch);
            out_consumed[0] = 0u;
        }
        return;
    }

    const uint32_t esc_base = s_offsets[tid];
    const uint8_t* escapes = payload + KV_SEAL4_MAIN_STREAM_BYTES;
    int local_esc_i = 0;
    for (size_t j = 0; j < vpt; ++j) {
        const uint16_t code = codes[j];
        const uint16_t exp_code = static_cast<uint16_t>(code & 0x0Fu);
        uint16_t value = 0;
        if (exp_code == KV_SEAL4_ESCAPE_CODE) {
            const uint32_t ei = esc_base + static_cast<uint32_t>(local_esc_i);
            value = d_ld_u16(escapes + 2u * static_cast<size_t>(ei));
            ++local_esc_i;
        } else {
            const uint16_t sign = static_cast<uint16_t>((code >> 11) & 0x01u);
            const uint16_t mant = static_cast<uint16_t>((code >> 4) & 0x7Fu);
            const uint16_t exp = static_cast<uint16_t>(120 + static_cast<int>(exp_code));
            value = static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
        }
        out_values[base_idx + j] = value;
    }
    __syncthreads();
    if (tid == 0) {
        out_status[0] = static_cast<int>(kv_seal4_status::ok);
        out_consumed[0] = static_cast<uint32_t>(KV_SEAL4_HEADER_BYTES + d_ld_u32(page + 18));
    }
}

inline bool cuda_success(cudaError_t e) { return e == cudaSuccess; }

}  // namespace

// ------------------------------------------------------------------ public API: names/sizing/billing/CRC
const char* kv_seal4_status_name(kv_seal4_status s) {
    switch (s) {
        case kv_seal4_status::ok: return "ok";
        case kv_seal4_status::invalid_argument: return "invalid_argument";
        case kv_seal4_status::truncated_page: return "truncated_page";
        case kv_seal4_status::trailing_bytes: return "trailing_bytes";
        case kv_seal4_status::bad_magic: return "bad_magic";
        case kv_seal4_status::bad_version: return "bad_version";
        case kv_seal4_status::bad_flags: return "bad_flags";
        case kv_seal4_status::bad_reserved: return "bad_reserved";
        case kv_seal4_status::bad_header_field: return "bad_header_field";
        case kv_seal4_status::bad_padding: return "bad_padding";
        case kv_seal4_status::payload_len_mismatch: return "payload_len_mismatch";
        case kv_seal4_status::crc_mismatch: return "crc_mismatch";
        case kv_seal4_status::escape_count_mismatch: return "escape_count_mismatch";
        case kv_seal4_status::output_too_small: return "output_too_small";
        case kv_seal4_status::out_of_bounds: return "out_of_bounds";
        case kv_seal4_status::cuda_error: return "cuda_error";
    }
    return "unknown";
}

size_t kv_seal4_values_count(uint16_t n_cells) {
    if (n_cells == 0 || n_cells > KV_SEAL4_PAGE_CELLS) return 0;
    return static_cast<size_t>(n_cells) * KV_SEAL4_VALUES_PER_CELL;
}

size_t kv_seal4_compressed_pad_bytes(uint16_t n_esc) { return compressed_pad_bytes_impl(n_esc); }

size_t kv_seal4_compressed_payload_bytes(uint16_t n_esc) { return compressed_payload_bytes_impl(n_esc); }

size_t kv_seal4_compressed_page_bytes(uint16_t n_esc) {
    return KV_SEAL4_HEADER_BYTES + compressed_payload_bytes_impl(n_esc);
}

size_t kv_seal4_raw_payload_bytes(uint16_t n_cells) {
    if (n_cells == 0 || n_cells > KV_SEAL4_PAGE_CELLS) return 0;
    return static_cast<size_t>(n_cells) * KV_SEAL4_VALUES_PER_CELL * 2u;
}

size_t kv_seal4_raw_page_bytes(uint16_t n_cells) {
    return KV_SEAL4_HEADER_BYTES + kv_seal4_raw_payload_bytes(n_cells);
}

size_t kv_seal4_max_page_bytes() { return KV_SEAL4_MAX_PAGE_BYTES; }

double kv_seal4_bf16_bytes_per_token_part() { return static_cast<double>(KV_SEAL4_VALUES_PER_CELL * 2); }

double kv_seal4_bf16_bytes_per_token_layer() { return 2.0 * kv_seal4_bf16_bytes_per_token_part(); }

double kv_seal4_bytes_per_token(uint64_t total_page_bytes, uint64_t n_tokens) {
    if (n_tokens == 0u) return 0.0;
    return static_cast<double>(total_page_bytes) / static_cast<double>(n_tokens);
}

double kv_seal4_compression_ratio(uint64_t total_page_bytes, uint64_t n_tokens, double ref_bytes_per_token) {
    if (n_tokens == 0u || total_page_bytes == 0u) return 0.0;
    return ref_bytes_per_token / kv_seal4_bytes_per_token(total_page_bytes, n_tokens);
}

uint32_t kv_seal4_crc32(const void* data, size_t len) {
    if (data == nullptr) return 0u;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(p[i]);
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xEDB88320u : 0u);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

// ------------------------------------------------------------------ public API: header/reader helpers
kv_seal4_status kv_seal4_peek_header(const uint8_t* page, size_t available, kv_seal4_page_header* out_header,
                                     size_t* out_total_bytes) {
    return peek_header_impl(page, available, out_header, out_total_bytes);
}

kv_seal4_status kv_seal4_validate_page(const uint8_t* page, size_t available, kv_seal4_page_header* out_header,
                                       size_t* out_total_bytes) {
    return validate_core(page, available, true, out_header, out_total_bytes);
}

// ------------------------------------------------------------------ public API: host CPU page codec
kv_seal4_status kv_seal4_encode_page(const uint16_t* bf16_values, uint16_t layer, uint8_t kv, uint32_t token_start,
                                     uint16_t n_cells, bool force_raw, uint8_t* out, size_t out_capacity,
                                     size_t* out_written) {
    if (out_written != nullptr) *out_written = 0;
    if (bf16_values == nullptr || out == nullptr) return kv_seal4_status::invalid_argument;
    if (n_cells < 1u || n_cells > KV_SEAL4_PAGE_CELLS) return kv_seal4_status::invalid_argument;
    if (kv > 1u) return kv_seal4_status::invalid_argument;

    const size_t n_values = static_cast<size_t>(n_cells) * KV_SEAL4_VALUES_PER_CELL;
    bool raw = force_raw || (n_cells < KV_SEAL4_PAGE_CELLS);
    uint16_t n_esc = 0;
    std::vector<uint16_t> codes;
    std::vector<uint16_t> escapes;

    if (!raw) {
        codes.resize(n_values);
        escapes.reserve(KV_SEAL4_ESC_CAP + 1u);
        for (size_t i = 0; i < n_values; ++i) {
            bool is_esc = false;
            const uint16_t code = make_code12(bf16_values[i], &is_esc);
            codes[i] = code;
            if (is_esc) {
                escapes.push_back(bf16_values[i]);
                if (escapes.size() > static_cast<size_t>(KV_SEAL4_ESC_CAP)) {
                    raw = true;
                    break;
                }
            }
        }
        if (!raw) n_esc = static_cast<uint16_t>(escapes.size());
    }

    const size_t payload_len =
        raw ? (n_values * 2u) : compressed_payload_bytes_impl(static_cast<size_t>(n_esc));
    const size_t total = KV_SEAL4_HEADER_BYTES + payload_len;
    if (out_capacity < total) return kv_seal4_status::output_too_small;
    uint8_t* payload = out + KV_SEAL4_HEADER_BYTES;

    if (raw) {
        for (size_t i = 0; i < n_values; ++i) st_u16(payload + 2u * i, bf16_values[i]);
        n_esc = 0;
    } else {
        const size_t n_pairs = n_values / 2u;
        for (size_t p = 0; p < n_pairs; ++p) {
            const uint32_t c0 = codes[2u * p];
            const uint32_t c1 = codes[2u * p + 1u];
            payload[3u * p + 0u] = static_cast<uint8_t>(c0 & 0xFFu);
            payload[3u * p + 1u] = static_cast<uint8_t>(((c0 >> 8) & 0x0Fu) | ((c1 & 0x0Fu) << 4));
            payload[3u * p + 2u] = static_cast<uint8_t>((c1 >> 4) & 0xFFu);
        }
        for (size_t j = 0; j < escapes.size(); ++j) {
            st_u16(payload + KV_SEAL4_MAIN_STREAM_BYTES + 2u * j, escapes[j]);
        }
        const size_t pad_n = compressed_pad_bytes_impl(static_cast<size_t>(n_esc));
        for (size_t k = 0; k < pad_n; ++k) {
            payload[KV_SEAL4_MAIN_STREAM_BYTES + 2u * static_cast<size_t>(n_esc) + k] = 0u;
        }
    }

    kv_seal4_page_header h{};
    h.magic = KV_SEAL4_MAGIC;
    h.version = KV_SEAL4_VERSION;
    h.flags = raw ? KV_SEAL4_FLAG_RAW : 0u;
    h.layer = layer;
    h.kv = kv;
    h.reserved0 = 0u;
    h.token_start = token_start;
    h.n_cells = n_cells;
    h.n_esc = n_esc;
    h.payload_len = static_cast<uint32_t>(payload_len);
    h.crc32 = kv_seal4_crc32(payload, payload_len);
    h.pad = 0u;
    h.reserved1 = 0u;
    pack_header_bytes(out, h);
    if (out_written != nullptr) *out_written = total;
    return kv_seal4_status::ok;
}

kv_seal4_status kv_seal4_decode_page(const uint8_t* page, size_t available, uint16_t* out_values, size_t out_count,
                                     kv_seal4_page_header* out_header, size_t* out_consumed) {
    return decode_core(page, available, true, out_values, out_count, out_header, out_consumed);
}

kv_seal4_status kv_seal4_decode_page_at(const uint8_t* buffer, size_t buffer_len, size_t offset,
                                        uint16_t* out_values, size_t out_count, kv_seal4_page_header* out_header,
                                        size_t* out_consumed) {
    if (out_consumed != nullptr) *out_consumed = 0;
    if (buffer == nullptr || out_values == nullptr) return kv_seal4_status::invalid_argument;
    if (offset >= buffer_len) return kv_seal4_status::out_of_bounds;
    return decode_core(buffer + offset, buffer_len - offset, false, out_values, out_count, out_header, out_consumed);
}

// ------------------------------------------------------------------ public API: CUDA page codec
kv_seal4_status kv_seal4_encode_page_cuda(const uint16_t* bf16_values, uint16_t layer, uint8_t kv,
                                          uint32_t token_start, uint16_t n_cells, bool force_raw, uint8_t* out,
                                          size_t out_capacity, size_t* out_written) {
    if (out_written != nullptr) *out_written = 0;
    if (bf16_values == nullptr || out == nullptr) return kv_seal4_status::invalid_argument;
    if (n_cells < 1u || n_cells > KV_SEAL4_PAGE_CELLS) return kv_seal4_status::invalid_argument;
    if (kv > 1u) return kv_seal4_status::invalid_argument;
    if (out_capacity < KV_SEAL4_MAX_PAGE_BYTES) return kv_seal4_status::output_too_small;

    const size_t n_values = static_cast<size_t>(n_cells) * KV_SEAL4_VALUES_PER_CELL;
    uint16_t* d_values = nullptr;
    uint8_t* d_out = nullptr;
    uint32_t* d_total = nullptr;
    int* d_status = nullptr;
    kv_seal4_status st = kv_seal4_status::cuda_error;

    if (!cuda_success(cudaMalloc(&d_values, n_values * sizeof(uint16_t)))) goto cleanup;
    if (!cuda_success(cudaMalloc(&d_out, KV_SEAL4_MAX_PAGE_BYTES))) goto cleanup;
    if (!cuda_success(cudaMalloc(&d_total, sizeof(uint32_t)))) goto cleanup;
    if (!cuda_success(cudaMalloc(&d_status, sizeof(int)))) goto cleanup;
    if (!cuda_success(cudaMemcpy(d_values, bf16_values, n_values * sizeof(uint16_t), cudaMemcpyHostToDevice))) {
        goto cleanup;
    }
    if (!cuda_success(cudaMemset(d_total, 0, sizeof(uint32_t)))) goto cleanup;
    if (!cuda_success(cudaMemset(d_status, 0xFF, sizeof(int)))) goto cleanup;
    kv_seal4_encode_page_kernel<<<1, 256>>>(d_values, layer, kv, token_start, n_cells, force_raw, d_out, d_total,
                                            d_status);
    if (!cuda_success(cudaGetLastError())) goto cleanup;
    if (!cuda_success(cudaDeviceSynchronize())) goto cleanup;
    {
        uint32_t total = 0;
        int status = static_cast<int>(kv_seal4_status::cuda_error);
        if (!cuda_success(cudaMemcpy(&total, d_total, sizeof(uint32_t), cudaMemcpyDeviceToHost))) goto cleanup;
        if (!cuda_success(cudaMemcpy(&status, d_status, sizeof(int), cudaMemcpyDeviceToHost))) goto cleanup;
        st = static_cast<kv_seal4_status>(status);
        if (st == kv_seal4_status::ok) {
            if (total > out_capacity || total > KV_SEAL4_MAX_PAGE_BYTES) {
                st = kv_seal4_status::output_too_small;
            } else if (!cuda_success(cudaMemcpy(out, d_out, total, cudaMemcpyDeviceToHost))) {
                st = kv_seal4_status::cuda_error;
            } else if (out_written != nullptr) {
                *out_written = total;
            }
        }
    }

cleanup:
    if (d_values != nullptr) cudaFree(d_values);
    if (d_out != nullptr) cudaFree(d_out);
    if (d_total != nullptr) cudaFree(d_total);
    if (d_status != nullptr) cudaFree(d_status);
    return st;
}

kv_seal4_status kv_seal4_decode_page_cuda(const uint8_t* page, size_t available, uint16_t* out_values,
                                          size_t out_count, kv_seal4_page_header* out_header,
                                          size_t* out_consumed) {
    if (out_consumed != nullptr) *out_consumed = 0;
    if (page == nullptr || out_values == nullptr) return kv_seal4_status::invalid_argument;
    if (available < KV_SEAL4_HEADER_BYTES) return kv_seal4_status::truncated_page;
    const uint32_t payload_len = ld_u32(page + 18);
    if (payload_len > KV_SEAL4_RAW_FULL_PAYLOAD_BYTES) return kv_seal4_status::payload_len_mismatch;
    const size_t total = KV_SEAL4_HEADER_BYTES + static_cast<size_t>(payload_len);
    if (available < total) return kv_seal4_status::truncated_page;
    if (available > total) return kv_seal4_status::trailing_bytes;

    uint8_t* d_page = nullptr;
    uint16_t* d_out = nullptr;
    uint32_t* d_consumed = nullptr;
    int* d_status = nullptr;
    kv_seal4_status st = kv_seal4_status::cuda_error;
    const size_t out_elems = (out_count > 0u) ? out_count : 1u;

    if (!cuda_success(cudaMalloc(&d_page, total))) goto cleanup;
    if (!cuda_success(cudaMalloc(&d_out, out_elems * sizeof(uint16_t)))) goto cleanup;
    if (!cuda_success(cudaMalloc(&d_consumed, sizeof(uint32_t)))) goto cleanup;
    if (!cuda_success(cudaMalloc(&d_status, sizeof(int)))) goto cleanup;
    if (!cuda_success(cudaMemcpy(d_page, page, total, cudaMemcpyHostToDevice))) goto cleanup;
    if (!cuda_success(cudaMemset(d_consumed, 0, sizeof(uint32_t)))) goto cleanup;
    if (!cuda_success(cudaMemset(d_status, 0xFF, sizeof(int)))) goto cleanup;
    kv_seal4_decode_page_kernel<<<1, 256>>>(d_page, total, true, d_out, out_count, d_consumed, d_status);
    if (!cuda_success(cudaGetLastError())) goto cleanup;
    if (!cuda_success(cudaDeviceSynchronize())) goto cleanup;
    {
        uint32_t consumed = 0;
        int status = static_cast<int>(kv_seal4_status::cuda_error);
        if (!cuda_success(cudaMemcpy(&consumed, d_consumed, sizeof(uint32_t), cudaMemcpyDeviceToHost))) goto cleanup;
        if (!cuda_success(cudaMemcpy(&status, d_status, sizeof(int), cudaMemcpyDeviceToHost))) goto cleanup;
        st = static_cast<kv_seal4_status>(status);
        if (st == kv_seal4_status::ok) {
            const uint16_t n_cells = ld_u16(page + 14);
            const size_t n_values = static_cast<size_t>(n_cells) * KV_SEAL4_VALUES_PER_CELL;
            if (n_values > out_count) {
                st = kv_seal4_status::output_too_small;
            } else if (!cuda_success(cudaMemcpy(out_values, d_out, n_values * sizeof(uint16_t),
                                                cudaMemcpyDeviceToHost))) {
                st = kv_seal4_status::cuda_error;
            } else {
                if (out_header != nullptr) unpack_header_bytes(page, out_header);
                if (out_consumed != nullptr) *out_consumed = consumed;
            }
        }
    }

cleanup:
    if (d_page != nullptr) cudaFree(d_page);
    if (d_out != nullptr) cudaFree(d_out);
    if (d_consumed != nullptr) cudaFree(d_consumed);
    if (d_status != nullptr) cudaFree(d_status);
    return st;
}

// ------------------------------------------------------------------ device-resident async wrappers (T4 wiring)
kv_seal4_status kv_seal4_encode_page_async_cuda(const uint16_t* d_bf16_values, uint16_t layer, uint8_t kv,
                                                uint32_t token_start, uint16_t n_cells, bool force_raw, uint8_t* d_out,
                                                size_t out_capacity, uint32_t* d_out_total, int* d_status, void* stream) {
    if (d_bf16_values == nullptr || d_out == nullptr || d_out_total == nullptr || d_status == nullptr) {
        return kv_seal4_status::invalid_argument;
    }
    if (n_cells < 1u || n_cells > KV_SEAL4_PAGE_CELLS) return kv_seal4_status::invalid_argument;
    if (kv > 1u) return kv_seal4_status::invalid_argument;
    if (out_capacity < KV_SEAL4_MAX_PAGE_BYTES) return kv_seal4_status::output_too_small;
    cudaStream_t cs = (cudaStream_t) stream;
    if (!cuda_success(cudaMemsetAsync(d_status, 0xFF, sizeof(int), cs))) return kv_seal4_status::cuda_error;
    kv_seal4_encode_page_kernel<<<1, 256, 0, cs>>>(d_bf16_values, layer, kv, token_start, n_cells, force_raw, d_out,
                                                  d_out_total, d_status);
    if (!cuda_success(cudaGetLastError())) return kv_seal4_status::cuda_error;
    return kv_seal4_status::ok;
}

kv_seal4_status kv_seal4_decode_page_async_cuda(const uint8_t* d_page, size_t available, uint16_t* d_out_values,
                                                size_t out_count, uint32_t* d_consumed, int* d_status, void* stream) {
    if (d_page == nullptr || d_out_values == nullptr || d_consumed == nullptr || d_status == nullptr) {
        return kv_seal4_status::invalid_argument;
    }
    if (available < KV_SEAL4_HEADER_BYTES || available > KV_SEAL4_MAX_PAGE_BYTES) {
        return kv_seal4_status::truncated_page;
    }
    cudaStream_t cs = (cudaStream_t) stream;
    if (!cuda_success(cudaMemsetAsync(d_consumed, 0, sizeof(uint32_t), cs))) return kv_seal4_status::cuda_error;
    if (!cuda_success(cudaMemsetAsync(d_status, 0xFF, sizeof(int), cs))) return kv_seal4_status::cuda_error;
    kv_seal4_decode_page_kernel<<<1, 256, 0, cs>>>(d_page, available, true, d_out_values, out_count, d_consumed,
                                                  d_status);
    if (!cuda_success(cudaGetLastError())) return kv_seal4_status::cuda_error;
    return kv_seal4_status::ok;
}

}  // namespace strata::kernels
