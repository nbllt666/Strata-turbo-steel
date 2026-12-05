// src/steer/steer_apply.cu - the residual-stream injection kernel for `STEER` (Step 1-9 of the numeric contract).
//
// Contract: docs/独立推理服务_Strata双引擎_工程实现文档_v4.0.md §9, cuda/steer_apply.cu (the CX-S reference
// implementation) and §7.2 / §8 for the COLD direction tables.  Two device entries, one numeric core:
//
//   * `steer_apply_layer_kernel`      路径 A（首版）：输入投影 `p_j` 由 host 以冻结的 `p_dev[T][U]` 传入，把本核与
//                                     引擎 fused read gate 解耦（集成步骤见 engine_patch/STEER_PROTOCOL.md）。
//   * `steer_apply_layer_kernel_pathb` 路径 B（本阶段新增）：不使用 read gate，`p_j` 在 kernel 内按
//                                     `p_j = Σ_s ω_s ⟨h_s, v̂_j⟩ / (1 + kPathBGuardDelta)`（ω_s = write_weight[s]）
//                                     现算（cuda/steer_apply.cu Step 3 的降级口径）。
//
// 两条入口共用 `steer_steps()`：Step 4-6（每 unit 一次 `compose_step()`）→ Step 7（堆叠 ΔH_pre[S][D]）→
// Step 8（s / δ / λ 共享标量）→ Step 9（h' = h + λ·Y_s）只有这一份实现，所以“同一组 p_j 输入 → 同一组 bits”。
//
// Hard rules (they are what makes the result bit-comparable with cx_steer):
//   * every unit goes through `cx_steer::compose_step()` from include/cx_steer/scalar_step.hpp - the single header,
//     host/device同源; no inline Δp / p_pre / clamp() formula is written here;
//   * no fast-math, no FMA contraction (the build flags carry -fmad=false; see engine_patch/apply.ps1);
//   * s / δ / λ are shared scalars for every stream: no per-stream capping, no per-stream ε projection, and ΔH_pre is
//     a stacked matrix [S][D] (never summed over s before Step 8);
//   * one block per token; every ordering that a float sum depends on is fixed (unit order j, stream order s, then
//     the block tree reduction).
//
// ΔH_pre is NOT materialised in shared memory: at hidden 4096 with 4 streams it would need 64 KiB (over the 48 KiB
// default limit), so each pass recomputes `ΔH_pre[s][d]` from the unit table - same formula, same order, therefore the
// same bits in every pass - and keeps only the O(1) reduction scalars in shared memory.
#include <cassert>
#include <cstddef>
#include <cstring>
#include <string>

#include <cuda_runtime.h>

#include <cx_steer/scalar_step.hpp>

#include "steer_protocol.h"

namespace strata::steer {
namespace {

constexpr int kSteerBlock = 256;  ///< threads per token; the tree reduction below assumes a power of two

/// Block-wide sum; the result is valid on `threadIdx.x == 0` only (contains __syncthreads).
template <int BLOCK>
__device__ __forceinline__ float block_sum(float value, float* scratch) {
  scratch[threadIdx.x] = value;
  __syncthreads();
  for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
    if (static_cast<int>(threadIdx.x) < stride) {
      scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    }
    __syncthreads();
  }
  return scratch[0];
}

/// `min(1, x)`: plain comparison (no fminf), NaN falls to 1.0 so s, λ ∈ (0,1].
__device__ __forceinline__ float min_one(float x) { return (x < 1.0f) ? x : 1.0f; }

/// One element of the stacked pre-capping matrix: `ΔH_pre[s][d] = Σ_j ω̃_{j,s} · Δp_eff_j · v̂_j[d]`.
/// Recomputed per pass (see the header comment): the unit order and the `(w·dp)·v` grouping are fixed, so every pass
/// yields the same bits, and the host/Python mirrors use the same grouping.
template <int MAX_STREAMS>
__device__ __forceinline__ float dh_pre_elem(const cx_steer::InjectUnitPOD<MAX_STREAMS>* units, int n_units,
                                             const float* s_dp, const float* dir_table, int dir_stride, int s,
                                             int d) {
  float acc = 0.0f;
  for (int j = 0; j < n_units; ++j) {
    const float dpe = s_dp[j];
    if (dpe == 0.0f) {
      continue;  // zero injection (κ→0 baseline): the term is exactly 0
    }
    const float* v = dir_table + static_cast<long long>(units[j].dir_slot) * dir_stride;
    acc += (units[j].write_weight[s] * dpe) * v[d];
  }
  return acc;
}

/// Step 4-9 的单一实现（路径 A 的冻结 `p_dev` 与路径 B 的现算 `p_j` 都喂到 `p_row`）。
///
/// @param h_base    本 token 的残差堆叠基址 `R + t·S·D`（就地写回）
/// @param p_row     本 token 的输入投影 `p_j`（`j < n_units`）；只在 `threadIdx.x == 0` 上读
/// @param s_dp      [out] shared `[kMaxUnits]`：Δp_eff_j
/// @param s_red     [out] shared `[kSteerBlock]`：block 归约暂存
/// @param s_scal    [out] shared `[4]`：s / ‖H‖_F / δ / λ
template <int MAX_STREAMS>
__device__ __forceinline__ void steer_steps(float* h_base, long long t, int S, int D,
                                            const cx_steer::InjectUnitPOD<MAX_STREAMS>* units, int n_units,
                                            const float* p_row, const float* dir_table, int dir_stride,
                                            const float* assistant_axis, const float* omega_layer, float tau,
                                            float epsilon, SteerAuditSlot* audit, float* diag, float* s_dp,
                                            float* s_red, float* s_scal) {
  const int tid = static_cast<int>(threadIdx.x);

  // ---- Step 4/5/6: one compose_step() call per unit (thread 0, unit order j) ----
  // Step 4 (the input-side safety clamp p̄ ∓ 3/inv_sigma) is inside compose_step(), so there is exactly one place in
  // this file where the projection is turned into Δp_eff.
  for (int j = 0; j < n_units; ++j) {
    if (tid == 0) {
      const cx_steer::InjectUnitPOD<MAX_STREAMS>& u = units[j];
      const float p_j = p_row[j];
      float p_pre = 0.0f;
      float p_tgt = 0.0f;
      float dp_eff = 0.0f;
      bool hit_lo = false;
      bool hit_hi = false;
      cx_steer::compose_step(p_j, u.p_bar, u.inv_sigma, u.alpha_abs, u.g, u.clamp_lo, u.clamp_hi, &p_pre, &p_tgt,
                             &dp_eff, &hit_lo, &hit_hi);
      (void)p_tgt;  // p_tgt 由 post-write 的 clamp_step(p_pre) 重算，不占审计槽
      s_dp[j] = dp_eff;
      if (audit != nullptr) {
        SteerAuditSlot& slot = audit[t * kMaxUnits + j];
        slot.p_pre = p_pre;
        slot.hit_lo = hit_lo ? static_cast<unsigned char>(1) : static_cast<unsigned char>(0);
        slot.hit_hi = hit_hi ? static_cast<unsigned char>(1) : static_cast<unsigned char>(0);
        slot.pad[0] = 0;
        slot.pad[1] = 0;
      }
    }
    __syncthreads();
  }

  // ---- Step 8(a): ‖H‖_F and ‖ΔH_pre‖_F over the stacked matrix ----
  float h2 = 0.0f;
  float pre2 = 0.0f;
  for (int s = 0; s < S; ++s) {
    const float* hs = h_base + static_cast<long long>(s) * D;
    for (int d = tid; d < D; d += kSteerBlock) {
      const float h = hs[d];
      const float p = dh_pre_elem<MAX_STREAMS>(units, n_units, s_dp, dir_table, dir_stride, s, d);
      h2 += h * h;
      pre2 += p * p;
    }
  }
  const float sum_h2 = block_sum<kSteerBlock>(h2, s_red);
  const float sum_pre2 = block_sum<kSteerBlock>(pre2, s_red);

  if (tid == 0) {
    const float norm_h = __fsqrt_rn(sum_h2);
    const float norm_pre = __fsqrt_rn(sum_pre2);
    // s = min(1, ε‖H‖_F / ‖ΔH_pre‖_F) ∈ (0,1]; ‖ΔH_pre‖_F = 0 → s = 1 (unscaled)
    float s_scale = 1.0f;
    if (norm_pre > 0.0f && norm_h > 0.0f) {
      s_scale = min_one((epsilon * norm_h) / norm_pre);
    }
    assert(s_scale > 0.0f && s_scale <= 1.0f);
    s_scal[0] = s_scale;
    s_scal[1] = norm_h;
  }
  __syncthreads();
  const float s_scale = s_scal[0];
  const float norm_h = s_scal[1];

  // ---- Step 8(b): ⟨X,A⟩_F = Σ_s ⟨s·ΔH_pre_s, â_ℓ⟩, δ = max(⟨X,A⟩_F − τ, 0) ----
  float xa = 0.0f;
  for (int s = 0; s < S; ++s) {
    for (int d = tid; d < D; d += kSteerBlock) {
      const float p = dh_pre_elem<MAX_STREAMS>(units, n_units, s_dp, dir_table, dir_stride, s, d);
      xa += (s_scale * p) * assistant_axis[d];
    }
  }
  const float proj = block_sum<kSteerBlock>(xa, s_red);
  if (tid == 0) {
    const float q = proj - tau;
    s_scal[2] = (q > 0.0f) ? q : 0.0f;  // one global-axis cap for every stream (τ = 0: a positive q still caps)
  }
  __syncthreads();
  const float delta = s_scal[2];

  // ---- Step 8(c): Y_s = X_s − δ·ω̃_s·â_ℓ, then λ = min(1, ε‖H‖_F / ‖Y‖_F) ----
  float y2 = 0.0f;
  for (int s = 0; s < S; ++s) {
    const float w_s = omega_layer[s];
    for (int d = tid; d < D; d += kSteerBlock) {
      const float p = dh_pre_elem<MAX_STREAMS>(units, n_units, s_dp, dir_table, dir_stride, s, d);
      const float y = (s_scale * p) - (delta * w_s) * assistant_axis[d];
      y2 += y * y;
    }
  }
  const float sum_y2 = block_sum<kSteerBlock>(y2, s_red);
  if (tid == 0) {
    const float norm_y = __fsqrt_rn(sum_y2);
    float lam = 1.0f;
    if (norm_y > 0.0f && norm_h > 0.0f) {
      lam = min_one((epsilon * norm_h) / norm_y);  // ‖ΔH_final‖_F = λ‖Y‖_F ≤ ε‖H‖_F (A10)
    }
    assert(lam > 0.0f && lam <= 1.0f);
    s_scal[3] = lam;
  }
  __syncthreads();
  const float lam = s_scal[3];

  // ---- Step 9: h'_s = h_s + λ·Y_s ----
  for (int s = 0; s < S; ++s) {
    float* hs = h_base + static_cast<long long>(s) * D;
    const float w_s = omega_layer[s];
    for (int d = tid; d < D; d += kSteerBlock) {
      const float p = dh_pre_elem<MAX_STREAMS>(units, n_units, s_dp, dir_table, dir_stride, s, d);
      const float y = (s_scale * p) - (delta * w_s) * assistant_axis[d];
      hs[d] += lam * y;
    }
  }

  if (diag != nullptr && tid == 0) {
    diag[2 * t + 0] = s_scale;
    diag[2 * t + 1] = lam;
  }
}

}  // namespace

// ---------------------------------------------------------------------------------------------- path A kernel

/// Step 1-6（`p_dev` 冻结）→ Step 7 → Step 8 → Step 9。参数含义见 `steer_steps()` 与下面的 launcher。
///
/// @param R              `[T][n_streams][hidden]` device residual stack, updated in place (`h' = h + λ·Y_s`)
/// @param T              tokens (blockIdx.x)
/// @param n_streams      runtime stream count (≤ MAX_STREAMS; qwen4 = 4, qwen3.6 = 1)
/// @param hidden         runtime hidden (profile.hidden_size)
/// @param units          this layer's units (a same-layer subset, `n_units ≤ kMaxUnits`)
/// @param n_units        number of units (0 is short-circuited by the launcher)
/// @param dir_table      `[kMaxDirs][dir_stride]` frozen direction table (`dir_slot → v̂_j`)
/// @param dir_stride     row stride of the direction table (≥ hidden)
/// @param assistant_axis this layer's Assistant Axis `â_ℓ` (device, `[hidden]`)
/// @param omega_layer    this layer's write gate `ω̃_s` (device, `[n_streams]`, Σ_s ω̃_s ≡ 1)
/// @param tau            this layer's capping threshold (≥ 0, finite; τ = 0 is legal)
/// @param epsilon        `epsilon[0]` - the group index is fixed to 0 in the first version
/// @param p_dev          frozen input projection `[T][p_dev_stride]` (host-computed, read gate decoupled)
/// @param p_dev_stride   row stride of `p_dev` (≥ n_units)
/// @param audit          [out] `[T][kMaxUnits]` Step 6 slots (8B each) or nullptr
/// @param diag           [out] `[T][2]` = (s, λ) or nullptr (diagnostics, not part of the 8B audit ledger)
template <int MAX_STREAMS>
__global__ void steer_apply_layer_kernel(float* R, long long T, int n_streams, int hidden,
                                         const cx_steer::InjectUnitPOD<MAX_STREAMS>* units, int n_units,
                                         const float* dir_table, int dir_stride, const float* assistant_axis,
                                         const float* omega_layer, float tau, float epsilon, const float* p_dev,
                                         int p_dev_stride, SteerAuditSlot* audit, float* diag) {
  // ---- Step 1: one block per token; `enabled` / `n_units == 0` are short-circuited by the launcher ----
  const long long t = static_cast<long long>(blockIdx.x);
  if (t >= T) {
    return;
  }
  const int S = n_streams;
  const int D = hidden;
  if (S < 1 || S > MAX_STREAMS || D < 1 || n_units < 0 || n_units > kMaxUnits) {
    return;  // capacity guard: the template fixes the bounds, an out-of-contract launch does nothing
  }

  extern __shared__ float smem[];
  float* s_dp = smem;                                   // [kMaxUnits]  Δp_eff_j
  float* s_red = s_dp + kMaxUnits;                      // [kSteerBlock] reduction scratch
  float* s_scal = s_red + kSteerBlock;                  // [4]          s / ‖H‖_F / δ / λ

  steer_steps<MAX_STREAMS>(R + t * static_cast<long long>(S) * D, t, S, D, units, n_units,
                           p_dev + t * static_cast<long long>(p_dev_stride), dir_table, dir_stride, assistant_axis,
                           omega_layer, tau, epsilon, audit, diag, s_dp, s_red, s_scal);
}

// ---------------------------------------------------------------------------------------------- path B kernel

/// Step 2/3（路径 B：`p_j` 在 kernel 内现算）→ Step 4-6 → Step 7 → Step 8 → Step 9。
///
/// `p_j = Σ_s ω_s ⟨h_s, v̂_j⟩ / (1 + kPathBGuardDelta)`，ω_s 取 `units[j].write_weight[s]`（路径 B 不使用逐元素
/// read gate，也不需要 host 传入 `p_dev`）。每个 `<h_s, v̂_j>` 是一次 block 树形归约，s 升序累加——顺序写死，
/// 与 `cuda/steer_apply.cu` Step 3、以及 steer_apply_test.cu 的 host 参考实现（同一棵归约树）逐 bit 对齐。
///
/// 其余参数与 `steer_apply_layer_kernel` 同名同义（`p_dev` / `p_dev_stride` 在路径 B 中不存在）。
///
/// @param p_scratch  shared `[kMaxUnits]`：本 token 的 `p_j`（紧跟在 s_dp/s_red/s_scal 之后的独立区段）
template <int MAX_STREAMS>
__global__ void steer_apply_layer_kernel_pathb(float* R, long long T, int n_streams, int hidden,
                                               const cx_steer::InjectUnitPOD<MAX_STREAMS>* units, int n_units,
                                               const float* dir_table, int dir_stride, const float* assistant_axis,
                                               const float* omega_layer, float tau, float epsilon,
                                               SteerAuditSlot* audit, float* diag) {
  const long long t = static_cast<long long>(blockIdx.x);
  if (t >= T) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int S = n_streams;
  const int D = hidden;
  if (S < 1 || S > MAX_STREAMS || D < 1 || n_units < 0 || n_units > kMaxUnits) {
    return;
  }

  extern __shared__ float smem[];
  float* s_dp = smem;                                   // [kMaxUnits]  Δp_eff_j
  float* s_red = s_dp + kMaxUnits;                      // [kSteerBlock] reduction scratch
  float* s_scal = s_red + kSteerBlock;                  // [4]          s / ‖H‖_F / δ / λ
  float* s_p = s_scal + 4;                              // [kMaxUnits]  路径 B 的输入投影 p_j

  float* h_base = R + t * static_cast<long long>(S) * D;
  const float guard = 1.0f + cx_steer::kPathBGuardDelta;  // Σ_s ω_s ≡ 1 → 分母恒为 1+δ（只防零除）

  // ---- Step 2/3: p_j = Σ_s ω_s·⟨h_s, v̂_j⟩ / (1+δ)，每 token 每 unit 一次 ----
  for (int j = 0; j < n_units; ++j) {
    const cx_steer::InjectUnitPOD<MAX_STREAMS>& u = units[j];
    const float* v = dir_table + static_cast<long long>(u.dir_slot) * dir_stride;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
      const float* hs = h_base + static_cast<long long>(s) * D;
      float dot = 0.0f;
      for (int d = tid; d < D; d += kSteerBlock) {
        dot += hs[d] * v[d];
      }
      const float ds = block_sum<kSteerBlock>(dot, s_red);   // 有效值只在 tid == 0 上
      const float term = u.write_weight[s] * ds;              // 乘、加分开（禁 FMA 收缩）
      acc = acc + term;
    }
    if (tid == 0) {
      s_p[j] = acc / guard;
    }
    __syncthreads();
  }

  steer_steps<MAX_STREAMS>(h_base, t, S, D, units, n_units, s_p, dir_table, dir_stride, assistant_axis, omega_layer,
                           tau, epsilon, audit, diag, s_dp, s_red, s_scal);
}

// ---------------------------------------------------------------------------------------------- host wrappers

int steer_apply_layer_launch(float* residual, long long tokens, int n_streams, int hidden, const SteerUnit* units,
                             int n_units, const float* dir_table, int dir_stride, const float* assistant_axis,
                             const float* omega_layer, float tau, const float epsilon_pair[kGroupCount],
                             const float* p_dev, int p_dev_stride, SteerAuditSlot* audit, long long audit_tokens,
                             float* diag, std::string& err, void* stream) {
  err.clear();
  if (residual == nullptr || tokens <= 0 || n_streams < 1 || n_streams > kMaxStreams || hidden < 1 ||
      hidden > kMaxHidden || units == nullptr || n_units < 0 || n_units > kMaxUnits || dir_table == nullptr ||
      dir_stride < hidden || assistant_axis == nullptr || omega_layer == nullptr || epsilon_pair == nullptr ||
      p_dev == nullptr || p_dev_stride < n_units) {
    err = "steer_apply_layer_launch: bad argument";
    return -1;
  }
  if (!(tau >= 0.0f)) {  // also rejects NaN
    err = "steer_apply_layer_launch: tau must be >= 0";
    return -1;
  }
  if (n_units == 0) {
    return 0;  // no unit on this layer: Step 7/8 never run, the residual is untouched
  }
  if (audit != nullptr && audit_tokens < tokens) {
    err = "steer_apply_layer_launch: the audit buffer holds fewer rows than tokens";
    return -1;
  }
  const float epsilon = epsilon_pair[0];  // 首版组索引固定 0（见 steer_protocol.h）

  const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
  const size_t r_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(n_streams) *
                         static_cast<size_t>(hidden) * sizeof(float);
  const size_t unit_bytes = static_cast<size_t>(n_units) * sizeof(SteerUnit);
  const size_t axis_bytes = static_cast<size_t>(hidden) * sizeof(float);
  const size_t omega_bytes = static_cast<size_t>(n_streams) * sizeof(float);
  const size_t pdev_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(p_dev_stride) * sizeof(float);
  const size_t audit_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(kMaxUnits) * sizeof(SteerAuditSlot);
  const size_t diag_bytes = static_cast<size_t>(tokens) * 2u * sizeof(float);

  int max_slot = 0;
  for (int j = 0; j < n_units; ++j) {
    if (units[j].dir_slot > max_slot) max_slot = units[j].dir_slot;
  }
  const size_t dir_bytes = static_cast<size_t>(max_slot + 1) * static_cast<size_t>(dir_stride) * sizeof(float);
  const size_t shared_floats = static_cast<size_t>(kMaxUnits) + static_cast<size_t>(kSteerBlock) + 4u;

  float* d_R = nullptr;
  SteerUnit* d_units = nullptr;
  float* d_dirs = nullptr;
  float* d_axis = nullptr;
  float* d_omega = nullptr;
  float* d_pdev = nullptr;
  SteerAuditSlot* d_audit = nullptr;
  float* d_diag = nullptr;

  int status = 0;
  do {
    if ((status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_R), r_bytes))) != 0) break;
    if ((status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_units), unit_bytes))) != 0) break;
    if ((status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_dirs), dir_bytes))) != 0) break;
    if ((status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_axis), axis_bytes))) != 0) break;
    if ((status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_omega), omega_bytes))) != 0) break;
    if ((status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_pdev), pdev_bytes))) != 0) break;
    if (audit != nullptr &&
        (status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_audit), audit_bytes))) != 0) {
      break;
    }
    if (diag != nullptr &&
        (status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_diag), diag_bytes))) != 0) {
      break;
    }

    if ((status = static_cast<int>(cudaMemcpyAsync(d_R, residual, r_bytes, cudaMemcpyHostToDevice, cu_stream))) != 0)
      break;
    if ((status = static_cast<int>(cudaMemcpyAsync(d_units, units, unit_bytes, cudaMemcpyHostToDevice, cu_stream))) !=
        0)
      break;
    if ((status = static_cast<int>(cudaMemcpyAsync(d_dirs, dir_table, dir_bytes, cudaMemcpyHostToDevice, cu_stream))) !=
        0)
      break;
    if ((status = static_cast<int>(
             cudaMemcpyAsync(d_axis, assistant_axis, axis_bytes, cudaMemcpyHostToDevice, cu_stream))) != 0) {
      break;
    }
    if ((status = static_cast<int>(
             cudaMemcpyAsync(d_omega, omega_layer, omega_bytes, cudaMemcpyHostToDevice, cu_stream))) != 0) {
      break;
    }
    if ((status = static_cast<int>(
             cudaMemcpyAsync(d_pdev, p_dev, pdev_bytes, cudaMemcpyHostToDevice, cu_stream))) != 0) {
      break;
    }

    const dim3 grid(static_cast<unsigned int>(tokens));
    const dim3 block(kSteerBlock);
    steer_apply_layer_kernel<kMaxStreams><<<grid, block, shared_floats * sizeof(float), cu_stream>>>(
        d_R, tokens, n_streams, hidden, d_units, n_units, d_dirs, dir_stride, d_axis, d_omega, tau, epsilon, d_pdev,
        p_dev_stride, d_audit, d_diag);
    if ((status = static_cast<int>(cudaGetLastError())) != 0) break;

    if ((status = static_cast<int>(cudaMemcpyAsync(residual, d_R, r_bytes, cudaMemcpyDeviceToHost, cu_stream))) != 0)
      break;
    if (audit != nullptr &&
        (status = static_cast<int>(
             cudaMemcpyAsync(audit, d_audit, audit_bytes, cudaMemcpyDeviceToHost, cu_stream))) != 0) {
      break;
    }
    if (diag != nullptr &&
        (status = static_cast<int>(cudaMemcpyAsync(diag, d_diag, diag_bytes, cudaMemcpyDeviceToHost, cu_stream))) !=
            0) {
      break;
    }
    if ((status = static_cast<int>(cudaStreamSynchronize(cu_stream))) != 0) break;
  } while (false);

  cudaFree(d_R);
  cudaFree(d_units);
  cudaFree(d_dirs);
  cudaFree(d_axis);
  cudaFree(d_omega);
  cudaFree(d_pdev);
  cudaFree(d_audit);
  cudaFree(d_diag);
  if (status != 0 && err.empty()) {
    err = std::string("steer_apply_layer_launch: ") + cudaGetErrorString(static_cast<cudaError_t>(status));
  }
  return status;
}

int steer_apply_layer_launch_pathb(float* residual, long long tokens, int n_streams, int hidden,
                                   const SteerUnit* units, int n_units, const float* dir_table, int dir_stride,
                                   const float* assistant_axis, const float* omega_layer, float tau,
                                   const float epsilon_pair[kGroupCount], SteerAuditSlot* audit, long long audit_tokens,
                                   float* diag, std::string& err, void* stream) {
  err.clear();
  if (residual == nullptr || tokens <= 0 || n_streams < 1 || n_streams > kMaxStreams || hidden < 1 ||
      hidden > kMaxHidden || units == nullptr || n_units < 0 || n_units > kMaxUnits || dir_table == nullptr ||
      dir_stride < hidden || assistant_axis == nullptr || omega_layer == nullptr || epsilon_pair == nullptr) {
    err = "steer_apply_layer_launch_pathb: bad argument";
    return -1;
  }
  if (!(tau >= 0.0f)) {
    err = "steer_apply_layer_launch_pathb: tau must be >= 0";
    return -1;
  }
  if (n_units == 0) {
    return 0;  // no unit on this layer: Step 2/3/7/8 never run, the residual is untouched
  }
  if (audit != nullptr && audit_tokens < tokens) {
    err = "steer_apply_layer_launch_pathb: the audit buffer holds fewer rows than tokens";
    return -1;
  }
  const float epsilon = epsilon_pair[0];

  const cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
  const size_t r_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(n_streams) *
                         static_cast<size_t>(hidden) * sizeof(float);
  const size_t unit_bytes = static_cast<size_t>(n_units) * sizeof(SteerUnit);
  const size_t axis_bytes = static_cast<size_t>(hidden) * sizeof(float);
  const size_t omega_bytes = static_cast<size_t>(n_streams) * sizeof(float);
  const size_t audit_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(kMaxUnits) * sizeof(SteerAuditSlot);
  const size_t diag_bytes = static_cast<size_t>(tokens) * 2u * sizeof(float);

  int max_slot = 0;
  for (int j = 0; j < n_units; ++j) {
    if (units[j].dir_slot > max_slot) max_slot = units[j].dir_slot;
  }
  const size_t dir_bytes = static_cast<size_t>(max_slot + 1) * static_cast<size_t>(dir_stride) * sizeof(float);
  // s_dp[kMaxUnits] + s_red[kSteerBlock] + s_scal[4] + s_p[kMaxUnits]
  const size_t shared_floats =
      static_cast<size_t>(2) * static_cast<size_t>(kMaxUnits) + static_cast<size_t>(kSteerBlock) + 4u;

  float* d_R = nullptr;
  SteerUnit* d_units = nullptr;
  float* d_dirs = nullptr;
  float* d_axis = nullptr;
  float* d_omega = nullptr;
  SteerAuditSlot* d_audit = nullptr;
  float* d_diag = nullptr;

  int status = 0;
  do {
    if ((status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_R), r_bytes))) != 0) break;
    if ((status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_units), unit_bytes))) != 0) break;
    if ((status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_dirs), dir_bytes))) != 0) break;
    if ((status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_axis), axis_bytes))) != 0) break;
    if ((status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_omega), omega_bytes))) != 0) break;
    if (audit != nullptr &&
        (status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_audit), audit_bytes))) != 0) {
      break;
    }
    if (diag != nullptr &&
        (status = static_cast<int>(cudaMalloc(reinterpret_cast<void**>(&d_diag), diag_bytes))) != 0) {
      break;
    }

    if ((status = static_cast<int>(cudaMemcpyAsync(d_R, residual, r_bytes, cudaMemcpyHostToDevice, cu_stream))) != 0)
      break;
    if ((status = static_cast<int>(cudaMemcpyAsync(d_units, units, unit_bytes, cudaMemcpyHostToDevice, cu_stream))) !=
        0)
      break;
    if ((status = static_cast<int>(cudaMemcpyAsync(d_dirs, dir_table, dir_bytes, cudaMemcpyHostToDevice, cu_stream))) !=
        0)
      break;
    if ((status = static_cast<int>(
             cudaMemcpyAsync(d_axis, assistant_axis, axis_bytes, cudaMemcpyHostToDevice, cu_stream))) != 0) {
      break;
    }
    if ((status = static_cast<int>(
             cudaMemcpyAsync(d_omega, omega_layer, omega_bytes, cudaMemcpyHostToDevice, cu_stream))) != 0) {
      break;
    }

    const dim3 grid(static_cast<unsigned int>(tokens));
    const dim3 block(kSteerBlock);
    steer_apply_layer_kernel_pathb<kMaxStreams><<<grid, block, shared_floats * sizeof(float), cu_stream>>>(
        d_R, tokens, n_streams, hidden, d_units, n_units, d_dirs, dir_stride, d_axis, d_omega, tau, epsilon, d_audit,
        d_diag);
    if ((status = static_cast<int>(cudaGetLastError())) != 0) break;

    if ((status = static_cast<int>(cudaMemcpyAsync(residual, d_R, r_bytes, cudaMemcpyDeviceToHost, cu_stream))) != 0)
      break;
    if (audit != nullptr &&
        (status = static_cast<int>(
             cudaMemcpyAsync(audit, d_audit, audit_bytes, cudaMemcpyDeviceToHost, cu_stream))) != 0) {
      break;
    }
    if (diag != nullptr &&
        (status = static_cast<int>(cudaMemcpyAsync(diag, d_diag, diag_bytes, cudaMemcpyDeviceToHost, cu_stream))) !=
            0) {
      break;
    }
    if ((status = static_cast<int>(cudaStreamSynchronize(cu_stream))) != 0) break;
  } while (false);

  cudaFree(d_R);
  cudaFree(d_units);
  cudaFree(d_dirs);
  cudaFree(d_axis);
  cudaFree(d_omega);
  cudaFree(d_audit);
  cudaFree(d_diag);
  if (status != 0 && err.empty()) {
    err = std::string("steer_apply_layer_launch_pathb: ") + cudaGetErrorString(static_cast<cudaError_t>(status));
  }
  return status;
}

}  // namespace strata::steer
