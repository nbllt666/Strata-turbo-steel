// CX-S 动机注入 · 纯标量核（**单一 header、唯一真相源**）。
//
// 契约来源：上游文档 v3.18 §5.5.1（`clamp_step()` 3 参 / `compose_step()` 7 参）。
// 三处调用点共用这一份源码：kernel（device，经 compose_step 间接调 clamp_step）/
// 线上 post-write（host，只调 clamp_step）/ 离线标量回放器（host，调 compose_step）。
// 编译产物只有 device / host 两路（A19 ① 的「三处」是调用点数量，不是编译产物数量）。
//
// 硬约束（A19 ④，静态检查见 tests/test_cuda_contract.py）：
//  1. 单一 header，无 host/device 分叉实现，**无 `#ifdef __CUDA_ARCH__` 浮点分支**；
//  2. `clamp()` 纯 IEEE 比较：禁 fmin/fmax、禁 std::fmin/std::fmax、禁 __fmin/__fmax；
//  3. 禁 fast-math（编译侧禁 `--use_fast_math` / `-ffast-math`）：fast-math 假设无
//     INF/NaN，会把 `p_pre > +INF` / `p_pre < −INF` 与 hit_* 判定优化掉，
//     直接破坏单侧钳位语义（clamp_lo/clamp_hi 明确含 ±INF）；
//  4. 禁 FMA 收缩（device `-fmad=false`）：`alpha_abs + (g−1)(p_dev−p̄)` 的乘与加
//     各自独立 round 到 binary32，两侧不得一侧收缩；
//  5. 无 libm 依赖、无张量依赖、不读写任何 device store / GDN·QSA state。
#pragma once

// CUDA 修饰符回退：host-only 编译（g++ / clang / MSVC）把三个修饰符退化为空，
// 保证同一份源码在 host 侧原样可编译 —— 这正是「单一 header」得以成立的前提。
#if !defined(__CUDACC__)
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif  // !defined(__CUDACC__)

namespace cx_steer {

// ---------------------------------------------------------------------------
// clamp_step()：3 参 + 3 输出（p_tgt / hit_lo / hit_hi）
// ---------------------------------------------------------------------------

/// 目标侧钳位（§5.4.1 Step 6）+ 两侧命中判定。
///
/// 纯 IEEE 比较实现（A19 ④）：
///     clamp(x, lo, hi) = (x < lo) ? lo : ((x > hi) ? hi : x)
/// ±INF 边界天然正确：`p_pre > +INF` 恒 false、`p_pre < −INF` 恒 false。
/// `hit_lo` / `hit_hi` 用**严格** `<` / `>`（边界值本身不算命中），不做 isnan 折叠。
///
/// 这是全工程唯一的 clamp 实现：`compose_step()`、kernel Step 4 / Step 6、
/// 线上 post-write、离线回放器全部经此函数，禁止在调用点另写内联分叉公式（A19 ②）。
///
/// @param p_pre    钳位前目标绝对投影（不截断）
/// @param clamp_lo 目标侧下界（可 −INF）
/// @param clamp_hi 目标侧上界（可 +INF）
/// @param p_tgt    [out] 钳位后目标绝对投影
/// @param hit_lo   [out] p_pre < clamp_lo
/// @param hit_hi   [out] p_pre > clamp_hi
__host__ __device__ __forceinline__ void clamp_step(float p_pre,
                                                   float clamp_lo,
                                                   float clamp_hi,
                                                   float* p_tgt,
                                                   bool* hit_lo,
                                                   bool* hit_hi) {
  // 命中判定严格 < / >（与 clamp 分支同一次比较语义，±INF 边界天然不命中）
  *hit_lo = (p_pre < clamp_lo);
  *hit_hi = (p_pre > clamp_hi);

  // 纯 IEEE 比较钳位（禁 fmin/fmax、禁任何 fast intrinsic）
  float tgt = p_pre;
  if (tgt < clamp_lo) {
    tgt = clamp_lo;
  } else if (tgt > clamp_hi) {
    tgt = clamp_hi;
  }
  *p_tgt = tgt;
}

// ---------------------------------------------------------------------------
// compose_step()：7 参 + 5 输出（p_pre / p_tgt / dp_eff / hit_lo / hit_hi）
// ---------------------------------------------------------------------------

/// Step 4（输入侧数值安全，幂等）→ Step 5（Δp 合成）→ Step 6（目标侧钳位）。
///
///     lo_safe = p_bar − 3/inv_sigma ; hi_safe = p_bar + 3/inv_sigma   （恒双侧、恒有限）
///     p_dev   = clamp(p_dev, lo_safe, hi_safe)      // 入参即 Step 4 输出，幂等保护
///     Δp      = alpha_abs + (g − 1)(p_dev − p_bar)  // 乘加，禁 FMA 收缩
///     p_pre   = p_bar + Δp                          // 钳位前，不截断
///     (p_tgt, hit_lo, hit_hi) = clamp_step(p_pre, clamp_lo, clamp_hi)
///     Δp_eff  = p_tgt − p_bar
///
/// 每个中间量都独立 round 到 binary32（Python 侧 `cx_steer.scalar.compose_step`
/// 是它的位级镜像，golden 见 tests/fixtures/scalar_golden.json）。
///
/// @note 不含 κ（已折进 g / alpha_abs）、不含 write_weight 合成、不含 Step 8 归约。
__host__ __device__ __forceinline__ void compose_step(float p_dev,
                                                     float p_bar,
                                                     float inv_sigma,
                                                     float alpha_abs,
                                                     float g,
                                                     float clamp_lo,
                                                     float clamp_hi,
                                                     float* p_pre,
                                                     float* p_tgt,
                                                     float* dp_eff,
                                                     bool* hit_lo,
                                                     bool* hit_hi) {
  // ---- Step 4：独立除法 3/inv_sigma（不与任何乘加合并），恒双侧恒有限边界 ----
  const float three_over = 3.0f / inv_sigma;
  const float lo_safe = p_bar - three_over;
  const float hi_safe = p_bar + three_over;

  float p_in = p_dev;
  bool safe_hit_lo = false;  // Step 4 的命中无审计语义，仅占位
  bool safe_hit_hi = false;
  clamp_step(p_dev, lo_safe, hi_safe, &p_in, &safe_hit_lo, &safe_hit_hi);
  (void)safe_hit_lo;
  (void)safe_hit_hi;

  // ---- Step 5：Δp = alpha_abs + (g−1)(p_dev−p̄) ----
  // 三个运算各自独立 round：先算 (g−1)，再算 (g−1)*(p_dev−p̄)，最后才加 alpha_abs。
  // 禁止写成 fmaf / __fmaf_rn（那会把乘加收缩成一次 round，与 Python 镜像分叉）。
  const float dm = p_in - p_bar;      // (p_dev − p̄)
  const float gm1 = g - 1.0f;         // (g − 1)
  const float prod = gm1 * dm;        // 独立乘法
  const float dp = alpha_abs + prod;  // 独立加法
  const float pre = p_bar + dp;       // 钳位前目标绝对投影

  // ---- Step 6：目标侧钳位（所有单元均执行，无旁路）----
  float tgt = 0.0f;
  bool lo_hit = false;
  bool hi_hit = false;
  clamp_step(pre, clamp_lo, clamp_hi, &tgt, &lo_hit, &hi_hit);

  const float eff = tgt - p_bar;  // 钳位后的有效偏离

  *p_pre = pre;
  *p_tgt = tgt;
  *dp_eff = eff;
  *hit_lo = lo_hit;
  *hit_hi = hi_hit;
}

}  // namespace cx_steer
