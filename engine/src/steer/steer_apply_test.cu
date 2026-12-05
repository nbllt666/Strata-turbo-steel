// src/steer/steer_apply_test.cu - the residual-injection kernel's GPU unit test + the golden fixture's generator.
//
// Contract: docs/独立推理服务_Strata双引擎_工程实现文档_v4.0.md §9.  Deterministic synthetic samples (T = 8, D = 64,
// U = 3, both stream counts, ±INF clamp bounds, g = 1, τ = 0 and τ > 0), no RNG, no model weights:
//
//   1. a HOST reference replay of Step 2/3-9 that calls `cx_steer::compose_step()` (the single header) and sums in
//      s-then-d order; 路径 B 的 `p_j` 用**与 kernel 同一棵 block 归约树**（kSteerBlock = 256，D ≤ 256 时每线程至多
//      一个 d）复算，因此审计槽在两条路径上都仍然逐 bit 相等；
//   2. the SAME inputs through the device entries: 路径 A `steer_apply_layer_launch()`（冻结 `p_dev`）与
//      路径 B `steer_apply_layer_launch_pathb()`（kernel 内现算 `p_j`）；
//   3. device vs host：审计槽 (p_pre / hit_lo / hit_hi) 逐 bit 相等，R 与 (s, λ) 用 abs 1e-5（block 归约顺序与顺序
//      求和不同，故这两项不要求 bit 相等 —— 口径见 engine_patch/STEER_PROTOCOL.md §7）；
//   4. the inputs and the HOST outputs are written to tests/fixtures/steer_apply_golden.json, which
//      tests/test_engine_patch.py replays with the Python mirror (cx_steer.scalar.compose_step + float32 loops)。
//      `"path"` 区分 A / B：A 的输入投影是 golden 里的 `p_dev`，B 的是 `p_pathb`（host 按同一棵归约树复算，Python
//      侧必须复算出同样的 bits 才能对上审计槽）。
//
// Output: `STEER_APPLY_TEST_PASS n_cases=<k> tokens=<T> units=<U> max_abs_diff=<x>` (exit 0), or a FAIL line per
// mismatch and exit 1.  Run it from the repository root: the golden path is relative.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>

#include <cuda_runtime.h>

#include <cx_steer/scalar_step.hpp>

#include "steer_protocol.h"

namespace strata::steer {

// 定义在 steer_apply.cu。路径 B 的入口没有进 steer_protocol.h（本阶段该头文件不在允许改动的清单里），
// 所以单测在这里做一次前置声明 —— 签名与定义逐字一致，链接期即校验。
int steer_apply_layer_launch_pathb(float* residual, long long tokens, int n_streams, int hidden,
                                   const SteerUnit* units, int n_units, const float* dir_table, int dir_stride,
                                   const float* assistant_axis, const float* omega_layer, float tau,
                                   const float epsilon_pair[kGroupCount], SteerAuditSlot* audit, long long audit_tokens,
                                   float* diag, std::string& err, void* stream = nullptr);

}  // namespace strata::steer

namespace {

using strata::steer::SteerAuditSlot;
using strata::steer::SteerUnit;

constexpr int kT = 8;         // tokens
constexpr int kD = 64;        // hidden
constexpr int kU = 3;         // units on the layer
constexpr int kDirs = 4;      // direction table rows (dir_slot 0..2 used)
constexpr float kTol = 1e-5f; // abs tolerance for R / s / λ (see the header)

/// 必须等于 `steer_apply.cu` 的 `kSteerBlock`：路径 B 的 host 参考实现要复刻同一棵归约树。
constexpr int kRefBlock = 256;
static_assert(kD <= kRefBlock, "tree_dot() 假设 D <= kSteerBlock（每线程至多一个 d）");

struct ApplyCase {
  const char* name;
  int n_streams;
  float tau;
  float epsilon;
  bool skewed_omega;  // 4 流时用 [0.97,0.01,0.01,0.01]（逼出 λ<1 的收尾投影），否则 [0.4,0.3,0.2,0.1]
  bool path_b;        // true = 走 kernel 内现算 p_j 的路径 B（units 带 flags bit1）
};

/// τ = 0 and τ > 0 for both stream counts; unit 2 has g = 1 (Δp = alpha_abs), unit 0 has clamp_hi = +INF and
/// unit 1 clamp_lo = −INF, so both one-sided clamp paths are exercised by every case (the tuned bounds also make
/// some samples miss by a hair, e.g. p_pre = 0.599 against clamp_hi = 0.60).
/// 最后两例是路径 B：S=1（ω 退化为 [1.0]）与 S=4 偏斜 ω（p_j 由四条流的加权点积合成，λ < 1）。
const ApplyCase kCases[] = {
    {"s1_tau0", 1, 0.0f, 0.01f, false, false},
    {"s1_tau_pos", 1, 0.04f, 0.01f, false, false},
    {"s4_tau0", 4, 0.0f, 0.01f, false, false},
    {"s4_tau_pos", 4, 0.04f, 0.01f, false, false},
    {"s4_cap_lambda", 4, 0.0f, 0.01f, true, false},
    {"s1_pathb_uniform", 1, 0.0f, 0.01f, false, true},
    {"s4_pathb_skew", 4, 0.04f, 0.01f, true, true},
};

/// Inputs + outputs of one case (host side).
struct CaseData {
  int n_streams = 1;
  float tau = 0.0f;
  float epsilon = 0.0f;
  bool path_b = false;
  std::vector<SteerUnit> units;                 // [kU]
  std::vector<float> dirs;                      // [kDirs][kD]
  std::vector<float> axis;                      // [kD]
  std::vector<float> omega;                     // [S]
  std::vector<float> p_dev;                     // [kT][kU]（路径 A 的输入投影；路径 B 不用）
  std::vector<float> p_pathb;                   // [kT][kU]（路径 B 的 host 复算值，导进 golden）
  std::vector<float> r_in;                      // [kT][S][kD]
  std::vector<float> r_out;                     // [kT][S][kD] (host reference)
  std::vector<SteerAuditSlot> audit;            // [kT][kMaxUnits]
  std::vector<float> diag;                      // [kT][2] = (s, λ)
  std::vector<float> delta;                     // [kT] capping 量（仅 host 参考，用于 golden 校验 τ 路径）
};

std::string f32_hex(float x) {
  unsigned int bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08x", bits);
  return std::string(buf);
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

/// 确定性合成方向：`0.1*(d*(j+3)+j*5) mod 11 − 0.5`，再按 host 侧 double 范数归一（同一份 float 上下行）。
void fill_unit_vector(std::vector<float>& v, int j) {
  double sum = 0.0;
  for (int d = 0; d < kD; ++d) {
    v[static_cast<size_t>(d)] = 0.1f * static_cast<float>((d * (j + 3) + j * 5) % 11) - 0.5f;
    sum += static_cast<double>(v[static_cast<size_t>(d)]) * static_cast<double>(v[static_cast<size_t>(d)]);
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(sum));
  for (int d = 0; d < kD; ++d) v[static_cast<size_t>(d)] *= inv;
}

/// `steer_apply.cu` 的 `block_sum<256>` 的 host 镜像：D ≤ 256 时每线程至多一个 d（其余线程贡献 +0），
/// 因此“先放 256 个槽、再按 stride 128→1 折半相加”与 device 的加法次序逐 bit 相同。
float tree_dot(const float* h, const float* v) {
  float scratch[kRefBlock];
  for (int i = 0; i < kRefBlock; ++i) scratch[i] = 0.0f;
  for (int d = 0; d < kD; ++d) scratch[d] = h[d] * v[d];
  for (int stride = kRefBlock / 2; stride > 0; stride >>= 1) {
    for (int i = 0; i < stride; ++i) scratch[i] = scratch[i] + scratch[i + stride];
  }
  return scratch[0];
}

void build_case(int n_streams, float tau, float epsilon, bool skewed_omega, bool path_b, CaseData& c) {
  const float kInf = std::numeric_limits<float>::infinity();
  c.n_streams = n_streams;
  c.tau = tau;
  c.epsilon = epsilon;
  c.path_b = path_b;
  const unsigned char path_flag = path_b ? static_cast<unsigned char>(cx_steer::kFlagPathB) : 0u;

  c.dirs.assign(static_cast<size_t>(kDirs) * kD, 0.0f);
  for (int j = 0; j < kDirs; ++j) {
    std::vector<float> row(static_cast<size_t>(kD));
    fill_unit_vector(row, j);
    std::memcpy(&c.dirs[static_cast<size_t>(j) * kD], row.data(), row.size() * sizeof(float));
  }

  // Assistant Axis = 归一化的 v̂_0 + v̂_1 + v̂_2：让 ⟨ΔH_pre, â⟩ 与 τ 真正同量级（否则 δ 恒为 0，
  // capping 分支形同虚设）。
  c.axis.assign(static_cast<size_t>(kD), 0.0f);
  {
    double sum = 0.0;
    std::vector<float> row(static_cast<size_t>(kD), 0.0f);
    for (int d = 0; d < kD; ++d) {
      float acc = 0.0f;
      for (int j = 0; j < 3; ++j) acc += c.dirs[static_cast<size_t>(j) * kD + d];
      row[static_cast<size_t>(d)] = acc;
      sum += static_cast<double>(acc) * static_cast<double>(acc);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(sum));
    for (int d = 0; d < kD; ++d) c.axis[static_cast<size_t>(d)] = row[static_cast<size_t>(d)] * inv;
  }

  c.omega.assign(static_cast<size_t>(n_streams), 0.0f);
  if (n_streams == 1) {
    c.omega[0] = 1.0f;
  } else if (skewed_omega) {
    const float w[4] = {0.97f, 0.01f, 0.01f, 0.01f};  // 单流独大：δ 的扣减把 ‖Y‖ 推过 ε‖H‖ → λ < 1
    for (int s = 0; s < n_streams; ++s) c.omega[static_cast<size_t>(s)] = w[s];
  } else {
    const float w[4] = {0.4f, 0.3f, 0.2f, 0.1f};
    for (int s = 0; s < n_streams; ++s) c.omega[static_cast<size_t>(s)] = w[s];
  }

  c.units.assign(static_cast<size_t>(kU), SteerUnit{});
  auto set_weights = [&](SteerUnit& u, const float* w) {
    for (int s = 0; s < strata::steer::kMaxStreams; ++s) u.write_weight[s] = 0.0f;
    for (int s = 0; s < n_streams; ++s) u.write_weight[s] = w[s];
  };
  const float w0_4[4] = {0.3f, 0.4f, 0.2f, 0.1f};
  const float w1_4[4] = {0.25f, 0.25f, 0.25f, 0.25f};
  const float w2_4[4] = {0.1f, 0.2f, 0.3f, 0.4f};
  const float w_one[4] = {1.0f, 0.0f, 0.0f, 0.0f};

  {  // u0: g > 1 amplification, clamp_lo finite / clamp_hi = +INF (neg_finite), one_sided flag
    SteerUnit& u = c.units[0];
    u.layer = 31; u.dir_slot = 0; u.layer_group = 1;
    u.alpha_abs = 0.12f; u.g = 1.18f; u.g_raw = 1.24f;
    u.p_bar = 0.10f; u.inv_sigma = 2.0f;
    u.clamp_lo = 0.05f; u.clamp_hi = kInf;   // 0.05：合成样本里 8 个 token 有 3 个 hit_lo
    u.unit_role = 0;
    u.flags = static_cast<unsigned char>(cx_steer::kFlagOneSidedClamp | path_flag);
    u.pair_mode = static_cast<unsigned char>(cx_steer::kPairModeBipolar); u.opp_unit_index = -1;
    set_weights(u, n_streams == 1 ? w_one : w0_4);
  }
  {  // u1: g < 1 damping, clamp_lo = −INF / clamp_hi finite (pos_finite)
    SteerUnit& u = c.units[1];
    u.layer = 31; u.dir_slot = 1; u.layer_group = 1;
    u.alpha_abs = 0.20f; u.g = 0.82f; u.g_raw = 0.80f;
    u.p_bar = 0.30f; u.inv_sigma = 1.5f;
    u.clamp_lo = -kInf; u.clamp_hi = 0.60f;   // 0.60：4 个 token hit_hi，另有 p_pre=0.599 的擦边不命中
    u.unit_role = 0;
    u.flags = static_cast<unsigned char>(cx_steer::kFlagOneSidedClamp | path_flag);
    u.pair_mode = static_cast<unsigned char>(cx_steer::kPairModeBipolar); u.opp_unit_index = -1;
    set_weights(u, n_streams == 1 ? w_one : w1_4);
  }
  {  // u2: g = 1 (Δp = alpha_abs only, p_pre ≡ p̄ + α = 0.5), both sides finite
    SteerUnit& u = c.units[2];
    u.layer = 31; u.dir_slot = 2; u.layer_group = 0;
    u.alpha_abs = 0.30f; u.g = 1.0f; u.g_raw = 1.0f;
    u.p_bar = 0.20f; u.inv_sigma = 1.0f;
    u.clamp_lo = -1.20f; u.clamp_hi = 0.40f;  // both 档：p_pre=0.5 > 0.4 → 每个 token 都 hit_hi
    u.unit_role = 0;
    u.flags = path_flag;
    u.pair_mode = static_cast<unsigned char>(cx_steer::kPairModeBipolar); u.opp_unit_index = -1;
    set_weights(u, n_streams == 1 ? w_one : w2_4);
  }

  c.p_dev.assign(static_cast<size_t>(kT) * kU, 0.0f);
  for (int t = 0; t < kT; ++t) {
    for (int j = 0; j < kU; ++j) {
      c.p_dev[static_cast<size_t>(t) * kU + j] =
          0.25f * static_cast<float>((t * 7 + j * 13) % 17) - 2.0f;  // [-2, 2]: Step 4 clamps some of them
    }
  }

  c.r_in.assign(static_cast<size_t>(kT) * n_streams * kD, 0.0f);
  for (int t = 0; t < kT; ++t) {
    for (int s = 0; s < n_streams; ++s) {
      for (int d = 0; d < kD; ++d) {
        const size_t i = (static_cast<size_t>(t) * n_streams + s) * kD + d;
        c.r_in[i] = 0.05f * static_cast<float>((t * 17 + s * 29 + d * 7) % 23) - 0.55f;
      }
    }
  }

  c.p_pathb.assign(static_cast<size_t>(kT) * kU, 0.0f);
  c.audit.assign(static_cast<size_t>(kT) * strata::steer::kMaxUnits, SteerAuditSlot{0.0f, 0, 0, {0, 0}});
  c.diag.assign(static_cast<size_t>(kT) * 2, 0.0f);
  c.delta.assign(static_cast<size_t>(kT), 0.0f);
  c.r_out.clear();
}

/// Host reference replay of Step 4-9: same formulas, same grouping, s-then-d sequential sums.
/// 路径 B 的 `p_j` 在这里先按 kernel 的归约树复算（写入 `c.p_pathb` 供 golden 使用）。
void host_replay(CaseData& c) {
  const int S = c.n_streams;
  std::vector<float> r = c.r_in;
  std::vector<float> s_dp(static_cast<size_t>(kU), 0.0f);
  const float guard = 1.0f + cx_steer::kPathBGuardDelta;

  for (int t = 0; t < kT; ++t) {
    // Step 2/3（仅路径 B）：p_j = Σ_s ω_s ⟨h_s, v̂_j⟩ / (1+δ)，ω_s = write_weight[s]
    if (c.path_b) {
      for (int j = 0; j < kU; ++j) {
        const SteerUnit& u = c.units[static_cast<size_t>(j)];
        const float* v = &c.dirs[static_cast<size_t>(u.dir_slot) * kD];
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {
          const float ds = tree_dot(&r[(static_cast<size_t>(t) * S + s) * kD], v);
          const float term = u.write_weight[s] * ds;  // 乘、加分开（禁 FMA 收缩）
          acc = acc + term;
        }
        c.p_pathb[static_cast<size_t>(t) * kU + j] = acc / guard;
      }
    }

    // Step 4/5/6
    for (int j = 0; j < kU; ++j) {
      const SteerUnit& u = c.units[static_cast<size_t>(j)];
      const float p_in = c.path_b ? c.p_pathb[static_cast<size_t>(t) * kU + j]
                                  : c.p_dev[static_cast<size_t>(t) * kU + j];
      float p_pre = 0.0f;
      float p_tgt = 0.0f;
      float dp_eff = 0.0f;
      bool hit_lo = false;
      bool hit_hi = false;
      cx_steer::compose_step(p_in, u.p_bar, u.inv_sigma, u.alpha_abs, u.g, u.clamp_lo, u.clamp_hi, &p_pre, &p_tgt,
                             &dp_eff, &hit_lo, &hit_hi);
      s_dp[static_cast<size_t>(j)] = dp_eff;
      SteerAuditSlot& slot = c.audit[static_cast<size_t>(t) * strata::steer::kMaxUnits + j];
      slot.p_pre = p_pre;
      slot.hit_lo = hit_lo ? 1 : 0;
      slot.hit_hi = hit_hi ? 1 : 0;
      slot.pad[0] = 0;
      slot.pad[1] = 0;
    }

    auto dh_pre = [&](int s, int d) {
      float acc = 0.0f;
      for (int j = 0; j < kU; ++j) {
        const float dpe = s_dp[static_cast<size_t>(j)];
        if (dpe == 0.0f) continue;
        const SteerUnit& u = c.units[static_cast<size_t>(j)];
        acc += (u.write_weight[s] * dpe) * c.dirs[static_cast<size_t>(u.dir_slot) * kD + d];
      }
      return acc;
    };

    // Step 8(a)
    float h2 = 0.0f;
    float pre2 = 0.0f;
    for (int s = 0; s < S; ++s) {
      for (int d = 0; d < kD; ++d) {
        const float h = r[(static_cast<size_t>(t) * S + s) * kD + d];
        const float p = dh_pre(s, d);
        h2 += h * h;
        pre2 += p * p;
      }
    }
    const float norm_h = std::sqrt(h2);
    const float norm_pre = std::sqrt(pre2);
    float s_scale = 1.0f;
    if (norm_pre > 0.0f && norm_h > 0.0f) {
      const float ratio = (c.epsilon * norm_h) / norm_pre;
      s_scale = (ratio < 1.0f) ? ratio : 1.0f;
    }

    // Step 8(b)
    float xa = 0.0f;
    for (int s = 0; s < S; ++s) {
      for (int d = 0; d < kD; ++d) xa += (s_scale * dh_pre(s, d)) * c.axis[static_cast<size_t>(d)];
    }
    const float q = xa - c.tau;
    const float delta = (q > 0.0f) ? q : 0.0f;

    // Step 8(c)
    float y2 = 0.0f;
    for (int s = 0; s < S; ++s) {
      const float w_s = c.omega[static_cast<size_t>(s)];
      for (int d = 0; d < kD; ++d) {
        const float y = (s_scale * dh_pre(s, d)) - (delta * w_s) * c.axis[static_cast<size_t>(d)];
        y2 += y * y;
      }
    }
    const float norm_y = std::sqrt(y2);
    float lam = 1.0f;
    if (norm_y > 0.0f && norm_h > 0.0f) {
      const float ratio = (c.epsilon * norm_h) / norm_y;
      lam = (ratio < 1.0f) ? ratio : 1.0f;
    }

    // Step 9
    for (int s = 0; s < S; ++s) {
      const float w_s = c.omega[static_cast<size_t>(s)];
      for (int d = 0; d < kD; ++d) {
        const float y = (s_scale * dh_pre(s, d)) - (delta * w_s) * c.axis[static_cast<size_t>(d)];
        r[(static_cast<size_t>(t) * S + s) * kD + d] += lam * y;
      }
    }
    c.diag[static_cast<size_t>(t) * 2 + 0] = s_scale;
    c.diag[static_cast<size_t>(t) * 2 + 1] = lam;
    c.delta[static_cast<size_t>(t)] = delta;
  }
  c.r_out = r;
}

// ------------------------------------------------------------------------------------------------ golden export

void print_bits(std::FILE* f, const float* v, int n) {
  std::fprintf(f, "[");
  for (int i = 0; i < n; ++i) {
    if (i != 0) std::fprintf(f, ",");
    std::fprintf(f, "\"%s\"", f32_hex(v[i]).c_str());
  }
  std::fprintf(f, "]");
}

void print_unit(std::FILE* f, const SteerUnit& u, int n_streams) {
  std::fprintf(f, "{\"layer\":%d,\"dir_slot\":%d,\"layer_group\":%d", u.layer, u.dir_slot, u.layer_group);
  std::fprintf(f, ",\"alpha_abs\":\"%s\"", f32_hex(u.alpha_abs).c_str());
  std::fprintf(f, ",\"g\":\"%s\"", f32_hex(u.g).c_str());
  std::fprintf(f, ",\"g_raw\":\"%s\"", f32_hex(u.g_raw).c_str());
  std::fprintf(f, ",\"p_bar\":\"%s\"", f32_hex(u.p_bar).c_str());
  std::fprintf(f, ",\"inv_sigma\":\"%s\"", f32_hex(u.inv_sigma).c_str());
  std::fprintf(f, ",\"clamp_lo\":\"%s\"", f32_hex(u.clamp_lo).c_str());
  std::fprintf(f, ",\"clamp_hi\":\"%s\"", f32_hex(u.clamp_hi).c_str());
  std::fprintf(f, ",\"write_weight\":");
  print_bits(f, u.write_weight, n_streams);
  std::fprintf(f, ",\"unit_role\":%u,\"flags\":%u,\"pair_mode\":%u,\"opp_unit_index\":%d}",
               static_cast<unsigned>(u.unit_role), static_cast<unsigned>(u.flags),
               static_cast<unsigned>(u.pair_mode), u.opp_unit_index);
}

bool write_golden(const char* path, const CaseData* cases, const ApplyCase* meta, int n_cases) {
  std::string p(path);
  const size_t slash = p.find_last_of('/');
  if (slash != std::string::npos && slash > 0) ::mkdir(p.substr(0, slash).c_str(), 0777);
  std::FILE* f = std::fopen(path, "w");
  if (f == nullptr) return false;

  std::fprintf(f, "{\n");
  std::fprintf(f, "  \"generator\": \"vendor/strata/engine/src/steer/steer_apply_test.cu\",\n");
  std::fprintf(f,
               "  \"contract\": \"Step 4-6 compose_step() -> Step 7 ΔH_pre[S][D] -> Step 8 s/δ/λ -> Step 9 "
               "h'=h+λY（文档 v4.0 §9）\",\n");
  std::fprintf(f,
               "  \"paths\": {\"A\": \"p_dev 由 host 冻结传入（steer_apply_layer_launch）\", \"B\": "
               "\"p_j = Σ_s ω_s·⟨h_s, v̂_j⟩/(1+1e-6) 在 kernel 内现算，ω_s = write_weight[s]"
               "（steer_apply_layer_launch_pathb）；host/Python 必须复刻同一棵 256 线程 block 归约树\"},\n");
  std::fprintf(f,
               "  \"tolerance\": {\"audit_p_pre_and_hits\": \"bits_equal\", \"r_out_s_lambda_delta\": \"abs 1e-5\"},\n");
  std::fprintf(f,
               "  \"note\": \"所有浮点字段都是 IEEE-754 binary32 位模式十六进制串（±INF 无损）；r_in 是输入残差、"
               "r_out = r_in + ΔH_final（Step 9 写回后的值，ΔH 即二者之差），与 s / lambda / delta 一起由 "
               "steer_apply_test 的 host 参考实现（同一份 scalar_step.hpp）产出，与 device 结果差 <= 1e-5；"
               "audit 槽逐 bit 相等（路径 B 的 p_pre 依赖 kernel 的归约顺序，故 host/Python 用同一棵归约树）。"
               "path=A 时输入投影取 p_dev，path=B 时取 p_pathb（host 复算值）。\",\n");
  std::fprintf(f, "  \"n_cases\": %d,\n", n_cases);
  std::fprintf(f, "  \"cases\": [\n");
  for (int c = 0; c < n_cases; ++c) {
    const CaseData& d = cases[c];
    const int S = d.n_streams;
    std::fprintf(f, "    {\n");
    std::fprintf(f, "      \"name\": \"%s\",\n", meta[c].name);
    std::fprintf(f, "      \"path\": \"%s\",\n", meta[c].path_b ? "B" : "A");
    std::fprintf(f, "      \"tokens\": %d,\n", kT);
    std::fprintf(f, "      \"n_streams\": %d,\n", S);
    std::fprintf(f, "      \"hidden\": %d,\n", kD);
    std::fprintf(f, "      \"n_units\": %d,\n", kU);
    std::fprintf(f, "      \"tau\": \"%s\",\n", f32_hex(d.tau).c_str());
    std::fprintf(f, "      \"epsilon\": \"%s\",\n", f32_hex(d.epsilon).c_str());
    std::fprintf(f, "      \"units\": [");
    for (int j = 0; j < kU; ++j) {
      if (j != 0) std::fprintf(f, ",");
      print_unit(f, d.units[static_cast<size_t>(j)], S);
    }
    std::fprintf(f, "],\n");
    std::fprintf(f, "      \"omega_layer\": ");
    print_bits(f, d.omega.data(), S);
    std::fprintf(f, ",\n      \"assistant_axis\": ");
    print_bits(f, d.axis.data(), kD);
    std::fprintf(f, ",\n      \"dir_table\": [");
    for (int j = 0; j < kDirs; ++j) {
      if (j != 0) std::fprintf(f, ",");
      print_bits(f, &d.dirs[static_cast<size_t>(j) * kD], kD);
    }
    std::fprintf(f, "],\n      ");
    if (d.path_b) {
      std::fprintf(f, "\"p_pathb\": [");
      for (int t = 0; t < kT; ++t) {
        if (t != 0) std::fprintf(f, ",");
        print_bits(f, &d.p_pathb[static_cast<size_t>(t) * kU], kU);
      }
      std::fprintf(f, "],\n      ");
    } else {
      std::fprintf(f, "\"p_dev\": [");
      for (int t = 0; t < kT; ++t) {
        if (t != 0) std::fprintf(f, ",");
        print_bits(f, &d.p_dev[static_cast<size_t>(t) * kU], kU);
      }
      std::fprintf(f, "],\n      ");
    }
    std::fprintf(f, "\"r_in\": [");
    for (int t = 0; t < kT; ++t) {
      if (t != 0) std::fprintf(f, ",");
      std::fprintf(f, "[");
      for (int s = 0; s < S; ++s) {
        if (s != 0) std::fprintf(f, ",");
        print_bits(f, &d.r_in[(static_cast<size_t>(t) * S + s) * kD], kD);
      }
      std::fprintf(f, "]");
    }
    std::fprintf(f, "],\n      \"r_out\": [");
    for (int t = 0; t < kT; ++t) {
      if (t != 0) std::fprintf(f, ",");
      std::fprintf(f, "[");
      for (int s = 0; s < S; ++s) {
        if (s != 0) std::fprintf(f, ",");
        print_bits(f, &d.r_out[(static_cast<size_t>(t) * S + s) * kD], kD);
      }
      std::fprintf(f, "]");
    }
    std::fprintf(f, "],\n      \"s\": [");
    for (int t = 0; t < kT; ++t) {
      if (t != 0) std::fprintf(f, ",");
      std::fprintf(f, "\"%s\"", f32_hex(d.diag[static_cast<size_t>(t) * 2 + 0]).c_str());
    }
    std::fprintf(f, "],\n      \"lambda\": [");
    for (int t = 0; t < kT; ++t) {
      if (t != 0) std::fprintf(f, ",");
      std::fprintf(f, "\"%s\"", f32_hex(d.diag[static_cast<size_t>(t) * 2 + 1]).c_str());
    }
    std::fprintf(f, "],\n      \"delta\": [");
    for (int t = 0; t < kT; ++t) {
      if (t != 0) std::fprintf(f, ",");
      std::fprintf(f, "\"%s\"", f32_hex(d.delta[static_cast<size_t>(t)]).c_str());
    }
    std::fprintf(f, "],\n      \"audit\": [");
    for (int t = 0; t < kT; ++t) {
      if (t != 0) std::fprintf(f, ",");
      std::fprintf(f, "[");
      for (int j = 0; j < kU; ++j) {
        if (j != 0) std::fprintf(f, ",");
        const SteerAuditSlot& slot = d.audit[static_cast<size_t>(t) * strata::steer::kMaxUnits + j];
        std::fprintf(f, "{\"p_pre_bits\":\"%s\",\"hit_lo\":%u,\"hit_hi\":%u}", f32_hex(slot.p_pre).c_str(),
                     static_cast<unsigned>(slot.hit_lo), static_cast<unsigned>(slot.hit_hi));
      }
      std::fprintf(f, "]");
    }
    std::fprintf(f, "]\n    }%s\n", (c + 1 < n_cases) ? "," : "");
  }
  std::fprintf(f, "  ]\n}\n");
  std::fclose(f);
  return true;
}

// ------------------------------------------------------------------------------------------------ comparisons

struct Diff {
  float max_abs = 0.0f;
  int audit_bit_mismatches = 0;
  int float_mismatches = 0;
};

Diff compare_case(const CaseData& host, const CaseData& dev, const char* name) {
  Diff d;
  for (size_t i = 0; i < host.r_out.size(); ++i) {
    const float a = host.r_out[i];
    const float b = dev.r_out[i];
    const float e = std::fabs(a - b);
    if (!(e <= kTol)) {
      if (d.float_mismatches < 6) {
        std::printf("STEER_APPLY_TEST_FAIL case=%s field=r_out index=%zu host=%s dev=%s\n", name, i,
                    f32_hex(a).c_str(), f32_hex(b).c_str());
      }
      ++d.float_mismatches;
    }
    if (!(e <= d.max_abs)) d.max_abs = e;  // NaN 也计入
  }
  for (int t = 0; t < kT; ++t) {
    for (int j = 0; j < kU; ++j) {
      const SteerAuditSlot& a = host.audit[static_cast<size_t>(t) * strata::steer::kMaxUnits + j];
      const SteerAuditSlot& b = dev.audit[static_cast<size_t>(t) * strata::steer::kMaxUnits + j];
      const bool ok = same_bits(a.p_pre, b.p_pre) && a.hit_lo == b.hit_lo && a.hit_hi == b.hit_hi;
      if (!ok) {
        if (d.audit_bit_mismatches < 6) {
          std::printf("STEER_APPLY_TEST_FAIL case=%s field=audit token=%d unit=%d p_pre=%s/%s hit=%u%u/%u%u\n",
                      name, t, j, f32_hex(a.p_pre).c_str(), f32_hex(b.p_pre).c_str(),
                      static_cast<unsigned>(a.hit_lo), static_cast<unsigned>(a.hit_hi),
                      static_cast<unsigned>(b.hit_lo), static_cast<unsigned>(b.hit_hi));
        }
        ++d.audit_bit_mismatches;
      }
    }
  }
  for (int t = 0; t < kT * 2; ++t) {
    const float a = host.diag[static_cast<size_t>(t)];
    const float b = dev.diag[static_cast<size_t>(t)];
    if (!(std::fabs(a - b) <= kTol)) {
      std::printf("STEER_APPLY_TEST_FAIL case=%s field=%s token=%d host=%s dev=%s\n", name,
                  (t % 2 == 0) ? "s" : "lambda", t / 2, f32_hex(a).c_str(), f32_hex(b).c_str());
      ++d.float_mismatches;
    }
  }
  return d;
}

}  // namespace

int main(int argc, char** argv) {
  const char* golden_path = (argc > 1) ? argv[1] : "tests/fixtures/steer_apply_golden.json";
  const int n_cases = static_cast<int>(sizeof(kCases) / sizeof(kCases[0]));

  std::vector<CaseData> host(static_cast<size_t>(n_cases));
  std::vector<CaseData> dev(static_cast<size_t>(n_cases));
  std::vector<ApplyCase> metas;
  for (int c = 0; c < n_cases; ++c) {
    const ApplyCase& m = kCases[c];
    metas.push_back(m);
    build_case(m.n_streams, m.tau, m.epsilon, m.skewed_omega, m.path_b, host[static_cast<size_t>(c)]);
    dev[static_cast<size_t>(c)] = host[static_cast<size_t>(c)];
    host_replay(host[static_cast<size_t>(c)]);
  }

  int failures = 0;
  float max_diff = 0.0f;
  for (int c = 0; c < n_cases; ++c) {
    const ApplyCase& m = kCases[c];
    CaseData& d = dev[static_cast<size_t>(c)];
    std::string err;
    const float eps_pair[strata::steer::kGroupCount] = {m.epsilon, m.epsilon};  // 首版组索引固定 0
    const int rc = m.path_b
                       ? strata::steer::steer_apply_layer_launch_pathb(
                             d.r_in.data(), kT, m.n_streams, kD, d.units.data(), kU, d.dirs.data(), kD,
                             d.axis.data(), d.omega.data(), m.tau, eps_pair, d.audit.data(), kT, d.diag.data(), err,
                             nullptr)
                       : strata::steer::steer_apply_layer_launch(
                             d.r_in.data(), kT, m.n_streams, kD, d.units.data(), kU, d.dirs.data(), kD,
                             d.axis.data(), d.omega.data(), m.tau, eps_pair, d.p_dev.data(), kU, d.audit.data(), kT,
                             d.diag.data(), err, nullptr);
    if (rc != 0) {
      std::printf("STEER_APPLY_TEST_FAIL case=%s field=launch rc=%d err=%s\n", m.name, rc, err.c_str());
      return 1;
    }
    d.r_out = d.r_in;  // the launcher updates r_in in place; r_out keeps the device result
    const Diff diff = compare_case(host[static_cast<size_t>(c)], d, m.name);
    failures += diff.audit_bit_mismatches + diff.float_mismatches;
    if (diff.max_abs > max_diff) max_diff = diff.max_abs;
  }

  if (failures != 0) {
    std::printf("STEER_APPLY_TEST_FAIL_TOTAL mismatches=%d n_cases=%d\n", failures, n_cases);
    return 1;
  }
  if (!write_golden(golden_path, host.data(), metas.data(), n_cases)) {
    std::fprintf(stderr, "GOLDEN_WRITE_FAIL path=%s\n", golden_path);
    return 1;
  }
  std::printf("STEER_APPLY_TEST_PASS n_cases=%d tokens=%d units=%d max_abs_diff=%.3e\n", n_cases, kT, kU,
              static_cast<double>(max_diff));
  std::printf("GOLDEN_WRITTEN path=%s n_cases=%d\n", golden_path, n_cases);
  return 0;
}
