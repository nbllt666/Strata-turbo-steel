// src/steer/steer_protocol.h - the engine side of the `STEER` control line, protocol v1 (host only).
//
// Contract: 独立推理服务_Strata双引擎_工程实现文档_v4.0.md §7 (the `STEER` line), §8 (the engine's patch list),
// §9 (numeric contract).  This header and steer_protocol.cpp are the ONLY place that reads a `STEER` line: the serve
// loops (q4_serve.hpp / q36_engine.cu) hand the raw line over and get either a `SteerRequest` or a code + message back
// (which the loop prints as `STEER_ERR` and then runs the request identically to an unsteered engine).
//
// Deliberately dependency-free: no JSON library (the engine's third_party/ has none), no CUDA headers, no iostream.
// The parser is a small strict JSON reader (object / array / string / number / bool / null) in steer_protocol.cpp.
//
// The unit POD is `cx_steer::InjectUnitPOD<4>` from the CX-S headers (the kernel's only input, 64 bytes, 8B-aligned):
// include/cx_steer/steer_types.hpp carries the field contract, so this file never re-declares the layout.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cx_steer/steer_types.hpp>

namespace strata::steer {

// --------------------------------------------------------------------------------------------------- limits (v1)
inline constexpr int kProtocolVersion = 1;
inline constexpr int kMaxStreams = 4;    ///< qwen4 (4 hc streams) / qwen3.6 (1) - the template's upper bound
inline constexpr int kMaxUnits = 64;     ///< §7.1 `audit.max_units` upper bound and the flat unit array's capacity
inline constexpr int kMaxDirs = 256;     ///< `direction.<slot>.<l>`, dir_slot ∈ [0, 256)
inline constexpr int kLegacyMaxDirs = 16;///< v1 冻结的 16 槽上界：旧 `steer_vectors.json`（max_dirs=16）与 q4-lite 沿用
inline constexpr int kLayerMin = 1;      ///< layer 0 has no direction (§7.2)
inline constexpr int kLayerMax = 39;
inline constexpr int kGroupCount = 2;    ///< epsilon[0] = GDN / epsilon[1] = QSA
inline constexpr int kMaxHidden = 65536;
/// Σ_s ω̃_{j,s} ≡ 1 的容差：CPU 侧按 binary32 归一，只允许舍入（不重归一，不静默缩放）。
inline constexpr float kWriteWeightSumTol = 1e-4f;
inline constexpr double kOmegaRowSumTol = 1e-4;

/// kernel 的唯一输入（= `cx_steer::InjectUnitPOD<4>`）：layer / dir_slot / layer_group / alpha_abs / g / g_raw /
/// p_bar / inv_sigma / clamp_lo / clamp_hi / write_weight[4] / unit_role / flags / pair_mode / opp_unit_index。
using SteerUnit = cx_steer::InjectUnitPOD<kMaxStreams>;

static_assert(sizeof(SteerUnit) == 64, "SteerUnit 必须是 64B（8 × 8B 槽，COLD 期整块搬运）");
static_assert(sizeof(SteerUnit) % 8 == 0, "SteerUnit 必须是 8B 整数倍");
static_assert(alignof(SteerUnit) == 8, "SteerUnit 必须 8B 对齐");

/// Step 6 审计槽（每 token 每 unit 8B，§9）：`1×float(p_pre) + 2×bool`。kernel 写、host 聚合读，同一份布局。
/// 不存 p_dev；p_tgt 由 post-write 用 `clamp_step(p_pre, clamp_lo, clamp_hi)` 重算，不另占槽。
struct SteerAuditSlot {
  float p_pre;
  unsigned char hit_lo;
  unsigned char hit_hi;
  unsigned char pad[2];
};

static_assert(sizeof(SteerAuditSlot) == 8, "SteerAuditSlot 必须是 8B（每 token 每 unit 一槽）");

// ------------------------------------------------------------------------------------------------ error codes
/// `STEER_ERR {"code":N,"message":"..."}` 的错误码（v1 冻结；新增码只许往后追加）。
enum SteerErrCode : int {
  kSteerOk = 0,
  kSteerErrNotSteerLine = 1,   ///< 不是 `STEER ` 开头的行（调用方应把它交给 GEN / BGEN 解析）
  kSteerErrBadJson = 2,        ///< JSON 语法错误 / 顶层不是对象 / 缺必填字段 / 字段类型错
  kSteerErrVersion = 3,        ///< `v` 缺失或 ≠ 1
  kSteerErrStreams = 4,        ///< `n_streams` ∉ {1,4}
  kSteerErrHidden = 5,         ///< `hidden` ∉ [1, 65536]
  kSteerErrEpsilon = 6,        ///< `epsilon` 不是两项、或任一项非有限 / ≤ 0
  kSteerErrUnits = 7,          ///< `units` 非数组 / 长度 > 64 / `enabled=true` 但为空
  kSteerErrLayer = 8,          ///< `layer` ∉ [1,39]
  kSteerErrDirSlot = 9,        ///< `dir_slot` ∉ [0,kMaxDirs)（256）
  kSteerErrLayerGroup = 10,    ///< `layer_group` ∉ {0,1}
  kSteerErrUnitValue = 11,     ///< alpha_abs / g / g_raw / p_bar 非有限，或 inv_sigma 非正 / 非有限
  kSteerErrClampSide = 12,     ///< clamp_lo / clamp_hi 为 NaN，或两侧同为 ±INF（`none` 档非法）
  kSteerErrWriteWeight = 13,   ///< `write_weight` 长度 ≠ n_streams / 有负值 / Σ 偏离 1 超容差
  kSteerErrRole = 14,          ///< `unit_role` ∉ {0,1}
  kSteerErrFlags = 15,         ///< `flags` 出现 bit0/bit1 之外的位
  kSteerErrPair = 16,          ///< `pair_mode` ∉ {0,1}，或 `opp_unit_index` 越界 / 与 pair_mode 不一致
  kSteerErrTau = 17,           ///< `tau_layer` 任一项 < 0 / 非有限，或与 omega 行数不一致
  kSteerErrOmega = 18,         ///< `omega_tilde_layer` 行宽 ≠ n_streams / 有负值 / 行和偏离 1 超容差
  kSteerErrAudit = 19,         ///< `audit` 字段非法（max_units ∉ (0,64] / max_tokens < 0 / 类型错）
  // --- GBIND v1（T9a）：只追加，0–19 的取值与语义保持冻结 ---
  kBindErrHeader = 20,         ///< `GBIND` 的 rid / hash / deadline 三个头字段语法错（含 body 的 request_id 不一致）
  kBindErrHash = 21,           ///< hash 既不是 64 个小写 hex，也不是单个 `-`（显式恒等释放）
  kBindErrDeadline = 22,       ///< deadline_ms ∉ [0, 5000]
};

/// 错误码的稳定短名（只用于日志与文档，不进入线上 `STEER_ERR` 行）。
const char* steer_err_name(int code);

// --------------------------------------------------------------------------------------------- request shape
struct SteerAuditCfg {
  bool enabled = false;
  int max_units = 0;    ///< 审计缓冲的 unit 维（≤ kMaxUnits）
  int max_tokens = 0;   ///< 审计缓冲的 token 维（容量；溢出只标记，不静默截断）
};

/// 一条 `STEER` 行解析后的产物（§7.1）。`omega_tilde_layer` / `tau_layer` 可选：缺省时引擎用 COLD 期固定表。
struct SteerRequest {
  int version = kProtocolVersion;
  unsigned long long request_id = 0;
  bool enabled = false;
  int n_streams = 1;
  int hidden = 0;
  float epsilon[kGroupCount] = {0.0f, 0.0f};
  std::vector<SteerUnit> units;
  bool has_omega = false;
  std::vector<float> omega_tilde_layer;  ///< [rows][n_streams]，行优先；has_omega=false 时为空
  bool has_tau = false;
  std::vector<float> tau_layer;          ///< [rows]
  SteerAuditCfg audit;

  int omega_rows() const {
    return has_omega && n_streams > 0 ? static_cast<int>(omega_tilde_layer.size() / static_cast<size_t>(n_streams))
                                     : 0;
  }
};

struct ParseResult {
  bool ok = false;
  int code = kSteerOk;
  std::string message;
  SteerRequest request;
};

/// 解析一条 `STEER {...}` 行（已去掉行尾 `\r` / `\n`）。
/// 失败时 `code != kSteerOk` 且 `message` 给出首个违约点；调用方打印 `serialize_steer_err(code, message)` 后按恒等继
/// 续（不打断会话）。
ParseResult parse_steer_line(const std::string& line);

// ----------------------------------------------------------------------------------------- response lines
/// `STEER_ERR {"code":N,"message":"..."}`（message 做 JSON 转义；不含换行）。
std::string serialize_steer_err(int code, const std::string& message);

/// `STEER_OK {"request_id":R,"units":N,"loaded_dirs":M}`：控制行被接受（方向表在 COLD 期已加载，M 为本次用到的
/// dir_slot 去重数；0 = enabled=false 或无 unit）。
std::string serialize_steer_ok(unsigned long long request_id, int units, int loaded_dirs);

// ---------------------------------------------------------- GBIND（T9a：请求级 bind + ack；见 engine_patch/GBIND_DESIGN.md）
/// `GBIND <request_id> <hash|-> <deadline_ms> <json>` 的结构化产物。
/// `json` 与 `STEER` 的 body **逐字段相同**：本层只剥前缀，数值校验一律转交 `parse_steer_line()`（不复制第二套契约）。
struct BindCommand {
  unsigned long long request_id = 0;
  bool identity_release = false;   ///< `hash == "-"`：显式恒等释放（只提前关闭窗口，不产生 `applied=true`）
  std::string hash;                ///< 64 个小写 hex；identity_release 时为空
  int deadline_ms = 0;             ///< 相对 t2 的等待预算（客户端声明；引擎以此校验"是否还在预算内"）
  SteerRequest request;            ///< 由 `parse_steer_line("STEER " + json)` 产出
};

struct BindParseResult {
  bool ok = false;
  int code = kSteerOk;
  std::string message;
  BindCommand cmd;
};

/// 解析一条 `GBIND` 行（已去掉行尾 `\r` / `\n`）。
BindParseResult parse_bind_line(const std::string& line);

/// `BIND_OK {"request_id":R,"hash":"…","applied":true|false,"state":"applied|identity_release","units":N,
///           "loaded_dirs":M,"t2_ms":a,"t4_ms":b,"wait_ms":c,"deadline_ms":D}`。
/// `applied=true` 的写点在全引擎**唯一**（INV-B3）；`identity_release` 时 `applied=false`、`units=0`。
std::string serialize_bind_ok(unsigned long long request_id, const std::string& hash, bool applied,
                              const std::string& state, int units, int loaded_dirs, double t2_ms, double t4_ms,
                              double wait_ms, int deadline_ms);

/// `BIND_ERR {"request_id":R,"code":"late|bind_busy|…","message":"…","phase":"…","t2_ms":a|null}`。
std::string serialize_bind_err(unsigned long long request_id, const std::string& code, const std::string& message,
                               const std::string& phase, bool has_t2, double t2_ms);

// -------------------------------------------------------------------------------------------- audit
/// `clamp_side`（派生自 clamp_lo / clamp_hi 的有限性，与 cx_steer.audit.derive_clamp_side 同口径）。
enum ClampSide : int {
  kClampSideInvalid = -1,
  kClampSideNegFinite = 0,  ///< clamp_lo 有限、clamp_hi = +INF（g_a > 1）
  kClampSidePosFinite = 1,  ///< clamp_lo = −INF、clamp_hi 有限（g_a < 1）
  kClampSideBoth = 2,       ///< 两侧有限（both / g_a = 1）
};

/// 由 `clamp_lo` / `clamp_hi` 的有限性派生 `clamp_side`；两侧同为 ±INF（或 NaN）→ `kClampSideInvalid`。
int clamp_side_of(float clamp_lo, float clamp_hi);

/// `STEER` 轮末的审计汇总（§9 / DONE 回传字段）。
struct SteerAuditSummary {
  long long samples = 0;              ///< 扫描的 unit×token 样本数
  long long clamp_hit_neg = 0;        ///< neg_finite 档 hit_lo 计数
  long long clamp_hit_pos = 0;        ///< pos_finite 档 hit_hi 计数
  long long clamp_hit_both = 0;       ///< both 档 hit_lo || hit_hi 计数
  long long clamp_hit_sat = 0;        ///< 两侧合计饱和数（neg + pos + both）
  long long clamp_hit_pos_upper = 0;  ///< 上侧饱和：pos + both 档 hit_hi
  long long both_hit_hi = 0;          ///< both 档 hit_hi（pos_upper 恒等式的中间量）
  bool audit_truncated = false;       ///< 写入量超过缓冲容量（不静默截断，调用方置 audit_truncated）
  long long audit_overflow_tokens = 0;///< 溢出 token 数
  bool identity_ok = false;           ///< sat == neg+pos+both 且 pos_upper == pos + both_hit_hi
  std::string message;                ///< identity_ok=false 时的说明（空 = 通过）
};

/// 聚合 Step 6 审计缓冲（`slots[t * max_units + j]`）：
/// - `clamp_hit_sat = neg + pos + both` 与 `clamp_hit_pos_upper = pos + both档 hit_hi` 两条恒等式在此校验；
/// - `n_tokens > max_tokens` → `audit_truncated=true` + `audit_overflow_tokens = n_tokens − max_tokens`，
///   只扫描缓冲能容纳的前 `max_tokens` 行（不假装扫过不存在的行）。
/// `units` 与 `slots` 的 unit 序一致（同一份 flat 数组）。
SteerAuditSummary aggregate_audit(const SteerUnit* units, int n_units,
                                  const SteerAuditSlot* slots, long long n_tokens,
                                  int max_units, long long max_tokens);

// ---------------------------------------------------------------------------------- device entry (steer_apply.cu)
/// 单层单次注入的 host 包装（实现在 steer_apply.cu；`stream` 是 `cudaStream_t`，此处用 void* 保持本头文件无 CUDA）。
///
/// @param residual        `[tokens][n_streams][hidden]` host 残差流堆叠（就地更新，回写 host）
/// @param units           本层 unit 的 flat 数组（`n_units ≤ kMaxUnits`）
/// @param dir_table       `[kMaxDirs][dir_stride]` 方向表（dir_slot → v̂_j）
/// @param assistant_axis  `[hidden]` 本层全局 Assistant Axis `â_ℓ`
/// @param omega_layer     `[n_streams]` 本层 write gate ω̃_s（Σ_s ω̃_s ≡ 1）
/// @param tau             本层 capping 阈值 τ（≥ 0 且有限，τ = 0 合法）
/// @param epsilon_pair    `epsilon[2]`；**首版组索引固定 0**（epsilon_pair[0]），组解析留待集成步骤
/// @param p_dev           `[tokens][p_dev_stride]` 冻结的输入投影（首版由 host 传入，解耦 read gate）
/// @param audit           [out] `[audit_tokens][kMaxUnits]` 审计槽，可空
/// @param audit_tokens    审计缓冲的 token 容量
/// @param diag            [out] `[tokens][2]` = (s, λ)，可空（诊断量，不进 8B 审计账本）
/// @param err             [out] 失败说明
/// @return 0 成功；-1 参数违约；>0 为 cudaError 码
int steer_apply_layer_launch(float* residual, long long tokens, int n_streams, int hidden,
                             const SteerUnit* units, int n_units,
                             const float* dir_table, int dir_stride,
                             const float* assistant_axis, const float* omega_layer,
                             float tau, const float epsilon_pair[kGroupCount],
                             const float* p_dev, int p_dev_stride,
                             SteerAuditSlot* audit, long long audit_tokens,
                             float* diag, std::string& err, void* stream = nullptr);

/// 路径 B（`STEER_PROTOCOL.md` §14.2）的 host 入口：`p_j` 在 kernel 内现算
/// （`p_j = Σ_s ω_s·⟨h_s, v̂_j⟩ / (1 + kPathBGuardDelta)`，ω_s = `units[j].write_weight[s]`），因此没有
/// `p_dev` / `p_dev_stride`；其余参数与语义和 `steer_apply_layer_launch` 逐条相同（`n_units == 0` 直接返回 0 且
/// residual 不变，`tau ≥ 0`，`dir_stride ≥ hidden`，审计容量不足返回 -1）。
///
/// 声明在这里（而不是只在 steer_apply.cu 的定义里）是引擎集成所需的唯一改动：`q36_engine.cu` 的
/// generation 相位逐层调用它。数值实现（`steer_steps()` / `steer_apply_layer_kernel_pathb`）仍只有
/// steer_apply.cu 里那一份。
int steer_apply_layer_launch_pathb(float* residual, long long tokens, int n_streams, int hidden,
                                   const SteerUnit* units, int n_units,
                                   const float* dir_table, int dir_stride,
                                   const float* assistant_axis, const float* omega_layer,
                                   float tau, const float epsilon_pair[kGroupCount],
                                   SteerAuditSlot* audit, long long audit_tokens,
                                   float* diag, std::string& err, void* stream);

}  // namespace strata::steer
