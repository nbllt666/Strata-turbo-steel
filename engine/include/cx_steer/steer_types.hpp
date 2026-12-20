// CX-S 动机注入 · C++/CUDA 侧类型契约（kernel 唯一输入）。
//
// 契约来源：上游文档 v3.18 §5.4（SteerTable 契约）/ §5.4.1（apply 执行契约）/ §10.5。
// 纠偏（spec D1/D2）：**旧模型常数禁止硬编码** —— 流数由模板参数 MAX_STREAMS 承载
// （qwen3.6-35b-a3b = 1、qwen4-35b-a3b = 4），hidden / num_layers 一律运行时传入；
// 本文件不出现任何旧基线（48 层 / 2560 维）数字。
//
// 约束：POD / 固定 GPU 地址 —— 不引入 std::optional、虚函数、std::string、容器。
#pragma once

#include <cstddef>
#include <type_traits>

namespace cx_steer {

// ---------------------------------------------------------------------------
// 枚举与常量（与 cx_steer/types.py 的 InjectUnit / UnitRole / PairMode 同口径）
// ---------------------------------------------------------------------------

/// `InjectUnit.flags` 位定义：
/// - bit0 = one_sided_clamp：**仅审计 / 编译期断言**，kernel Step 3–9 不读该位
///   （±INF 边界已编码在 clamp_lo / clamp_hi 两个 float 里）；
/// - bit1 = path_b：kernel **唯一读取**的 flags 位（路径 A/B 分支，§5.4.1 Step 3）。
enum InjectUnitFlagBits : unsigned char {
  kFlagOneSidedClamp = 1u << 0,
  kFlagPathB = 1u << 1,
};

enum UnitRoleCode : unsigned char {
  kUnitRolePrimary = 0,
  kUnitRoleDerivedOpposite = 1,
};

enum PairModeCode : unsigned char {
  kPairModeBipolar = 0,
  kPairModeIndependent = 1,
};

/// Step 8 归约标量重置值：`__float_as_uint(1.0f)`（未缩放 = 1.0，§5.4.1 Step 8）。
inline constexpr unsigned int kEpsMinBitsOne = 0x3F800000u;

/// 路径 B 分母保护 `/(1 + δ)` 的 δ（§5.2 路径 B / §5.4.1 Step 3）。
inline constexpr float kPathBGuardDelta = 1e-6f;

// ---------------------------------------------------------------------------
// InjectUnitPOD：flat `InjectUnit[]` 的元素类型
// ---------------------------------------------------------------------------

/// kernel 唯一输入（§5.4）。所有量由 CPU 合成完毕；不含 α_norm / κ / k_add /
/// id 字符串 / w 张量 / g_a。
///
/// `alignas(8)`：`write_weight[MAX_STREAMS]` 后跟 3 个 uint8，MAX_STREAMS 为奇数时
/// 自然大小不是 8 的整数倍（如 1 流 = 52B），而本结构是 COLD 期按固定 GPU 地址
/// 批量搬运的 POD —— 强制 8B 对齐使 `sizeof` 恒为 8 的整数倍（由下方 static_assert
/// 固化），对齐/搬运口径与审计槽 8B 一致。
template <int MAX_STREAMS>
struct alignas(8) InjectUnitPOD {
  static_assert(MAX_STREAMS >= 1, "MAX_STREAMS 必须 >= 1（单流模型不补齐到 4 流）");

  int layer;               // 1..num_layers-1；layer 0 无方向
  int dir_slot;            // → COLD 期固定方向表 [max_dirs][hidden]
  int layer_group;         // 0=GDN / 1=QSA → epsilon[layer_group]（= group_resolved）
  float alpha_abs;         // = κ·α_norm·‖h̄‖；independent B = −k_add·alpha_abs_a
  float g;                 // = 1 + κ(g_raw−1)（primary）；B 单元 = 1/g_a
  float g_raw;             // primary 的 raw 增益；derived（unit_role=1）填 NaN 哨兵
                           //   【kernel 永不读；审计序列化为 null】
  float p_bar;             // 该层该方向标定均值
  float inv_sigma;         // 1/σ；Step 4 独立算恒双侧安全边界 p_bar ± 3/inv_sigma
  float clamp_lo;          // Step 6 目标侧绝对投影下界（可 −INF）
  float clamp_hi;          // Step 6 目标侧绝对投影上界（可 +INF）
  float write_weight[MAX_STREAMS];  // ω̃_{j,s}；兼作路径 B 降级的 ω_s
  unsigned char unit_role; // 0=primary / 1=derived_opposite（仅审计/断言分支）
  unsigned char flags;     // bit0=one_sided_clamp（kernel 不读）/ bit1=path_b（kernel 读）
  unsigned char pair_mode; // 0=bipolar / 1=independent（仅审计，kernel 不分支配对）
  int opp_unit_index;      // bipolar = -1；independent = 配对单元索引（仅审计）
};

// ---------------------------------------------------------------------------
// SteeringSpecView：每请求一份（set_spec 只同步标量 + 固定地址指针）
// ---------------------------------------------------------------------------

/// 逐请求 spec 视图（§5.4 `SteeringSpec`）。
/// 三张 Step 8 表均为 `[num_layers]` 全索引、每卡一份完整全表副本：
/// kernel 侧用**全局 layer 直接索引 `[l]`**，不做 `layer_local = layer − first_layer`
/// 偏移（A14 / A17）。本结构只持有**基地址**，按层解析由 launcher 完成。
template <int MAX_STREAMS>
struct SteeringSpecView {
  unsigned long long request_id;
  unsigned long long agent_id;
  unsigned long long preset_version;
  unsigned long long rules_version;
  unsigned int n_units;
  bool enabled;                        // 【唯一权威开关】false → kernel 整体不启动
  float epsilon[2];                    // [0]=GDN / [1]=QSA
  float kappa;                         // 仅审计 + 编译期断言；kernel 不读（禁二次收缩）
  const float* assistant_axis;         // [num_layers][hidden]；layer 0 行置零、kernel 不读
  const float* omega_tilde_layer;      // [num_layers][n_streams]；U_ℓ=0 行填 uniform 哨兵
  const float* tau_layer;              // [num_layers]；tau_layer[l] ≥ 0 且有限（τ=0 合法）
  const InjectUnitPOD<MAX_STREAMS>* units;  // flat InjectUnit[]（同层子集）
  int n_streams;                       // 运行时流数（qwen3.6=1 / qwen4=4），≤ MAX_STREAMS
  int hidden;                          // 运行时 hidden（profile.hidden_size）
  int num_layers;                      // 运行时层数（profile.num_layers）
};

// ---------------------------------------------------------------------------
// 编译期断言：POD 与 8B 打包（两条都是硬约束，任一破坏即编译失败）
// ---------------------------------------------------------------------------

static_assert(std::is_trivially_copyable_v<InjectUnitPOD<1>>,
              "InjectUnitPOD<1> 必须是 trivially copyable（POD，可整块 memcpy 到固定 GPU 地址）");
static_assert(std::is_trivially_copyable_v<InjectUnitPOD<2>>,
              "InjectUnitPOD<2> 必须是 trivially copyable");
static_assert(std::is_trivially_copyable_v<InjectUnitPOD<4>>,
              "InjectUnitPOD<4> 必须是 trivially copyable");
static_assert(std::is_trivially_copyable_v<InjectUnitPOD<8>>,
              "InjectUnitPOD<8> 必须是 trivially copyable");

static_assert(sizeof(InjectUnitPOD<1>) % 8 == 0, "InjectUnitPOD<1> 大小必须是 8B 整数倍");
static_assert(sizeof(InjectUnitPOD<2>) % 8 == 0, "InjectUnitPOD<2> 大小必须是 8B 整数倍");
static_assert(sizeof(InjectUnitPOD<4>) % 8 == 0, "InjectUnitPOD<4> 大小必须是 8B 整数倍");
static_assert(sizeof(InjectUnitPOD<8>) % 8 == 0, "InjectUnitPOD<8> 大小必须是 8B 整数倍");

static_assert(std::is_trivially_copyable_v<SteeringSpecView<1>>,
              "SteeringSpecView 必须是 trivially copyable（无虚函数 / 无 optional / 无字符串）");
static_assert(std::is_trivially_copyable_v<SteeringSpecView<4>>,
              "SteeringSpecView 必须是 trivially copyable");

}  // namespace cx_steer
