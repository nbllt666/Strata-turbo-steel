// src/steer/steer_tables.h - COLD 期方向表（方向 v̂ / Assistant Axis â_ℓ / ω̃ / τ）的加载、校验与上卡。
//
// 契约：docs/独立推理服务_Strata双引擎_工程实现文档_v4.0.md §7.2（COLD 期加载方向表）、§8（固定 GPU 表）、
// §9（数值契约）。本类只做 host 侧：把一个只读文件读成 CPU 侧的完整全表，校验形状与单位化，再整表复制到
// 每张卡上（COLD 期一次，此后每请求只搬 units 与标量）。
//
// 两种输入格式（`load()` 按文件头自动判定：前 4 字节是 "GGUF" → GGUF，否则按 JSON 读）：
//   * GGUF：`direction.<slot>.<l>` 与 `assistant_axis.<l>`（l ∈ [1, num_layers)，slot ∈ [0, max_dirs)）。
//     复用 vendor 自带的只读 reader（`strata/artifact/gguf_reader.hpp`：header-only、mmap、无 ggml 依赖），
//     因此本文件不加任何新的第三方依赖。张量必须是 F32、元素数 == hidden；metadata 里的 F32/F64 数组也接受
//     （但该 reader 对长度 > 1024 的 metadata 数组只保留前 64 项，读到这种文件会给出明确错误而不是静默截断）。
//   * JSON 兜底（`steer_vectors.json`，见 engine_patch/STEER_PROTOCOL.md §13）：
//     {"hidden":2048,"num_layers":40,"max_dirs":16,
//      "directions":{"<slot>":{"<layer>":[floats...]}},"assistant_axis":{"<layer>":[floats...]}}
//     只写 layer 1..num_layers-1；缺层 / 维度错 / 非有限 / 轴非单位化都返回错误码。
//
// 布局（与 §8 的固定 GPU 表一一对应，每卡一份完整全表）：
//   dirs[slot][layer][d]  → device `[max_dirs][num_layers][hidden]`
//   axis[layer][d]        → device `[num_layers][hidden]`
//   omega[layer][s] / tau[layer] → device `[num_layers][n_streams]` / `[num_layers]`
//
// 逐层切片（kernel 的输入形态）不需要额外拷贝：`device_layer_dirs(gpu, l)` 返回
// `dev_dirs + l*hidden`、行距 `num_layers*hidden`，正好使 `dir_table + slot*dir_stride + d` 命中
// `dirs[slot][l][d]`（kernel 只读 d ∈ [0, hidden)）。
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "steer_protocol.h"

namespace strata::steer {

/// 方向表加载 / 上卡的本机错误码（与 `STEER_ERR` 的 code 空间独立：这些是 COLD 期的本地失败，
/// 失败即“拒绝加载 steer 并降级恒等”，不进线上的 `STEER_ERR` 行）。
enum SteerTableErrCode : int {
  kSteerTableOk = 0,
  kSteerTableErrOpen = 1,       ///< 文件打不开 / 读失败
  kSteerTableErrFormat = 2,     ///< 既不是 GGUF 也不是本文件定义的 JSON / JSON 语法错
  kSteerTableErrHidden = 3,     ///< 声明的 hidden 与调用方期望不符
  kSteerTableErrDims = 4,       ///< 行宽 ≠ hidden / num_layers 不符 / 字段类型错
  kSteerTableErrLayer = 5,      ///< layer 越界（< 1 或 ≥ num_layers）
  kSteerTableErrMissing = 6,    ///< 缺 layer（某个 slot / axis 的 layer 1..num_layers-1 不全）
  kSteerTableErrUnitNorm = 7,   ///< ‖â_ℓ‖ 偏离 1 超容差（kAxisNormTol）
  kSteerTableErrZeroLayer = 8,  ///< layer 0 行非零（layer 0 无方向，必须是零行）
  kSteerTableErrValue = 9,      ///< 分量非有限（NaN / ±INF）
  kSteerTableErrDirs = 10,      ///< slot 越界 / max_dirs ∉ [1, kMaxDirs]
  kSteerTableErrOmega = 11,     ///< ω̃ 行宽 / 行和 / 负值不合法
  kSteerTableErrTau = 12,       ///< τ 非有限 / < 0
  kSteerTableErrDevice = 13,    ///< cudaMalloc / cudaMemcpy 失败（或卡数非法）
};

/// 错误码的稳定短名（日志与文档用，不进入线上协议行）。
const char* steer_table_err_name(int code);

/// `‖â_ℓ‖ ≈ 1` 的容差（绝对偏差上限，§7.2 / §9：axis 是单位向量）。
inline constexpr double kAxisNormTol = 1e-4;

/// CPU 侧方向表 + 每卡一份的 device 副本。不可拷贝（持有 cudaMalloc 的裸指针）。
struct SteerTables {
  SteerTables() = default;
  ~SteerTables() { free(); }
  SteerTables(const SteerTables&) = delete;
  SteerTables& operator=(const SteerTables&) = delete;

  int hidden = 0;        ///< 每行的宽度（qwen3.6 / qwen4 = 2048）
  int num_layers = 0;    ///< 全局层数（40）；layer 0 无方向，行恒零
  int max_dirs = 0;      ///< 方向槽位数（≤ kMaxDirs = 16）
  std::string format;    ///< "gguf" / "json"（`load()` 成功后写入）

  std::vector<float> dirs;              ///< `[max_dirs][num_layers][hidden]`（行优先，缺省全 0）
  std::vector<float> axis;              ///< `[num_layers][hidden]`（layer 0 零行）
  std::vector<unsigned char> has_slot;  ///< `[max_dirs]`：该槽是否真的带方向（0 = 空槽，整列为零）

  /// 读文件并校验（自动判定 GGUF / JSON）。成功返回 kSteerTableOk。
  /// 期望值全部由调用方给出（不在这里假设模型常数）：hidden / num_layers / max_dirs。
  /// 失败时 `err` 给出首个违约点，对象保持“空表 + 已释放”的状态（调用方降级恒等）。
  int load(const std::string& path, int hidden, int num_layers, int max_dirs, std::string& err);

  /// 方向行 `v̂`（CPU）：`dirs + (slot*num_layers + layer)*hidden`；空槽返回全零行。
  const float* direction(int slot, int layer) const;
  /// Assistant Axis 行 `â_ℓ`（CPU）：`axis + layer*hidden`。
  const float* assistant_axis(int layer) const;

  /// 把整份全表复制到前 `devices` 张卡（每卡一份完整副本；COLD 期一次）。
  /// 已复制过时先 `free()` 再重新分配（幂等）。成功返回 kSteerTableOk。
  int replicate_to_device(int devices, std::string& err);

  /// 上传 ω̃ `[num_layers][n_streams]` 与 τ `[num_layers]`（逐项校验：ω̃ 每行 ≥ 0 且和 ≈ 1、τ ≥ 0 且有限）。
  /// 必须在 `replicate_to_device()` 之后调用（device 副本还不存在 → kSteerTableErrDevice）。
  int upload_omega_tau(const float* omega, int n_streams, const float* tau, std::string& err);

  // ---- device 视图（每卡一份；gpu 越界返回 nullptr）----
  int replicas() const { return static_cast<int>(dev_dirs_.size()); }
  int device_dir_stride() const { return num_layers * hidden; }  ///< 方向表的 slot 行距

  const float* device_dirs(int gpu) const;
  const float* device_axis(int gpu) const;
  const float* device_layer_dirs(int gpu, int layer) const;      ///< = device_dirs(gpu) + layer*hidden
  const float* device_omega(int gpu) const;                      ///< `[num_layers][n_streams]`，未上传为 nullptr
  const float* device_layer_omega(int gpu, int layer) const;     ///< 长度 n_streams
  const float* device_tau(int gpu) const;                        ///< `[num_layers]`，未上传为 nullptr
  const float* device_layer_tau(int gpu, int layer) const;       ///< = device_tau(gpu) + layer
  int omega_streams() const { return omega_streams_; }

  /// 释放所有 device 副本（可重复调用）。
  void free();

 private:
  int load_json(const std::string& path, std::string& err);
  int load_gguf(const std::string& path, std::string& err);
  void reset(int hidden, int num_layers, int max_dirs);

  std::vector<float*> dev_dirs_;
  std::vector<float*> dev_axis_;
  std::vector<float*> dev_omega_;
  std::vector<float*> dev_tau_;
  int omega_streams_ = 0;
};

}  // namespace strata::steer
