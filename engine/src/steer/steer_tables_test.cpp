// src/steer/steer_tables_test.cpp - 方向表加载器（steer_tables.h/.cpp）的 host 单测。
//
// 覆盖两件事：
//   1. **JSON 兜底格式全覆盖**（合法 / 缺 layer / 非单位 axis / 维度错 / NaN / 非有限 / layer 0 非零 / 头字段不符 /
//      语法错 / 文件不存在）——每种违约都断言到具体错误码，失败后表必须是空的（调用方据此降级恒等）；
//   2. **GGUF 复用链路**：测试自己写一个最小的 GGUF v3 文件（F32 张量，`direction.<slot>.<l>` /
//      `assistant_axis.<l>`），用 vendor 自带的 `strata/artifact/gguf_reader.hpp` 读回来——证明“轻量复用”不是纸面
//      结论（该 reader 对长度 > 1024 的 metadata 数组只保留前 64 项，所以方向行必须存成 F32 张量）。
//
// 另有一段设备检查（有 GPU 才跑）：`replicate_to_device()` 每卡一份全表 + `upload_omega_tau()` 的逐行校验。
//
// 输出：`STEER_TABLES_TEST_PASS n=<N>`（exit 0），任何一条不符先打印 `STEER_TABLES_TEST_FAIL ...`，最后 exit 1。
// 从仓库根运行（临时文件写到 /tmp，不落在仓库里）。
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "steer_tables.h"

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_fail;
    std::printf("STEER_TABLES_TEST_FAIL %s\n", what.c_str());
  }
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

bool all_zero(const float* row, int n) {
  if (row == nullptr) return false;
  for (int d = 0; d < n; ++d) {
    if (row[d] != 0.0f) return false;
  }
  return true;
}

std::string num(double v) {
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.17g", v);  // 双精度可原样回读 → 落成 float 后与期望逐 bit 相同
  return std::string(buf);
}

/// 确定性单位向量：`sin(0.7*(salt+1) + 0.3*d)` 归一化后乘 `scale`（scale ≠ 1 用来造“非单位 axis”）。
std::vector<double> unit_row(int salt, int len, double scale) {
  std::vector<double> v(static_cast<std::size_t>(len), 0.0);
  double sum = 0.0;
  for (int d = 0; d < len; ++d) {
    const double x = std::sin(0.7 * (salt + 1) + 0.3 * d) + 0.11 * salt;
    v[static_cast<std::size_t>(d)] = x;
    sum += x * x;
  }
  const double inv = 1.0 / std::sqrt(sum);
  for (int d = 0; d < len; ++d) v[static_cast<std::size_t>(d)] *= inv * scale;
  return v;
}

std::vector<float> to_f32(const std::vector<double>& v) {
  std::vector<float> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<float>(v[i]);
  return out;
}

std::string row_json(int salt, int len, double scale, int bad_index = -1, const char* bad_token = nullptr) {
  const std::vector<double> v = unit_row(salt, len, scale);
  std::string out = "[";
  for (int d = 0; d < len; ++d) {
    if (d != 0) out += ",";
    out += (d == bad_index && bad_token != nullptr) ? std::string(bad_token) : num(v[static_cast<std::size_t>(d)]);
  }
  out += "]";
  return out;
}

// ------------------------------------------------------------------------------------------------ JSON fixture

struct JsonOptions {
  int hidden = 8;              // 头部声明的 hidden
  int num_layers = 4;
  int max_dirs = 2;
  int dir_len = 8;             // 方向行长度（≠ hidden 用来造“维度错”）
  int axis_len = 8;            // axis 行长度
  double axis_scale = 1.0;     // ≠ 1 用来造“非单位 axis”
  int skip_dir_layer = -1;     // 该层不写（造“缺 layer”）
  int skip_axis_layer = -1;
  bool dir_layer0_nonzero = false;
  int bad_dir_index = -1;      // 该分量写 bad_token
  const char* bad_token = nullptr;
  bool include_slot1 = false;  // 第二个槽（默认留空 → 空槽整列零行）
};

std::string build_json(const JsonOptions& o) {
  std::string s = "{\"hidden\":" + std::to_string(o.hidden) + ",\"num_layers\":" + std::to_string(o.num_layers) +
                  ",\"max_dirs\":" + std::to_string(o.max_dirs) + ",\"directions\":{";
  const int slots = o.include_slot1 ? 2 : 1;
  for (int slot = 0; slot < slots; ++slot) {
    if (slot != 0) s += ",";
    s += "\"" + std::to_string(slot) + "\":{";
    bool first = true;
    if (slot == 0 && o.dir_layer0_nonzero) {
      s += "\"0\":" + row_json(77, o.dir_len, 1.0);
      first = false;
    }
    for (int l = 1; l < o.num_layers; ++l) {
      if (l == o.skip_dir_layer) continue;
      if (!first) s += ",";
      first = false;
      s += "\"" + std::to_string(l) + "\":" + row_json(slot * 10 + l, o.dir_len, 1.0, o.bad_dir_index, o.bad_token);
    }
    s += "}";
  }
  s += "},\"assistant_axis\":{";
  bool first_axis = true;
  for (int l = 1; l < o.num_layers; ++l) {
    if (l == o.skip_axis_layer) continue;
    if (!first_axis) s += ",";
    first_axis = false;
    s += "\"" + std::to_string(l) + "\":" + row_json(100 + l, o.axis_len, o.axis_scale);
  }
  s += "}}\n";
  return s;
}

bool write_file(const std::string& path, const std::string& text) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) return false;
  const std::size_t n = std::fwrite(text.data(), 1, text.size(), f);
  std::fclose(f);
  return n == text.size();
}

// ------------------------------------------------------------------------------------------------ GGUF fixture

struct GgufTensor {
  std::string name;
  std::vector<float> data;
};

void put_u32(std::string& out, unsigned int v) { out.append(reinterpret_cast<const char*>(&v), sizeof(v)); }

void put_u64(std::string& out, unsigned long long v) {
  out.append(reinterpret_cast<const char*>(&v), sizeof(v));
}

void put_str(std::string& out, const std::string& s) {
  put_u64(out, s.size());
  out += s;
}

/// 最小 GGUF v3：无 metadata KV（alignment 取 reader 的默认 32），全部张量都是 1 维 F32。
bool write_gguf(const std::string& path, int hidden, const std::vector<GgufTensor>& tensors) {
  std::string header;
  header += "GGUF";
  put_u32(header, 3);                                    // version
  put_u64(header, static_cast<unsigned long long>(tensors.size()));  // n_tensors
  put_u64(header, 0ull);                                 // n_kv
  unsigned long long offset = 0;
  for (const GgufTensor& t : tensors) {
    put_str(header, t.name);
    put_u32(header, 1);                                  // n_dims
    put_u64(header, static_cast<unsigned long long>(hidden));
    put_u32(header, 0);                                  // type = F32
    put_u64(header, offset);
    offset += static_cast<unsigned long long>(t.data.size()) * sizeof(float);
  }
  const std::size_t align = 32;
  const std::size_t data_start = (header.size() + align - 1) / align * align;
  std::string blob = header;
  blob.append(data_start - header.size(), '\0');
  for (const GgufTensor& t : tensors) {
    blob.append(reinterpret_cast<const char*>(t.data.data()), t.data.size() * sizeof(float));
  }
  return write_file(path, blob);
}

std::vector<float> padded(const std::vector<double>& v, int hidden) {
  std::vector<float> out = to_f32(v);
  out.resize(static_cast<std::size_t>(hidden), 0.0f);
  return out;
}

// ----------------------------------------------------------------------------------------------- device checks

void device_checks(strata::steer::SteerTables& tables) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
    std::printf("STEER_TABLES_TEST_SKIP_DEVICE no CUDA device visible (device checks skipped)\n");
    return;
  }
  std::string err;
  const int rc = tables.replicate_to_device(1, err);
  check(rc == strata::steer::kSteerTableOk, "replicate_to_device(1): " + err);
  check(tables.replicas() == 1, "replicas() == 1");
  check(tables.active_layer_count() > 0, "活跃层已识别（NFR-1 稀疏分配）");
  check(tables.device_dir_stride() == tables.active_layer_count() * tables.hidden,
        "device dir stride == n_active*hidden（仅活跃层常驻）");
  check(tables.device_dirs(0) != nullptr && tables.device_axis(0) != nullptr, "device tables allocated");
  check(tables.device_layer_dirs(0, 1) == tables.device_dirs(0),
        "device_layer_dirs(first active layer 1) == base（active_index=0）");
  check(tables.device_layer_dirs(0, 2) == tables.device_dirs(0) + 1 * tables.hidden,
        "device_layer_dirs(l) == base + active_index(l)*hidden（紧凑切片）");
  check(tables.device_layer_dirs(0, 0) == nullptr, "device_layer_dirs(inactive layer 0) == nullptr");
  check(tables.device_layer_dirs(0, tables.num_layers) == nullptr, "device_layer_dirs(out of range) == nullptr");

  // ω̃ [num_layers][1] / τ [num_layers] 合法上传
  std::vector<float> omega(static_cast<std::size_t>(tables.num_layers), 1.0f);
  std::vector<float> tau(static_cast<std::size_t>(tables.num_layers), 0.0f);
  tau[2] = 0.25f;
  err.clear();
  const int up = tables.upload_omega_tau(omega.data(), 1, tau.data(), err);
  check(up == strata::steer::kSteerTableOk, "upload_omega_tau(valid): " + err);
  check(tables.omega_streams() == 1, "omega_streams() == 1");
  check(tables.device_layer_omega(0, 2) == tables.device_omega(0) + 2, "device_layer_omega(l) == base + l*n_streams");
  check(tables.device_layer_tau(0, 2) == tables.device_tau(0) + 2, "device_layer_tau(l) == base + l");

  // ω̃ 行和 ≠ 1 → 拒绝
  std::vector<float> bad_omega = omega;
  bad_omega[1] = 0.5f;
  err.clear();
  check(tables.upload_omega_tau(bad_omega.data(), 1, tau.data(), err) == strata::steer::kSteerTableErrOmega,
        "upload_omega_tau(bad row sum) → kSteerTableErrOmega");
  // ω̃ 负值（行和仍为 1）→ 拒绝
  std::vector<float> neg_omega(static_cast<std::size_t>(tables.num_layers) * 2, 0.0f);
  for (int l = 0; l < tables.num_layers; ++l) {
    neg_omega[static_cast<std::size_t>(l) * 2 + 0] = 1.25f;
    neg_omega[static_cast<std::size_t>(l) * 2 + 1] = -0.25f;
  }
  err.clear();
  check(tables.upload_omega_tau(neg_omega.data(), 2, tau.data(), err) == strata::steer::kSteerTableErrOmega,
        "upload_omega_tau(negative weight, row sum 1) → kSteerTableErrOmega");
  // τ < 0 → 拒绝
  std::vector<float> bad_tau = tau;
  bad_tau[0] = -0.5f;
  err.clear();
  check(tables.upload_omega_tau(omega.data(), 1, bad_tau.data(), err) == strata::steer::kSteerTableErrTau,
        "upload_omega_tau(negative tau) → kSteerTableErrTau");

  tables.free();
  check(tables.replicas() == 0 && tables.device_dirs(0) == nullptr && tables.device_omega(0) == nullptr,
        "free() 释放全部 device 副本");
}

}  // namespace

int main(int argc, char** argv) {
  (void)argc;
  (void)argv;
  using strata::steer::SteerTables;

  const std::string json_path = "/tmp/steer_tables_test.json";
  const std::string gguf_path = "/tmp/steer_tables_test.gguf";
  const std::string missing_gguf_path = "/tmp/steer_tables_test_missing.gguf";
  const int kHidden = 8;
  const int kLayers = 4;
  const int kDirs = 2;

  // ---- 1. 合法 JSON（只写 slot 0，slot 1 留空；axis 1..3 单位化）----
  {
    JsonOptions o;
    check(write_file(json_path, build_json(o)), "写入合法 JSON");
    SteerTables t;
    std::string err;
    const int rc = t.load(json_path, kHidden, kLayers, kDirs, err);
    check(rc == strata::steer::kSteerTableOk, "合法 JSON 加载: " + err);
    check(t.format == "json", "format == json");
    check(t.hidden == kHidden && t.num_layers == kLayers && t.max_dirs == kDirs, "头字段回读");
    check(t.has_slot[0] == 1 && t.has_slot[1] == 0, "slot 0 有方向、slot 1 是空槽");

    bool rows_ok = true;
    for (int l = 1; l < kLayers; ++l) {
      const std::vector<float> want = to_f32(unit_row(0 * 10 + l, kHidden, 1.0));
      const float* got = t.direction(0, l);
      for (int d = 0; d < kHidden; ++d) rows_ok = rows_ok && same_bits(got[d], want[static_cast<std::size_t>(d)]);
    }
    check(rows_ok, "direction(0, l) 逐 bit 等于文件里的单位向量（layer 1..3）");
    check(t.direction(1, 1) != nullptr && all_zero(t.direction(1, 1), kHidden), "空槽 slot 1 是零行");
    check(t.direction(0, 0) != nullptr && all_zero(t.direction(0, 0), kHidden), "direction(0, 0) 是零行（layer 0 无方向）");
    check(t.assistant_axis(0) != nullptr && all_zero(t.assistant_axis(0), kHidden), "assistant_axis(0) 是零行");
    check(t.direction(kDirs, 1) == nullptr && t.assistant_axis(kLayers) == nullptr, "越界访问返回 nullptr");

    // NFR-1：只常驻活跃层（layer 1..3 有非零方向；layer 0 恒非活跃），host 紧凑布局 [slot][active][hidden]
    check(t.active_layer_count() == kLayers - 1 && t.active_layers.size() == 3 &&
              t.active_layers[0] == 1 && t.active_layers[1] == 2 && t.active_layers[2] == 3,
          "活跃层列表 = {1,2,3}（layer 0 非活跃）");
    check(t.layer_is_active(1) && t.layer_is_active(3) && !t.layer_is_active(0),
          "layer_is_active(1/3)=true, layer_is_active(0)=false");
    int stride1 = 0, stride2 = 0, stride0 = 0;
    const float* h1 = t.layer_dirs_host(1, stride1);
    const float* h2 = t.layer_dirs_host(2, stride2);
    const float* h0 = t.layer_dirs_host(0, stride0);
    check(stride1 == 3 * kHidden && h2 == h1 + kHidden,
          "layer_dirs_host 紧凑布局：dir_stride = n_active*hidden，相邻活跃层差 hidden");
    check(h0 != nullptr && stride0 == kHidden && all_zero(h0, kDirs * kHidden),
          "非活跃层 layer_dirs_host 返回共享零表（stride=hidden，全零）");
    check(t.direction(0, 1) == h1 && t.direction(0, 2) == h2, "direction() 指向紧凑表对应活跃层槽行");

    double norm = 0.0;
    const float* a1 = t.assistant_axis(1);
    for (int d = 0; d < kHidden; ++d) norm += static_cast<double>(a1[d]) * static_cast<double>(a1[d]);
    check(std::fabs(std::sqrt(norm) - 1.0) <= strata::steer::kAxisNormTol, "axis(1) 单位长度");

    device_checks(t);
  }

  // ---- 2. 缺 axis layer → kSteerTableErrMissing，且失败后表为空 ----
  {
    JsonOptions o;
    o.skip_axis_layer = 2;
    check(write_file(json_path, build_json(o)), "写入缺 axis layer 的 JSON");
    SteerTables t;
    std::string err;
    check(t.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrMissing,
          "缺 axis layer 2 → kSteerTableErrMissing");
    check(!err.empty(), "错误信息非空");
    check(t.hidden == 0 && t.dirs.empty() && t.axis.empty(), "加载失败后表为空（调用方降级恒等）");
  }

  // ---- 3. 缺 direction layer → kSteerTableErrMissing ----
  {
    JsonOptions o;
    o.skip_dir_layer = 3;
    write_file(json_path, build_json(o));
    SteerTables t;
    std::string err;
    check(t.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrMissing,
          "缺 direction.0.3 → kSteerTableErrMissing");
  }

  // ---- 4. 非单位 axis（×2）→ kSteerTableErrUnitNorm ----
  {
    JsonOptions o;
    o.axis_scale = 2.0;
    write_file(json_path, build_json(o));
    SteerTables t;
    std::string err;
    check(t.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrUnitNorm,
          "‖â‖ = 2 → kSteerTableErrUnitNorm");
  }

  // ---- 5. 维度错：方向行 7 项、axis 行 9 项、头字段 hidden 不符 ----
  {
    JsonOptions o;
    o.dir_len = kHidden - 1;
    write_file(json_path, build_json(o));
    SteerTables t;
    std::string err;
    check(t.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrDims,
          "方向行 7 项 → kSteerTableErrDims");

    JsonOptions o2;
    o2.axis_len = kHidden + 1;
    write_file(json_path, build_json(o2));
    SteerTables t2;
    err.clear();
    check(t2.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrDims,
          "axis 行 9 项 → kSteerTableErrDims");

    JsonOptions o3;
    o3.hidden = kHidden + 1;
    write_file(json_path, build_json(o3));
    SteerTables t3;
    err.clear();
    check(t3.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrHidden,
          "头部 hidden 9 != 8 → kSteerTableErrHidden");

    JsonOptions o4;
    o4.max_dirs = 3;
    write_file(json_path, build_json(o4));
    SteerTables t4;
    err.clear();
    check(t4.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrDirs,
          "头部 max_dirs 3 != 2 → kSteerTableErrDirs");
  }

  // ---- 6. NaN / +INF 分量 → kSteerTableErrValue（负分量合法，见 case 1）----
  {
    JsonOptions o;
    o.bad_dir_index = 2;
    o.bad_token = "NaN";
    write_file(json_path, build_json(o));
    SteerTables t;
    std::string err;
    check(t.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrValue,
          "方向分量 NaN → kSteerTableErrValue");

    JsonOptions o2;
    o2.bad_dir_index = 5;
    o2.bad_token = "Infinity";
    write_file(json_path, build_json(o2));
    SteerTables t2;
    err.clear();
    check(t2.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrValue,
          "方向分量 +INF → kSteerTableErrValue");

    JsonOptions o3;
    o3.bad_dir_index = 0;
    o3.bad_token = "-NaN";
    write_file(json_path, build_json(o3));
    SteerTables t3;
    err.clear();
    check(t3.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrValue,
          "方向分量 -NaN → kSteerTableErrValue");
  }

  // ---- 7. layer 0 非零行 → kSteerTableErrZeroLayer ----
  {
    JsonOptions o;
    o.dir_layer0_nonzero = true;
    write_file(json_path, build_json(o));
    SteerTables t;
    std::string err;
    check(t.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrZeroLayer,
          "direction.0.0 非零 → kSteerTableErrZeroLayer");
  }

  // ---- 8. JSON 语法错 / 文件不存在 ----
  {
    check(write_file(json_path, "{\"hidden\":8,\"num_layers\":4,\"max_dirs\":2,\"directions\":{"),
          "写入坏 JSON");
    SteerTables t;
    std::string err;
    check(t.load(json_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrFormat,
          "坏 JSON → kSteerTableErrFormat");
    SteerTables t2;
    err.clear();
    check(t2.load("/tmp/steer_tables_does_not_exist.json", kHidden, kLayers, kDirs, err) ==
              strata::steer::kSteerTableErrOpen,
          "文件不存在 → kSteerTableErrOpen");
  }

  // ---- 9. GGUF：slot 1 的 F32 张量（vendor reader 复用）----
  {
    const int gh = kHidden;
    std::vector<GgufTensor> tensors;
    for (int l = 1; l < kLayers; ++l) {
      tensors.push_back({"direction.1." + std::to_string(l), padded(unit_row(10 + l, gh, 1.0), gh)});
    }
    for (int l = 1; l < kLayers; ++l) {
      tensors.push_back({"assistant_axis." + std::to_string(l), padded(unit_row(100 + l, gh, 1.0), gh)});
    }
    check(write_gguf(gguf_path, gh, tensors), "写入合成 GGUF v3");
    SteerTables t;
    std::string err;
    const int rc = t.load(gguf_path, kHidden, kLayers, kDirs, err);
    check(rc == strata::steer::kSteerTableOk, "GGUF 加载（复用 strata/artifact/gguf_reader.hpp）: " + err);
    check(t.format == "gguf", "format == gguf");
    check(t.has_slot[0] == 0 && t.has_slot[1] == 1, "GGUF：slot 1 有方向、slot 0 是空槽");
    bool rows_ok = true;
    for (int l = 1; l < kLayers; ++l) {
      const std::vector<float> want = to_f32(unit_row(10 + l, gh, 1.0));
      const float* got = t.direction(1, l);
      for (int d = 0; d < gh; ++d) rows_ok = rows_ok && same_bits(got[d], want[static_cast<std::size_t>(d)]);
    }
    check(rows_ok, "GGUF direction(1, l) 逐 bit 等于张量内容");
    check(all_zero(t.direction(0, 1), kHidden) && all_zero(t.assistant_axis(0), kHidden),
          "GGUF：空槽 / layer 0 都是零行");
    double norm = 0.0;
    const float* a2 = t.assistant_axis(2);
    for (int d = 0; d < kHidden; ++d) norm += static_cast<double>(a2[d]) * static_cast<double>(a2[d]);
    check(std::fabs(std::sqrt(norm) - 1.0) <= strata::steer::kAxisNormTol, "GGUF axis(2) 单位长度");
  }

  // ---- 10. GGUF 缺 axis 张量 → kSteerTableErrMissing ----
  {
    std::vector<GgufTensor> tensors;
    for (int l = 1; l < kLayers; ++l) {
      tensors.push_back({"direction.0." + std::to_string(l), padded(unit_row(l, kHidden, 1.0), kHidden)});
    }
    for (int l = 1; l < kLayers - 1; ++l) {  // 故意少 assistant_axis.3
      tensors.push_back({"assistant_axis." + std::to_string(l), padded(unit_row(100 + l, kHidden, 1.0), kHidden)});
    }
    check(write_gguf(missing_gguf_path, kHidden, tensors), "写入缺 axis 的 GGUF");
    SteerTables t;
    std::string err;
    check(t.load(missing_gguf_path, kHidden, kLayers, kDirs, err) == strata::steer::kSteerTableErrMissing,
          "GGUF 缺 assistant_axis.3 → kSteerTableErrMissing");
  }

  std::remove(json_path.c_str());
  std::remove(gguf_path.c_str());
  std::remove(missing_gguf_path.c_str());

  if (g_fail != 0) {
    std::printf("STEER_TABLES_TEST_FAIL_TOTAL failures=%d checks=%d\n", g_fail, g_checks);
    return 1;
  }
  std::printf("STEER_TABLES_TEST_PASS n=%d\n", g_checks);
  return 0;
}
