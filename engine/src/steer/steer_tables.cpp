// src/steer/steer_tables.cpp - COLD 期方向表的两种格式读取（GGUF / JSON 兜底）、校验与上卡。
//
// 契约：独立推理服务_Strata双引擎_工程实现文档_v4.0.md §7.2 / §8 / §9。 纯 host 侧：不启动 kernel、
// 不碰模型权重；CUDA 只用于 `replicate_to_device()` / `upload_omega_tau()` 的整表复制。
//
// GGUF 侧复用 vendor 自带的只读 reader（`strata/artifact/gguf_reader.hpp`，header-only + mmap，无 ggml 依赖）：
// 它给出 metadata KV 与张量目录，`tensor_data()` 直接指向 mmap 的 payload，F32 方向行可以整块 memcpy 出来。
// 该 reader 对长度 > 1024 的 metadata 数组只保留前 64 项（`read_value` 的采样上限），所以方向行必须是 F32
// 张量；若文件把 2048 维方向存成 metadata 数组，这里给出明确错误而不是静默读到 64 项。
//
// JSON 兜底用一个只为这份 schema 写的最小严格读取器（对象 / 数组 / 数字 / 字符串，允许 NaN / ±Infinity 字面量，
// 以便把“非有限分量”报成 kSteerTableErrValue 而不是语法错）。
#include "steer_tables.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string_view>
#include <utility>

#include <cuda_runtime.h>

#include "strata/artifact/gguf_reader.hpp"

namespace strata::steer {
namespace {

// -------------------------------------------------------------------------------------------------- JSON reader

enum class Jt { kNull, kBool, kNumber, kString, kArray, kObject };

struct Jv {
  Jt type = Jt::kNull;
  bool boolean = false;
  double number = 0.0;
  std::string text;
  std::vector<Jv> items;                            // kArray
  std::vector<std::pair<std::string, Jv>> members;  // kObject

  const Jv* find(const std::string& key) const {
    for (const auto& kv : members) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
};

constexpr int kJMaxDepth = 16;

bool equals_ci(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const char x = a[i];
    const char y = b[i];
    const char lx = (x >= 'A' && x <= 'Z') ? static_cast<char>(x - 'A' + 'a') : x;
    const char ly = (y >= 'A' && y <= 'Z') ? static_cast<char>(y - 'A' + 'a') : y;
    if (lx != ly) return false;
  }
  return true;
}

/// 最小严格 JSON 读取器（schema 只需要对象 / 数组 / 数字 / 字符串；允许 NaN / ±Infinity 字面量）。
class JParser {
 public:
  explicit JParser(const std::string& src) : src_(src) {}

  bool parse(Jv& out, std::string& err) {
    skip_ws();
    if (!value(out, 0, err)) return false;
    skip_ws();
    if (pos_ != src_.size()) {
      err = "trailing characters at offset " + std::to_string(pos_);
      return false;
    }
    return true;
  }

 private:
  const std::string& src_;
  std::size_t pos_ = 0;

  void skip_ws() {
    while (pos_ < src_.size()) {
      const char c = src_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool literal(std::string_view word) {
    if (src_.compare(pos_, word.size(), word) != 0) return false;
    pos_ += word.size();
    return true;
  }

  bool number_token(Jv& out, std::string& err) {
    const std::size_t start = pos_;
    if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
    const std::size_t digits0 = pos_;
    while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    if (pos_ == digits0) {
      err = "bad number at offset " + std::to_string(start);
      return false;
    }
    if (pos_ < src_.size() && src_[pos_] == '.') {
      ++pos_;
      const std::size_t frac0 = pos_;
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
      if (pos_ == frac0) {
        err = "bad number at offset " + std::to_string(start);
        return false;
      }
    }
    if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
      const std::size_t exp0 = pos_;
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
      if (pos_ == exp0) {
        err = "bad number at offset " + std::to_string(start);
        return false;
      }
    }
    const std::string token = src_.substr(start, pos_ - start);
    char* end = nullptr;
    const double v = std::strtod(token.c_str(), &end);
    if (end != token.c_str() + token.size()) {
      err = "bad number at offset " + std::to_string(start);
      return false;
    }
    out.type = Jt::kNumber;
    out.number = v;
    return true;
  }

  bool value(Jv& out, int depth, std::string& err) {
    if (depth > kJMaxDepth) {
      err = "nesting deeper than 16";
      return false;
    }
    if (pos_ >= src_.size()) {
      err = "unexpected end of file";
      return false;
    }
    const char c = src_[pos_];
    switch (c) {
      case '{':
        return object(out, depth, err);
      case '[':
        return array(out, depth, err);
      case '"':
        out.type = Jt::kString;
        return string(out.text, err);
      case 't':
        if (!literal("true")) { err = "bad literal"; return false; }
        out.type = Jt::kBool;
        out.boolean = true;
        return true;
      case 'f':
        if (!literal("false")) { err = "bad literal"; return false; }
        out.type = Jt::kBool;
        out.boolean = false;
        return true;
      case 'n':
        if (equals_nan()) { out.type = Jt::kNumber; out.number = std::numeric_limits<double>::quiet_NaN(); return true; }
        if (!literal("null")) { err = "bad literal"; return false; }
        out.type = Jt::kNull;
        return true;
      case 'N':
        if (equals_nan()) { out.type = Jt::kNumber; out.number = std::numeric_limits<double>::quiet_NaN(); return true; }
        err = "bad literal";
        return false;
      case 'i':
      case 'I':
        if (equals_inf()) { out.type = Jt::kNumber; out.number = std::numeric_limits<double>::infinity(); return true; }
        err = "bad literal";
        return false;
      case '-': {
        std::size_t probe = 1;
        while (probe < 4 && pos_ + probe < src_.size() &&
               ((src_[pos_ + probe] >= 'a' && src_[pos_ + probe] <= 'z') ||
                (src_[pos_ + probe] >= 'A' && src_[pos_ + probe] <= 'Z'))) {
          ++probe;
        }
        if (pos_ + 1 < src_.size()) {
          const std::string_view word(src_.data() + pos_ + 1, probe - 1);
          if (equals_ci(word, "nan")) {
            pos_ += 1 + word.size();
            out.type = Jt::kNumber;
            out.number = -std::numeric_limits<double>::quiet_NaN();
            return true;
          }
          if (equals_ci(word, "inf") || equals_ci(word, "infinity")) {
            pos_ += 1 + word.size();
            out.type = Jt::kNumber;
            out.number = -std::numeric_limits<double>::infinity();
            return true;
          }
        }
        return number_token(out, err);
      }
      default:
        return number_token(out, err);
    }
  }

  bool equals_nan() {
    if (pos_ + 3 > src_.size()) return false;
    if (!equals_ci(std::string_view(src_.data() + pos_, 3), "nan")) return false;
    pos_ += 3;
    return true;
  }

  bool equals_inf() {
    if (pos_ + 3 <= src_.size() && equals_ci(std::string_view(src_.data() + pos_, 3), "inf")) {
      pos_ += 3;
      if (pos_ + 5 <= src_.size() && equals_ci(std::string_view(src_.data() + pos_, 5), "inity")) pos_ += 5;
      return true;
    }
    if (pos_ + 8 <= src_.size() && equals_ci(std::string_view(src_.data() + pos_, 8), "infinity")) {
      pos_ += 8;
      return true;
    }
    return false;
  }

  bool object(Jv& out, int depth, std::string& err) {
    out.type = Jt::kObject;
    ++pos_;  // '{'
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == '}') {
      ++pos_;
      return true;
    }
    for (;;) {
      skip_ws();
      if (pos_ >= src_.size() || src_[pos_] != '"') {
        err = "object key must be a string at offset " + std::to_string(pos_);
        return false;
      }
      std::string key;
      if (!string(key, err)) return false;
      skip_ws();
      if (pos_ >= src_.size() || src_[pos_] != ':') {
        err = "missing ':' after \"" + key + "\"";
        return false;
      }
      ++pos_;
      skip_ws();
      Jv child;
      if (!value(child, depth + 1, err)) {
        err += " (in \"" + key + "\")";
        return false;
      }
      out.members.emplace_back(std::move(key), std::move(child));
      skip_ws();
      if (pos_ < src_.size() && src_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < src_.size() && src_[pos_] == '}') {
        ++pos_;
        return true;
      }
      err = "expected ',' or '}' at offset " + std::to_string(pos_);
      return false;
    }
  }

  bool array(Jv& out, int depth, std::string& err) {
    out.type = Jt::kArray;
    ++pos_;  // '['
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == ']') {
      ++pos_;
      return true;
    }
    for (;;) {
      skip_ws();
      Jv child;
      if (!value(child, depth + 1, err)) {
        err += " (at item " + std::to_string(out.items.size()) + ")";
        return false;
      }
      out.items.push_back(std::move(child));
      skip_ws();
      if (pos_ < src_.size() && src_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < src_.size() && src_[pos_] == ']') {
        ++pos_;
        return true;
      }
      err = "expected ',' or ']' at offset " + std::to_string(pos_);
      return false;
    }
  }

  bool string(std::string& out, std::string& err) {
    ++pos_;  // '"'
    out.clear();
    while (pos_ < src_.size()) {
      const char c = src_[pos_++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20u) {
        err = "raw control character in a string at offset " + std::to_string(pos_ - 1);
        return false;
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= src_.size()) break;
      const char esc = src_[pos_++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        default:
          err = std::string("bad escape '\\") + esc + "'";
          return false;
      }
    }
    err = "unterminated string";
    return false;
  }
};

// ----------------------------------------------------------------------------------------- value accessors

/// 整数值的数字（拒绝 1.5 这类“整数值不符”的写法）。
bool int_value(const Jv& v, long long& out) {
  if (v.type != Jt::kNumber) return false;
  if (!(v.number >= -9.2e18 && v.number <= 9.2e18)) return false;
  const long long r = static_cast<long long>(v.number);
  if (static_cast<double>(r) != v.number) return false;
  out = r;
  return true;
}

/// 键名 "12" / "-3" → 整数（方向表的 slot / layer 键都是整数）。
bool key_to_int(const std::string& key, long long& out) {
  if (key.empty() || key.size() > 8) return false;
  std::size_t i = 0;
  bool neg = false;
  if (key[0] == '-') {
    neg = true;
    i = 1;
    if (key.size() == 1) return false;
  }
  long long v = 0;
  for (; i < key.size(); ++i) {
    if (key[i] < '0' || key[i] > '9') return false;
    v = v * 10 + (key[i] - '0');
  }
  out = neg ? -v : v;
  return true;
}

/// 一行方向 / axis：数组、长度 == hidden、逐项有限。
int fill_row(const Jv& row, const std::string& path, int hidden, float* dst, std::string& err) {
  if (row.type != Jt::kArray) {
    err = path + ": expected an array of " + std::to_string(hidden) + " numbers";
    return kSteerTableErrDims;
  }
  if (row.items.size() != static_cast<std::size_t>(hidden)) {
    err = path + ": length " + std::to_string(row.items.size()) + " != hidden " + std::to_string(hidden);
    return kSteerTableErrDims;
  }
  for (int d = 0; d < hidden; ++d) {
    const Jv& x = row.items[static_cast<std::size_t>(d)];
    if (x.type != Jt::kNumber) {
      err = path + "[" + std::to_string(d) + "]: expected a number";
      return kSteerTableErrDims;
    }
    const float v = static_cast<float>(x.number);
    if (!std::isfinite(v)) {
      err = path + "[" + std::to_string(d) + "]: must be finite (NaN / INF are illegal)";
      return kSteerTableErrValue;
    }
    dst[d] = v;
  }
  return kSteerTableOk;
}

bool row_is_zero(const float* row, int hidden) {
  for (int d = 0; d < hidden; ++d) {
    if (row[d] != 0.0f) return false;
  }
  return true;
}

/// `‖â_ℓ‖ ≈ 1`（double 累加后与 1 比，容差 kAxisNormTol）。
int check_axis_norm(const float* row, int hidden, const std::string& path, std::string& err) {
  double sum = 0.0;
  for (int d = 0; d < hidden; ++d) sum += static_cast<double>(row[d]) * static_cast<double>(row[d]);
  const double norm = std::sqrt(sum);
  if (!(std::fabs(norm - 1.0) <= kAxisNormTol)) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), ": |norm - 1| = %.9g > %g (Assistant Axis must be unit length)", std::fabs(norm - 1.0),
                  kAxisNormTol);
    err = path + buf;
    return kSteerTableErrUnitNorm;
  }
  return kSteerTableOk;
}

bool read_whole_file(const std::string& path, std::string& out, std::string& err) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    err = "cannot open " + path;
    return false;
  }
  char buf[64 * 1024];
  out.clear();
  for (;;) {
    const std::size_t n = std::fread(buf, 1, sizeof(buf), f);
    if (n > 0) out.append(buf, n);
    if (n < sizeof(buf)) break;
  }
  const bool bad = std::ferror(f) != 0;
  std::fclose(f);
  if (bad) {
    err = "read error on " + path;
    return false;
  }
  return true;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ error names

const char* steer_table_err_name(int code) {
  switch (code) {
    case kSteerTableOk: return "ok";
    case kSteerTableErrOpen: return "open";
    case kSteerTableErrFormat: return "format";
    case kSteerTableErrHidden: return "hidden";
    case kSteerTableErrDims: return "dims";
    case kSteerTableErrLayer: return "layer";
    case kSteerTableErrMissing: return "missing";
    case kSteerTableErrUnitNorm: return "unit_norm";
    case kSteerTableErrZeroLayer: return "zero_layer";
    case kSteerTableErrValue: return "value";
    case kSteerTableErrDirs: return "dirs";
    case kSteerTableErrOmega: return "omega";
    case kSteerTableErrTau: return "tau";
    case kSteerTableErrDevice: return "device";
    default: return "unknown";
  }
}

// ------------------------------------------------------------------------------------------------------- load

void SteerTables::reset(int h, int layers, int dirs_count) {
  hidden = h;
  num_layers = layers;
  max_dirs = dirs_count;
  format.clear();
  // 加载期间先按全层暂存（JSON/GGUF 的校验与逐层填充沿用原布局），成功后再由 finalize_active_layers()
  // 压缩为仅活跃层常驻；失败路径 reset(0,0,0) 会清空全部成员（含活跃层与零表）。
  dirs.assign(static_cast<std::size_t>(h > 0 ? h : 0) * static_cast<std::size_t>(layers > 0 ? layers : 0) *
                  static_cast<std::size_t>(dirs_count > 0 ? dirs_count : 0),
              0.0f);
  axis.assign(static_cast<std::size_t>(h > 0 ? h : 0) * static_cast<std::size_t>(layers > 0 ? layers : 0), 0.0f);
  has_slot.assign(static_cast<std::size_t>(dirs_count > 0 ? dirs_count : 0), 0);
  active_layers.clear();
  layer_active_index_.assign(static_cast<std::size_t>(layers > 0 ? layers : 0), -1);
  zero_row_.assign(static_cast<std::size_t>(h > 0 ? h : 0), 0.0f);
  zero_dirs_.clear();
}

void SteerTables::finalize_active_layers() {
  active_layers.clear();
  layer_active_index_.assign(static_cast<std::size_t>(num_layers > 0 ? num_layers : 0), -1);
  zero_dirs_.clear();
  if (hidden <= 0 || num_layers <= 0 || max_dirs <= 0) {
    dirs.clear();
    return;
  }
  const std::size_t full_expect = static_cast<std::size_t>(max_dirs) * static_cast<std::size_t>(num_layers) *
                                  static_cast<std::size_t>(hidden);
  if (dirs.size() != full_expect) return;  // 不合法状态：保持空表（调用方不会走到这里）
  for (int l = kLayerMin; l < num_layers; ++l) {
    bool active = false;
    for (int slot = 0; slot < max_dirs && !active; ++slot) {
      const float* row = &dirs[(static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_layers) +
                                static_cast<std::size_t>(l)) *
                               static_cast<std::size_t>(hidden)];
      active = !row_is_zero(row, hidden);
    }
    if (active) {
      layer_active_index_[static_cast<std::size_t>(l)] = static_cast<int>(active_layers.size());
      active_layers.push_back(l);
    }
  }
  const std::size_t n_active = active_layers.size();
  std::vector<float> compact(static_cast<std::size_t>(max_dirs) * n_active * static_cast<std::size_t>(hidden), 0.0f);
  for (int slot = 0; slot < max_dirs; ++slot) {
    for (std::size_t ai = 0; ai < n_active; ++ai) {
      const int l = active_layers[ai];
      const float* src = &dirs[(static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_layers) +
                                static_cast<std::size_t>(l)) *
                               static_cast<std::size_t>(hidden)];
      float* dst = &compact[(static_cast<std::size_t>(slot) * n_active + ai) * static_cast<std::size_t>(hidden)];
      std::memcpy(dst, src, static_cast<std::size_t>(hidden) * sizeof(float));
    }
  }
  dirs.swap(compact);  // 旧的 80 MiB 级临时全表随局部 vector 析构释放
}

int SteerTables::load(const std::string& path, int hidden_in, int num_layers_in, int max_dirs_in, std::string& err) {
  err.clear();
  if (hidden_in < 1 || hidden_in > kMaxHidden) {
    err = "steer_tables: hidden " + std::to_string(hidden_in) + " outside [1," + std::to_string(kMaxHidden) + "]";
    return kSteerTableErrHidden;
  }
  if (num_layers_in < 2 || num_layers_in > kLayerMax + 1) {
    err = "steer_tables: num_layers " + std::to_string(num_layers_in) + " outside [2," +
          std::to_string(kLayerMax + 1) + "]";
    return kSteerTableErrDims;
  }
  if (max_dirs_in < 1 || max_dirs_in > kMaxDirs) {
    err = "steer_tables: max_dirs " + std::to_string(max_dirs_in) + " outside [1," + std::to_string(kMaxDirs) + "]";
    return kSteerTableErrDirs;
  }
  reset(hidden_in, num_layers_in, max_dirs_in);

  // 格式判定：前 4 字节是 "GGUF"（0x46 0x47 0x55 0x47）→ GGUF，否则按 JSON 兜底。
  std::FILE* probe = std::fopen(path.c_str(), "rb");
  if (probe == nullptr) {
    err = "steer_tables: cannot open " + path;
    reset(0, 0, 0);
    return kSteerTableErrOpen;
  }
  char magic[4] = {0, 0, 0, 0};
  const std::size_t got = std::fread(magic, 1, sizeof(magic), probe);
  std::fclose(probe);
  const bool is_gguf = got == sizeof(magic) && static_cast<unsigned char>(magic[0]) == 0x47u &&
                       static_cast<unsigned char>(magic[1]) == 0x47u &&
                       static_cast<unsigned char>(magic[2]) == 0x55u &&
                       static_cast<unsigned char>(magic[3]) == 0x46u;

  const int rc = is_gguf ? load_gguf(path, err) : load_json(path, err);
  if (rc != kSteerTableOk) {
    reset(0, 0, 0);
    return rc;
  }
  finalize_active_layers();  // 校验通过后只常驻活跃层（layer 0 永不在内）
  format = is_gguf ? "gguf" : "json";
  return kSteerTableOk;
}

// -------------------------------------------------------------------------------------------------- JSON path

int SteerTables::load_json(const std::string& path, std::string& err) {
  std::string text;
  if (!read_whole_file(path, text, err)) return kSteerTableErrOpen;

  Jv root;
  std::string jerr;
  JParser parser(text);
  if (!parser.parse(root, jerr)) {
    err = "steer_vectors.json: " + jerr;
    return kSteerTableErrFormat;
  }
  if (root.type != Jt::kObject) {
    err = "steer_vectors.json: the top level must be an object";
    return kSteerTableErrFormat;
  }

  // ---- 头部三字段：hidden / num_layers / max_dirs 必须与调用方期望一致 ----
  const Jv* hv = root.find("hidden");
  long long hv_int = 0;
  if (hv == nullptr || !int_value(*hv, hv_int)) {
    err = "steer_vectors.json.hidden: missing or not an integer";
    return kSteerTableErrDims;
  }
  if (hv_int != hidden) {
    err = "steer_vectors.json.hidden: " + std::to_string(hv_int) + " != expected " + std::to_string(hidden);
    return kSteerTableErrHidden;
  }
  const Jv* lv = root.find("num_layers");
  long long lv_int = 0;
  if (lv == nullptr || !int_value(*lv, lv_int)) {
    err = "steer_vectors.json.num_layers: missing or not an integer";
    return kSteerTableErrDims;
  }
  if (lv_int != num_layers) {
    err = "steer_vectors.json.num_layers: " + std::to_string(lv_int) + " != expected " + std::to_string(num_layers);
    return kSteerTableErrDims;
  }
  const Jv* mv = root.find("max_dirs");
  long long mv_int = 0;
  if (mv == nullptr || !int_value(*mv, mv_int)) {
    err = "steer_vectors.json.max_dirs: missing or not an integer";
    return kSteerTableErrDirs;
  }
  if (mv_int < 1 || mv_int > kMaxDirs || mv_int != max_dirs) {
    err = "steer_vectors.json.max_dirs: " + std::to_string(mv_int) + " != expected " + std::to_string(max_dirs) +
          " (or outside [1," + std::to_string(kMaxDirs) + "])";
    return kSteerTableErrDirs;
  }

  // ---- directions.<slot>.<layer> ----
  const Jv* dirs_node = root.find("directions");
  if (dirs_node == nullptr || dirs_node->type != Jt::kObject) {
    err = "steer_vectors.json.directions: missing or not an object";
    return kSteerTableErrDims;
  }
  std::vector<unsigned char> seen(static_cast<std::size_t>(num_layers), 0);
  for (const auto& slot_kv : dirs_node->members) {
    long long slot = 0;
    if (!key_to_int(slot_kv.first, slot) || slot < 0 || slot >= max_dirs) {
      err = "steer_vectors.json.directions[\"" + slot_kv.first + "\"]: slot outside [0," + std::to_string(max_dirs) +
            ")";
      return kSteerTableErrDirs;
    }
    const Jv& layers_obj = slot_kv.second;
    if (layers_obj.type != Jt::kObject) {
      err = "steer_vectors.json.directions[\"" + slot_kv.first + "\"]: expected an object keyed by layer";
      return kSteerTableErrDims;
    }
    for (int l = 0; l < num_layers; ++l) seen[static_cast<std::size_t>(l)] = 0;
    for (const auto& layer_kv : layers_obj.members) {
      long long layer = 0;
      if (!key_to_int(layer_kv.first, layer)) {
        err = "steer_vectors.json.directions[\"" + slot_kv.first + "\"]: layer key \"" + layer_kv.first +
              "\" is not an integer";
        return kSteerTableErrLayer;
      }
      if (layer < 0 || layer >= num_layers) {
        err = "steer_vectors.json.directions[\"" + slot_kv.first + "\"][" + std::to_string(layer) +
              "]: layer outside [0," + std::to_string(num_layers) + ")";
        return kSteerTableErrLayer;
      }
      float* dst = &dirs[(static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_layers) +
                          static_cast<std::size_t>(layer)) *
                         static_cast<std::size_t>(hidden)];
      const int rc = fill_row(layer_kv.second,
                              "steer_vectors.json.directions[\"" + slot_kv.first + "\"][" + std::to_string(layer) + "]",
                              hidden, dst, err);
      if (rc != kSteerTableOk) return rc;
      if (layer == 0) {
        if (!row_is_zero(dst, hidden)) {
          err = "steer_vectors.json.directions[\"" + slot_kv.first + "\"][0]: layer 0 has no direction, the row must "
                "be all zeros";
          return kSteerTableErrZeroLayer;
        }
        continue;  // layer 0 不参与“缺层”判定
      }
      seen[static_cast<std::size_t>(layer)] = 1;
    }
    for (int l = kLayerMin; l < num_layers; ++l) {
      if (seen[static_cast<std::size_t>(l)] == 0) {
        err = "steer_vectors.json.directions[\"" + slot_kv.first + "\"][" + std::to_string(l) +
              "]: missing (a slot must carry every layer 1.." + std::to_string(num_layers - 1) + ")";
        return kSteerTableErrMissing;
      }
    }
    has_slot[static_cast<std::size_t>(slot)] = 1;
  }

  // ---- assistant_axis.<layer> ----
  const Jv* axis_node = root.find("assistant_axis");
  if (axis_node == nullptr || axis_node->type != Jt::kObject) {
    err = "steer_vectors.json.assistant_axis: missing or not an object";
    return kSteerTableErrDims;
  }
  for (int l = 0; l < num_layers; ++l) seen[static_cast<std::size_t>(l)] = 0;
  for (const auto& layer_kv : axis_node->members) {
    long long layer = 0;
    if (!key_to_int(layer_kv.first, layer)) {
      err = "steer_vectors.json.assistant_axis: layer key \"" + layer_kv.first + "\" is not an integer";
      return kSteerTableErrLayer;
    }
    if (layer < 0 || layer >= num_layers) {
      err = "steer_vectors.json.assistant_axis[" + std::to_string(layer) + "]: layer outside [0," +
            std::to_string(num_layers) + ")";
      return kSteerTableErrLayer;
    }
    float* dst = &axis[static_cast<std::size_t>(layer) * static_cast<std::size_t>(hidden)];
    const int rc = fill_row(layer_kv.second, "steer_vectors.json.assistant_axis[" + std::to_string(layer) + "]", hidden,
                            dst, err);
    if (rc != kSteerTableOk) return rc;
    if (layer == 0) {
      if (!row_is_zero(dst, hidden)) {
        err = "steer_vectors.json.assistant_axis[0]: layer 0 has no axis, the row must be all zeros";
        return kSteerTableErrZeroLayer;
      }
      continue;
    }
    seen[static_cast<std::size_t>(layer)] = 1;
  }
  for (int l = kLayerMin; l < num_layers; ++l) {
    if (seen[static_cast<std::size_t>(l)] == 0) {
      err = "steer_vectors.json.assistant_axis[" + std::to_string(l) + "]: missing (every layer 1.." +
            std::to_string(num_layers - 1) + " needs an axis)";
      return kSteerTableErrMissing;
    }
  }
  for (int l = kLayerMin; l < num_layers; ++l) {
    const int rc = check_axis_norm(&axis[static_cast<std::size_t>(l) * static_cast<std::size_t>(hidden)], hidden,
                                   "steer_vectors.json.assistant_axis[" + std::to_string(l) + "]", err);
    if (rc != kSteerTableOk) return rc;
  }
  return kSteerTableOk;
}

// -------------------------------------------------------------------------------------------------- GGUF path

int SteerTables::load_gguf(const std::string& path, std::string& err) {
  std::unique_ptr<::strata::GgufFile> file;
  try {
    file = std::make_unique<::strata::GgufFile>(path);
  } catch (const std::exception& e) {
    const std::string what = e.what();
    err = "cx-o-vectors.gguf: " + what;
    const bool io = what.find("cannot open") != std::string::npos || what.find("mmap") != std::string::npos ||
                    what.find("fstat") != std::string::npos;
    return io ? kSteerTableErrOpen : kSteerTableErrFormat;
  }

  const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(float);

  // 读一行：优先 F32 张量（mmap 直读），其次 metadata 里的 F32/F64 数组（该 reader 对 > 1024 项的数组只保留
  // 前 64 项，长度对不上就明确报错）。返回 kSteerTableOk 且 *found 置位；名字不存在时 *found = false。
  auto read_row = [&](const std::string& name, float* dst, bool* found, std::string& out_err) -> int {
    *found = false;
    const ::strata::TensorInfo* t = file->find(name);
    if (t != nullptr) {
      if (t->type != 0) {
        out_err = "cx-o-vectors.gguf: " + name + " is a " + t->type_name() + " tensor; direction rows must be F32";
        return kSteerTableErrDims;
      }
      if (t->elements() != static_cast<std::uint64_t>(hidden)) {
        out_err = "cx-o-vectors.gguf: " + name + " has " + std::to_string(t->elements()) + " elements != hidden " +
                  std::to_string(hidden);
        return kSteerTableErrDims;
      }
      if (::strata::tensor_payload_bytes(*t) != static_cast<std::uint64_t>(row_bytes) ||
          t->offset > file->file_size() - file->data_start() ||
          row_bytes > file->file_size() - file->data_start() - t->offset) {
        out_err = "cx-o-vectors.gguf: " + name + " payload does not fit the file";
        return kSteerTableErrDims;
      }
      std::memcpy(dst, file->tensor_data(*t), row_bytes);
      *found = true;
      return kSteerTableOk;
    }
    const ::strata::MetaValue* mv = file->get(name);
    if (mv != nullptr) {
      if (mv->type != ::strata::MetaType::ARRAY ||
          (mv->elem != ::strata::MetaType::F32 && mv->elem != ::strata::MetaType::F64)) {
        out_err = "cx-o-vectors.gguf: " + name + " is not a F32/F64 array";
        return kSteerTableErrDims;
      }
      if (mv->count != static_cast<std::uint64_t>(hidden) || mv->items.size() != mv->count) {
        out_err = "cx-o-vectors.gguf: " + name + " is a metadata array of " + std::to_string(mv->count) +
                  " entries but only " + std::to_string(mv->items.size()) +
                  " survive the reader's sample cap; store directions as F32 tensors";
        return kSteerTableErrDims;
      }
      for (int d = 0; d < hidden; ++d) dst[d] = static_cast<float>(mv->items[static_cast<std::size_t>(d)].num());
      *found = true;
      return kSteerTableOk;
    }
    return kSteerTableOk;
  };

  auto name_of = [](const char* prefix, int a, int b, bool with_b) {
    std::string s(prefix);
    s += std::to_string(a);
    if (with_b) {
      s += '.';
      s += std::to_string(b);
    }
    return s;
  };

  std::vector<float> scratch(static_cast<std::size_t>(hidden), 0.0f);

  // ---- direction.<slot>.<l> ----
  for (int slot = 0; slot < max_dirs; ++slot) {
    bool present = false;
    for (int l = kLayerMin; l < num_layers && !present; ++l) {
      bool found = false;
      const int rc = read_row(name_of("direction.", slot, l, true), scratch.data(), &found, err);
      if (rc != kSteerTableOk) return rc;
      present = found;
    }
    if (!present) continue;  // 空槽：整列保持零行

    for (int l = kLayerMin; l < num_layers; ++l) {
      const std::string name = name_of("direction.", slot, l, true);
      float* dst = &dirs[(static_cast<std::size_t>(slot) * static_cast<std::size_t>(num_layers) +
                          static_cast<std::size_t>(l)) *
                         static_cast<std::size_t>(hidden)];
      bool found = false;
      const int rc = read_row(name, dst, &found, err);
      if (rc != kSteerTableOk) return rc;
      if (!found) {
        err = "cx-o-vectors.gguf: " + name + " is missing (a slot must carry every layer 1.." +
              std::to_string(num_layers - 1) + ")";
        return kSteerTableErrMissing;
      }
      for (int d = 0; d < hidden; ++d) {
        if (!std::isfinite(dst[d])) {
          err = "cx-o-vectors.gguf: " + name + "[" + std::to_string(d) + "]: must be finite (NaN / INF are illegal)";
          return kSteerTableErrValue;
        }
      }
    }
    // layer 0 若存在必须是零行（layer 0 无方向）
    {
      bool found = false;
      const int rc = read_row(name_of("direction.", slot, 0, true), scratch.data(), &found, err);
      if (rc != kSteerTableOk) return rc;
      if (found && !row_is_zero(scratch.data(), hidden)) {
        err = "cx-o-vectors.gguf: " + name_of("direction.", slot, 0, true) +
              ": layer 0 has no direction, the row must be all zeros";
        return kSteerTableErrZeroLayer;
      }
    }
    has_slot[static_cast<std::size_t>(slot)] = 1;
  }

  // ---- assistant_axis.<l> ----
  for (int l = kLayerMin; l < num_layers; ++l) {
    const std::string name = name_of("assistant_axis.", l, 0, false);
    float* dst = &axis[static_cast<std::size_t>(l) * static_cast<std::size_t>(hidden)];
    bool found = false;
    const int rc = read_row(name, dst, &found, err);
    if (rc != kSteerTableOk) return rc;
    if (!found) {
      err = "cx-o-vectors.gguf: " + name + " is missing (every layer 1.." + std::to_string(num_layers - 1) +
            " needs an axis)";
      return kSteerTableErrMissing;
    }
    for (int d = 0; d < hidden; ++d) {
      if (!std::isfinite(dst[d])) {
        err = "cx-o-vectors.gguf: " + name + "[" + std::to_string(d) + "]: must be finite (NaN / INF are illegal)";
        return kSteerTableErrValue;
      }
    }
    const int nrc = check_axis_norm(dst, hidden, "cx-o-vectors.gguf: " + name, err);
    if (nrc != kSteerTableOk) return nrc;
  }
  {
    bool found = false;
    const int rc = read_row(name_of("assistant_axis.", 0, 0, false), scratch.data(), &found, err);
    if (rc != kSteerTableOk) return rc;
    if (found && !row_is_zero(scratch.data(), hidden)) {
      err = "cx-o-vectors.gguf: assistant_axis.0: layer 0 has no axis, the row must be all zeros";
      return kSteerTableErrZeroLayer;
    }
  }
  return kSteerTableOk;
}

// -------------------------------------------------------------------------------------------------- CPU views

const float* SteerTables::direction(int slot, int layer) const {
  if (slot < 0 || slot >= max_dirs || layer < 0 || layer >= num_layers || hidden <= 0) return nullptr;
  const int ai = layer < static_cast<int>(layer_active_index_.size()) ? layer_active_index_[static_cast<std::size_t>(layer)] : -1;
  if (ai < 0) return zero_row_.size() == static_cast<std::size_t>(hidden) ? zero_row_.data() : nullptr;
  const std::size_t n_active = active_layers.size();
  const std::size_t need = static_cast<std::size_t>(max_dirs) * n_active * static_cast<std::size_t>(hidden);
  if (n_active == 0 || dirs.size() < need) {
    return zero_row_.size() == static_cast<std::size_t>(hidden) ? zero_row_.data() : nullptr;
  }
  return &dirs[(static_cast<std::size_t>(slot) * n_active + static_cast<std::size_t>(ai)) *
               static_cast<std::size_t>(hidden)];
}

bool SteerTables::layer_is_active(int layer) const {
  return layer >= 0 && layer < num_layers && layer < static_cast<int>(layer_active_index_.size()) &&
         layer_active_index_[static_cast<std::size_t>(layer)] >= 0;
}

const float* SteerTables::layer_dirs_host(int layer, int& dir_stride) const {
  if (hidden > 0 && layer_is_active(layer)) {
    const int ai = layer_active_index_[static_cast<std::size_t>(layer)];
    const std::size_t n_active = active_layers.size();
    const std::size_t need = static_cast<std::size_t>(max_dirs) * n_active * static_cast<std::size_t>(hidden);
    if (ai >= 0 && dirs.size() >= need) {
      dir_stride = static_cast<int>(n_active) * hidden;
      return dirs.data() + static_cast<std::size_t>(ai) * static_cast<std::size_t>(hidden);
    }
  }
  // 非活跃层（方向行全零）：共享零表 `[max_dirs][hidden]`，每槽一整行零；path-B 上传/点积结果与旧零行等价。
  dir_stride = hidden > 0 ? hidden : 0;
  if (hidden <= 0 || max_dirs <= 0) return nullptr;
  const std::size_t need = static_cast<std::size_t>(max_dirs) * static_cast<std::size_t>(hidden);
  if (zero_dirs_.size() != need) zero_dirs_.assign(need, 0.0f);
  return zero_dirs_.data();
}

const float* SteerTables::assistant_axis(int layer) const {
  if (layer < 0 || layer >= num_layers || hidden <= 0) return nullptr;
  return &axis[static_cast<std::size_t>(layer) * static_cast<std::size_t>(hidden)];
}

// --------------------------------------------------------------------------------------------------- device

void SteerTables::free() {
  int prev = 0;
  const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
  for (std::size_t g = 0; g < dev_dirs_.size(); ++g) {
    cudaSetDevice(static_cast<int>(g));
    if (dev_dirs_[g] != nullptr) cudaFree(dev_dirs_[g]);
    if (dev_axis_[g] != nullptr) cudaFree(dev_axis_[g]);
    if (g < dev_omega_.size() && dev_omega_[g] != nullptr) cudaFree(dev_omega_[g]);
    if (g < dev_tau_.size() && dev_tau_[g] != nullptr) cudaFree(dev_tau_[g]);
  }
  dev_dirs_.clear();
  dev_axis_.clear();
  dev_omega_.clear();
  dev_tau_.clear();
  omega_streams_ = 0;
  if (have_prev) cudaSetDevice(prev);
}

int SteerTables::replicate_to_device(int devices, std::string& err) {
  err.clear();
  if (hidden < 1 || num_layers < 2 || max_dirs < 1 ||
      active_layers.size() > static_cast<std::size_t>(num_layers) ||
      dirs.size() != static_cast<std::size_t>(max_dirs) * active_layers.size() * static_cast<std::size_t>(hidden) ||
      axis.size() != static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(hidden)) {
    err = "steer_tables: load() must succeed before replicate_to_device()";
    return kSteerTableErrDevice;
  }
  int available = 0;
  const cudaError_t q = cudaGetDeviceCount(&available);
  if (q != cudaSuccess) {
    err = std::string("steer_tables: cudaGetDeviceCount: ") + cudaGetErrorString(q);
    return kSteerTableErrDevice;
  }
  if (devices < 1 || devices > available) {
    err = "steer_tables: asked for " + std::to_string(devices) + " device copies, " + std::to_string(available) +
          " visible";
    return kSteerTableErrDevice;
  }

  free();
  int prev = 0;
  const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
  const std::size_t dir_bytes = dirs.size() * sizeof(float);
  const std::size_t axis_bytes = axis.size() * sizeof(float);
  int status = 0;
  std::string where;
  for (int g = 0; g < devices; ++g) {
    dev_dirs_.push_back(nullptr);
    dev_axis_.push_back(nullptr);
    if (cudaSetDevice(g) != cudaSuccess) {
      status = -1;
      where = "cudaSetDevice(" + std::to_string(g) + ")";
      break;
    }
    float* dd = nullptr;
    float* da = nullptr;
    cudaError_t e = cudaSuccess;
    if (dir_bytes > 0) {  // 无活跃层时不分配方向表（device_dirs() 返回 nullptr）
      e = cudaMalloc(reinterpret_cast<void**>(&dd), dir_bytes);
      if (e != cudaSuccess) {
        status = static_cast<int>(e);
        where = "cudaMalloc(dirs) on device " + std::to_string(g);
        break;
      }
      dev_dirs_[static_cast<std::size_t>(g)] = dd;
    }
    e = cudaMalloc(reinterpret_cast<void**>(&da), axis_bytes);
    if (e != cudaSuccess) {
      status = static_cast<int>(e);
      where = "cudaMalloc(axis) on device " + std::to_string(g);
      break;
    }
    dev_axis_[static_cast<std::size_t>(g)] = da;
    if (dir_bytes > 0) e = cudaMemcpy(dd, dirs.data(), dir_bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(da, axis.data(), axis_bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
      status = static_cast<int>(e);
      where = "cudaMemcpy on device " + std::to_string(g);
      break;
    }
  }
  if (have_prev) cudaSetDevice(prev);
  if (status != 0) {
    free();
    err = "steer_tables: " + where + ": " + cudaGetErrorString(static_cast<cudaError_t>(status));
    return kSteerTableErrDevice;
  }
  return kSteerTableOk;
}

int SteerTables::upload_omega_tau(const float* omega, int n_streams, const float* tau, std::string& err) {
  err.clear();
  if (replicas() < 1) {
    err = "steer_tables: replicate_to_device() must run before upload_omega_tau()";
    return kSteerTableErrDevice;
  }
  if (omega == nullptr || tau == nullptr) {
    err = "steer_tables: upload_omega_tau: null table";
    return kSteerTableErrOmega;
  }
  if (n_streams < 1 || n_streams > kMaxStreams) {
    err = "steer_tables: n_streams " + std::to_string(n_streams) + " outside [1," + std::to_string(kMaxStreams) + "]";
    return kSteerTableErrOmega;
  }
  for (int l = 0; l < num_layers; ++l) {
    double sum = 0.0;
    for (int s = 0; s < n_streams; ++s) {
      const float w = omega[static_cast<std::size_t>(l) * static_cast<std::size_t>(n_streams) +
                           static_cast<std::size_t>(s)];
      if (!std::isfinite(w) || w < 0.0f) {
        err = "steer_tables: omega[" + std::to_string(l) + "][" + std::to_string(s) +
              "]: must be finite and >= 0";
        return kSteerTableErrOmega;
      }
      sum += static_cast<double>(w);
    }
    if (std::fabs(sum - 1.0) > kOmegaRowSumTol) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "steer_tables: omega[%d]: row sum %.9g != 1 (tolerance %g)", l, sum,
                    kOmegaRowSumTol);
      err = buf;
      return kSteerTableErrOmega;
    }
    const float t = tau[l];
    if (!std::isfinite(t) || t < 0.0f) {
      err = "steer_tables: tau[" + std::to_string(l) + "]: must be finite and >= 0";
      return kSteerTableErrTau;
    }
  }

  // 旧的 ω̃ / τ 副本先释放（重复调用幂等，n_streams 变化时不会留下旧形状）。
  int prev = 0;
  const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
  for (std::size_t g = 0; g < dev_omega_.size(); ++g) {
    cudaSetDevice(static_cast<int>(g));
    if (dev_omega_[g] != nullptr) cudaFree(dev_omega_[g]);
    if (dev_tau_[g] != nullptr) cudaFree(dev_tau_[g]);
  }
  dev_omega_.assign(dev_dirs_.size(), nullptr);
  dev_tau_.assign(dev_dirs_.size(), nullptr);

  const std::size_t omega_bytes = static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(n_streams) *
                                  sizeof(float);
  const std::size_t tau_bytes = static_cast<std::size_t>(num_layers) * sizeof(float);
  int status = 0;
  std::string where;
  for (std::size_t g = 0; g < dev_dirs_.size(); ++g) {
    if (cudaSetDevice(static_cast<int>(g)) != cudaSuccess) {
      status = -1;
      where = "cudaSetDevice(" + std::to_string(g) + ")";
      break;
    }
    float* dw = nullptr;
    float* dt = nullptr;
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&dw), omega_bytes);
    if (e != cudaSuccess) {
      status = static_cast<int>(e);
      where = "cudaMalloc(omega) on device " + std::to_string(g);
      break;
    }
    dev_omega_[g] = dw;
    e = cudaMalloc(reinterpret_cast<void**>(&dt), tau_bytes);
    if (e != cudaSuccess) {
      status = static_cast<int>(e);
      where = "cudaMalloc(tau) on device " + std::to_string(g);
      break;
    }
    dev_tau_[g] = dt;
    e = cudaMemcpy(dw, omega, omega_bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(dt, tau, tau_bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
      status = static_cast<int>(e);
      where = "cudaMemcpy(omega/tau) on device " + std::to_string(g);
      break;
    }
  }
  if (have_prev) cudaSetDevice(prev);
  if (status != 0) {
    for (std::size_t g = 0; g < dev_omega_.size(); ++g) {
      cudaSetDevice(static_cast<int>(g));
      if (dev_omega_[g] != nullptr) cudaFree(dev_omega_[g]);
      if (dev_tau_[g] != nullptr) cudaFree(dev_tau_[g]);
    }
    dev_omega_.clear();
    dev_tau_.clear();
    err = "steer_tables: " + where + ": " + cudaGetErrorString(static_cast<cudaError_t>(status));
    return kSteerTableErrDevice;
  }
  omega_streams_ = n_streams;
  return kSteerTableOk;
}

const float* SteerTables::device_dirs(int gpu) const {
  if (gpu < 0 || static_cast<std::size_t>(gpu) >= dev_dirs_.size()) return nullptr;
  return dev_dirs_[static_cast<std::size_t>(gpu)];
}

const float* SteerTables::device_axis(int gpu) const {
  if (gpu < 0 || static_cast<std::size_t>(gpu) >= dev_axis_.size()) return nullptr;
  return dev_axis_[static_cast<std::size_t>(gpu)];
}

const float* SteerTables::device_layer_dirs(int gpu, int layer) const {
  const float* base = device_dirs(gpu);
  if (base == nullptr || layer < 0 || layer >= num_layers || hidden <= 0) return nullptr;
  if (layer >= static_cast<int>(layer_active_index_.size())) return nullptr;
  const int ai = layer_active_index_[static_cast<std::size_t>(layer)];
  if (ai < 0) return nullptr;  // 非活跃层不在 device 紧凑表内
  return base + static_cast<std::size_t>(ai) * static_cast<std::size_t>(hidden);
}

const float* SteerTables::device_omega(int gpu) const {
  if (gpu < 0 || static_cast<std::size_t>(gpu) >= dev_omega_.size()) return nullptr;
  return dev_omega_[static_cast<std::size_t>(gpu)];
}

const float* SteerTables::device_layer_omega(int gpu, int layer) const {
  const float* base = device_omega(gpu);
  if (base == nullptr || layer < 0 || layer >= num_layers || omega_streams_ < 1) return nullptr;
  return base + static_cast<std::size_t>(layer) * static_cast<std::size_t>(omega_streams_);
}

const float* SteerTables::device_tau(int gpu) const {
  if (gpu < 0 || static_cast<std::size_t>(gpu) >= dev_tau_.size()) return nullptr;
  return dev_tau_[static_cast<std::size_t>(gpu)];
}

const float* SteerTables::device_layer_tau(int gpu, int layer) const {
  const float* base = device_tau(gpu);
  if (base == nullptr || layer < 0 || layer >= num_layers) return nullptr;
  return base + layer;
}

}  // namespace strata::steer
