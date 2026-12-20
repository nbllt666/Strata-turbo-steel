// src/steer/steer_protocol.cpp - `STEER` control line v1: the parser, the two response lines and the audit roll-up.
//
// Contract: 独立推理服务_Strata双引擎_工程实现文档_v4.0.md §7 (line), §9 (audit fields).  Pure host, no JSON
// library: the reader below is the smallest strict JSON subset the line needs (object / array / string / number /
// bool / null).  Nothing here touches CUDA or the model, so the unit test compiles and runs without a GPU.
#include "steer_protocol.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <utility>

namespace strata::steer {
namespace {

// -------------------------------------------------------------------------------------------------- JSON reader

enum class JType { kNull, kBool, kNumber, kString, kArray, kObject };

struct JValue {
  JType type = JType::kNull;
  bool boolean = false;
  double number = 0.0;
  std::string text;
  std::vector<JValue> items;                              // kArray
  std::vector<std::pair<std::string, JValue>> members;    // kObject（保序，字段少，线性查找足够）

  const JValue* find(const char* key) const {
    for (const auto& kv : members) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
};

constexpr int kMaxDepth = 32;

class JParser {
 public:
  explicit JParser(const std::string& src) : src_(src) {}

  bool parse(JValue& out, std::string& err) {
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

  bool literal(const char* word) {
    const std::size_t n = std::char_traits<char>::length(word);
    if (src_.compare(pos_, n, word) != 0) return false;
    pos_ += n;
    return true;
  }

  bool value(JValue& out, int depth, std::string& err) {
    if (depth > kMaxDepth) {
      err = "nesting deeper than 32";
      return false;
    }
    if (pos_ >= src_.size()) {
      err = "unexpected end of line";
      return false;
    }
    switch (src_[pos_]) {
      case '{':
        return object(out, depth, err);
      case '[':
        return array(out, depth, err);
      case '"':
        out.type = JType::kString;
        return string(out.text, err);
      case 't':
        if (!literal("true")) { err = "bad literal"; return false; }
        out.type = JType::kBool;
        out.boolean = true;
        return true;
      case 'f':
        if (!literal("false")) { err = "bad literal"; return false; }
        out.type = JType::kBool;
        out.boolean = false;
        return true;
      case 'n':
        if (!literal("null")) { err = "bad literal"; return false; }
        out.type = JType::kNull;
        return true;
      default:
        out.type = JType::kNumber;
        return number(out.number, err);
    }
  }

  bool object(JValue& out, int depth, std::string& err) {
    out.type = JType::kObject;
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
      JValue child;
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

  bool array(JValue& out, int depth, std::string& err) {
    out.type = JType::kArray;
    ++pos_;  // '['
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == ']') {
      ++pos_;
      return true;
    }
    for (;;) {
      skip_ws();
      JValue child;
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

  static void append_utf8(unsigned int cp, std::string& out) {
    if (cp < 0x80u) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  bool hex4(unsigned int& out) {
    if (pos_ + 4 > src_.size()) return false;
    unsigned int v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = src_[pos_ + static_cast<std::size_t>(i)];
      int d = -1;
      if (c >= '0' && c <= '9') d = c - '0';
      else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
      if (d < 0) return false;
      v = (v << 4) | static_cast<unsigned int>(d);
    }
    pos_ += 4;
    out = v;
    return true;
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
        case 'u': {
          unsigned int cp = 0;
          if (!hex4(cp)) { err = "bad \\u escape"; return false; }
          if (cp >= 0xD800u && cp <= 0xDBFFu) {   // surrogate pair
            if (pos_ + 1 >= src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') {
              err = "unpaired high surrogate";
              return false;
            }
            pos_ += 2;
            unsigned int lo = 0;
            if (!hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) { err = "bad low surrogate"; return false; }
            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            err = "unpaired low surrogate";
            return false;
          }
          append_utf8(cp, out);
          break;
        }
        default:
          err = std::string("bad escape '\\") + esc + "'";
          return false;
      }
    }
    err = "unterminated string";
    return false;
  }

  bool number(double& out, std::string& err) {
    const std::size_t start = pos_;
    if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
    const std::size_t digits0 = pos_;
    while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
    if (pos_ == digits0) {
      err = "bad number at offset " + std::to_string(start);
      return false;
    }
    if (pos_ < src_.size() && src_[pos_] == '.') {
      ++pos_;
      const std::size_t frac0 = pos_;
      while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
      if (pos_ == frac0) {
        err = "bad number at offset " + std::to_string(start);
        return false;
      }
    }
    if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
      const std::size_t exp0 = pos_;
      while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
      if (pos_ == exp0) {
        err = "bad number at offset " + std::to_string(start);
        return false;
      }
    }
    const std::string token = src_.substr(start, pos_ - start);
    char* end = nullptr;
    out = std::strtod(token.c_str(), &end);
    if (end != token.c_str() + token.size()) {
      err = "bad number at offset " + std::to_string(start);
      return false;
    }
    return true;
  }
};

// ----------------------------------------------------------------------------------------- value accessors

/// 首个错误即固定（后续检查不再覆盖），保证错误码可复现。
struct Emit {
  int code = kSteerOk;
  std::string message;
  void fail(int c, std::string m) {
    if (code == kSteerOk) {
      code = c;
      message = std::move(m);
    }
  }
  bool ok() const { return code == kSteerOk; }
};

bool int_value(const JValue& v, long long& out) {
  if (v.type != JType::kNumber) return false;
  if (!(v.number >= -9.2e18 && v.number <= 9.2e18)) return false;
  const long long r = static_cast<long long>(v.number);
  if (static_cast<double>(r) != v.number) return false;  // 拒绝 1.5 这类“整数值不符”的数字
  out = r;
  return true;
}

bool as_float(const JValue& v, float& out) {
  if (v.type != JType::kNumber) return false;
  out = static_cast<float>(v.number);
  return true;
}

const JValue* member(const JValue& obj, const char* key) { return obj.find(key); }

/// 必填整数：缺失 / 类型错 → kSteerErrBadJson。
bool require_int(const JValue& obj, const char* key, const std::string& path, long long& out, Emit& e) {
  const JValue* v = member(obj, key);
  if (v == nullptr) {
    e.fail(kSteerErrBadJson, path + "." + key + ": missing");
    return false;
  }
  if (!int_value(*v, out)) {
    e.fail(kSteerErrBadJson, path + "." + key + ": expected an integer");
    return false;
  }
  return true;
}

bool optional_int(const JValue& obj, const char* key, const std::string& path, long long fallback, long long& out,
                  Emit& e) {
  const JValue* v = member(obj, key);
  if (v == nullptr) {
    out = fallback;
    return true;
  }
  if (!int_value(*v, out)) {
    e.fail(kSteerErrBadJson, path + "." + key + ": expected an integer");
    return false;
  }
  return true;
}

/// 必填浮点（接受 JSON 数字；float 溢出为 ±INF 由调用方按字段语义判定）。
bool require_float(const JValue& obj, const char* key, const std::string& path, float& out, Emit& e) {
  const JValue* v = member(obj, key);
  if (v == nullptr) {
    e.fail(kSteerErrBadJson, path + "." + key + ": missing");
    return false;
  }
  if (!as_float(*v, out)) {
    e.fail(kSteerErrBadJson, path + "." + key + ": expected a number");
    return false;
  }
  return true;
}

std::string index_path(const std::string& base, int i) { return base + "[" + std::to_string(i) + "]"; }

// ----------------------------------------------------------------------------------------------- unit parsing

bool parse_unit(const JValue& node, int index, int n_streams, SteerUnit& out, Emit& e) {
  if (node.type != JType::kObject) {
    e.fail(kSteerErrBadJson, "units[" + std::to_string(index) + "]: expected an object");
    return false;
  }
  const std::string path = index_path("units", index);
  long long iv = 0;

  if (!require_int(node, "layer", path, iv, e)) return false;
  if (iv < kLayerMin || iv > kLayerMax) {
    e.fail(kSteerErrLayer, path + ".layer: " + std::to_string(iv) + " outside [" +
                               std::to_string(kLayerMin) + "," + std::to_string(kLayerMax) + "]");
    return false;
  }
  out.layer = static_cast<int>(iv);

  if (!require_int(node, "dir_slot", path, iv, e)) return false;
  if (iv < 0 || iv >= kMaxDirs) {
    e.fail(kSteerErrDirSlot, path + ".dir_slot: " + std::to_string(iv) + " outside [0," +
                                 std::to_string(kMaxDirs) + ")");
    return false;
  }
  out.dir_slot = static_cast<int>(iv);

  if (!require_int(node, "layer_group", path, iv, e)) return false;
  if (iv < 0 || iv >= kGroupCount) {
    e.fail(kSteerErrLayerGroup, path + ".layer_group: " + std::to_string(iv) + " outside {0,1}");
    return false;
  }
  out.layer_group = static_cast<int>(iv);

  float fv = 0.0f;
  if (!require_float(node, "alpha_abs", path, fv, e)) return false;
  if (!std::isfinite(fv)) {
    e.fail(kSteerErrUnitValue, path + ".alpha_abs: must be finite");
    return false;
  }
  out.alpha_abs = fv;

  if (!require_float(node, "g", path, fv, e)) return false;
  if (!std::isfinite(fv)) {
    e.fail(kSteerErrUnitValue, path + ".g: must be finite");
    return false;
  }
  out.g = fv;

  // g_raw: derived（unit_role=1）填 null → kernel 永不读，审计序列化为 null；primary 必须有限。
  const JValue* graw = member(node, "g_raw");
  if (graw == nullptr || graw->type == JType::kNull) {
    out.g_raw = std::numeric_limits<float>::quiet_NaN();
  } else {
    if (!as_float(*graw, fv) || !std::isfinite(fv)) {
      e.fail(kSteerErrUnitValue, path + ".g_raw: expected a finite number or null");
      return false;
    }
    out.g_raw = fv;
  }

  if (!require_float(node, "p_bar", path, fv, e)) return false;
  if (!std::isfinite(fv)) {
    e.fail(kSteerErrUnitValue, path + ".p_bar: must be finite");
    return false;
  }
  out.p_bar = fv;

  if (!require_float(node, "inv_sigma", path, fv, e)) return false;
  if (!std::isfinite(fv) || !(fv > 0.0f)) {
    e.fail(kSteerErrUnitValue, path + ".inv_sigma: must be positive and finite");
    return false;
  }
  out.inv_sigma = fv;

  float lo = 0.0f;
  float hi = 0.0f;
  if (!require_float(node, "clamp_lo", path, lo, e)) return false;
  if (!require_float(node, "clamp_hi", path, hi, e)) return false;
  if (std::isnan(lo) || std::isnan(hi)) {
    e.fail(kSteerErrClampSide, path + ".clamp_lo/clamp_hi: NaN is not a legal bound");
    return false;
  }
  if (clamp_side_of(lo, hi) == kClampSideInvalid) {
    e.fail(kSteerErrClampSide, path + ": clamp_lo=-INF and clamp_hi=+INF (no clamp side) is illegal");
    return false;
  }
  out.clamp_lo = lo;
  out.clamp_hi = hi;

  // write_weight：长度由 n_streams 决定（不是固定 4），逐项 ≥ 0 且 Σ ≈ 1（f32 容差 < 1e-4，不重归一）。
  const JValue* ww = member(node, "write_weight");
  if (ww == nullptr) {
    e.fail(kSteerErrBadJson, path + ".write_weight: missing");
    return false;
  }
  if (ww->type != JType::kArray) {
    e.fail(kSteerErrWriteWeight, path + ".write_weight: expected an array");
    return false;
  }
  if (ww->items.size() != static_cast<std::size_t>(n_streams)) {
    e.fail(kSteerErrWriteWeight, path + ".write_weight: length " + std::to_string(ww->items.size()) +
                                     " != n_streams " + std::to_string(n_streams));
    return false;
  }
  double wsum = 0.0;
  for (int s = 0; s < kMaxStreams; ++s) out.write_weight[s] = 0.0f;
  for (std::size_t s = 0; s < ww->items.size(); ++s) {
    float w = 0.0f;
    if (!as_float(ww->items[s], w)) {
      e.fail(kSteerErrWriteWeight, path + ".write_weight[" + std::to_string(s) + "]: expected a number");
      return false;
    }
    if (!std::isfinite(w) || w < 0.0f) {
      e.fail(kSteerErrWriteWeight, path + ".write_weight[" + std::to_string(s) + "]: must be finite and >= 0");
      return false;
    }
    out.write_weight[s] = w;
    wsum += static_cast<double>(w);
  }
  if (std::fabs(wsum - 1.0) > static_cast<double>(kWriteWeightSumTol)) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), ".write_weight: sum %.9g != 1 (tolerance %g)", wsum,
                  static_cast<double>(kWriteWeightSumTol));
    e.fail(kSteerErrWriteWeight, path + buf);
    return false;
  }

  if (!require_int(node, "unit_role", path, iv, e)) return false;
  if (iv < 0 || iv > 1) {
    e.fail(kSteerErrRole, path + ".unit_role: " + std::to_string(iv) + " outside {0,1}");
    return false;
  }
  out.unit_role = static_cast<unsigned char>(iv);

  long long flags = 0;
  if (!optional_int(node, "flags", path, 0, flags, e)) return false;
  if (flags < 0 || flags > (cx_steer::kFlagOneSidedClamp | cx_steer::kFlagPathB)) {
    e.fail(kSteerErrFlags, path + ".flags: " + std::to_string(flags) + " has bits outside {bit0,bit1}");
    return false;
  }
  out.flags = static_cast<unsigned char>(flags);

  long long pair = 0;
  if (!optional_int(node, "pair_mode", path, 0, pair, e)) return false;
  if (pair < 0 || pair > 1) {
    e.fail(kSteerErrPair, path + ".pair_mode: " + std::to_string(pair) + " outside {0,1}");
    return false;
  }
  out.pair_mode = static_cast<unsigned char>(pair);

  long long opp = -1;
  if (!optional_int(node, "opp_unit_index", path, -1, opp, e)) return false;
  if (opp < -1 || opp >= kMaxUnits) {
    e.fail(kSteerErrPair, path + ".opp_unit_index: " + std::to_string(opp) + " outside [-1,63]");
    return false;
  }
  out.opp_unit_index = static_cast<int>(opp);
  return true;
}

// ---------------------------------------------------------------------------------------------- table parsing

/// `omega_tilde_layer`：可选；行宽 = n_streams，逐项 ≥ 0，行和 ≈ 1（空行 uniform 由 CPU 合成，不在这里补）。
bool parse_omega(const JValue& node, const std::string& path, int n_streams, SteerRequest& req, Emit& e) {
  if (node.type != JType::kArray) {
    e.fail(kSteerErrOmega, path + ": expected an array of rows");
    return false;
  }
  if (node.items.size() > static_cast<std::size_t>(kLayerMax + 1)) {
    e.fail(kSteerErrOmega, path + ": " + std::to_string(node.items.size()) + " rows > " +
                               std::to_string(kLayerMax + 1));
    return false;
  }
  req.omega_tilde_layer.clear();
  req.omega_tilde_layer.reserve(node.items.size() * static_cast<std::size_t>(n_streams));
  for (std::size_t r = 0; r < node.items.size(); ++r) {
    const JValue& row = node.items[r];
    const std::string rp = path + "[" + std::to_string(r) + "]";
    if (row.type != JType::kArray) {
      e.fail(kSteerErrOmega, rp + ": expected an array");
      return false;
    }
    if (row.items.size() != static_cast<std::size_t>(n_streams)) {
      e.fail(kSteerErrOmega, rp + ": length " + std::to_string(row.items.size()) + " != n_streams " +
                                 std::to_string(n_streams));
      return false;
    }
    double sum = 0.0;
    for (std::size_t s = 0; s < row.items.size(); ++s) {
      float w = 0.0f;
      if (!as_float(row.items[s], w) || !std::isfinite(w) || w < 0.0f) {
        e.fail(kSteerErrOmega, rp + "[" + std::to_string(s) + "]: must be finite and >= 0");
        return false;
      }
      sum += static_cast<double>(w);
      req.omega_tilde_layer.push_back(w);
    }
    if (std::fabs(sum - 1.0) > kOmegaRowSumTol) {
      char buf[96];
      std::snprintf(buf, sizeof(buf), ": row sum %.9g != 1 (tolerance %g)", sum, kOmegaRowSumTol);
      e.fail(kSteerErrOmega, rp + buf);
      return false;
    }
  }
  req.has_omega = true;
  return true;
}

/// `tau_layer`：可选；逐项 ≥ 0 且有限（τ = 0 合法，正 q 仍触发 capping）。
bool parse_tau(const JValue& node, const std::string& path, SteerRequest& req, Emit& e) {
  if (node.type != JType::kArray) {
    e.fail(kSteerErrTau, path + ": expected an array of numbers");
    return false;
  }
  if (node.items.size() > static_cast<std::size_t>(kLayerMax + 1)) {
    e.fail(kSteerErrTau, path + ": " + std::to_string(node.items.size()) + " rows > " +
                             std::to_string(kLayerMax + 1));
    return false;
  }
  req.tau_layer.clear();
  req.tau_layer.reserve(node.items.size());
  for (std::size_t l = 0; l < node.items.size(); ++l) {
    float t = 0.0f;
    if (!as_float(node.items[l], t)) {
      e.fail(kSteerErrTau, path + "[" + std::to_string(l) + "]: expected a number");
      return false;
    }
    if (!std::isfinite(t) || t < 0.0f) {
      e.fail(kSteerErrTau, path + "[" + std::to_string(l) + "]: must be finite and >= 0");
      return false;
    }
    req.tau_layer.push_back(t);
  }
  req.has_tau = true;
  return true;
}

bool parse_audit(const JValue& node, const std::string& path, SteerRequest& req, Emit& e) {
  if (node.type != JType::kObject) {
    e.fail(kSteerErrAudit, path + ": expected an object");
    return false;
  }
  const JValue* en = member(node, "enabled");
  if (en != nullptr) {
    if (en->type != JType::kBool) {
      e.fail(kSteerErrAudit, path + ".enabled: expected a boolean");
      return false;
    }
    req.audit.enabled = en->boolean;
  }
  long long v = 0;
  if (!optional_int(node, "max_units", path, 0, v, e)) return false;
  if (v < 0 || v > kMaxUnits) {
    e.fail(kSteerErrAudit, path + ".max_units: " + std::to_string(v) + " outside [0,64]");
    return false;
  }
  req.audit.max_units = static_cast<int>(v);
  if (!optional_int(node, "max_tokens", path, 0, v, e)) return false;
  if (v < 0) {
    e.fail(kSteerErrAudit, path + ".max_tokens: " + std::to_string(v) + " < 0");
    return false;
  }
  req.audit.max_tokens = static_cast<int>(v);
  if (req.audit.enabled && req.audit.max_units <= 0) {
    e.fail(kSteerErrAudit, path + ".max_units: must be > 0 when audit is enabled");
    return false;
  }
  return true;
}

void escape_json_string(const std::string& in, std::string& out) {
  out.clear();
  for (const char c : in) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
}

}  // namespace

// ------------------------------------------------------------------------------------------------ error names

const char* steer_err_name(int code) {
  switch (code) {
    case kSteerOk: return "ok";
    case kSteerErrNotSteerLine: return "not_steer_line";
    case kSteerErrBadJson: return "bad_json";
    case kSteerErrVersion: return "version";
    case kSteerErrStreams: return "n_streams";
    case kSteerErrHidden: return "hidden";
    case kSteerErrEpsilon: return "epsilon";
    case kSteerErrUnits: return "units";
    case kSteerErrLayer: return "layer";
    case kSteerErrDirSlot: return "dir_slot";
    case kSteerErrLayerGroup: return "layer_group";
    case kSteerErrUnitValue: return "unit_value";
    case kSteerErrClampSide: return "clamp_side";
    case kSteerErrWriteWeight: return "write_weight";
    case kSteerErrRole: return "unit_role";
    case kSteerErrFlags: return "flags";
    case kSteerErrPair: return "pair";
    case kSteerErrTau: return "tau";
    case kSteerErrOmega: return "omega";
    case kSteerErrAudit: return "audit";
    default: return "unknown";
  }
}

// ------------------------------------------------------------------------------------------------ parse a line

ParseResult parse_steer_line(const std::string& line) {
  ParseResult res;
  Emit e;

  std::size_t begin = 0;
  while (begin < line.size() && (line[begin] == ' ' || line[begin] == '\t')) ++begin;
  std::size_t end = line.size();
  while (end > begin && (line[end - 1] == ' ' || line[end - 1] == '\t' || line[end - 1] == '\r' ||
                         line[end - 1] == '\n')) {
    --end;
  }
  const std::string_view trimmed(line.data() + begin, end - begin);
  const std::string_view keyword = "STEER";
  if (trimmed.size() < keyword.size() || trimmed.compare(0, keyword.size(), keyword) != 0) {
    res.code = kSteerErrNotSteerLine;
    res.message = "expected a line starting with 'STEER'";
    return res;
  }
  if (trimmed.size() > keyword.size() && trimmed[keyword.size()] != ' ') {
    res.code = kSteerErrNotSteerLine;
    res.message = "expected 'STEER <json>'";
    return res;
  }
  std::size_t payload0 = keyword.size();
  while (payload0 < trimmed.size() && (trimmed[payload0] == ' ' || trimmed[payload0] == '\t')) ++payload0;
  if (payload0 >= trimmed.size()) {
    res.code = kSteerErrBadJson;
    res.message = "empty payload: expected STEER <json>";
    return res;
  }
  const std::string payload(trimmed.substr(payload0));

  JValue root;
  std::string jerr;
  JParser parser(payload);
  if (!parser.parse(root, jerr)) {
    res.code = kSteerErrBadJson;
    res.message = "json: " + jerr;
    return res;
  }
  if (root.type != JType::kObject) {
    res.code = kSteerErrBadJson;
    res.message = "json: the top level must be an object";
    return res;
  }

  SteerRequest& req = res.request;

  // ---- v（版本）
  long long v = 0;
  if (!require_int(root, "v", "steer", v, e)) {
    res.code = e.code;
    res.message = e.message;
    return res;
  }
  if (v != kProtocolVersion) {
    e.fail(kSteerErrVersion, "v: " + std::to_string(v) + " is not the supported version " +
                                 std::to_string(kProtocolVersion));
  }
  req.version = static_cast<int>(v);

  // ---- request_id / enabled
  long long rid = 0;
  if (e.ok() && !require_int(root, "request_id", "steer", rid, e)) { /* e 已置位 */
  }
  if (rid < 0) e.fail(kSteerErrBadJson, "request_id: must be >= 0");
  req.request_id = static_cast<unsigned long long>(rid);

  if (e.ok()) {
    const JValue* en = root.find("enabled");
    if (en == nullptr) {
      e.fail(kSteerErrBadJson, "enabled: missing");
    } else if (en->type != JType::kBool) {
      e.fail(kSteerErrBadJson, "enabled: expected a boolean");
    } else {
      req.enabled = en->boolean;
    }
  }

  // ---- n_streams / hidden / epsilon
  long long ns = 0;
  if (e.ok() && !require_int(root, "n_streams", "steer", ns, e)) { /* e 已置位 */
  }
  if (e.ok() && ns != 1 && ns != kMaxStreams) {
    e.fail(kSteerErrStreams, "n_streams: " + std::to_string(ns) + " outside {1," + std::to_string(kMaxStreams) + "}");
  }
  req.n_streams = static_cast<int>(ns);

  long long hid = 0;
  if (e.ok() && !require_int(root, "hidden", "steer", hid, e)) { /* e 已置位 */
  }
  if (e.ok() && (hid < 1 || hid > kMaxHidden)) {
    e.fail(kSteerErrHidden, "hidden: " + std::to_string(hid) + " outside [1," + std::to_string(kMaxHidden) + "]");
  }
  req.hidden = static_cast<int>(hid);

  if (e.ok()) {
    const JValue* eps = root.find("epsilon");
    if (eps == nullptr) {
      e.fail(kSteerErrBadJson, "epsilon: missing");
    } else if (eps->type != JType::kArray || eps->items.size() != static_cast<std::size_t>(kGroupCount)) {
      e.fail(kSteerErrEpsilon, "epsilon: expected an array of 2 numbers ([GDN, QSA])");
    } else {
      for (int g = 0; g < kGroupCount; ++g) {
        float x = 0.0f;
        if (!as_float(eps->items[static_cast<std::size_t>(g)], x)) {
          e.fail(kSteerErrEpsilon, "epsilon[" + std::to_string(g) + "]: expected a number");
          break;
        }
        if (!std::isfinite(x) || !(x > 0.0f)) {
          e.fail(kSteerErrEpsilon, "epsilon[" + std::to_string(g) + "]: must be positive and finite");
          break;
        }
        req.epsilon[g] = x;
      }
    }
  }

  // ---- units
  if (e.ok()) {
    const JValue* us = root.find("units");
    if (us == nullptr) {
      e.fail(kSteerErrBadJson, "units: missing");
    } else if (us->type != JType::kArray) {
      e.fail(kSteerErrUnits, "units: expected an array");
    } else if (us->items.size() > static_cast<std::size_t>(kMaxUnits)) {
      e.fail(kSteerErrUnits, "units: " + std::to_string(us->items.size()) + " > max_units " +
                                 std::to_string(kMaxUnits));
    } else if (req.enabled && us->items.empty()) {
      e.fail(kSteerErrUnits, "units: enabled=true needs at least one unit");
    } else {
      req.units.resize(us->items.size());
      for (std::size_t j = 0; j < us->items.size() && e.ok(); ++j) {
        parse_unit(us->items[j], static_cast<int>(j), req.n_streams, req.units[j], e);
      }
      // 配对一致性：bipolar → opp = -1；independent → opp ∈ [0,n) 且 ≠ 自身。
      for (std::size_t j = 0; j < req.units.size() && e.ok(); ++j) {
        const SteerUnit& u = req.units[j];
        if (u.pair_mode == static_cast<unsigned char>(cx_steer::kPairModeBipolar)) {
          if (u.opp_unit_index != -1) {
            e.fail(kSteerErrPair, "units[" + std::to_string(j) + "].opp_unit_index: bipolar units use -1");
          }
        } else {
          const int opp = u.opp_unit_index;
          if (opp < 0 || opp >= static_cast<int>(req.units.size()) || opp == static_cast<int>(j)) {
            e.fail(kSteerErrPair, "units[" + std::to_string(j) + "].opp_unit_index: independent units reference a peer");
          }
        }
      }
    }
  }

  // ---- 可选固定表：omega_tilde_layer / tau_layer
  if (e.ok()) {
    const JValue* om = root.find("omega_tilde_layer");
    if (om != nullptr) parse_omega(*om, "omega_tilde_layer", req.n_streams, req, e);
  }
  if (e.ok()) {
    const JValue* tl = root.find("tau_layer");
    if (tl != nullptr) parse_tau(*tl, "tau_layer", req, e);
  }
  if (e.ok() && req.has_omega && req.has_tau && req.omega_rows() != static_cast<int>(req.tau_layer.size())) {
    e.fail(kSteerErrTau, "tau_layer: " + std::to_string(req.tau_layer.size()) + " entries for " +
                             std::to_string(req.omega_rows()) + " omega rows");
  }

  // ---- audit
  if (e.ok()) {
    const JValue* au = root.find("audit");
    if (au != nullptr) parse_audit(*au, "audit", req, e);
  }

  if (!e.ok()) {
    res.ok = false;
    res.code = e.code;
    res.message = e.message;
    return res;
  }
  res.ok = true;
  res.code = kSteerOk;
  return res;
}

// ------------------------------------------------------------------------------------------------ responses

std::string serialize_steer_err(int code, const std::string& message) {
  std::string esc;
  escape_json_string(message, esc);
  std::string out = "STEER_ERR {\"code\":";
  out += std::to_string(code);
  out += ",\"message\":\"";
  out += esc;
  out += "\"}";
  return out;
}

std::string serialize_steer_ok(unsigned long long request_id, int units, int loaded_dirs) {
  std::string out = "STEER_OK {\"request_id\":";
  out += std::to_string(request_id);
  out += ",\"units\":";
  out += std::to_string(units);
  out += ",\"loaded_dirs\":";
  out += std::to_string(loaded_dirs);
  out += "}";
  return out;
}

// ---------------------------------------------------------------------------------------------- GBIND (T9a)

namespace {

/// 64 个小写 hex（`candidate_execution_hash` 的线格式）。
bool is_hex64(const std::string& s) {
  if (s.size() != 64) return false;
  for (char c : s) {
    const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!hex) return false;
  }
  return true;
}

bool parse_u64_dec(const std::string& s, unsigned long long& out) {
  if (s.empty()) return false;
  unsigned long long v = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    v = v * 10ull + (unsigned long long) (c - '0');
  }
  out = v;
  return true;
}

bool parse_i32_dec(const std::string& s, int& out) {
  if (s.empty()) return false;
  long long v = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    v = v * 10 + (c - '0');
    if (v > 1000000000LL) return false;
  }
  out = (int) v;
  return true;
}

}  // namespace

BindParseResult parse_bind_line(const std::string& line) {
  BindParseResult res;
  std::size_t i = 0;
  const auto skip_ws = [&]() {
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
  };
  const auto token = [&]() {
    skip_ws();
    const std::size_t b = i;
    while (i < line.size() && line[i] != ' ' && line[i] != '\t') ++i;
    return line.substr(b, i - b);
  };

  skip_ws();
  const std::string_view keyword = "GBIND";
  if (line.size() < keyword.size() || line.compare(0, keyword.size(), keyword) != 0) {
    res.code = kSteerErrNotSteerLine;
    res.message = "expected a line starting with 'GBIND'";
    return res;
  }
  i = keyword.size();
  const std::string rid_s = token();
  const std::string hash_s = token();
  const std::string dl_s = token();
  skip_ws();
  if (i >= line.size()) {
    res.code = kBindErrHeader;
    res.message = "GBIND needs 4 fields: <request_id> <hash|-> <deadline_ms> <json>";
    return res;
  }
  const std::string json = line.substr(i);   // 剩下的全是 body：它自带空格

  if (!parse_u64_dec(rid_s, res.cmd.request_id)) {
    res.code = kBindErrHeader;
    res.message = "request_id: not a decimal integer";
    return res;
  }
  if (hash_s == "-") {
    res.cmd.identity_release = true;
  } else if (is_hex64(hash_s)) {
    res.cmd.hash = hash_s;
  } else {
    res.code = kBindErrHash;
    res.message = "hash: 64 lowercase hex digits or '-'";
    return res;
  }
  if (!parse_i32_dec(dl_s, res.cmd.deadline_ms) || res.cmd.deadline_ms < 0 || res.cmd.deadline_ms > 5000) {
    res.code = kBindErrDeadline;
    res.message = "deadline_ms: [0, 5000]";
    return res;
  }

  // body 就是一条 `STEER` body：转交 frozen 解析器（不复制任何数值校验）
  const ParseResult body = parse_steer_line("STEER " + json);
  if (!body.ok) {
    res.code = body.code;
    res.message = "body: " + body.message;
    return res;
  }
  if (body.request.request_id != res.cmd.request_id) {
    res.code = kBindErrHeader;
    res.message = "request_id: GBIND says " + std::to_string(res.cmd.request_id) + ", the body says " +
                  std::to_string(body.request.request_id);
    return res;
  }
  res.cmd.request = body.request;
  res.ok = true;
  res.code = kSteerOk;
  return res;
}

std::string serialize_bind_ok(unsigned long long request_id, const std::string& hash, bool applied,
                              const std::string& state, int units, int loaded_dirs, double t2_ms, double t4_ms,
                              double wait_ms, int deadline_ms) {
  char buf[640];
  std::snprintf(buf, sizeof buf,
                "BIND_OK {\"request_id\":%llu,\"hash\":\"%s\",\"applied\":%s,\"state\":\"%s\",\"units\":%d,"
                "\"loaded_dirs\":%d,\"t2_ms\":%.3f,\"t4_ms\":%.3f,\"wait_ms\":%.3f,\"deadline_ms\":%d}",
                request_id, hash.c_str(), applied ? "true" : "false", state.c_str(), units, loaded_dirs, t2_ms, t4_ms,
                wait_ms, deadline_ms);
  return std::string(buf);
}

std::string serialize_bind_err(unsigned long long request_id, const std::string& code, const std::string& message,
                               const std::string& phase, bool has_t2, double t2_ms) {
  std::string esc;
  escape_json_string(message, esc);
  std::string out = "BIND_ERR {\"request_id\":";
  out += std::to_string(request_id);
  out += ",\"code\":\"";
  out += code;
  out += "\",\"message\":\"";
  out += esc;
  out += "\",\"phase\":\"";
  out += phase;
  out += "\",\"t2_ms\":";
  if (has_t2) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3f", t2_ms);
    out += b;
  } else {
    out += "null";
  }
  out += "}";
  return out;
}


// ------------------------------------------------------------------------------------------------ audit roll-up

int clamp_side_of(float clamp_lo, float clamp_hi) {
  if (!std::isfinite(clamp_lo) && !std::isfinite(clamp_hi)) return kClampSideInvalid;
  if (std::isnan(clamp_lo) || std::isnan(clamp_hi)) return kClampSideInvalid;
  const bool lo_finite = std::isfinite(clamp_lo);
  const bool hi_finite = std::isfinite(clamp_hi);
  if (lo_finite && hi_finite) return kClampSideBoth;
  if (lo_finite) return kClampSideNegFinite;
  return kClampSidePosFinite;
}

SteerAuditSummary aggregate_audit(const SteerUnit* units, int n_units, const SteerAuditSlot* slots,
                                  long long n_tokens, int max_units, long long max_tokens) {
  SteerAuditSummary s;
  if (units == nullptr || slots == nullptr || n_units < 0 || n_units > kMaxUnits || max_units <= 0 ||
      max_units > kMaxUnits) {
    s.message = "aggregate_audit: bad buffer/units shape";
    return s;
  }
  if (n_tokens < 0 || max_tokens < 0) {
    s.message = "aggregate_audit: negative token count";
    return s;
  }
  if (n_tokens > max_tokens) {
    s.audit_truncated = true;
    s.audit_overflow_tokens = n_tokens - max_tokens;
  }
  const long long rows = n_tokens < max_tokens ? n_tokens : max_tokens;

  for (long long t = 0; t < rows; ++t) {
    for (int j = 0; j < n_units; ++j) {
      const SteerAuditSlot& slot = slots[t * static_cast<long long>(max_units) + j];
      const SteerUnit& u = units[j];
      const int side = clamp_side_of(u.clamp_lo, u.clamp_hi);
      const bool hit_lo = slot.hit_lo != 0;
      const bool hit_hi = slot.hit_hi != 0;
      if (side == kClampSideInvalid) {
        if (s.message.empty()) {
          s.message = "aggregate_audit: unit " + std::to_string(j) + " has no clamp side";
        }
        return s;
      }
      if (side == kClampSideNegFinite) {
        if (hit_lo) ++s.clamp_hit_neg;
      } else if (side == kClampSidePosFinite) {
        if (hit_hi) ++s.clamp_hit_pos;
      } else {
        if (hit_lo || hit_hi) ++s.clamp_hit_both;
        if (hit_hi) ++s.both_hit_hi;
      }
      if (hit_lo || hit_hi) ++s.clamp_hit_sat;
      if (hit_hi) ++s.clamp_hit_pos_upper;
      ++s.samples;
    }
  }

  if (s.clamp_hit_sat != s.clamp_hit_neg + s.clamp_hit_pos + s.clamp_hit_both) {
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "clamp_hit_sat=%lld != clamp_hit_neg(%lld) + clamp_hit_pos(%lld) + clamp_hit_both(%lld)",
                  s.clamp_hit_sat, s.clamp_hit_neg, s.clamp_hit_pos, s.clamp_hit_both);
    s.message = buf;
    return s;
  }
  if (s.clamp_hit_pos_upper != s.clamp_hit_pos + s.both_hit_hi) {
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "clamp_hit_pos_upper=%lld != clamp_hit_pos(%lld) + both hit_hi(%lld)", s.clamp_hit_pos_upper,
                  s.clamp_hit_pos, s.both_hit_hi);
    s.message = buf;
    return s;
  }
  s.identity_ok = true;
  return s;
}

}  // namespace strata::steer
