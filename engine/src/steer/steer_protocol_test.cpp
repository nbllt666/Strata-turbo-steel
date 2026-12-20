// src/steer/steer_protocol_test.cpp - the `STEER` line v1 parser's unit test (host only, no GPU needed).
//
// Every case is a frozen line of text, so a failure names the case and both codes:
//     STEER_PROTOCOL_TEST_PASS n=<checks>
// or
//     STEER_PROTOCOL_TEST_FAIL case=<name> expected=<code> got=<code> message=<msg>
//     STEER_PROTOCOL_TEST_FAIL_TOTAL failures=<k>
// and exit 1.  Covers §7.1 (§7.3) of the v4.0 document: legal lines (both stream counts, ±INF clamp bounds,
// g_raw = null, optional omega / tau tables, audit block, CRLF) and every error code path (negative τ, Σω ≠ 1,
// layer outside [1,39], more than 64 units, unknown version, broken JSON, ...), plus the Step 6 audit roll-up's two
// identities and the overflow flag.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "steer_protocol.h"

namespace {

using strata::steer::ParseResult;
using strata::steer::SteerAuditSlot;
using strata::steer::SteerAuditSummary;
using strata::steer::SteerUnit;

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* name, const std::string& detail) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::printf("STEER_PROTOCOL_TEST_FAIL case=%s %s\n", name, detail.c_str());
  }
}

// ------------------------------------------------------------------------------------------------ line builders

/// 一个 unit 对象（数字用字符串传入，方便写 ±1.6e38 / null 这类极端值）。
std::string make_unit(const std::string& layer = "31", const std::string& slot = "3",
                      const std::string& group = "1", const std::string& alpha = "0.12",
                      const std::string& g = "1.18", const std::string& g_raw = "1.24",
                      const std::string& p_bar = "0.10", const std::string& inv_sigma = "2.0",
                      const std::string& clamp_lo = "-1.40", const std::string& clamp_hi = "1.6e38",
                      const std::string& ww = "[0.3,0.4,0.2,0.1]", const std::string& role = "0",
                      const std::string& flags = "1", const std::string& pair = "0",
                      const std::string& opp = "-1") {
  std::string s = "{";
  s += "\"layer\":" + layer;
  s += ",\"dir_slot\":" + slot;
  s += ",\"layer_group\":" + group;
  s += ",\"alpha_abs\":" + alpha;
  s += ",\"g\":" + g;
  s += ",\"g_raw\":" + g_raw;
  s += ",\"p_bar\":" + p_bar;
  s += ",\"inv_sigma\":" + inv_sigma;
  s += ",\"clamp_lo\":" + clamp_lo;
  s += ",\"clamp_hi\":" + clamp_hi;
  s += ",\"write_weight\":" + ww;
  s += ",\"unit_role\":" + role;
  s += ",\"flags\":" + flags;
  s += ",\"pair_mode\":" + pair;
  s += ",\"opp_unit_index\":" + opp;
  s += "}";
  return s;
}

std::string join_units(const std::vector<std::string>& units) {
  std::string out = "[";
  for (std::size_t i = 0; i < units.size(); ++i) {
    if (i != 0) out += ",";
    out += units[i];
  }
  out += "]";
  return out;
}

/// 一行 `STEER`；`extra` 原样插在 `units` 之后（以逗号开头，用于 omega / tau / audit）。
std::string make_line(const std::string& n_streams, const std::string& units_array, const std::string& extra = "",
                      const std::string& epsilon = "[0.05,0.05]", const std::string& enabled = "true",
                      const std::string& hidden = "2048", const std::string& v = "1") {
  return std::string("STEER {\"v\":") + v + ",\"request_id\":88421,\"enabled\":" + enabled +
         ",\"n_streams\":" + n_streams + ",\"hidden\":" + hidden + ",\"epsilon\":" + epsilon +
         ",\"units\":" + units_array + extra + "}";
}

std::string omega_tau_extra(int rows, int n_streams) {
  std::string omega = ",\"omega_tilde_layer\":[";
  for (int r = 0; r < rows; ++r) {
    if (r != 0) omega += ",";
    omega += "[";
    for (int s = 0; s < n_streams; ++s) {
      if (s != 0) omega += ",";
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.9g", 1.0 / static_cast<double>(n_streams));
      omega += buf;
    }
    omega += "]";
  }
  omega += "],\"tau_layer\":[";
  for (int r = 0; r < rows; ++r) {
    if (r != 0) omega += ",";
    omega += (r == 0 ? "0" : "0.5");
  }
  omega += "]";
  return omega;
}

// ------------------------------------------------------------------------------------------------ parse cases

struct ParseCase {
  const char* name;
  std::string line;
  bool expect_ok;
  int expect_code;
};

std::vector<ParseCase> build_cases() {
  std::vector<ParseCase> c;
  const std::string u4 = make_unit();                                    // doc §7.1 的 unit
  const std::string u1 = make_unit("7", "0", "0", "0.5", "1.0", "null", "0.0", "1.0", "-1.0", "-1.0", "[1.0]");

  // ---- legal
  c.push_back({"doc_canonical", make_line("4", "[" + u4 + "]"), true, 0});
  c.push_back({"single_stream", make_line("1", "[" + u1 + "]"), true, 0});
  c.push_back({"disabled_empty_units", make_line("4", "[]", "", "[0.05,0.05]", "false"), true, 0});
  c.push_back({"clamp_pos_finite", make_line("4", "[" + make_unit("12", "1", "0", "0.2", "0.82", "0.8", "0.3",
                                                                  "1.5", "-3.4e38", "1.6") + "]"),
               true, 0});
  c.push_back({"dir_slot_15", make_line("4", "[" + make_unit("39", "15") + "]"), true, 0});
  c.push_back({"dir_slot_255", make_line("4", "[" + make_unit("39", "255") + "]"), true, 0});   // kMaxDirs=256 的上界内
  c.push_back({"omega_tau_present", make_line("4", "[" + u4 + "]", omega_tau_extra(2, 4)), true, 0});
  c.push_back({"audit_block", make_line("4", "[" + u4 + "]",
                                       ",\"audit\":{\"enabled\":true,\"max_units\":64,\"max_tokens\":4096}"),
               true, 0});
  c.push_back({"crlf_and_spaces", "  " + make_line("4", "[" + u4 + "]", omega_tau_extra(2, 4)) + " \r", true, 0});

  // ---- illegal
  c.push_back({"negative_tau",
               make_line("4", "[" + u4 + "]", ",\"tau_layer\":[-0.25,0.5]"), false,
               strata::steer::kSteerErrTau});
  c.push_back({"tau_not_finite",
               make_line("4", "[" + u4 + "]", ",\"tau_layer\":[1e400,0.5]"), false,
               strata::steer::kSteerErrTau});
  c.push_back({"omega_tau_rows_disagree",
               make_line("4", "[" + u4 + "]", ",\"omega_tilde_layer\":[[0.25,0.25,0.25,0.25]],\"tau_layer\":[0,0]"),
               false, strata::steer::kSteerErrTau});
  c.push_back({"weight_sum_not_one",
               make_line("4", "[" + make_unit("31", "3", "1", "0.12", "1.18", "1.24", "0.10", "2.0", "-1.40",
                                              "1.6e38", "[0.3,0.4,0.2,0.0]") + "]"),
               false, strata::steer::kSteerErrWriteWeight});
  c.push_back({"weight_length_not_n_streams",
               make_line("4", "[" + make_unit("31", "3", "1", "0.12", "1.18", "1.24", "0.10", "2.0", "-1.40",
                                              "1.6e38", "[0.5,0.5]") + "]"),
               false, strata::steer::kSteerErrWriteWeight});
  c.push_back({"weight_negative",
               make_line("4", "[" + make_unit("31", "3", "1", "0.12", "1.18", "1.24", "0.10", "2.0", "-1.40",
                                              "1.6e38", "[1.2,-0.2,0.0,0.0]") + "]"),
               false, strata::steer::kSteerErrWriteWeight});
  c.push_back({"layer_zero", make_line("4", "[" + make_unit("0") + "]"), false,
               strata::steer::kSteerErrLayer});
  c.push_back({"layer_40", make_line("4", "[" + make_unit("40") + "]"), false,
               strata::steer::kSteerErrLayer});
  c.push_back({"dir_slot_256", make_line("4", "[" + make_unit("31", "256") + "]"), false,
               strata::steer::kSteerErrDirSlot});
  c.push_back({"layer_group_2", make_line("4", "[" + make_unit("31", "3", "2") + "]"), false,
               strata::steer::kSteerErrLayerGroup});
  c.push_back({"unit_role_2", make_line("4", "[" + make_unit("31", "3", "1", "0.12", "1.18", "1.24", "0.10", "2.0",
                                                              "-1.40", "1.6e38", "[0.3,0.4,0.2,0.1]", "2") + "]"),
               false, strata::steer::kSteerErrRole});
  c.push_back({"flags_bit2", make_line("4", "[" + make_unit("31", "3", "1", "0.12", "1.18", "1.24", "0.10", "2.0",
                                                            "-1.40", "1.6e38", "[0.3,0.4,0.2,0.1]", "0", "4") + "]"),
               false, strata::steer::kSteerErrFlags});
  c.push_back({"pair_mode_2", make_line("4", "[" + make_unit("31", "3", "1", "0.12", "1.18", "1.24", "0.10", "2.0",
                                                             "-1.40", "1.6e38", "[0.3,0.4,0.2,0.1]", "0", "1", "2") +
                                            "]"),
               false, strata::steer::kSteerErrPair});
  c.push_back({"independent_needs_peer",
               make_line("4", "[" + make_unit("31", "3", "1", "0.12", "1.18", "1.24", "0.10", "2.0", "-1.40",
                                              "1.6e38", "[0.3,0.4,0.2,0.1]", "1", "1", "1", "5") + "]"),
               false, strata::steer::kSteerErrPair});
  c.push_back({"bipolar_needs_minus_one",
               make_line("4", "[" + make_unit("31", "3", "1", "0.12", "1.18", "1.24", "0.10", "2.0", "-1.40",
                                              "1.6e38", "[0.3,0.4,0.2,0.1]", "1", "1", "0", "0") + "]"),
               false, strata::steer::kSteerErrPair});
  c.push_back({"clamp_none_both_inf",
               make_line("4", "[" + make_unit("31", "3", "1", "0.12", "1.18", "1.24", "0.10", "2.0", "-1e400",
                                              "1e400") + "]"),
               false, strata::steer::kSteerErrClampSide});
  c.push_back({"inv_sigma_zero",
               make_line("4", "[" + make_unit("31", "3", "1", "0.12", "1.18", "1.24", "0.10", "0") + "]"), false,
               strata::steer::kSteerErrUnitValue});
  c.push_back({"g_nan_via_inf",
               make_line("4", "[" + make_unit("31", "3", "1", "1e400", "1.18") + "]"), false,
               strata::steer::kSteerErrUnitValue});
  c.push_back({"n_streams_2", make_line("2", "[" + u4 + "]"), false, strata::steer::kSteerErrStreams});
  c.push_back({"hidden_zero", make_line("4", "[" + u4 + "]", "", "[0.05,0.05]", "true", "0"), false,
               strata::steer::kSteerErrHidden});
  c.push_back({"epsilon_zero", make_line("4", "[" + u4 + "]", "", "[0.0,0.05]"), false,
               strata::steer::kSteerErrEpsilon});
  c.push_back({"epsilon_single", make_line("4", "[" + u4 + "]", "", "[0.05]"), false,
               strata::steer::kSteerErrEpsilon});
  c.push_back({"unknown_version", make_line("4", "[" + u4 + "]", "", "[0.05,0.05]", "true", "2048", "2"), false,
               strata::steer::kSteerErrVersion});
  c.push_back({"enabled_without_units", make_line("4", "[]"), false, strata::steer::kSteerErrUnits});
  c.push_back({"audit_max_units_65", make_line("4", "[" + u4 + "]",
                                               ",\"audit\":{\"enabled\":true,\"max_units\":65,\"max_tokens\":16}"),
               false, strata::steer::kSteerErrAudit});
  c.push_back({"omega_row_sum", make_line("4", "[" + u4 + "]",
                                          ",\"omega_tilde_layer\":[[0.25,0.25,0.25,0.5]]"), false,
               strata::steer::kSteerErrOmega});
  c.push_back({"omega_row_width", make_line("4", "[" + u4 + "]",
                                            ",\"omega_tilde_layer\":[[0.5,0.5]]"), false,
               strata::steer::kSteerErrOmega});
  c.push_back({"bad_json_missing_brace", "STEER {\"v\":1,\"request_id\":1,\"enabled\":true", false,
               strata::steer::kSteerErrBadJson});
  c.push_back({"bad_json_trailing", make_line("4", "[" + u4 + "]") + " junk", false,
               strata::steer::kSteerErrBadJson});
  c.push_back({"missing_epsilon", "STEER {\"v\":1,\"request_id\":1,\"enabled\":true,\"n_streams\":4,"
                                  "\"hidden\":2048,\"units\":[]}",
               false, strata::steer::kSteerErrBadJson});
  c.push_back({"not_a_steer_line", "GEN 4 1,2,3", false, strata::steer::kSteerErrNotSteerLine});
  c.push_back({"keyword_prefix", "STEERING {}", false, strata::steer::kSteerErrNotSteerLine});

  // 65 units: one over the cap
  std::vector<std::string> many;
  for (int i = 0; i < 65; ++i) many.push_back(make_unit(std::to_string(1 + (i % 39))));
  c.push_back({"units_over_cap", make_line("4", join_units(many)), false, strata::steer::kSteerErrUnits});

  return c;
}

// ------------------------------------------------------------------------------------------------ checks

void check_canonical_details() {
  const std::string line = make_line(
      "4",
      "[" + make_unit() + "," +
          make_unit("32", "4", "0", "0.3", "0.82", "null", "0.2", "1.5", "-3.4e38", "1.6", "[0.25,0.25,0.25,0.25]",
                    "1", "0", "1", "0") +
          "]",
      omega_tau_extra(2, 4) + ",\"audit\":{\"enabled\":true,\"max_units\":8,\"max_tokens\":128}");
  const ParseResult r = strata::steer::parse_steer_line(line);
  check(r.ok, "canonical_parse", "line should parse: " + r.message);
  if (!r.ok) return;
  const strata::steer::SteerRequest& q = r.request;
  check(q.version == 1, "canonical_version", "version != 1");
  check(q.request_id == 88421ull, "canonical_request_id", "request_id != 88421");
  check(q.enabled, "canonical_enabled", "enabled should be true");
  check(q.n_streams == 4, "canonical_streams", "n_streams != 4");
  check(q.hidden == 2048, "canonical_hidden", "hidden != 2048");
  check(q.epsilon[0] == 0.05f && q.epsilon[1] == 0.05f, "canonical_epsilon", "epsilon != [0.05,0.05]");
  check(q.units.size() == 2, "canonical_units", "unit count != 2");
  check(q.has_omega && q.omega_rows() == 2, "canonical_omega", "omega rows != 2");
  check(q.omega_tilde_layer.size() == 8, "canonical_omega_size", "omega size != rows*n_streams");
  check(q.has_tau && q.tau_layer.size() == 2, "canonical_tau", "tau size != 2");
  check(q.tau_layer[0] == 0.0f, "canonical_tau_zero", "tau[0] should be exactly 0 (legal)");
  check(q.audit.enabled && q.audit.max_units == 8 && q.audit.max_tokens == 128, "canonical_audit",
        "audit block not parsed");
  if (q.units.size() == 2) {
    const SteerUnit& u = q.units[0];
    check(u.layer == 31 && u.dir_slot == 3 && u.layer_group == 1, "canonical_unit_selectors",
          "layer/dir_slot/layer_group mismatch");
    check(u.alpha_abs == 0.12f, "canonical_unit_alpha", "alpha_abs mismatch");
    check(u.g == 1.18f && u.g_raw == 1.24f, "canonical_unit_g", "g / g_raw mismatch");
    check(u.p_bar == 0.10f && u.inv_sigma == 2.0f, "canonical_unit_pbar", "p_bar / inv_sigma mismatch");
    check(u.clamp_lo == -1.40f && u.clamp_hi > 1.0e38f, "canonical_unit_clamp", "clamp bounds mismatch");
    check(u.write_weight[0] == 0.3f && u.write_weight[1] == 0.4f && u.write_weight[2] == 0.2f &&
              u.write_weight[3] == 0.1f,
          "canonical_unit_weights", "write_weight mismatch");
    check(u.unit_role == 0 && u.flags == 1 && u.pair_mode == 0 && u.opp_unit_index == -1, "canonical_unit_meta",
          "role/flags/pair/opp mismatch");
    const SteerUnit& d = q.units[1];
    check(d.unit_role == 1 && std::isnan(d.g_raw), "canonical_derived_graw",
          "derived unit must carry a NaN g_raw sentinel");
    check(d.pair_mode == 1 && d.opp_unit_index == 0, "canonical_independent_pair", "independent pair mismatch");
  }
}

void check_single_stream_weights() {
  const std::string line = make_line("1", "[" + make_unit("7", "0", "0", "0.5", "1.0", "1.0", "0.0", "1.0", "-1.0",
                                                          "-1.0", "[1.0]") +
                                              "]");
  const ParseResult r = strata::steer::parse_steer_line(line);
  check(r.ok, "single_stream_parse", "line should parse: " + r.message);
  if (!r.ok) return;
  check(r.request.n_streams == 1, "single_stream_n", "n_streams != 1");
  check(r.request.units.size() == 1 && r.request.units[0].write_weight[0] == 1.0f &&
            r.request.units[0].write_weight[1] == 0.0f && r.request.units[0].write_weight[3] == 0.0f,
        "single_stream_weights", "write_weight[4] must be [1,0,0,0] for n_streams=1");
  check(!r.request.has_omega && !r.request.has_tau, "single_stream_tables_absent",
        "omega / tau must stay absent (engine fixed tables)");
}

void check_error_serialization() {
  const std::string s = strata::steer::serialize_steer_err(strata::steer::kSteerErrTau, "tau < 0");
  check(s == "STEER_ERR {\"code\":17,\"message\":\"tau < 0\"}", "serialize_err_format",
        "got: " + s);
  const std::string esc = strata::steer::serialize_steer_err(2, std::string("a\"b\\c\n"));
  check(esc == "STEER_ERR {\"code\":2,\"message\":\"a\\\"b\\\\c\\n\"}", "serialize_err_escape",
        "got: " + esc);
  const std::string ok = strata::steer::serialize_steer_ok(88421ull, 2, 3);
  check(ok == "STEER_OK {\"request_id\":88421,\"units\":2,\"loaded_dirs\":3}", "serialize_ok_format",
        "got: " + ok);
  for (int code = 0; code < 20; ++code) {
    const char* name = strata::steer::steer_err_name(code);
    check(name != nullptr && std::strcmp(name, "unknown") != 0, "err_name_table", "missing name for a v1 code");
  }
}

void check_clamp_side() {
  const float inf = std::numeric_limits<float>::infinity();
  check(strata::steer::clamp_side_of(-1.0f, inf) == strata::steer::kClampSideNegFinite, "side_neg",
        "clamp_side(-1,+INF) != neg_finite");
  check(strata::steer::clamp_side_of(-inf, 1.0f) == strata::steer::kClampSidePosFinite, "side_pos",
        "clamp_side(-INF,1) != pos_finite");
  check(strata::steer::clamp_side_of(-1.0f, 1.0f) == strata::steer::kClampSideBoth, "side_both",
        "clamp_side(-1,1) != both");
  check(strata::steer::clamp_side_of(-inf, inf) == strata::steer::kClampSideInvalid, "side_invalid",
        "clamp_side(-INF,+INF) != invalid");
}

void check_audit_rollup() {
  const float inf = std::numeric_limits<float>::infinity();
  SteerUnit units[3];
  std::memset(units, 0, sizeof(units));
  units[0].clamp_lo = -1.4f; units[0].clamp_hi = inf;   // neg_finite
  units[1].clamp_lo = -inf;  units[1].clamp_hi = 1.6f;  // pos_finite
  units[2].clamp_lo = -1.2f; units[2].clamp_hi = 1.2f;  // both

  // 4 tokens x 3 units; row 3 is all clear.
  std::vector<SteerAuditSlot> slots(4 * strata::steer::kMaxUnits);
  std::memset(slots.data(), 0, slots.size() * sizeof(SteerAuditSlot));
  auto put = [&](int t, int j, bool lo, bool hi) {
    SteerAuditSlot& s = slots[static_cast<size_t>(t) * strata::steer::kMaxUnits + j];
    s.p_pre = 0.5f;
    s.hit_lo = lo ? 1 : 0;
    s.hit_hi = hi ? 1 : 0;
  };
  put(0, 0, true, false);
  put(0, 1, false, true);
  put(0, 2, true, false);
  put(2, 1, false, true);
  put(2, 2, false, true);

  const SteerAuditSummary s = strata::steer::aggregate_audit(units, 3, slots.data(), 4, strata::steer::kMaxUnits, 4);
  check(s.samples == 12, "audit_samples", "samples != 12");
  check(s.clamp_hit_neg == 1, "audit_neg", "clamp_hit_neg != 1");
  check(s.clamp_hit_pos == 2, "audit_pos", "clamp_hit_pos != 2");
  check(s.clamp_hit_both == 2, "audit_both", "clamp_hit_both != 2");
  check(s.clamp_hit_sat == 5, "audit_sat", "clamp_hit_sat != 5");
  check(s.clamp_hit_pos_upper == 3, "audit_pos_upper", "clamp_hit_pos_upper != 3");
  check(s.both_hit_hi == 1, "audit_both_hi", "both hit_hi != 1");
  check(s.identity_ok, "audit_identity", "identity should hold: " + s.message);
  check(!s.audit_truncated && s.audit_overflow_tokens == 0, "audit_no_overflow", "unexpected overflow flag");

  // 5 tokens declared, the buffer holds 4: truncated, and only the resident rows are scanned.
  const SteerAuditSummary o =
      strata::steer::aggregate_audit(units, 3, slots.data(), 5, strata::steer::kMaxUnits, 4);
  check(o.audit_truncated && o.audit_overflow_tokens == 1, "audit_overflow",
        "5 tokens into a 4-token buffer must set truncated + overflow 1");
  check(o.samples == 12, "audit_overflow_samples", "only 4 rows may be scanned");

  // A unit without a legal clamp side must be reported, not silently counted.
  units[2].clamp_lo = -inf;
  units[2].clamp_hi = inf;
  const SteerAuditSummary bad =
      strata::steer::aggregate_audit(units, 3, slots.data(), 4, strata::steer::kMaxUnits, 4);
  check(!bad.identity_ok && !bad.message.empty(), "audit_bad_side",
        "a unit with no clamp side must fail the roll-up");
}

}  // namespace

int main() {
  const std::vector<ParseCase> cases = build_cases();
  for (const ParseCase& c : cases) {
    const ParseResult r = strata::steer::parse_steer_line(c.line);
    char detail[512];
    std::snprintf(detail, sizeof(detail), "expected_ok=%d expected_code=%d got_ok=%d got_code=%d message=%s",
                  c.expect_ok ? 1 : 0, c.expect_code, r.ok ? 1 : 0, r.code, r.message.c_str());
    check(r.ok == c.expect_ok && r.code == c.expect_code, c.name, detail);
  }

  check_canonical_details();
  check_single_stream_weights();
  check_error_serialization();
  check_clamp_side();
  check_audit_rollup();

  if (g_failures != 0) {
    std::printf("STEER_PROTOCOL_TEST_FAIL_TOTAL failures=%d n=%d\n", g_failures, g_checks);
    return 1;
  }
  std::printf("STEER_PROTOCOL_TEST_PASS n=%d\n", g_checks);
  return 0;
}
