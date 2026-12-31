// Host-only convergence polish and contraction-gated early-exit policy.
// Host-only code with no mutable global/TLS state and no environment reads.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace recycle_gate {

enum class Cls {
  Hold = 0,
  Probe = 1,
  Pass2Stop = 2,
  Pass3Wait = 3,
  Pass3Stop = 4,
};

inline const char* clsName(Cls c) {
  switch (c) {
    case Cls::Hold: return "HOLD";
    case Cls::Probe: return "PROBE";
    case Cls::Pass2Stop: return "PASS2_STOP";
    case Cls::Pass3Wait: return "PASS3_WAIT";
    case Cls::Pass3Stop: return "PASS3_STOP";
  }
  return "HOLD";
}

struct Config {
  bool on = false;
  bool probe = false;
  bool polish = false;
  double tau2 = 0.0;
  double rhoMax = 0.0;
  double tau3 = 0.0;
  double chainMult = 1.0;
  int minPass = 2;
  bool minPassSet = false;

  bool active() const { return on || polish; }
  bool breaksEarly(double recycleTolerance) const { return recycleTolerance > 0.0 && !(polish || on); }
};

struct State {
  Cls cls = Cls::Hold;
  int polishAt = -1;
  double d1 = -1.0;
  double d2 = -1.0;
  double d3 = -1.0;
  double rho2 = -1.0;
  double d2ChainMax = -1.0;
  double d3ChainMax = -1.0;
};

struct ChainSpan {
  int chainId = 0;
  int begin = 0;
  int end = 0;
};

inline bool parseStrictDouble(const char* s, double& out) {
  if (!s || !*s) return false;
  if (std::isspace((unsigned char)s[0])) return false;
  if (std::strchr(s, 'x') || std::strchr(s, 'X')) return false;
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (end == s || !end || *end != '\0' || !std::isfinite(v)) return false;
  if (v == 0.0 && std::signbit(v)) return false;
  out = v;
  return true;
}

inline bool parse(const char* arg, Config& cfg, std::string& err) {
  if (!arg || !*arg) {
    err = "--recycle-gate requires probe or <tau2>:<rhoMax>[:<tau3>]";
    return false;
  }
  Config next = cfg;
  next.on = false;
  next.probe = false;
  next.tau2 = 0.0;
  next.rhoMax = 0.0;
  next.tau3 = 0.0;
  next.chainMult = 1.0;
  if (!std::strcmp(arg, "probe")) {
    next.on = true;
    next.probe = true;
    cfg = next;
    return true;
  }
  std::vector<std::string> parts;
  const char* p = arg;
  while (true) {
    const char* c = std::strchr(p, ':');
    if (!c) {
      parts.emplace_back(p);
      break;
    }
    parts.emplace_back(p, (size_t)(c - p));
    p = c + 1;
  }
  if (parts.size() == 4) {
    err = "--recycle-gate: chainMult is not wired in v1; use probe or <tau2>:<rhoMax>[:<tau3>]";
    return false;
  }
  if (parts.size() < 2 || parts.size() > 3) {
    err = "--recycle-gate expects probe or <tau2>:<rhoMax>[:<tau3>]";
    return false;
  }
  if (parts.back().empty()) {
    err = "--recycle-gate: trailing empty field is not allowed";
    return false;
  }
  double tau2 = 0.0, rhoMax = 0.0, tau3 = 0.0;
  if (!parseStrictDouble(parts[0].c_str(), tau2) || tau2 <= 0.0) {
    err = "--recycle-gate: tau2 must be a finite positive number";
    return false;
  }
  if (!parseStrictDouble(parts[1].c_str(), rhoMax) || rhoMax <= 0.0 || rhoMax > 1.0) {
    err = "--recycle-gate: rhoMax must be in (0, 1]";
    return false;
  }
  if (parts.size() == 3) {
    if (!parseStrictDouble(parts[2].c_str(), tau3) || tau3 < 0.0) {
      err = "--recycle-gate: tau3 must be a finite non-negative number";
      return false;
    }
  }
  next.on = true;
  next.probe = false;
  next.tau2 = tau2;
  next.rhoMax = rhoMax;
  next.tau3 = tau3;
  next.chainMult = 1.0;
  cfg = next;
  return true;
}

inline bool classifyPass2(const Config& cfg, State& st, double d1, double d2, double d2ChainMax,
                          bool drawn, int pass, int lastPass) {
  st.d1 = d1;
  st.d2 = d2;
  st.d2ChainMax = d2ChainMax;
  st.rho2 = (std::isfinite(d1) && std::isfinite(d2) && d1 > 0.0 && d2 >= 0.0) ? (d2 / d1) : 1e9;
  if (cfg.probe) {
    st.cls = Cls::Probe;
    return false;
  }
  if (!drawn || !std::isfinite(d1) || !std::isfinite(d2) || d1 <= 0.0 || d2 < 0.0) {
    st.cls = Cls::Hold;
    return false;
  }
  const bool chainOk2 = (d2ChainMax < 0.0) || (std::isfinite(d2ChainMax) && d2ChainMax < cfg.tau2 * cfg.chainMult);
  if (d2 < cfg.tau2 && st.rho2 <= cfg.rhoMax && chainOk2 && pass < lastPass) {
    st.cls = Cls::Pass2Stop;
    st.polishAt = pass + 1;
    return false;
  }
  if (cfg.tau3 > 0.0 && st.rho2 <= cfg.rhoMax && chainOk2 && pass + 1 < lastPass) {
    st.cls = Cls::Pass3Wait;
    return false;
  }
  st.cls = Cls::Hold;
  return false;
}

inline bool classifyPass3(const Config& cfg, State& st, double d3, double d3ChainMax,
                          bool drawn, int pass, int lastPass) {
  st.d3 = d3;
  st.d3ChainMax = d3ChainMax;
  if (st.cls != Cls::Pass3Wait || !drawn || !std::isfinite(d3) || d3 < 0.0) {
    if (st.cls == Cls::Pass3Wait) st.cls = Cls::Hold;
    return false;
  }
  const bool chainOk3 = (d3ChainMax < 0.0) || (std::isfinite(d3ChainMax) && d3ChainMax < cfg.tau3 * cfg.chainMult);
  if (d3 < cfg.tau3 && chainOk3 && pass < lastPass) {
    st.cls = Cls::Pass3Stop;
    st.polishAt = pass + 1;
    return false;
  }
  st.cls = Cls::Hold;
  return false;
}

inline bool wantStop(const State& st, int pass) {
  return st.polishAt >= 0 && pass == st.polishAt;
}

inline std::vector<ChainSpan> buildChainSpans(const int* asymId, int n) {
  std::vector<ChainSpan> spans;
  if (!asymId || n <= 0) return spans;
  int start = 0;
  for (int i = 1; i <= n; ++i) {
    if (i == n || asymId[i] != asymId[start]) {
      spans.push_back({asymId[start], start, i});
      start = i;
    }
  }
  return spans;
}

} // namespace recycle_gate
