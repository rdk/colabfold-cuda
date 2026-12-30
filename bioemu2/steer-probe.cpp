// cpp/bioemu2/src/steer.h on the host, as JSON, for tools/check-native-bioemu2-steering.mjs to hold to
// shared/bioemu2/potentials.js and sampler.js (and to af3-any-model's recorded run):
//
//   steer-probe potentials <topology dump>                 every default potential's energy and gradient, one-hot
//                                                          weights, on the dump's frames at its recorded times
//   steer-probe sample <steering dump> <topology dump>     edm_gd and edm_fk on the dump's toy denoiser and draws
//   steer-probe specs <potentials.yaml>                    the file's potentials and their parameters over t
//   steer-probe bench <topology dump> [--shrink=<f>]       each potential's gradient, timed (the frame scaled by f: a
//                                                          collapsed early estimate, where the overlap sums are dense)
//   steer-probe toy <topology dump> <steps> [--compact]    a whole steered run on the toy denoiser (--compact: it
//                                                          returns the reference outright at every sigma)
//
// The tables are the dump's own host tables (tools/oracle/dump_bioemu2_topology.py), as the JavaScript checks read
// them, so a difference is in the potentials or the sampler and never in a table. Built with the featuriser's flags
// (g++ -std=c++17 -O2 -ffp-contract=off).
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <iostream>
#include <limits>
#include <random>

#include "../cpp/featurise/json.h"
#include "../cpp/bioemu2/src/potentials_yaml.h"

using namespace be2steer;

static std::string readAll(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot read " + path);
  std::string s;
  char buf[1 << 16];
  size_t n;
  while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
  fclose(f);
  return s;
}
// (Python's json writes NaN and Infinity, which JSON does not have: null here, as the JavaScript checks read them)
static lf::Json load(const std::string& path) {
  std::string t = readAll(path), out;
  out.reserve(t.size());
  bool inString = false;
  for (size_t i = 0; i < t.size();) {
    if (inString) {
      const char c = t[i++];
      out += c;
      if (c == '\\' && i < t.size()) out += t[i++];
      else if (c == '"') inString = false;
      continue;
    }
    if (t[i] == '"') {
      inString = true;
      out += t[i++];
    } else if (!t.compare(i, 3, "NaN")) { out += "null"; i += 3; }
    else if (!t.compare(i, 9, "-Infinity")) { out += "null"; i += 9; }
    else if (!t.compare(i, 8, "Infinity")) { out += "null"; i += 8; }
    else out += t[i++];
  }
  return lf::JsonReader(out).parse();
}
static double num(const lf::Json& v) {
  if (v.kind == lf::Json::Bool) return v.b ? 1 : 0;
  if (v.kind == lf::Json::Null) return std::numeric_limits<double>::quiet_NaN();
  if (v.kind != lf::Json::Number) throw std::runtime_error("expected numeric JSON value");
  return v.n;
}
static std::vector<double> flat(const lf::Json& v) {
  std::vector<double> out;
  std::function<void(const lf::Json&)> walk = [&](const lf::Json& x) {
    if (x.kind == lf::Json::Array) for (auto& y : x.a) walk(y); else out.push_back(num(x));
  };
  walk(v);
  return out;
}
static int toIntChecked(double x, const char* what) {
  if (!std::isfinite(x) || x < (double)INT_MIN || x > (double)INT_MAX || std::trunc(x) != x)
    throw std::runtime_error(std::string(what) + " must contain finite integer values");
  return (int)x;
}
static long long toLLChecked(double x, const char* what) {
  constexpr double kMaxExact = 9007199254740992.0;  // 2^53 exact double integer range
  if (!std::isfinite(x) || x < -kMaxExact || x > kMaxExact || std::trunc(x) != x)
    throw std::runtime_error(std::string(what) + " must contain finite integer values");
  return (long long)x;
}
static std::vector<int> ints(const std::vector<double>& v, const char* what = "integer array") {
  std::vector<int> out;
  out.reserve(v.size());
  for (double x : v) out.push_back(toIntChecked(x, what));
  return out;
}

static const lf::Json& reqKey(const lf::Json& obj, const char* k) {
  if (!obj.isObject()) throw std::runtime_error(std::string("expected JSON object for key ") + k);
  const lf::Json* v = obj.get(k);
  if (!v) throw std::runtime_error(std::string("missing key ") + k);
  return *v;
}
static const lf::Json& reqObj(const lf::Json& obj, const char* k) {
  const lf::Json& v = reqKey(obj, k);
  if (!v.isObject()) throw std::runtime_error(std::string("key ") + k + " must be an object");
  return v;
}
static const lf::Json& reqArr(const lf::Json& obj, const char* k) {
  const lf::Json& v = reqKey(obj, k);
  if (!v.isArray()) throw std::runtime_error(std::string("key ") + k + " must be an array");
  return v;
}
static double reqNum(const lf::Json& obj, const char* k) {
  const lf::Json& v = reqKey(obj, k);
  if (!v.isNumber() || !std::isfinite(v.n)) throw std::runtime_error(std::string("key ") + k + " must be a finite number");
  return v.n;
}
static int parsePositiveInt(const char* s, const char* what) {
  if (!s || !*s) throw std::runtime_error(std::string(what) + " must be a positive integer");
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(s, &end, 10);
  if (errno != 0 || !end || *end != '\0' || v <= 0 || v > INT_MAX)
    throw std::runtime_error(std::string(what) + " must be a positive integer, not '" + s + "'");
  return (int)v;
}

// the dump's host tables (hostTables applied for the default potentials, as the dump records them)
static Tables hostFromDump(const lf::Json& host) {
  if (!host.isObject()) throw std::runtime_error("steer.host must be an object");
  auto F = [&](const char* k) { return flat(reqKey(host, k)); };
  auto rowsOf = [&](const char* k) {
    const lf::Json& arr = reqArr(host, k);
    std::vector<std::vector<int>> out;
    for (auto& r : arr.a) out.push_back(ints(flat(r), k));
    return out;
  };
  Tables t;
  t.pad = ints(F("atom_pad_mask"), "atom_pad_mask");
  t.nPad = (int)t.pad.size();
  t.chain = ints(F("atom_chain_id"), "atom_chain_id");
  t.radius = F("atom_vdw_radius");
  t.chainSizes = ints(F("chain_sizes"), "chain_sizes");
  if ((int)t.chain.size() != t.nPad) throw std::runtime_error("atom_chain_id length must equal atom_pad_mask length");
  if ((int)t.radius.size() != t.nPad) throw std::runtime_error("atom_vdw_radius length must equal atom_pad_mask length");
  auto sp = rowsOf("symmetric_chain_pairs");
  if (sp.size() == 2) {
    if (sp[0].size() != sp[1].size()) throw std::runtime_error("symmetric_chain_pairs rows must have equal length");
    t.pairA = sp[0]; t.pairB = sp[1];
  } else if (!sp.empty()) {
    throw std::runtime_error("symmetric_chain_pairs must have 0 or 2 rows");
  }
  t.interMask = ints(F("interchain_steric_atom_mask"), "interchain_steric_atom_mask");
  t.polyMask = ints(F("polymer_steric_atom_mask"), "polymer_steric_atom_mask");
  if ((int)t.interMask.size() != t.nPad) throw std::runtime_error("interchain_steric_atom_mask length must equal atom_pad_mask length");
  if ((int)t.polyMask.size() != t.nPad) throw std::runtime_error("polymer_steric_atom_mask length must equal atom_pad_mask length");
  for (double k : F("interchain_bonded_pair_key")) t.interKeys.insert(toLLChecked(k, "interchain_bonded_pair_key"));
  for (double k : F("polymer_bonded_pair_key")) t.polyKeys.insert(toLLChecked(k, "polymer_bonded_pair_key"));
  auto cl = rowsOf("polymer_local_clash_index");
  if (cl.size() != 2 || cl[0].size() != cl[1].size()) throw std::runtime_error("polymer_local_clash_index must have 2 equal rows");
  t.clashI = cl[0]; t.clashJ = cl[1];
  auto bi = rowsOf("bond_index");
  if (bi.size() != 2 || bi[0].size() != bi[1].size()) throw std::runtime_error("bond_index must have 2 equal rows");
  t.bondI = bi[0]; t.bondJ = bi[1];
  auto ai = rowsOf("angle_index");
  if (ai.size() != 3 || ai[0].size() != ai[1].size() || ai[0].size() != ai[2].size())
    throw std::runtime_error("angle_index must have 3 equal rows");
  t.angleI = ai[0]; t.angleJ = ai[1]; t.angleC = ai[2];
  auto rb = rowsOf("rdkit_bounds_index");
  if (rb.size() == 2) {
    if (rb[0].size() != rb[1].size()) throw std::runtime_error("rdkit_bounds_index rows must have equal length");
    t.rbI = rb[0]; t.rbJ = rb[1];
  } else if (!rb.empty()) {
    throw std::runtime_error("rdkit_bounds_index must have 0 or 2 rows");
  }
  t.rbBond = ints(F("rdkit_bounds_bond_mask"), "rdkit_bounds_bond_mask");
  t.rbAngle = ints(F("rdkit_bounds_angle_mask"), "rdkit_bounds_angle_mask");
  t.rbUpper = F("rdkit_upper_bounds"); t.rbLower = F("rdkit_lower_bounds");
  auto quads = [&](const char* k) {
    std::vector<std::array<int, 4>> out;
    auto r = rowsOf(k);
    if (r.size() == 4) {
      const size_t n = r[0].size();
      if (r[1].size() != n || r[2].size() != n || r[3].size() != n)
        throw std::runtime_error(std::string(k) + " rows must have equal length");
      for (size_t c = 0; c < n; ++c) out.push_back({r[0][c], r[1][c], r[2][c], r[3][c]});
    } else if (!r.empty()) {
      throw std::runtime_error(std::string(k) + " must have 0 or 4 rows");
    }
    return out;
  };
  t.chiral = quads("chiral_atom_index"); t.chiralOri = ints(F("chiral_atom_orientations"), "chiral_atom_orientations");
  t.stereo = quads("stereo_bond_index"); t.stereoOri = ints(F("stereo_bond_orientations"), "stereo_bond_orientations");
  t.planarImp = quads("planar_improper_index");
  t.bondLower[8] = F("bond_lower.8"); t.bondUpper[8] = F("bond_upper.8");
  t.angleLower[9] = F("angle_lower.9"); t.angleUpper[9] = F("angle_upper.9");
  if (t.bondLower[8].size() < t.bondI.size() || t.bondUpper[8].size() < t.bondI.size())
    throw std::runtime_error("bond_lower.8 and bond_upper.8 must be at least as long as bond_index");
  if (t.angleLower[9].size() < t.angleI.size() || t.angleUpper[9].size() < t.angleI.size())
    throw std::runtime_error("angle_lower.9 and angle_upper.9 must be at least as long as angle_index");
  if (t.rbBond.size() < t.rbI.size() || t.rbAngle.size() < t.rbI.size() ||
      t.rbUpper.size() < t.rbI.size() || t.rbLower.size() < t.rbI.size())
    throw std::runtime_error("rdkit_bounds_* arrays must be at least as long as rdkit_bounds_index");
  if (t.chiralOri.size() < t.chiral.size())
    throw std::runtime_error("chiral_atom_orientations must be at least as long as chiral_atom_index");
  if (t.stereoOri.size() < t.stereo.size())
    throw std::runtime_error("stereo_bond_orientations must be at least as long as stereo_bond_index");
  auto checkAtomIdx = [&](const std::vector<int>& v, const char* what) {
    for (int idx : v) {
      if (idx < 0 || idx >= t.nPad)
        throw std::runtime_error(std::string(what) + " atom index out of range [0, nPad)");
    }
  };
  auto checkQuadIdx = [&](const std::vector<std::array<int, 4>>& q, const char* what) {
    for (const auto& quad : q) {
      for (int idx : quad) {
        if (idx < 0 || idx >= t.nPad)
          throw std::runtime_error(std::string(what) + " atom index out of range [0, nPad)");
      }
    }
  };
  checkAtomIdx(t.clashI, "polymer_local_clash_index");
  checkAtomIdx(t.clashJ, "polymer_local_clash_index");
  checkAtomIdx(t.bondI, "bond_index");
  checkAtomIdx(t.bondJ, "bond_index");
  checkAtomIdx(t.angleI, "angle_index");
  checkAtomIdx(t.angleJ, "angle_index");
  checkAtomIdx(t.angleC, "angle_index");
  checkAtomIdx(t.rbI, "rdkit_bounds_index");
  checkAtomIdx(t.rbJ, "rdkit_bounds_index");
  checkQuadIdx(t.chiral, "chiral_atom_index");
  checkQuadIdx(t.stereo, "stereo_bond_index");
  checkQuadIdx(t.planarImp, "planar_improper_index");
  exclusions(t);
  return t;
}

static std::string formatJsonNumber(double v) {
  if (!std::isfinite(v)) return "null";
  char buf[40];
  snprintf(buf, sizeof buf, "%.17g", v);
  return buf;
}
static void printJsonNumber(double v) {
  std::cout << formatJsonNumber(v);
}
static std::string escapeJsonString(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          snprintf(buf, sizeof buf, "\\u%04x", (unsigned)c);
          out += buf;
        } else {
          out += (char)c;
        }
        break;
    }
  }
  return out;
}

static void printArray(const std::vector<double>& v) {
  std::cout << "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) std::cout << ",";
    printJsonNumber(v[i]);
  }
  std::cout << "]";
}

int main(int argc0, char** argv0) {
  try {
    // the flags out of the command (bench's --shrink=<factor>, toy's --compact), the words left as argv
    double shrink = 0;
    bool compact = false;
    std::vector<char*> words = {argv0[0]};
    for (int i = 1; i < argc0; ++i) {
      const std::string a = argv0[i];
      if (a.compare(0, 9, "--shrink=") == 0) {
        char* end = nullptr;
        shrink = strtod(a.c_str() + 9, &end);
        if (a.size() == 9 || *end || !std::isfinite(shrink) || !(shrink > 0))
          throw std::runtime_error("--shrink= takes a positive finite factor, not '" + a.substr(9) + "'");
      } else if (a == "--compact") compact = true;
      else if (a.compare(0, 2, "--") == 0) throw std::runtime_error("unknown flag " + a + " (--shrink=<factor>, --compact)");
      else words.push_back(argv0[i]);
    }
    const int argc = (int)words.size();
    char** argv = words.data();
    std::string what = argc > 1 ? argv[1] : "";
    if (shrink > 0 && what != "bench") throw std::runtime_error("--shrink is bench's");
    if (compact && what != "toy") throw std::runtime_error("--compact is toy's");
    if (what == "potentials" && argc == 3) {
      lf::Json dump = load(argv[2]);
      const lf::Json& steer = reqObj(dump, "steer");
      Tables t = hostFromDump(reqObj(steer, "host"));
      const auto specs = defaultSpecs();
      std::vector<std::vector<double>> frames;
      for (auto& f : reqArr(dump, "coords").a) {
        auto coords = flat(f);
        if (coords.size() < (size_t)t.nPad * 3) throw std::runtime_error("coords frame shorter than 3 * nPad");
        frames.push_back(std::move(coords));
      }
      std::cout << "{\"times\":[";
      bool first = true;
      for (auto& at : reqArr(steer, "times").a) {
        const double tt = reqNum(at, "t");
        StepParams p = stepParameters(tt, specs);
        std::cout << (first ? "" : ",") << "{\"t\":" << tt << ",\"interval\":[";
        auto iv = guidanceInterval(tt, specs);
        for (size_t i = 0; i < iv.size(); ++i) std::cout << (i ? "," : "") << iv[i];
        std::cout << "],\"energies\":[";
        std::string grads = "";
        for (size_t i = 0; i < specs.size(); ++i) {
          std::vector<double> e;
          std::cout << (i ? "," : "") << "[";
          for (size_t f = 0; f < frames.size(); ++f) {
            std::vector<double> grad(frames[f].size(), 0.0), w(specs.size(), 0.0);
            w[i] = 1;
            double v = energies(frames[f].data(), t, p, specs, grad.data(), &w)[i];
            std::cout << (f ? "," : "");
            printJsonNumber(v);
            grads += (f || i ? "," : "");
            std::string g = "[";
            for (size_t k = 0; k < grad.size(); ++k) { g += (k ? "," : ""); g += formatJsonNumber(grad[k]); }
            grads += g + "]";
          }
          std::cout << "]";
        }
        std::cout << "],\"grads\":[" << grads << "]}";
        first = false;
      }
      std::cout << "]}\n";
      return 0;
    }
    if (what == "sample" && argc == 4) {
      lf::Json dump = load(argv[2]);
      lf::Json topo = load(argv[3]);
      Tables t = hostFromDump(reqObj(reqObj(topo, "steer"), "host"));
      std::vector<double> mask(t.pad.begin(), t.pad.end());
      const double pNum = reqNum(dump, "particles"), sNum = reqNum(dump, "steps");
      if (!(pNum >= 1.0 && pNum <= (double)INT_MAX) || !(sNum >= 1.0 && sNum <= (double)INT_MAX))
        throw std::runtime_error("particles and steps must be positive integers");
      const int P = (int)pNum, steps = (int)sNum;
      const lf::Json* gd = dump.get("gd_steps");
      if (gd && !gd->isNull() && (!gd->isNumber() || !std::isfinite(gd->n) || gd->n < 0 || gd->n > (double)INT_MAX))
        throw std::runtime_error("gd_steps must be a non-negative finite number");
      const std::vector<double> ref = flat(reqKey(dump, "ref"));
      if (ref.size() < (size_t)t.nPad * 3) throw std::runtime_error("ref shorter than 3 * nPad");
      const lf::Json& D = reqObj(dump, "draws");
      const lf::Json& x0Arr = reqArr(D, "x0");
      const lf::Json& rotArr = reqArr(D, "rot");
      const lf::Json& transArr = reqArr(D, "trans");
      const lf::Json& epsArr = reqArr(D, "eps");
      const lf::Json& uniArr = reqArr(D, "uniform");
      Draws draws;
      draws.x0 = [&] {
        Particles x;
        for (auto& p : x0Arr.a) {
          auto v = flat(p);
          if (v.size() > ref.size() || v.size() < (size_t)t.nPad * 3)
            throw std::runtime_error("draws.x0 particle length mismatch");
          x.push_back(std::move(v));
        }
        if ((int)x.size() != P) throw std::runtime_error("draws.x0 particle count mismatch");
        return x;
      };
      draws.step = [&](int k, std::vector<std::array<double, 9>>& rot, std::vector<std::array<double, 3>>& trans, Particles& eps) {
        rot.clear(); trans.clear(); eps.clear();
        if (k < 0 || (size_t)k >= rotArr.a.size() || !rotArr.a[(size_t)k].isArray())
          throw std::runtime_error("draws.rot missing step " + std::to_string(k));
        if (k < 0 || (size_t)k >= transArr.a.size() || !transArr.a[(size_t)k].isArray())
          throw std::runtime_error("draws.trans missing step " + std::to_string(k));
        if (k < 0 || (size_t)k >= epsArr.a.size() || !epsArr.a[(size_t)k].isArray())
          throw std::runtime_error("draws.eps missing step " + std::to_string(k));
        for (auto& r : rotArr.a[(size_t)k].a) {
          auto v = flat(r);
          if (v.size() != 9)
            throw std::runtime_error("draws.rot entry must have 9 elements, got " + std::to_string(v.size()));
          std::array<double, 9> a;
          std::copy(v.begin(), v.end(), a.begin());
          rot.push_back(a);
        }
        for (auto& r : transArr.a[(size_t)k].a) {
          auto v = flat(r);
          if (v.size() != 3)
            throw std::runtime_error("draws.trans entry must have 3 elements, got " + std::to_string(v.size()));
          trans.push_back({v[0], v[1], v[2]});
        }
        for (auto& e : epsArr.a[(size_t)k].a) {
          auto v = flat(e);
          if (v.size() < (size_t)t.nPad * 3) throw std::runtime_error("draws.eps entry shorter than 3 * nPad");
          eps.push_back(std::move(v));
        }
        if ((int)rot.size() != P || (int)trans.size() != P || (int)eps.size() != P)
          throw std::runtime_error("draws.step particle count mismatch at step " + std::to_string(k));
      };
      draws.uniform = [&](int k, int groups) {
        if (k < 0 || (size_t)k >= uniArr.a.size())
          throw std::runtime_error("draws.uniform missing step " + std::to_string(k));
        auto u = flat(uniArr.a[(size_t)k]);
        if (groups < 0 || u.size() < (size_t)groups)
          throw std::runtime_error("draws.uniform step " + std::to_string(k) + " shorter than groups");
        return u;
      };
      const double SD = 16;
      Denoise toy = [&](const Particles& x, double sigma, const Particles*) {
        const double c = (SD * SD) / (sigma * sigma + SD * SD);
        Particles out(x.size());
        for (size_t p = 0; p < x.size(); ++p) {
          out[p].resize(x[p].size());
          for (size_t i = 0; i < x[p].size(); ++i) out[p][i] = c * x[p][i] + (1 - c) * ref[i];
        }
        return out;
      };
      std::cout << "{";
      bool first = true;
      for (auto [name, interval] : {std::pair<const char*, int>{"edm_gd", 0}, {"edm_fk", 3}}) {
        SteerSettings o;
        o.steps = steps; o.stepScale = 1.5; o.resamplingInterval = interval; o.gdSteps = (gd && !gd->isNull()) ? (int)gd->n : 20;
        std::vector<TraceRow> trace;
        Particles x = steeredSample(toy, t, mask, P, draws, o, defaultSpecs(), nullptr, &trace);
        std::cout << (first ? "" : ",") << "\"" << name << "\":{\"x\":[";
        for (int p = 0; p < P; ++p) { std::cout << (p ? "," : ""); printArray(x[p]); }
        std::cout << "],\"idx\":[";
        for (size_t k = 0; k < trace.size(); ++k) {
          std::cout << (k ? "," : "") << "[";
          for (size_t i = 0; i < trace[k].idx.size(); ++i) std::cout << (i ? "," : "") << trace[k].idx[i];
          std::cout << "]";
        }
        std::cout << "]}";
        first = false;
      }
      // edm_fkc: the toy denoiser's vector-Jacobian product, written out (check-bioemu2-steering.js's)
      DenoiseGrad withGrad = [&](const Particles& x, double sigma, const Particles*, double tHat) {
        DenoisedGrad r;
        r.den = toy(x, sigma, nullptr);
        const StepParams prm = stepParameters(tHat, defaultSpecs());
        const double c = (SD * SD) / (sigma * sigma + SD * SD), dc = (-2 * sigma * SD * SD) / std::pow(sigma * sigma + SD * SD, 2);
        const std::vector<double> ones(defaultSpecs().size(), 1.0);
        for (size_t p = 0; p < r.den.size(); ++p) {
          std::vector<double> gD(r.den[p].size(), 0.0);
          auto e = energies(r.den[p].data(), t, prm, defaultSpecs(), gD.data(), &ones);
          double sum = 0; for (double v : e) sum = sum + v;
          r.u += sum;
          std::vector<double> gx(gD.size());
          for (size_t i = 0; i < gD.size(); ++i) gx[i] = gD[i] * c;
          r.gx.push_back(gx);
          double sg = 0;
          for (size_t i = 0; i < gD.size(); ++i) sg += gD[i] * dc * (x[p][i] - ref[i]);
          r.gs.push_back(sg);
        }
        return r;
      };
      FkcSettings fo; fo.steps = steps;
      int nonFinite = -1;
      Particles x = fkcSample(withGrad, t, mask, P, draws, fo, defaultSpecs(), nullptr, nullptr, &nonFinite);
      std::cout << ",\"edm_fkc\":{\"bad\":" << nonFinite << ",\"x\":[";
      for (int p = 0; p < P; ++p) { std::cout << (p ? "," : ""); printArray(x[p]); }
      std::cout << "]}}\n";
      return 0;
    }
    if (what == "bench" && argc == 3) {          // (each potential's gradient, timed: where the host's time goes)
      lf::Json dump = load(argv[2]);
      Tables t = hostFromDump(reqObj(reqObj(dump, "steer"), "host"));
      const auto specs = defaultSpecs();
      const lf::Json& coords = reqArr(dump, "coords");
      if (coords.a.empty()) throw std::runtime_error("coords is empty");
      std::vector<double> x = flat(coords.a[0]);
      if (x.size() < (size_t)t.nPad * 3) throw std::runtime_error("coords[0] shorter than 3 * nPad");
      // (a denoised estimate early in sampling is a COLLAPSED molecule: the sample shrunk toward its centre, which is
      // where the overlap sums are dense)
      if (shrink > 0) for (auto& v : x) v *= shrink;
      StepParams p = stepParameters(0.9, specs);
      for (size_t i = 0; i < specs.size(); ++i) {
        std::vector<double> w(specs.size(), 0.0), grad(x.size());
        w[i] = 1;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 200; ++r) energies(x.data(), t, p, specs, grad.data(), &w, true);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
        printf("%-32s %8.1f us a gradient\n", specs[i].kind.c_str(), us);
      }
      return 0;
    }
    if (what == "toy" && argc == 4) {            // (a whole steered run on the toy denoiser, random draws: its cost)
      lf::Json dump = load(argv[2]);
      Tables t = hostFromDump(reqObj(reqObj(dump, "steer"), "host"));
      std::vector<double> mask(t.pad.begin(), t.pad.end());
      const lf::Json& coords = reqArr(dump, "coords");
      if (coords.a.empty()) throw std::runtime_error("coords is empty");
      const std::vector<double> ref = flat(coords.a[0]);
      const int P = 5, n = (int)mask.size();
      if (ref.size() < (size_t)n * 3) throw std::runtime_error("coords[0] shorter than 3 * nPad");
      const int toySteps = parsePositiveInt(argv[3], "steps");
      std::mt19937_64 g(1);
      std::normal_distribution<double> Nd(0, 1);
      Draws draws;
      draws.x0 = [&] { Particles x(P, std::vector<double>(n * 3)); for (auto& v : x) for (auto& a : v) a = Nd(g); return x; };
      draws.step = [&](int, std::vector<std::array<double, 9>>& rot, std::vector<std::array<double, 3>>& trans, Particles& eps) {
        rot.assign(P, {1, 0, 0, 0, 1, 0, 0, 0, 1}); trans.assign(P, {0, 0, 0});
        eps.assign(P, std::vector<double>(n * 3)); for (auto& v : eps) for (auto& a : v) a = Nd(g);
      };
      draws.uniform = [&](int, int groups) { return std::vector<double>(groups, 0.5); };
      Denoise toy = [&](const Particles& x, double sigma, const Particles*) {
        const double c = compact ? 0.0 : 256 / (sigma * sigma + 256);
        Particles out(x.size(), std::vector<double>(n * 3));
        for (size_t p = 0; p < x.size(); ++p) for (int i = 0; i < n * 3; ++i) out[p][i] = c * x[p][i] + (1 - c) * ref[i];
        return out;
      };
      SteerSettings o; o.steps = toySteps; o.stepScale = 1.5;
      auto t0 = std::chrono::steady_clock::now();
      steeredSample(toy, t, mask, P, draws, o, defaultSpecs());
      printf("%d steps, %d particles: %.1f s\n", o.steps, P, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      return 0;
    }
    if (what == "specs" && argc == 3) {
      std::vector<Spec> specs;
      try {
        specs = potentialSpecs(parseSimpleYaml(readAll(argv[2])));
      } catch (const std::exception& e) {
        std::cout << "{\"error\":\"" << escapeJsonString(e.what()) << "\"}\n";
        return 0;
      }
      std::cout << "{\"kinds\":[";
      for (size_t i = 0; i < specs.size(); ++i) std::cout << (i ? "," : "") << "\"" << escapeJsonString(specs[i].kind) << "\"";
      std::cout << "],\"tolerance\":[";
      for (size_t i = 0; i < specs.size(); ++i) {
        std::cout << (i ? "," : "");
        printJsonNumber(specs[i].sigmaTolerance);
      }
      std::cout << "],\"at\":[";
      for (int k = 0; k <= 20; ++k) {
        const double t = k / 20.0;
        StepParams p = stepParameters(t, specs);
        std::cout << (k ? "," : "") << "{\"guidance_weight\":"; printArray(p.guidance);
        std::cout << ",\"resampling_weight\":"; printArray(p.resampling);
        for (auto& name : paramNames()) {
          std::cout << ",\"" << name << "\":[";
          for (size_t i = 0; i < specs.size(); ++i) {
            std::cout << (i ? "," : "");
            printJsonNumber(p.buffers[name][i]);
          }
          std::cout << "]";
        }
        auto iv = guidanceInterval(t, specs);
        std::cout << ",\"interval\":[";
        for (size_t i = 0; i < iv.size(); ++i) std::cout << (i ? "," : "") << iv[i];
        std::cout << "]}";
      }
      std::cout << "]}\n";
      return 0;
    }
    std::cerr << "usage: steer-probe potentials <topology dump> | sample <steering dump> <topology dump> | specs <potentials.yaml>\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
