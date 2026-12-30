// boltz2's `force`: the sampler steered toward a forced contact, transcribed from genuine Boltz-2 2.2.1
// (boltz/model/modules/diffusionv2.py AtomDiffusion.sample and boltz/model/potentials/potentials.py
// Potential.compute_gradient / FlatBottomPotential / ContactPotentital / schedules.py). Included from sampler.cuh
// inside the LF_SAMPLER_OPTIONS_ONLY guard: it uses M, scratch, STREAM and CK.
//
// Each step, after the denoiser and before the Euler update, Boltz runs num_gd_steps (20) plain gradient-descent
// iterations on the DENOISED estimate, taking a potential's term only on every guidance_interval-th iteration (the
// contact term's interval is 4, so 5 of the 20), then adds the accumulated update to the estimate:
//
//   update = 0
//   repeat 20:  if (it % 4 == 0) g = weight * dEnergy/dx, measured at (estimate + update);  update -= g
//   estimate += update
//
// Boltz skips the whole update on the final step (step_idx < num_sampling_steps - 1).
//
// One constraint row is the cartesian product of the two tokens' atoms in ONE union group (constraints.h
// boltz2ForcePairs), and the group is weighed by a softmax, so the force is shared across the product rather than
// applied to any one atom pair. For a 9-atom and a 6-atom residue that is 54 pairs, and with union_lambda 0 at the
// first step each carries a fifty-fourth - which is why Boltz's forced contact is a nudge of about 0.12 Angstrom an
// iteration, not a Angstrom. Reproducing that is the point of this file.
//
// Per group g, exactly as Potential.compute_gradient has it:
//   negExp_p   = exp(-union_lambda * E_p)
//   Z_g        = sum of negExp over the group
//   softmax_p  = negExp_p / Z_g          (0 where Z_g is 0, as Boltz guards it)
//   f_g        = sum of E_p * softmax_p over the group
//   dSoftmax_p = dEnergy_p * softmax_p * (1 + union_lambda * (E_p - f_g))
// and dSoftmax_p is scattered onto the pair's two atoms along +/- the unit vector between them.
//
// E and dEnergy are FlatBottomPotential's, including its negation branch: a NEGATED pair keeps (-inf, threshold], so
// it is penalised above the threshold and pulled together; a non-negated one has its bound swapped into [threshold,
// +inf), so it is penalised below and pushed apart. Boltz sets contact_negation_mask true on every forced pair, so a
// job's maxDistance is the negated case, however the name reads. Both branches are here because Boltz has both.
//
// Schedules over steering_t = 1 - step_idx / num_sampling_steps (linear in step index, NOT in sigma):
//   guidance_weight  PiecewiseStepFunction([0.25, 0.75], [0, 0.5, 1.0])  - 1.0, then 0.5, then 0 over the last quarter
//   union_lambda     ExponentialInterpolation(8 -> 0, alpha -2)          - 0 at the first step, 8 at the last
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
// pxproject.cuh is host-only and carries the dihedral both the guided and the forced-contact
// builds measure, so it comes in whichever switches are set; symcom.cuh is the guidance term's own.
#include "pxproject.cuh"
#if LF_PHYS_GUIDE
#include "symcom.cuh"
#include <memory>
#if LF_FORCE_TRACE
#include <chrono>
#endif
#endif

namespace lf::force {

constexpr int GD_STEPS = 20;          // steering_args["num_gd_steps"]
constexpr int GUIDANCE_INTERVAL = 4;  // ContactPotentital's guidance_interval

struct Pairs {
  std::vector<int> a, b;              // atom slots
  std::vector<float> bound;
  std::vector<int> group;             // contiguous from 0
  std::vector<char> negated;
  int groups = 0;
  bool any = false;
};

inline bool hasNonEmpty(const char* key) { return M.has(key) && M.len(key) > 0; }

// Is a forced constraint present? Read before the sampler builds anything, to keep the captured-graph loop off
// (sampler.cuh's loopPath), since the update runs on the host.
// A batch may come from a featuriser built with different switches. Each
// reader must honor its own opt-in even when the other one enabled this file.
inline bool active() {
  return LF_BOLTZ2_FORCE && (hasNonEmpty("batch.forcePairs") || hasNonEmpty("batch.forcePairThreshold") ||
                             hasNonEmpty("batch.forcePairGroup") || hasNonEmpty("batch.forcePairNegation"));
}

inline size_t batchAtomSlots(const char* what) {
  const double dt = M.meta("batch.tokens"), dd = M.meta("batch.dense");
  if (!std::isfinite(dt) || !std::isfinite(dd) || dt <= 0.0 || dd <= 0.0 ||
      dt != std::floor(dt) || dd != std::floor(dd) ||
      dt > (double)std::numeric_limits<int>::max() || dd > (double)std::numeric_limits<int>::max())
    lfFailJob(std::string(what) + ": invalid batch atom dimensions");
  const size_t tokens = (size_t)dt, dense = (size_t)dd;
  if (tokens > std::numeric_limits<size_t>::max() / dense)
    lfFailJob(std::string(what) + ": batch atom dimensions overflow");
  return tokens * dense;
}

inline const float* liveAtomMask(size_t slots, const char* what) {
  const char* key = nullptr;
  bool binary = true;
  if (M.has("batch.predDenseAtomMask")) key = "batch.predDenseAtomMask";
  else if (M.has("batch.refMask")) key = "batch.refMask";
  else if (M.has("batch.vdwRadius")) { key = "batch.vdwRadius"; binary = false; }
  if (!key) return nullptr;
  if (M.len(key) != slots)
    lfFailJob(std::string(what) + ": atom liveness mask length does not match batch atom slots");
  const float* mask = M.f(key);
  for (size_t sl = 0; sl < slots; ++sl) {
    const float v = mask[sl];
    if (binary ? (v != 0.f && v != 1.f) : (!std::isfinite(v) || v < 0.f))
      lfFailJob(std::string(what) + ": invalid atom liveness mask value");
  }
  return mask;
}

inline bool isLiveSlot(const float* mask, int slot) {
  return slot >= 0 && (!mask || (std::isfinite(mask[(size_t)slot]) && mask[(size_t)slot] > 0.f));
}

inline bool parseIndexFloat(float v, size_t limit, int& out) {
  if (!std::isfinite(v) || v < 0.f || v != std::floor(v)) return false;
  const double dv = (double)v;
  if (dv > (double)std::numeric_limits<int>::max()) return false;
  const size_t idx = (size_t)dv;
  if (idx >= limit) return false;
  out = (int)idx;
  return true;
}

// The forced pairs, built once a job (known by its segment's own id, as in constraints.cuh: a served job reuses the slot).
inline const Pairs& pairs() {
  static const Pairs NONE{};
  if (!active()) return NONE;
  if (!M.has("batch.forcePairs") || !M.has("batch.forcePairThreshold") ||
      !M.has("batch.forcePairGroup") || !M.has("batch.forcePairNegation")) {
    lfFailJob("boltz2 force: missing companion forced-constraint tables");
  }
  static LF_TLS long seen = -1;
  static LF_TLS Pairs held;
  const long id = M.segs[M.at("batch.forcePairs").seg].id;
  if (seen == id) return held;
  seen = -1;          // (a job refused below leaves no half-read table behind)
  held = Pairs{};

  const float* pr = M.f("batch.forcePairs");
  const float* th = M.f("batch.forcePairThreshold");
  const float* gr = M.f("batch.forcePairGroup");
  const float* ng = M.f("batch.forcePairNegation");
  const size_t n = M.len("batch.forcePairThreshold");
  if (n == 0 || M.len("batch.forcePairs") != 2 * n || M.len("batch.forcePairGroup") != n ||
      M.len("batch.forcePairNegation") != n) {
    lfFailJob("boltz2 force: the forced-constraint tables disagree on their length");
  }
  const size_t slots = batchAtomSlots("boltz2 force");
  const float* mask = liveAtomMask(slots, "boltz2 force");
  const size_t groupLimit = std::min(n, (size_t)std::numeric_limits<int>::max());
  for (size_t k = 0; k < n; ++k) {
    int ia = -1, ib = -1, g = -1;
    if (!parseIndexFloat(pr[2 * k], slots, ia) || !parseIndexFloat(pr[2 * k + 1], slots, ib) ||
        ia == ib || !isLiveSlot(mask, ia) || !isLiveSlot(mask, ib) ||
        !parseIndexFloat(gr[k], groupLimit, g) || !std::isfinite(th[k]) || !(th[k] > 0.f) ||
        (ng[k] != 0.f && ng[k] != 1.f)) {
      lfFailJob("boltz2 force: pair " + std::to_string(k) + " has invalid atom slots, group, threshold, or negation");
    }
    held.a.push_back(ia);
    held.b.push_back(ib);
    held.bound.push_back(th[k]);
    held.group.push_back(g);
    held.negated.push_back(ng[k] != 0.f ? 1 : 0);
    held.groups = std::max(held.groups, g + 1);
  }
  held.any = !held.a.empty();
  seen = id;
  printf("boltz2 force: %zu forced atom pair(s) in %d group(s) steered on the denoised estimate (num_gd_steps %d,"
         " interval %d, weight 1.0/0.5/0 and union_lambda 0->8 across the schedule)\n",
         held.a.size(), held.groups, GD_STEPS, GUIDANCE_INTERVAL);
  return held;
}

// PiecewiseStepFunction(thresholds=[0.25, 0.75], values=[0.0, 0.5, 1.0]) - the first threshold t does not exceed
inline double guidanceWeight(double t) { return t > 0.75 ? 1.0 : t > 0.25 ? 0.5 : 0.0; }
// ExponentialInterpolation(start=8, end=0, alpha=-2): start + (end - start) * (exp(alpha t) - 1) / (exp(alpha) - 1)
inline double unionLambda(double t) {
  const double a = -2.0;
  return 8.0 + (0.0 - 8.0) * (std::exp(a * t) - 1.0) / (std::exp(a) - 1.0);
}
// The sampler starts at t=1 and decreases toward t=0. With start=1, end=5 and alpha=-2,
// the first step therefore uses 5 A and later steps approach 1 A.
inline double comBuffer(double t) {
  const double a = -2.0;
  return 1.0 + (5.0 - 1.0) * (std::exp(a * t) - 1.0) / (std::exp(a) - 1.0);
}
inline double steeringT(int step, int steps) { return 1.0 - (double)(step - 1) / (double)steps; }

// 2.0 A is both models' own buffer; --define=LF_PHYS_GUIDE_BUFFER=<A> moves it, for a test that
// needs the term to actually bite on a pair the network already places correctly.
#ifndef LF_PHYS_GUIDE_BUFFER
#define LF_PHYS_GUIDE_BUFFER 2.0
#endif

// ---------------------------------------------------------------- the two models' constants
// Boltz-2's are get_potentials (boltz/model/potentials/potentials.py); Protenix-2's are its
// shipped preset, model_configs["sample_diffusion"]["guidance"] in configs/configs_base.py.
//
// (Read Protenix's preset, not its classes' defaults: ChiralAtomPotential's buffer is 0.34906 there, 0.6155 in the preset, with
// weight 0. The preset is also disabled as shipped: Protenix-2 steers nothing unless asked to.)
//
// mu: Protenix scales every inner step (engine.py: x0 + mu * grad, mu 0.1); Boltz subtracts its gradient as it is.
struct ModelGuidance {
  double connWeight, connBuffer;
  double chiralWeight, chiralBuffer;
  double stereoWeight, stereoBuffer;
  double vdwWeight, vdwBuffer;
  double mu;
  int connInterval, chiralInterval, stereoInterval, vdwInterval;
  bool vdwVina;        // Protenix's Vina energy rather than Boltz's flat bottom
  bool lastStep;       // guides the last step as well (Protenix; Boltz: step_idx < num_sampling_steps - 1)
  bool vdwScheduled;   // Boltz's steric weight falls to 0 past t = 0.4; Protenix's is constant
  bool stereoAtan2;    // Protenix uses a signed atan2 and regularised derivatives
  bool chiralProject;  // project x0 before the gradient updates
  // The component distance bounds. Both models restrain the same RDKit intervals, with their own
  // relative buffers around them, and differ only in the penalty: Boltz's PoseBustersPotential is a
  // FlatBottomPotential (constant force outside the interval), Protenix's PairwiseDistancePotential
  // is quadratic. Protenix's three buffers are all zero in configs_base, so its bounds are the bare
  // intervals; Boltz widens bonds and angles by an eighth and clashes by a tenth.
  double pairWeight, pairBondBuffer, pairAngleBuffer, pairClashBuffer;
  int pairInterval;
  bool pairQuadratic;  // Protenix's quadratic penalty rather than Boltz's flat bottom
  // boltz2's SymmetricChainCOMPotential, the heaviest weight in its set. Its buffer is a schedule
  // rather than a constant (comBuffer below). Protenix's registry has a term of the same shape, but
  // its shipped list is configuration rather than code, so its weight is left at zero here.
  double comWeight;
  int comInterval;
  // boltz2's PlanarBondPotential: two impropers a planar double bond, |phi| held under the buffer.
  double planarWeight, planarBuffer;
  int planarInterval;
};

inline constexpr ModelGuidance BOLTZ2_GUIDANCE = {
    0.15, LF_PHYS_GUIDE_BUFFER, 0.10, 0.52360, 0.05, 0.52360, 0.125, 0.225, 1.0, 1, 1, 1, 5, false, false, true, false, false,
    0.01, 0.125, 0.125, 0.10, 1, false, 0.5, 4, 0.05, 0.26180, 1};
inline constexpr ModelGuidance PROTENIX2_GUIDANCE = {
    0.15, 2.0, 0.00, 0.6155,  0.25, 0.52360, 0.1,   0.225, 0.1, 1, 1, 1, 1, true, true, false, true, true,
    0.5,  0.0,   0.0,   0.0,  1, true,  0.0, 1, 0.00, 0.26180, 1};
static_assert(!BOLTZ2_GUIDANCE.chiralProject && !BOLTZ2_GUIDANCE.vdwVina && BOLTZ2_GUIDANCE.vdwScheduled &&
              !BOLTZ2_GUIDANCE.lastStep && !BOLTZ2_GUIDANCE.stereoAtan2 && BOLTZ2_GUIDANCE.mu == 1.0);
static_assert(PROTENIX2_GUIDANCE.chiralProject && PROTENIX2_GUIDANCE.vdwVina && !PROTENIX2_GUIDANCE.vdwScheduled &&
              PROTENIX2_GUIDANCE.lastStep && PROTENIX2_GUIDANCE.stereoAtan2 &&
              PROTENIX2_GUIDANCE.chiralWeight == 0.0 && PROTENIX2_GUIDANCE.mu == 0.1);
// The tail of each row above, which a positional initialiser makes easy to put in the wrong column.
static_assert(!BOLTZ2_GUIDANCE.pairQuadratic && BOLTZ2_GUIDANCE.pairWeight == 0.01 &&
              BOLTZ2_GUIDANCE.pairBondBuffer == 0.125 && BOLTZ2_GUIDANCE.pairAngleBuffer == 0.125 &&
              BOLTZ2_GUIDANCE.pairClashBuffer == 0.10 && BOLTZ2_GUIDANCE.pairInterval == 1);
static_assert(PROTENIX2_GUIDANCE.pairQuadratic && PROTENIX2_GUIDANCE.pairWeight == 0.5 &&
              PROTENIX2_GUIDANCE.pairBondBuffer == 0.0 && PROTENIX2_GUIDANCE.pairAngleBuffer == 0.0 &&
              PROTENIX2_GUIDANCE.pairClashBuffer == 0.0 && PROTENIX2_GUIDANCE.pairInterval == 1);
static_assert(BOLTZ2_GUIDANCE.comWeight == 0.5 && BOLTZ2_GUIDANCE.comInterval == 4 &&
              BOLTZ2_GUIDANCE.planarWeight == 0.05 && BOLTZ2_GUIDANCE.planarInterval == 1);
static_assert(PROTENIX2_GUIDANCE.comWeight == 0.0 && PROTENIX2_GUIDANCE.planarWeight == 0.0);

// Which model's column to use. The batch says so, because one program folds for either and a
// build switch would have made it use one model's constants for the other.
inline const ModelGuidance& guide() {
#if LF_PHYS_GUIDE
  if (M.has("batch.guidanceModel")) {
    if (M.len("batch.guidanceModel") != 1)
      lfFailJob("physical guidance: batch.guidanceModel must have length 1");
    const float gm = M.f("batch.guidanceModel")[0];
    if (gm == 1.f) return PROTENIX2_GUIDANCE;
    if (gm == 0.f) return BOLTZ2_GUIDANCE;
    lfFailJob("physical guidance: batch.guidanceModel must be 0 or 1");
  }
#endif
  return BOLTZ2_GUIDANCE;
}

// ---------------------------------------------------------------- inter-chain covalent bonds
// boltz/model/potentials/potentials.py ConnectionsPotential and protenix/tfg/potentials.py
// InterchainBondPotential, which agree:
//
//   E = k * max(0, d - BUFFER),  k = 1,  BUFFER = 2.0 A,  weight 0.15, every iteration
//
// No union grouping and no negation, so a pair's gradient is its own: unit vector along the
// pair, scaled by 1 where it is too far apart and 0 where it is not. Boltz keeps only bonds
// across two chains (the featuriser applies that filter; constraints.h interchainBondPairs).

struct Conns { std::vector<int> a, b; bool any = false; };

// ---------------------------------------------------------------- stereocentres
// boltz/model/potentials/potentials.py ChiralAtomPotential and protenix/tfg/potentials.py's of
// the same name. Four atoms a centre and the sign its reference conformer takes; the dihedral is
// held on the side of that sign, no nearer zero than the buffer.
//
//   buffer 0.52360 rad (30 degrees; an ideal centre measures 0.6155), weight 0.10, every iteration
//
// The featuriser measures the sign on refPos with the same quadruple ordering used here, so the
// constraint means "keep the reference handedness" whatever the ordering convention. Boltz indexes
// from RDKit's chiral tags instead, so this is an equivalent constraint, not the same table.
// Protenix projects its own centre-last quadruples before refinement, with zero gradient weight.

struct Chirals {
  std::vector<int> q;
  std::vector<double> sign;
  bool any = false;
#if LF_PHYS_GUIDE
  lf::pxproject::Layout projection;
#endif
};

// ---------------------------------------------------------------- stereo double bonds
// boltz/model/potentials/potentials.py StereoBondPotential and protenix/tfg/potentials.py's of the
// same name, on the ABSOLUTE dihedral across a double bond:
//
//   reference trans -> |phi| held in [pi - buffer, +inf)
//   reference cis   -> |phi| held in (-inf, buffer]
//
// k = 1, buffer 0.52360 rad, Boltz-2's weight 0.05 and Protenix-2's 0.25.
//
// AbsDihedralPotential takes |phi| and flips the gradient where phi was negative, which is the only
// difference from the signed form the chirality term uses.

struct Stereos { std::vector<int> q; std::vector<float> trans; bool any = false; };

// ---------------------------------------------------------------- steric overlap
// boltz/model/potentials/potentials.py VDWOverlapPotential. Protenix's steric term is a different
// function (VinaStericPotential, two Gaussians and a quadratic), so this is Boltz-2's alone.
// Protenix-2's own steric term, VinaStericPotential (protenix/tfg/potentials.py), on the SAME
// pairs and the same threshold as Boltz's: cross-chain, chains a bond joins excluded whole, single-
// atom chains dropped, a pair evaluated only where d < (r_a + r_b) * (1 - buffer). Only the energy
// differs, and it is AutoDock Vina's, on the surface distance s = d - (r_a + r_b):
//
//   g1  = -0.0356 * exp(-(s / 0.5)^2)
//   g2  = -0.00516 * exp(-((s - 3) / 2)^2)
//   rep =  0.840 * s^2   where s < 0
//
// The batch says which model it is (batch.guidanceModel), so one program folds for either; a
// build switch would have made it use Protenix's energy for Boltz-2 as well (PLUMB, 8147025358).
//
// Its energy is discontinuous at the threshold, as Protenix's own is: g1 and g2 are non-zero for
// s > 0, but a pair beyond the threshold is not evaluated at all, so the energy steps there. That
// is Protenix's own behaviour, not a transcription slip.

// (conns() is defined below: the steric term reads it to leave covalently joined chains alone)
inline const Conns& conns();

struct Vdw {
  std::vector<float> radius;          // a dense slot's radius, 0 where it holds no atom
  std::vector<int> chain;             // ...and its compact local chain index, -1 where none
  std::vector<int> extChain;          // sorted distinct external chain IDs for live atoms
  std::vector<int> knownChain;        // sorted distinct non-negative external chain IDs in batch.asymId
  std::vector<char> chainBig;         // a chain holding more than one atom (Boltz drops single ions)
  std::vector<uint64_t> joined;       // sorted sparse pairs (min<<32)|max of local chains a bond joins
  std::vector<int> live;              // the slots that hold an atom
  int chains = 0;                     // compact live chain count (size of extChain)
  double cell = 5.0;                  // the grid's cell, at least the largest bound
  bool any = false;

  int localChain(int extId) const {
    auto it = std::lower_bound(extChain.begin(), extChain.end(), extId);
    return (it != extChain.end() && *it == extId) ? (int)(it - extChain.begin()) : -1;
  }

  // Resolve a float32-encoded external chain ID against knownChain, rejecting out-of-range IDs,
  // missing/inexact IDs, and float32 rounding collisions above 2^24.
  bool resolveFloatChain(float v, int& out) const {
    if (!std::isfinite(v) || v < 0.f || v != std::floor(v) ||
        (double)v > (double)std::numeric_limits<int>::max())
      return false;
    const int target = (int)(double)v;
    auto it = std::lower_bound(knownChain.begin(), knownChain.end(), target);
    if (it == knownChain.end() || *it != target) return false;
    if (it != knownChain.begin() && (float)*(it - 1) == v) return false;
    auto next = it + 1;
    if (next != knownChain.end() && (float)*next == v) return false;
    out = *it;
    return true;
  }

  static uint64_t pairKey(int ca, int cb) {
    const uint32_t lo = (uint32_t)(ca < cb ? ca : cb);
    const uint32_t hi = (uint32_t)(ca < cb ? cb : ca);
    return ((uint64_t)lo << 32) | (uint64_t)hi;
  }

  bool isJoined(int ca, int cb) const {
    return !joined.empty() && std::binary_search(joined.begin(), joined.end(), pairKey(ca, cb));
  }
};

inline bool vdwActive() { return LF_PHYS_GUIDE && M.has("batch.vdwRadius") && M.len("batch.vdwRadius") > 0; }

inline const Vdw& vdw() {
  static const Vdw NONE{};
  if (!vdwActive()) return NONE;
  static LF_TLS long seen = -1;
  static LF_TLS Vdw held;
  const long id = M.segs[M.at("batch.vdwRadius").seg].id;
  if (seen == id) return held;
  seen = -1;
  held = Vdw{};

  const ModelGuidance& G = guide();
  const float* r = M.f("batch.vdwRadius");
  const size_t slots = M.len("batch.vdwRadius");
  const size_t expectedSlots = batchAtomSlots("steric overlap");
  const int dense = (int)M.meta("batch.dense"), tokens = (int)M.meta("batch.tokens");
  if (slots != expectedSlots || slots > (size_t)std::numeric_limits<int>::max())
    lfFailJob("steric overlap: the radii do not match the batch's atom slots");
  const float* mask = liveAtomMask(slots, "steric overlap");
  if (!M.has("batch.asymId") || M.len("batch.asymId") != (size_t)tokens)
    lfFailJob("physical guidance requires a chain assignment for every token");
  const int* asym = M.i("batch.asymId");

  held.knownChain.reserve((size_t)tokens);
  for (int t = 0; t < tokens; ++t) {
    if (asym[t] >= 0 && asym[t] < std::numeric_limits<int>::max())
      held.knownChain.push_back(asym[t]);
  }
  std::sort(held.knownChain.begin(), held.knownChain.end());
  held.knownChain.erase(std::unique(held.knownChain.begin(), held.knownChain.end()), held.knownChain.end());

  held.radius.assign(r, r + slots);
  held.chain.assign(slots, -1);
  double biggest = 0;
  for (size_t sl = 0; sl < slots; ++sl) {
    if (!std::isfinite(held.radius[sl]) || held.radius[sl] < 0.f)
      lfFailJob("steric overlap: invalid atom radius");
    if (!(held.radius[sl] > 0.f) || !isLiveSlot(mask, (int)sl)) {
      held.radius[sl] = 0.f;
      continue;
    }
    const int cid = asym[sl / (size_t)dense];
    if (cid < 0 || cid == std::numeric_limits<int>::max())
      lfFailJob("physical guidance: a live atom has an invalid chain assignment");
    held.chain[sl] = cid;
    held.extChain.push_back(cid);
    held.live.push_back((int)sl);
    biggest = std::max(biggest, (double)held.radius[sl]);
  }
  std::sort(held.extChain.begin(), held.extChain.end());
  held.extChain.erase(std::unique(held.extChain.begin(), held.extChain.end()), held.extChain.end());
  held.chains = (int)held.extChain.size();
  for (int sl : held.live)
    held.chain[(size_t)sl] = held.localChain(held.chain[(size_t)sl]);
  if (held.live.empty() || held.chains <= 1) { seen = id; return held; }   // (one chain: no cross-chain pair)

  held.chainBig.assign((size_t)held.chains, 0);
  int occupied = 0;
  {
    std::vector<int> count((size_t)held.chains, 0);
    for (int sl : held.live) count[(size_t)held.chain[sl]] += 1;
    for (int c = 0; c < held.chains; ++c)
      if (count[(size_t)c] > 1) { held.chainBig[(size_t)c] = 1; ++occupied; }
  }
  if (occupied < 2) { seen = id; return held; }

  // chains a covalent bond joins are left alone, as Boltz leaves them (sparse sorted pair keys)
  const size_t totalPairs = (size_t)occupied * (size_t)(occupied - 1) / 2;
  const Conns& c = conns();
  for (size_t k = 0; k < c.a.size(); ++k) {
    const int ca = (size_t)c.a[k] < slots ? held.chain[(size_t)c.a[k]] : -1;
    const int cb = (size_t)c.b[k] < slots ? held.chain[(size_t)c.b[k]] : -1;
    if (ca < 0 || cb < 0 || ca == cb || !held.chainBig[(size_t)ca] || !held.chainBig[(size_t)cb]) continue;
    held.joined.push_back(Vdw::pairKey(ca, cb));
  }
  std::sort(held.joined.begin(), held.joined.end());
  held.joined.erase(std::unique(held.joined.begin(), held.joined.end()), held.joined.end());
  if (held.joined.size() >= totalPairs) { seen = id; return held; }

  held.cell = std::max(2.0 * biggest * (1.0 - G.vdwBuffer), 1.0);
  held.any = true;
  seen = id;
  printf("steric overlap: %zu atom(s) across %d chains checked for clashes, %s (buffer %.3f, weight %.3f, every %d iterations)\n",
         held.live.size(), occupied, G.vdwVina ? "protenix2's Vina terms" : "boltz2's flat bottom",
         G.vdwBuffer, G.vdwWeight, G.vdwInterval);
  return held;
}

// PiecewiseStepFunction(thresholds=[0.4], values=[0.125, 0.0]): values[0] holds while t <= 0.4 (Boltz advances only on
// t > threshold, schedules.py:35)
inline double vdwWeight(double t) {
  const auto& g = guide();
  return (!g.vdwScheduled || !(t > 0.4)) ? g.vdwWeight : 0.0;
}

#if LF_PHYS_GUIDE
// How much beyond its own bound a pair is still kept in the list below. Wider means a longer list
// and more distances to measure an iteration; narrower means the list is built again more often.
// Measured on a 3090 over 0.5, 1.0, 1.15, 2.0 and 3.0 Angstrom: 0.5 is plainly too tight (it
// rebuilds too often, costing 9% on two chains and 12% on four), and everything from 1.0 up sits
// within a few percent, the best of it between 1.15 and 2.0 on the larger job. This is BioEmu-2's
// own constant, which was chosen over more cases than the two measured here, and it lies inside
// that band. BioEmu-2 also narrows its skin where the atoms are dense (steer.h, lastAvgPerCell);
// this one is fixed, which would be the thing to revisit on a crowded job.
#ifndef LF_STERIC_SKIN
#define LF_STERIC_SKIN 1.15
#endif
static_assert((double)(LF_STERIC_SKIN) >= 0.0, "LF_STERIC_SKIN: a negative skin would drop pairs");

// The cross-chain pairs close enough to matter, held across the inner iterations.
//
// Which pairs are eligible at all - not the same chain, neither chain a lone ion, no covalent bond
// joining the two - does not depend on the coordinates, and the atoms hardly move between
// iterations. So the grid is walked once and those tests are applied once, instead of turning up
// every neighbour twenty times a step and dropping most of them again on `ca == cb`.
//
// The list is built with a skin and made again once the two largest displacements since it was
// built add up to that skin: a pair is closed by two atoms, each moving at most its own distance,
// so until then no pair can have come within its bound unseen.
struct StericList {
  std::vector<int> a, b;      // dense slots, a < b, sorted: a fixed order, so a seed repeats
  std::vector<double> ref;    // where each live atom sat when the list was built, 3 per live atom
  size_t builds = 0;          // how often it had to be built, for the trace
  bool valid = false;
};

struct StericGrid {
  double cs = 1.0;
  int dim[3] = {1, 1, 1};
  size_t cells = 1;
};

inline StericGrid stericGrid(const double lo[3], const double hi[3], double cell, size_t nl) {
  StericGrid g;
  g.cs = cell;
  double want[3] = {1.0, 1.0, 1.0};
  bool singleCell = !(g.cs > 0.0) || !std::isfinite(g.cs);
  for (int cc = 0; cc < 3; ++cc)
    if (!std::isfinite(hi[cc] - lo[cc])) singleCell = true;
  if (!singleCell) {
    const double maxCells = std::min((double)std::numeric_limits<int>::max(), std::max(4096.0, 8.0 * (double)nl));
    for (;;) {
      bool ok = true;
      for (int cc = 0; cc < 3; ++cc) {
        want[cc] = std::floor((hi[cc] - lo[cc]) / g.cs) + 1.0;
        if (!std::isfinite(want[cc]) || want[cc] < 1.0) { ok = false; break; }
      }
      if (ok && want[0] * want[1] * want[2] <= maxCells) break;
      const double nextCs = g.cs * 1.25;
      if (!std::isfinite(nextCs) || !(nextCs > g.cs)) { singleCell = true; break; }
      g.cs = nextCs;
    }
  }
  if (singleCell) want[0] = want[1] = want[2] = 1.0;
  for (int cc = 0; cc < 3; ++cc) g.dim[cc] = std::max(1, (int)want[cc]);
  g.cells = (size_t)g.dim[0] * (size_t)g.dim[1] * (size_t)g.dim[2];
  return g;
}

inline int stericCoordCell(double v, double lo, double cs, int dim) {
  if (dim <= 1) return 0;
  const double t = (v - lo) / cs;
  return !(t > 0.0) ? 0 : (t >= (double)(dim - 1) ? dim - 1 : (int)t);
}

// Built on the same uniform grid as the walk it replaces, its cells widened by the skin so that a
// pair within bound + skin is always among the 27 visited. A stray atom still stretches the box,
// and the cells still grow until there are at most eight an atom (KITE). The caller has already
// established that the coordinates are finite.
inline void buildStericList(StericList& L, const Vdw& vd, const ModelGuidance& G,
                            const float* x, const double* upd, double skin) {
  const size_t nl = vd.live.size();
  L.a.clear();
  L.b.clear();
  if (!vd.any || nl == 0) {
    L.ref.clear();
    L.valid = true;
    ++L.builds;
    return;
  }
  L.ref.resize(nl * 3);
  const double inf = std::numeric_limits<double>::infinity();
  double lo[3] = {inf, inf, inf}, hi[3] = {-inf, -inf, -inf};
  for (size_t u = 0; u < nl; ++u) {
    const size_t sl = (size_t)vd.live[u] * 3;
    for (int cc = 0; cc < 3; ++cc) {
      const double v = (double)x[sl + cc] + upd[sl + cc];
      if (!std::isfinite(v)) {
        L.valid = false;
        return;
      }
      L.ref[u * 3 + cc] = v;
      lo[cc] = std::min(lo[cc], v);
      hi[cc] = std::max(hi[cc], v);
    }
  }
  const StericGrid grid = stericGrid(lo, hi, vd.cell + skin, nl);
  std::vector<int> head(grid.cells, -1), next(nl, -1);
  auto cellOf = [&](size_t u, int* ix) {
    for (int cc = 0; cc < 3; ++cc) ix[cc] = stericCoordCell(L.ref[u * 3 + cc], lo[cc], grid.cs, grid.dim[cc]);
    return ((size_t)ix[0] * grid.dim[1] + ix[1]) * grid.dim[2] + ix[2];
  };
  for (size_t u = 0; u < nl; ++u) {
    int ix[3];
    const size_t cidx = cellOf(u, ix);
    next[u] = head[cidx];
    head[cidx] = (int)u;
  }
  for (size_t u = 0; u < nl; ++u) {
    const int sa = vd.live[u];
    const int ca = vd.chain[(size_t)sa];
    if (ca < 0 || (size_t)ca >= vd.chainBig.size() || !vd.chainBig[(size_t)ca]) continue;
    int ix[3];
    cellOf(u, ix);
    for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
      const int jx = ix[0] + dx, jy = ix[1] + dy, jz = ix[2] + dz;
      if (jx < 0 || jy < 0 || jz < 0 || jx >= grid.dim[0] || jy >= grid.dim[1] || jz >= grid.dim[2]) continue;
      for (int v2 = head[((size_t)jx * grid.dim[1] + jy) * grid.dim[2] + jz]; v2 >= 0; v2 = next[(size_t)v2]) {
        if ((size_t)v2 <= u) continue;                          // (each pair once)
        const int sb = vd.live[(size_t)v2];
        const int cb = vd.chain[(size_t)sb];
        if (ca == cb) continue;                                 // (same chain: not Boltz's business here)
        if (cb < 0 || (size_t)cb >= vd.chainBig.size() || !vd.chainBig[(size_t)cb]) continue;
        if (vd.isJoined(ca, cb)) continue;                      // (chains a bond joins)
        const double reach =
            ((double)vd.radius[(size_t)sa] + (double)vd.radius[(size_t)sb]) * (1.0 - G.vdwBuffer) + skin;
        double d2 = 0;
        for (int cc = 0; cc < 3; ++cc) {
          const double r = L.ref[u * 3 + cc] - L.ref[(size_t)v2 * 3 + cc];
          d2 += r * r;
        }
        if (!(d2 < reach * reach)) continue;
        L.a.push_back(sa);
        L.b.push_back(sb);
      }
    }
  }
  // Sorted by slot, so that the order the walk accumulates in does not depend on where the grid
  // happened to put the atoms, nor on which iteration the list was built at.
  std::vector<size_t> ord(L.a.size());
  for (size_t k = 0; k < ord.size(); ++k) ord[k] = k;
  std::sort(ord.begin(), ord.end(), [&](size_t i, size_t j) {
    return L.a[i] != L.a[j] ? L.a[i] < L.a[j] : L.b[i] < L.b[j];
  });
  std::vector<int> sa2(ord.size()), sb2(ord.size());
  for (size_t k = 0; k < ord.size(); ++k) { sa2[k] = L.a[ord[k]]; sb2[k] = L.b[ord[k]]; }
  L.a.swap(sa2);
  L.b.swap(sb2);
  L.valid = true;
  ++L.builds;
}
#endif

inline bool stereoActive() {
  return LF_PHYS_GUIDE && (hasNonEmpty("batch.stereoIndex") || hasNonEmpty("batch.stereoOrient"));
}

inline const Stereos& stereos() {
  static const Stereos NONE{};
  if (!stereoActive()) return NONE;
  if (!M.has("batch.stereoIndex") || !M.has("batch.stereoOrient"))
    lfFailJob("stereo bonds: missing batch.stereoIndex or batch.stereoOrient");
  static LF_TLS long seen = -1;
  static LF_TLS Stereos held;
  const long id = M.segs[M.at("batch.stereoIndex").seg].id;
  if (seen == id) return held;
  seen = -1;
  held = Stereos{};
  const float* ix = M.f("batch.stereoIndex");
  const float* tr = M.f("batch.stereoOrient");
  const size_t n = M.len("batch.stereoOrient");
  if (n == 0 || M.len("batch.stereoIndex") != 4 * n)
    lfFailJob("stereo bonds: the index and the orientations disagree on their length");
  const size_t slots = batchAtomSlots("stereo bonds");
  const float* mask = liveAtomMask(slots, "stereo bonds");
  for (size_t k = 0; k < n; ++k) {
    if (tr[k] != 0.f && tr[k] != 1.f)
      lfFailJob("stereo bonds: bond " + std::to_string(k) + " has an invalid orientation");
    for (int c = 0; c < 4; ++c) {
      int a = -1;
      if (!parseIndexFloat(ix[4 * k + c], slots, a) || !isLiveSlot(mask, a))
        lfFailJob("stereo bonds: bond " + std::to_string(k) + " names an invalid atom slot");
      held.q.push_back(a);
    }
    held.trans.push_back(tr[k]);
  }
  const ModelGuidance& G = guide();
  held.any = !held.trans.empty();
  seen = id;
  printf("stereo bonds: %zu double bond(s) held to their reference geometry (buffer %.5f rad, weight %.2f)\n",
         held.trans.size(), G.stereoBuffer, G.stereoWeight);
  return held;
}

#if LF_PHYS_GUIDE
inline bool compactProjectionAsym(const int* asym, size_t tokens, std::vector<int>& out) {
  if (!asym) return false;
  std::vector<int> uniq;
  uniq.reserve(tokens);
  for (size_t t = 0; t < tokens; ++t) {
    if (asym[t] >= 0 && asym[t] < std::numeric_limits<int>::max())
      uniq.push_back(asym[t]);
  }
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
  if (uniq.size() >= (size_t)std::numeric_limits<int>::max()) return false;
  out.resize(tokens);
  for (size_t t = 0; t < tokens; ++t) {
    if (asym[t] < 0 || asym[t] == std::numeric_limits<int>::max()) {
      out[t] = -1;
    } else {
      out[t] = (int)(std::lower_bound(uniq.begin(), uniq.end(), asym[t]) - uniq.begin());
    }
  }
  return true;
}
#endif

// Boltz runs every one of these under its `physical_guidance_update` steering argument, and
// --physical-guidance is that argument here. The featuriser exports a guidance table only when the
// fold asks (af3_export.h), so there is nothing to gate on this side: a job that did not ask
// carries no table, and a job that did carries its own. That is also what keeps an asked job and an
// unasked one byte-identical in a batch or on a server - no state of ours crosses between them.
inline bool chiralActive() {
  return LF_PHYS_GUIDE && (hasNonEmpty("batch.chiralIndex") || hasNonEmpty("batch.chiralOrient"));
}

inline const Chirals& chirals() {
  static const Chirals NONE{};
  if (!chiralActive()) return NONE;
  if (!M.has("batch.chiralIndex") || !M.has("batch.chiralOrient"))
    lfFailJob("chirality: missing batch.chiralIndex or batch.chiralOrient");
  static LF_TLS long seen = -1;
  static LF_TLS Chirals held;
  const long id = M.segs[M.at("batch.chiralIndex").seg].id;
  if (seen == id) return held;
  seen = -1;
  held = Chirals{};

  const float* ix = M.f("batch.chiralIndex");
  const float* sg = M.f("batch.chiralOrient");
  const size_t n = M.len("batch.chiralOrient");
  if (n == 0 || M.len("batch.chiralIndex") != 4 * n)
    lfFailJob("chirality: the index and the signs disagree on their length");
  const size_t slots = batchAtomSlots("chirality");
  const float* mask = liveAtomMask(slots, "chirality");
  for (size_t k = 0; k < n; ++k) {
    if (!std::isfinite(sg[k]) || sg[k] == 0.f)
      lfFailJob("chirality: centre " + std::to_string(k) + " has an invalid sign");
    for (int c = 0; c < 4; ++c) {
      int a = -1;
      if (!parseIndexFloat(ix[4 * k + c], slots, a) || !isLiveSlot(mask, a))
        lfFailJob("chirality: centre " + std::to_string(k) + " names an invalid atom slot");
      held.q.push_back(a);
    }
    held.sign.push_back(sg[k] > 0.f ? 1.f : -1.f);
  }
  held.any = !held.sign.empty();
  const ModelGuidance& G = guide();
#if LF_PHYS_GUIDE
  if (held.any && G.chiralProject) {
    std::vector<int> compactAsym;
    if (!M.has("batch.asymId") || M.len("batch.asymId") != (size_t)M.meta("batch.tokens") ||
        !compactProjectionAsym(M.i("batch.asymId"), M.len("batch.asymId"), compactAsym) ||
        !held.projection.init(held.q, (int)M.meta("batch.dense"),
                              compactAsym.data(), compactAsym.size()))
      lfFailJob("chirality: missing chain assignment for a projected atom");
  }
#endif
  seen = id;
  printf("chirality: %zu quadruple(s), buffer %.5f rad, weight %.2f%s\n", held.sign.size(),
         G.chiralBuffer, G.chiralWeight, G.chiralProject ? ", projection" : "");
  return held;
}

// phi and dphi/dx for one quadruple, as DihedralPotential has them. g is four xyz triples.
inline double dihedral(const double* xi, const double* xj, const double* xk, const double* xl, double* g,
                       bool stereoAtan2 = false) {
#if LF_PHYS_GUIDE
  if (stereoAtan2) {
    const auto d = lf::pxproject::dihedralPx(xi, xj, xk, xl);
    for (int a = 0; a < 4; ++a) for (int c = 0; c < 3; ++c) g[3 * a + c] = d.g[a][c];
    return d.phi;
  }
#else
  (void)stereoAtan2;
#endif
  // the plain convention, in pxproject.cuh so that a host test can reach it
  const lf::pxproject::DihedralG d = lf::pxproject::dihedralBoltz(xi, xj, xk, xl);
  for (int c = 0; c < 12; ++c) g[c] = d.g[c];
  return d.phi;
}

inline bool connActive() { return LF_PHYS_GUIDE && M.has("batch.connectedPairs") && M.len("batch.connectedPairs") > 0; }

// Built once a job, known by its segment's own id, as pairs() above is.
inline const Conns& conns() {
  static const Conns NONE{};
  if (!connActive()) return NONE;
  static LF_TLS long seen = -1;
  static LF_TLS Conns held;
  const long id = M.segs[M.at("batch.connectedPairs").seg].id;
  if (seen == id) return held;
  seen = -1;
  held = Conns{};

  const float* pr = M.f("batch.connectedPairs");
  const size_t count = M.len("batch.connectedPairs");
  if (count % 2) lfFailJob("physical guidance: connectedPairs requires a [2, N] index");
  const size_t n = count / 2;
  const size_t slots = batchAtomSlots("physical guidance");
  const float* mask = liveAtomMask(slots, "physical guidance");
  for (size_t k = 0; k < n; ++k) {
    int ia = -1, ib = -1;
    if (!parseIndexFloat(pr[2 * k], slots, ia) || !parseIndexFloat(pr[2 * k + 1], slots, ib) ||
        !isLiveSlot(mask, ia) || !isLiveSlot(mask, ib) || ia == ib)
      lfFailJob("physical guidance: bond " + std::to_string(k) + " names invalid atom slots");
    held.a.push_back(ia);
    held.b.push_back(ib);
  }
  const ModelGuidance& G = guide();
  held.any = !held.a.empty();
  seen = id;
  printf("physical guidance: %zu inter-chain bond(s) held under %.1f A while sampling (weight %.2f, every iteration)\n",
         held.a.size(), G.connBuffer, G.connWeight);
  return held;
}

#if LF_PHYS_GUIDE
// ---------------------------------------------------------------- symmetric chains
// boltz2's SymmetricChainCOMPotential. Chains that are copies of one entity have their centroids
// held at least comBuffer(t) apart, so two copies cannot settle on top of each other.
//
// Two details are Boltz's rather than the obvious choice, and both are kept:
//   - a chain of one atom takes no part (chain_sizes > 1), so a lone ion never pushes anything;
//   - the gradient is gathered back to the atoms, not shared among them (grad_atom = grad_com[
//     com_index]), so every atom of a chain carries the chain's whole gradient and the force on a
//     chain grows with its atom count. Dividing by the atom count would be the true derivative of
//     a centroid, and would not be Boltz.
struct SymChains { std::vector<int> a, b; bool any = false; };

inline bool comActive() {
  return LF_PHYS_GUIDE && guide().comWeight > 0 && M.has("batch.symmetricChains") &&
         M.len("batch.symmetricChains") > 0;
}

inline const SymChains& symChains() {
  static const SymChains NONE{};
  if (!comActive()) return NONE;
  static LF_TLS long seen = -1;
  static LF_TLS SymChains held;
  const long id = M.segs[M.at("batch.symmetricChains").seg].id;
  if (seen == id) return held;
  seen = -1;
  held = SymChains{};
  const size_t count = M.len("batch.symmetricChains"), n = count / 2;
  if (count % 2) lfFailJob("symmetric chains require a [2, P] index");
  if (!vdwActive()) lfFailJob("symmetric chains require atom radii and chain assignments");
  const float* idx = M.f("batch.symmetricChains");
  const Vdw& vd = vdw();
  for (size_t k = 0; k < n; ++k) {
    int ea = -1, eb = -1;
    if (!vd.resolveFloatChain(idx[k], ea) || !vd.resolveFloatChain(idx[n + k], eb) || ea == eb)
      lfFailJob("symmetric chains name a missing, duplicate, or ambiguous chain");
    // Boltz drops a chain of a single atom (or zero live atoms); chainBig carries that test
    const int a = vd.localChain(ea), b = vd.localChain(eb);
    if (a < 0 || b < 0 || a >= (int)vd.chainBig.size() || b >= (int)vd.chainBig.size() ||
        !vd.chainBig[(size_t)a] || !vd.chainBig[(size_t)b]) continue;
    held.a.push_back(a);
    held.b.push_back(b);
  }
  const ModelGuidance& G = guide();
  held.any = !held.a.empty();
  if (held.any)
    printf("symmetric chains: %zu pair(s) of copies, buffer 5.0 toward 1.0 A, weight %.3f, every %d iterations\n",
           held.a.size(), G.comWeight, G.comInterval);
  seen = id;
  return held;
}

// ---------------------------------------------------------------- planar double bonds
// boltz2's PlanarBondPotential. The export carries six atoms a bond; the potential builds two
// impropers from them by index - [1,2,3,0] and [4,5,0,3] - and holds each |dihedral| under the
// buffer (0.26180 rad, 15 degrees). The order of the six is part of the constraint: see
// planarGuidance in cpp/featurise/af3_export.h for how it is reproduced without a SMARTS engine.
struct Planars { std::vector<int> six; bool any = false; };   // six atoms a bond, the match's own order

inline bool planarActive() {
  return LF_PHYS_GUIDE && guide().planarWeight > 0 && M.has("batch.planarIndex") &&
         M.len("batch.planarIndex") > 0;
}

inline const Planars& planars() {
  static const Planars NONE{};
  if (!planarActive()) return NONE;
  static LF_TLS long seen = -1;
  static LF_TLS Planars held;
  const long id = M.segs[M.at("batch.planarIndex").seg].id;
  if (seen == id) return held;
  seen = -1;
  held = Planars{};
  const size_t count = M.len("batch.planarIndex");
  if (count % 6) lfFailJob("planar bonds require a [6, N] index");
  const size_t slots = batchAtomSlots("planar bonds");
  const float* mask = liveAtomMask(slots, "planar bonds");
  const float* idx = M.f("batch.planarIndex");
  // The six go through as they are: pxproject::planarGradient takes the two impropers from them by
  // position, which is where Boltz's [1,2,3,0] and [4,5,0,3] live, and where a test can reach them.
  for (size_t k = 0; k < count; ++k) {
    int slot = -1;
    if (!parseIndexFloat(idx[k], slots, slot) || !isLiveSlot(mask, slot))
      lfFailJob("planar bonds name a slot that is not an atom");
    held.six.push_back(slot);
  }
  const ModelGuidance& G = guide();
  held.any = !held.six.empty();
  if (held.any)
    printf("planar bonds: %zu bond(s), %zu improper(s), buffer %.5f rad, weight %.3f, every %d iterations\n",
           count / 6, count / 3, G.planarBuffer, G.planarWeight, G.planarInterval);
  seen = id;
  return held;
}

// Both models restrain these bounds, so the export carries them for either; the weight says which
// asked. Only Protenix projects, so the layout below is built for it alone.
// Keep M.has("batch.pairwiseIndex") (not hasNonEmpty) so an empty index tensor is still rejected in readPairwise().
inline bool pairwiseActive() {
  return LF_PHYS_GUIDE && guide().pairWeight > 0 &&
         (M.has("batch.pairwiseIndex") || hasNonEmpty("batch.pairwiseLower") ||
          hasNonEmpty("batch.pairwiseUpper") || hasNonEmpty("batch.pairwiseIsBond") ||
          hasNonEmpty("batch.pairwiseIsAngle"));
}

struct Pairwise {
  std::vector<lf::pxproject::PairBound> bounds;
  lf::pxproject::Layout projection;
};

// Owned by one invocation of sample(). Reuse across its steps and samples, then
// release on return or exception, including when the server keeps weights resident.
inline std::unique_ptr<Pairwise> readPairwise(size_t atoms) {
  if (!pairwiseActive()) return {};
  const size_t slots = batchAtomSlots("pairwise distances");
  const float* mask = liveAtomMask(slots, "pairwise distances");
  if (!M.has("batch.pairwiseIndex"))
    lfFailJob("pairwise distances have missing batch.pairwiseIndex");
  if (!vdwActive() || !M.has("batch.asymId") ||
      M.len("batch.asymId") != (size_t)M.meta("batch.tokens"))
    lfFailJob("pairwise distances require atom radii and chain assignments");
  const Vdw& vd = vdw();
  const Chirals& ch = chirals();
  const ModelGuidance& G = guide();
  auto held = std::make_unique<Pairwise>();
  const size_t count = M.len("batch.pairwiseIndex"), n = count / 2;
  if (!n || count % 2) lfFailJob("pairwise distances require a [2,M] index");
  for (const char* key : {"batch.pairwiseLower", "batch.pairwiseUpper",
                          "batch.pairwiseIsBond", "batch.pairwiseIsAngle"})
    if (!M.has(key) || M.len(key) != n)
      lfFailJob(std::string("pairwise distances have missing or wrong-length ") + key);
  const float* index = M.f("batch.pairwiseIndex");
  const float* lo = M.f("batch.pairwiseLower");
  const float* hi = M.f("batch.pairwiseUpper");
  const float* bond = M.f("batch.pairwiseIsBond");
  const float* angle = M.f("batch.pairwiseIsAngle");
  auto slot = [&](float x) {
    int idx = -1;
    if (!parseIndexFloat(x, std::min(atoms, vd.radius.size()), idx) || !isLiveSlot(mask, idx) ||
        !(vd.radius[(size_t)idx] > 0.f) || !std::isfinite(vd.radius[(size_t)idx]))
      lfFailJob("pairwise distances require a live atom in each slot");
    return idx;
  };
  held->bounds.reserve(n);
  for (size_t k = 0; k < n; ++k) {
    const int i = slot(index[k]), j = slot(index[n+k]);
    if (i == j || !std::isfinite(lo[k]) || !std::isfinite(hi[k]) || lo[k] < 0.f || hi[k] < 0.f ||
        (bond[k] != 0.f && bond[k] != 1.f) || (angle[k] != 0.f && angle[k] != 1.f))
      lfFailJob("invalid pairwise distance row " + std::to_string(k));
    // The export carries the component intervals. Both models clamp them in the potential with an
    // fp32 radius limit - Boltz's bond_cutoffs, 0.35 plus the pair's mean radius, is the same
    // number - and widen them by their own relative buffers, which are all zero for Protenix.
    // Halving each radius before adding preserves bit-exact fp32 parity on standard radii while
    // avoiding FLT_MAX + FLT_MAX overflow.
    const float limit = 0.35f + (0.5f * vd.radius[(size_t)i] + 0.5f * vd.radius[(size_t)j]);
    if (!std::isfinite(limit))
      lfFailJob("invalid pairwise distance row " + std::to_string(k));
    held->bounds.push_back(lf::pxproject::pairBound(i, j, lo[k], hi[k], bond[k] != 0.f, angle[k] != 0.f, limit,
                                                    G.pairBondBuffer, G.pairAngleBuffer, G.pairClashBuffer));
  }
  // Protenix alone projects x0 before refining it; Boltz has no projection step to lay out for.
  if (G.chiralProject) {
    std::vector<int> compactAsym;
    if (!compactProjectionAsym(M.i("batch.asymId"), M.len("batch.asymId"), compactAsym) ||
        !held->projection.init(ch.q, (int)M.meta("batch.dense"), compactAsym.data(),
                               compactAsym.size(), held->bounds))
      lfFailJob("pairwise distances require a valid chain for each projected atom");
  }
  return held;
}
#endif

// (whether the job has anything for guideContacts to do: the sampler's captured loop cannot stop for it)
inline bool guided() {
#if LF_PHYS_GUIDE
  if (pairwiseActive() || comActive() || planarActive()) return true;
#endif
  return active() || connActive() || chiralActive() || stereoActive() || vdwActive();
}

// The denoised estimate with the forced contacts stepped toward their bound. A copy in scratch - `d` is the
// denoiser's - or `d` itself where there is nothing to do.
#if LF_PHYS_GUIDE
inline const float* guideContacts(const float* d, size_t atoms, int step, int steps, int ns, const Pairwise* pw) {
  const bool doPairs = pw != nullptr && !pw->bounds.empty();
#else
inline const float* guideContacts(const float* d, size_t atoms, int step, int steps, int ns) {
  constexpr bool doPairs = false;
#endif
  const ModelGuidance& G = guide();
  const Pairs& p = pairs();
  const Conns& c = conns();
  const Chirals& ch = chirals();
  const Stereos& st = stereos();
  const Vdw& vd = vdw();
#if LF_PHYS_GUIDE
  const SymChains& sy = symChains();
  const Planars& pl = planars();
  const bool doCom = sy.any;
  const bool doPlanar = pl.any;
#else
  constexpr bool doCom = false;
  constexpr bool doPlanar = false;
#endif
#if LF_PHYS_GUIDE
  const auto& layout = doPairs ? pw->projection : ch.projection;
#endif
  if (step >= steps && !G.lastStep) return d;
  const double t = steeringT(step, steps), w = guidanceWeight(t), lambda = unionLambda(t);
  // the contacts fall silent over the last quarter of the schedule; the bonds and centres do not
  const bool doContacts = p.any && w > 0;
  const double wVdw = vdwWeight(t);
  const bool doVdw = vd.any && wVdw > 0;
  if ((doCom || doVdw) && !vd.live.empty() && (size_t)vd.live.back() >= atoms)
    lfFailJob("physical guidance: an active slot lies outside the sampler's atoms");
  if (!doContacts && !c.any && !ch.any && !st.any && !doVdw && !doPairs && !doCom && !doPlanar) return d;
  for (size_t k = 0; k < ch.q.size(); ++k)
    if ((size_t)ch.q[k] >= atoms) lfFailJob("chirality: a centre lies outside the sampler's atoms");
  for (size_t k = 0; k < st.q.size(); ++k)
    if ((size_t)st.q[k] >= atoms) lfFailJob("stereo bonds: a bond lies outside the sampler's atoms");
#if LF_PHYS_GUIDE
  for (size_t k = 0; k < pl.six.size(); ++k)
    if ((size_t)pl.six[k] >= atoms) lfFailJob("planar bonds: a bond lies outside the sampler's atoms");
  if (doPairs)
    for (const auto& b : pw->bounds)
      if (b.i < 0 || b.j < 0 || (size_t)b.i >= atoms || (size_t)b.j >= atoms)
        lfFailJob("pairwise distances: a pair lies outside the sampler's atoms");
  if (G.chiralProject)
    for (int sl : layout.slot)
      if (sl < 0 || (size_t)sl >= atoms)
        lfFailJob("projection: an atom lies outside the sampler's atoms");
#endif
  for (size_t k = 0; k < p.a.size(); ++k)
    if ((size_t)p.a[k] >= atoms || (size_t)p.b[k] >= atoms) lfFailJob("boltz2 force: a pair lies outside the sampler's atoms");
  for (size_t k = 0; k < c.a.size(); ++k)
    if ((size_t)c.a[k] >= atoms || (size_t)c.b[k] >= atoms) lfFailJob("physical guidance: a bond lies outside the sampler's atoms");

  if (ns < 0) lfFailJob("physical guidance: negative sample count");
  if (ns == 0 || atoms == 0) return d;
  if (atoms > std::numeric_limits<size_t>::max() / 3)
    lfFailJob("physical guidance: atom coordinate buffer size overflows");
  const size_t n3 = atoms * 3;
  if (n3 > std::numeric_limits<size_t>::max() / (size_t)ns ||
      n3 * (size_t)ns > std::numeric_limits<size_t>::max() / sizeof(float))
    lfFailJob("physical guidance: coordinate transfer size overflows");
  const size_t all3 = n3 * (size_t)ns, np = p.a.size();
  if (np > std::numeric_limits<size_t>::max() / 3)
    lfFailJob("boltz2 force: pair buffer size overflows");
  float* g = scratch<float>("sample.guided", all3);
  std::vector<float> host(all3);
  CK(cudaMemcpyAsync(host.data(), d, all3 * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));

  std::vector<double> upd(n3), grad(n3), E(np), dE(np), negExp(np), soft(np), unit(np * 3), Z, F;
#if LF_PHYS_GUIDE
  std::vector<double> projected, correction;
  StericList steric;              // its buffers are kept across the samples, its contents are not
  // the chain centroids and their gradient, one entry a chain, reused across the samples
  std::vector<double> com, gcom;
  std::vector<int> comCount;
#endif
#if LF_PHYS_GUIDE && LF_STERIC_VERIFY
  std::vector<double> gradBefore(n3);
  double stericWorstAbs = 0, stericWorstRel = 0;
  size_t stericChecks = 0;
#endif
  for (int s = 0; s < ns; ++s) {
    float* x = host.data() + (size_t)s * n3;
    std::fill(upd.begin(), upd.end(), 0.0);
#if LF_PHYS_GUIDE
    steric.valid = false;         // (another sample's coordinates: nothing here carries over)
    // Engine order: project this sample's denoised x0, then refine it with the usual mu.
    if (G.chiralProject && !layout.slot.empty()) {
#if LF_FORCE_TRACE
      const auto started = std::chrono::steady_clock::now();
#endif
      if (!layout.apply(x, ch.sign, G.chiralBuffer, projected, correction))
        lfFailJob("singular or non-finite projection at step " + std::to_string(step) +
                  " sample " + std::to_string(s));
#if LF_FORCE_TRACE
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
      printf("projection step %d sample %d, %zu named atoms, %.3f ms\n", step, s, layout.slot.size(), ms);
#endif
    }
#endif
    for (int it = 0; it < GD_STEPS; ++it) {
      const bool contactIt = doContacts && (it % GUIDANCE_INTERVAL) == 0;
      const bool connIt = c.any && (it % G.connInterval) == 0;
      const bool chiralIt = ch.any && !G.chiralProject && (it % G.chiralInterval) == 0;
      const bool stereoIt = st.any && (it % G.stereoInterval) == 0;
      const bool vdwIt = doVdw && (it % G.vdwInterval) == 0;
      const bool pairIt = doPairs && (it % G.pairInterval) == 0;
      const bool comIt = doCom && (it % G.comInterval) == 0;
      const bool planarIt = doPlanar && (it % G.planarInterval) == 0;
      if (!contactIt && !connIt && !chiralIt && !stereoIt && !vdwIt && !pairIt && !comIt && !planarIt) continue;
      std::fill(grad.begin(), grad.end(), 0.0);
#if LF_PHYS_GUIDE
      // the symmetric chains: their centroids held apart, the gradient gathered back to the atoms
      if (comIt) {
        lf::symcom::centroids(vd.live, vd.chain, x, upd.data(), vd.chains, com, comCount);
        if (!lf::symcom::gradient(sy.a, sy.b, com, vd.chains, comBuffer(t), G.comWeight, gcom))
          lfFailJob("non-finite centroid distance during refinement");
        lf::symcom::scatter(vd.live, vd.chain, gcom, vd.chains, grad.data());
      }
      // the planar double bonds: a flat bottom on |phi| with no lower bound, two impropers a bond
      if (planarIt)
        for (size_t k = 0; k + 5 < pl.six.size(); k += 6)
          lf::pxproject::planarGradient(&pl.six[k], x, upd.data(), G.planarBuffer, G.planarWeight,
                                        grad.data());
#endif
      // the inter-chain bonds first: each pair on its own, no grouping, weight applied here
      if (connIt)
        for (size_t k = 0; k < c.a.size(); ++k) {
          const size_t ia = (size_t)c.a[k] * 3, ib = (size_t)c.b[k] * 3;
          double r[3], len = 0;
          for (int q = 0; q < 3; ++q) {
            r[q] = ((double)x[ia + q] + upd[ia + q]) - ((double)x[ib + q] + upd[ib + q]);
            len += r[q] * r[q];
          }
          len = std::sqrt(len);
          if (!(len > G.connBuffer) || len <= 0) continue;    // (inside the bound: no energy, no gradient)
          for (int q = 0; q < 3; ++q) {
            const double g1 = G.connWeight * r[q] / len;      // dE/dd = 1 above the bound
            grad[ia + q] += g1;
            grad[ib + q] -= g1;
          }
        }
#if LF_PHYS_GUIDE
      // the component distance bounds: Protenix's quadratic term, or Boltz's PoseBusters flat bottom
      if (pairIt &&
          !(G.pairQuadratic
                ? lf::pxproject::pairGradient(pw->bounds, x, upd.data(), grad.data(), G.pairWeight)
                : lf::pxproject::pairGradientFlat(pw->bounds, x, upd.data(), grad.data(), G.pairWeight)))
        lfFailJob("non-finite pairwise distance during refinement");
#endif
      // the stereocentres: a flat bottom on the signed dihedral, weight applied here
      if (chiralIt)
        for (size_t k = 0; k < ch.sign.size(); ++k) {
          const int* q = &ch.q[k * 4];
          double xs[4][3], g[12];
          for (int v = 0; v < 4; ++v)
            for (int cc = 0; cc < 3; ++cc) xs[v][cc] = (double)x[(size_t)q[v] * 3 + cc] + upd[(size_t)q[v] * 3 + cc];
          const double phi = dihedral(xs[0], xs[1], xs[2], xs[3], g);
          const double lo = ch.sign[k] > 0 ? G.chiralBuffer : -INFINITY;
          const double hi = ch.sign[k] > 0 ? INFINITY : -G.chiralBuffer;
          const double dE = phi < lo ? -1.0 : (phi > hi ? 1.0 : 0.0);
          if (dE == 0.0) continue;
          for (int v = 0; v < 4; ++v)
            for (int cc = 0; cc < 3; ++cc) grad[(size_t)q[v] * 3 + cc] += G.chiralWeight * dE * g[v * 3 + cc];
        }
      // the stereo double bonds: a flat bottom on |phi|, the gradient flipped where phi was negative
      if (stereoIt)
        for (size_t k = 0; k < st.trans.size(); ++k) {
          const int* q = &st.q[k * 4];
          double xs[4][3], g[12];
          for (int v = 0; v < 4; ++v)
            for (int cc = 0; cc < 3; ++cc) xs[v][cc] = (double)x[(size_t)q[v] * 3 + cc] + upd[(size_t)q[v] * 3 + cc];
          const double phi = dihedral(xs[0], xs[1], xs[2], xs[3], g, G.stereoAtan2);
          const double a = phi < 0 ? -phi : phi;         // (AbsDihedralPotential's variable)
          const double flip = phi < 0 ? -1.0 : 1.0;      // (...and its gradient, flipped below zero)
          const double lo = st.trans[k] > 0 ? 3.14159265358979323846 - G.stereoBuffer : -INFINITY;
          const double hi = st.trans[k] > 0 ? INFINITY : G.stereoBuffer;
          const double dE = a < lo ? -1.0 : (a > hi ? 1.0 : 0.0);
          if (dE == 0.0) continue;
          for (int v = 0; v < 4; ++v)
            for (int cc = 0; cc < 3; ++cc)
              grad[(size_t)q[v] * 3 + cc] += G.stereoWeight * dE * flip * g[v * 3 + cc];
        }
      // steric overlap: every cross-chain pair that is too close, taken from the list above. vdwActive() is false
      // without LF_PHYS_GUIDE, so with only boltz2's forced contacts built in this term never runs and the list it
      // needs is not declared either.
#if LF_PHYS_GUIDE
      if (vdwIt) {
        const size_t nl = vd.live.size();
#if LF_STERIC_VERIFY
        std::copy(grad.begin(), grad.end(), gradBefore.begin());
#endif
        constexpr double skin = (double)(LF_STERIC_SKIN);
        // One pass over the live atoms: whether the coordinates are still finite, and the two largest distances any
        // atom has moved since the list was built. Coordinates that are not finite have no cell, so the term sits that
        // iteration out and the sampler reports them itself; the list goes with them, as it cannot span one.
        bool allFinite = true;
        double max1 = 0, max2 = 0;               // (squared)
        for (size_t u = 0; u < nl && allFinite; ++u) {
          const size_t sl = (size_t)vd.live[u] * 3;
          double p[3];
          for (int cc = 0; cc < 3; ++cc) {
            p[cc] = (double)x[sl + cc] + upd[sl + cc];
            if (!std::isfinite(p[cc])) { allFinite = false; break; }
          }
          if (!allFinite || !steric.valid) continue;       // (nothing yet to measure against)
          double d2 = 0;
          for (int cc = 0; cc < 3; ++cc) {
            const double v = p[cc] - steric.ref[u * 3 + cc];
            d2 += v * v;
          }
          if (d2 > max2) { if (d2 > max1) { max2 = max1; max1 = d2; } else max2 = d2; }
        }
        if (!allFinite) {
          steric.valid = false;
        } else {
          // It takes two atoms to close a pair, and they are two different atoms, so the list holds until the two
          // largest displacements together cover the skin - not until one of them does. BioEmu-2's own Verlet lists
          // judge theirs the same way (cpp/bioemu2/src/steer.h, VERLET_SKIN 1.15).
          if (steric.valid && max1 > 0 && std::sqrt(max1) + std::sqrt(max2) > skin - 1e-7) steric.valid = false;
          if (!steric.valid) buildStericList(steric, vd, G, x, upd.data(), skin);
          for (size_t k = 0; k < steric.a.size(); ++k) {
            const int sa = steric.a[k], sb = steric.b[k];
            const double bound = ((double)vd.radius[(size_t)sa] + (double)vd.radius[(size_t)sb]) * (1.0 - G.vdwBuffer);
            const size_t ia = (size_t)sa * 3, ib = (size_t)sb * 3;
            double r3[3], len = 0;
            for (int cc = 0; cc < 3; ++cc) {
              r3[cc] = ((double)x[ia + cc] + upd[ia + cc]) - ((double)x[ib + cc] + upd[ib + cc]);
              len += r3[cc] * r3[cc];
            }
            len = std::sqrt(len);
            if (G.vdwVina && len < 1e-8) len = 1e-8;  // Vina clamps both the distance and the unit-vector divisor.
            if (!(len < bound) || !(len > 0)) continue;          // (beyond the threshold: not evaluated)
            double dEdd = -1.0;                                  // (Boltz: dE/dd = -1 below the bound)
            if (G.vdwVina) {
              // Protenix's Vina terms on the surface distance, and their derivatives
              const double sumR = (double)vd.radius[(size_t)sa] + (double)vd.radius[(size_t)sb];
              const double sd = len - sumR;
              const double e1 = -0.0356 * std::exp(-(sd / 0.5) * (sd / 0.5));
              const double e2 = -0.00516 * std::exp(-((sd - 3.0) / 2.0) * ((sd - 3.0) / 2.0));
              dEdd = -2.0 * e1 * (sd / 0.5) * (1.0 / 0.5)
                   + -0.5 * e2 * (sd - 3.0)
                   + (sd < 0 ? 0.840 * 2.0 * sd : 0.0);
            }
            for (int cc = 0; cc < 3; ++cc) {
              const double g1 = wVdw * dEdd * r3[cc] / len;
              grad[ia + cc] += g1;
              grad[ib + cc] -= g1;
            }
          }
#if LF_STERIC_VERIFY
          // The grid walk this list replaces, kept verbatim as the reference. Built with
          // LF_STERIC_VERIFY=1 it runs beside the list on every iteration of every real fold and
          // stops the job on any disagreement, so a pair the list missed cannot pass unnoticed.
          {
            std::vector<double> gradList(grad);
            std::copy(gradBefore.begin(), gradBefore.end(), grad.begin());
            const double inf = std::numeric_limits<double>::infinity();
            double lo[3] = {inf, inf, inf}, hi[3] = {-inf, -inf, -inf};
            for (size_t u = 0; u < nl; ++u) {
              const size_t sl = (size_t)vd.live[u] * 3;
              for (int cc = 0; cc < 3; ++cc) {
                const double v = (double)x[sl + cc] + upd[sl + cc];
                lo[cc] = std::min(lo[cc], v); hi[cc] = std::max(hi[cc], v);
              }
            }
            const StericGrid grid = stericGrid(lo, hi, vd.cell, nl);
            std::vector<int> head(grid.cells, -1), next(nl, -1);
            auto cellOf = [&](size_t u) {
              const size_t sl = (size_t)vd.live[u] * 3;
              int ix[3];
              for (int cc = 0; cc < 3; ++cc) {
                const double v = (double)x[sl + cc] + upd[sl + cc];
                ix[cc] = stericCoordCell(v, lo[cc], grid.cs, grid.dim[cc]);
              }
              return ((size_t)ix[0] * grid.dim[1] + ix[1]) * grid.dim[2] + ix[2];
            };
            for (size_t u = 0; u < nl; ++u) { const size_t cidx = cellOf(u); next[u] = head[cidx]; head[cidx] = (int)u; }
            for (size_t u = 0; u < nl; ++u) {
              const int sa = vd.live[u];
              const int ca = vd.chain[(size_t)sa];
              if (ca < 0 || (size_t)ca >= vd.chainBig.size() || !vd.chainBig[(size_t)ca]) continue;
              int ix[3];
              {
                const size_t sl = (size_t)sa * 3;
                for (int cc = 0; cc < 3; ++cc) {
                  const double v = (double)x[sl + cc] + upd[sl + cc];
                  ix[cc] = stericCoordCell(v, lo[cc], grid.cs, grid.dim[cc]);
                }
              }
              for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
                const int jx = ix[0] + dx, jy = ix[1] + dy, jz = ix[2] + dz;
                if (jx < 0 || jy < 0 || jz < 0 || jx >= grid.dim[0] || jy >= grid.dim[1] || jz >= grid.dim[2]) continue;
                for (int v2 = head[((size_t)jx * grid.dim[1] + jy) * grid.dim[2] + jz]; v2 >= 0; v2 = next[(size_t)v2]) {
                  if ((size_t)v2 <= u) continue;
                  const int sb = vd.live[(size_t)v2];
                  const int cb = vd.chain[(size_t)sb];
                  if (ca == cb) continue;
                  if (cb < 0 || (size_t)cb >= vd.chainBig.size() || !vd.chainBig[(size_t)cb]) continue;
                  if (vd.isJoined(ca, cb)) continue;
                  const double bound = ((double)vd.radius[(size_t)sa] + (double)vd.radius[(size_t)sb]) * (1.0 - G.vdwBuffer);
                  const size_t ia = (size_t)sa * 3, ib = (size_t)sb * 3;
                  double r3[3], len = 0;
                  for (int cc = 0; cc < 3; ++cc) {
                    r3[cc] = ((double)x[ia + cc] + upd[ia + cc]) - ((double)x[ib + cc] + upd[ib + cc]);
                    len += r3[cc] * r3[cc];
                  }
                  len = std::sqrt(len);
                  if (G.vdwVina && len < 1e-8) len = 1e-8;
                  if (!(len < bound) || !(len > 0)) continue;
                  double dEdd = -1.0;
                  if (G.vdwVina) {
                    const double sumR = (double)vd.radius[(size_t)sa] + (double)vd.radius[(size_t)sb];
                    const double sd = len - sumR;
                    const double e1 = -0.0356 * std::exp(-(sd / 0.5) * (sd / 0.5));
                    const double e2 = -0.00516 * std::exp(-((sd - 3.0) / 2.0) * ((sd - 3.0) / 2.0));
                    dEdd = -2.0 * e1 * (sd / 0.5) * (1.0 / 0.5)
                         + -0.5 * e2 * (sd - 3.0)
                         + (sd < 0 ? 0.840 * 2.0 * sd : 0.0);
                  }
                  for (int cc = 0; cc < 3; ++cc) {
                    const double g1 = wVdw * dEdd * r3[cc] / len;
                    grad[ia + cc] += g1;
                    grad[ib + cc] -= g1;
                  }
                }
              }
            }
            double worstAbs = 0, scale = 0;
            for (size_t i = 0; i < n3; ++i) {
              if (!std::isfinite(gradList[i]) || !std::isfinite(grad[i]))
                lfFailJob("steric verify: non-finite gradient at step " + std::to_string(step) +
                          " sample " + std::to_string(s) + " iteration " + std::to_string(it));
              worstAbs = std::max(worstAbs, std::fabs(gradList[i] - grad[i]));
              scale = std::max(scale, std::fabs(grad[i]));
            }
            stericWorstAbs = std::max(stericWorstAbs, worstAbs);
            stericWorstRel = std::max(stericWorstRel, scale > 0 ? worstAbs / scale : 0.0);
            ++stericChecks;
            if (!std::isfinite(worstAbs) || !std::isfinite(scale) || !(worstAbs <= 1e-9 * std::max(1.0, scale)))
              lfFailJob("steric pair list disagrees with the grid walk at step " + std::to_string(step) +
                        " sample " + std::to_string(s) + " iteration " + std::to_string(it) +
                        ": largest difference " + std::to_string(worstAbs) +
                        " against a largest gradient of " + std::to_string(scale));
            std::copy(gradList.begin(), gradList.end(), grad.begin());
          }
#endif
        }
      }
#endif
      if (!contactIt) {
        for (size_t i = 0; i < n3; ++i) upd[i] -= G.mu * grad[i];
        continue;
      }
      // FlatBottomPotential on each pair's distance, measured at the estimate plus the update so far
      for (size_t k = 0; k < np; ++k) {
        const size_t ia = (size_t)p.a[k] * 3, ib = (size_t)p.b[k] * 3;
        double r[3], len = 0;
        for (int c = 0; c < 3; ++c) {
          r[c] = ((double)x[ia + c] + upd[ia + c]) - ((double)x[ib + c] + upd[ib + c]);
          len += r[c] * r[c];
        }
        len = std::sqrt(len);
        for (int c = 0; c < 3; ++c) unit[k * 3 + c] = len > 0 ? r[c] / len : 0.0;
        const double bound = (double)p.bound[k];
        if (p.negated[k]) {           // (-inf, bound]: penalised above it, k = 1
          E[k] = len > bound ? len - bound : 0.0;
          dE[k] = len > bound ? 1.0 : 0.0;
        } else {                      // the bound swapped to [bound, +inf): penalised below it
          E[k] = len < bound ? bound - len : 0.0;
          dE[k] = len < bound ? -1.0 : 0.0;
        }
      }
      // the union softmax over each group, as Potential.compute_gradient has it
      Z.assign((size_t)p.groups, 0.0);
      F.assign((size_t)p.groups, 0.0);
      for (size_t k = 0; k < np; ++k) { negExp[k] = std::exp(-lambda * E[k]); Z[(size_t)p.group[k]] += negExp[k]; }
      for (size_t k = 0; k < np; ++k) {
        const double z = Z[(size_t)p.group[k]];
        soft[k] = z == 0.0 ? 0.0 : negExp[k] / z;     // (Boltz zeroes the group where Z underflows to 0)
        F[(size_t)p.group[k]] += E[k] * soft[k];
      }
      for (size_t k = 0; k < np; ++k) {
        const double dSoftmax = w * dE[k] * soft[k] * (1.0 + lambda * (E[k] - F[(size_t)p.group[k]]));
        if (dSoftmax == 0.0) continue;
        const size_t ia = (size_t)p.a[k] * 3, ib = (size_t)p.b[k] * 3;
        for (int c = 0; c < 3; ++c) {
          grad[ia + c] += dSoftmax * unit[k * 3 + c];
          grad[ib + c] -= dSoftmax * unit[k * 3 + c];
        }
      }
      for (size_t i = 0; i < n3; ++i) upd[i] -= G.mu * grad[i];   // (each term already weighted above)
    }
#if LF_FORCE_TRACE
    // (--define=LF_FORCE_TRACE=1: the closest pair of each group before and after this step's update, first sample)
    if (s == 0) {
      auto closest = [&](bool withUpdate) {
        double best = 1e30;
        for (size_t k = 0; k < np; ++k) {
          const size_t ia = (size_t)p.a[k] * 3, ib = (size_t)p.b[k] * 3;
          double len = 0;
          for (int c = 0; c < 3; ++c) {
            const double u = withUpdate ? upd[ia + c] - upd[ib + c] : 0.0;
            const double v = (double)x[ia + c] - (double)x[ib + c] + u;
            len += v * v;
          }
          best = std::min(best, std::sqrt(len));
        }
        return best;
      };
      printf("force trace: step %3d/%d t %.3f w %.2f lambda %.3f closest %.3f -> %.3f A\n",
             step, steps, t, w, lambda, closest(false), closest(true));
    }
#endif
    for (size_t i = 0; i < n3; ++i) x[i] = (float)((double)x[i] + upd[i]);
  }

#if LF_PHYS_GUIDE
#if LF_STERIC_VERIFY
  if (stericChecks)
    printf("steric verify: step %d, %zu iteration(s) checked against the grid walk, largest difference %.3e "
           "(%.3e relative), %zu list build(s)\n",
           step, stericChecks, stericWorstAbs, stericWorstRel, steric.builds);
#elif LF_FORCE_TRACE
  if (vd.any) printf("steric list: step %d, %zu build(s) over %d sample(s), %zu pair(s) held\n",
                     step, steric.builds, ns, steric.a.size());
#endif
#endif
  CK(cudaMemcpyAsync(g, host.data(), all3 * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  return g;
}

}  // namespace lf::force
