#pragma once
// Host-only recycle-annealed Pairformer depth schedule.
// Strictly zero device kernels, zero shared memory, zero arch guards, zero env reads.
// Default-OFF: ELIDE == 0 preserves the exact parent launch sequence byte-for-byte.
#include <cctype>
#include <cstdint>
#include <set>
#include <string>

namespace depth_anneal {

enum class Track : int { Pair = 0, Both = 1 };

struct Config {
  bool on = false;
  std::string spec;
  Track track = Track::Pair;
  int tail = 3;
  int iface = 1;
  int minTokens = 256;
};

#ifndef LF_DA_TLS
#define LF_DA_TLS thread_local
#endif

inline LF_DA_TLS uint64_t ELIDE = 0;
inline LF_DA_TLS Track TRACK = Track::Pair;
inline LF_DA_TLS bool TIMING = false;
inline LF_DA_TLS double LAST_PF_MS = -1.0;

struct ElideGuard {
  uint64_t prevMask;
  Track prevTrack;
  bool prevTiming;
  double prevPfMs;
  ElideGuard() : prevMask(ELIDE), prevTrack(TRACK), prevTiming(TIMING), prevPfMs(LAST_PF_MS) {}
  ~ElideGuard() noexcept {
    ELIDE = prevMask;
    TRACK = prevTrack;
    TIMING = prevTiming;
    LAST_PF_MS = prevPfMs;
  }
};

inline int popcount64(uint64_t m) {
  int c = 0;
  while (m) {
    c += (int)(m & 1ull);
    m >>= 1;
  }
  return c;
}

inline bool parseNonNegInt(const std::string& s, int& out) {
  if (s.empty()) return false;
  long long v = 0;
  for (char ch : s) {
    if (!std::isdigit((unsigned char)ch)) return false;
    v = v * 10 + (ch - '0');
    if (v > 1000000) return false;
  }
  out = (int)v;
  return true;
}

inline bool parseTrack(const std::string& s, Track& out, std::string& err) {
  if (s == "pair") {
    out = Track::Pair;
    return true;
  }
  if (s == "both") {
    out = Track::Both;
    return true;
  }
  err = "invalid --depth-anneal-track='" + s + "' (expected 'pair' or 'both')";
  return false;
}

// Parse --depth-anneal=<spec> into a 64-bit mask of elided block indices.
// Accepts comma-separated tokens: K, A-B, or A-B:S (S >= 2 keeps anchors A, A+S, A+2S, ... dense
// and elides the interior indices, capping max unbroken skip gap at S-1).
// Hard-refuses blocks > 64, k < 8, k >= blocks - 6, duplicates, or empty elision.
inline bool parseSpec(const std::string& spec, int blocks, uint64_t& outMask, std::string& err) {
  outMask = 0;
  if (blocks <= 0 || blocks > 64) {
    err = "--depth-anneal requires 1 <= blocks <= 64 (got " + std::to_string(blocks) + ")";
    return false;
  }
  if (spec.empty()) {
    err = "--depth-anneal requires a non-empty block spec";
    return false;
  }
  const int loOk = 8;
  const int hiEx = blocks - 6;
  auto addElide = [&](int k) -> bool {
    if (k < loOk || k >= hiEx) {
      err = "--depth-anneal refuses protected block index " + std::to_string(k) +
            " (allowed range [" + std::to_string(loOk) + ", " + std::to_string(hiEx - 1) +
            "] for blocks=" + std::to_string(blocks) + ")";
      return false;
    }
    const uint64_t bit = 1ull << k;
    if (outMask & bit) {
      err = "--depth-anneal duplicate block index " + std::to_string(k);
      return false;
    }
    outMask |= bit;
    return true;
  };
  size_t pos = 0;
  while (pos <= spec.size()) {
    const size_t comma = spec.find(',', pos);
    const std::string tok = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
    if (tok.empty()) {
      err = "--depth-anneal empty token in spec '" + spec + "'";
      return false;
    }
    int stride = 0;
    std::string rng = tok;
    const size_t colon = tok.find(':');
    if (colon != std::string::npos) {
      rng = tok.substr(0, colon);
      const std::string sStr = tok.substr(colon + 1);
      if (!parseNonNegInt(sStr, stride) || stride < 2) {
        err = "--depth-anneal invalid stride token '" + tok + "' (expected stride >= 2)";
        return false;
      }
      if (stride > 4) {
        err = "--depth-anneal stride " + std::to_string(stride) + " in '" + tok +
              "' exceeds max gap cap (stride <= 4 keeps skip gap <= 3)";
        return false;
      }
    }
    const size_t dash = rng.find('-');
    if (dash == std::string::npos) {
      if (colon != std::string::npos) {
        err = "--depth-anneal stride requires a range A-B:S (got '" + tok + "')";
        return false;
      }
      int k = 0;
      if (!parseNonNegInt(rng, k)) {
        err = "--depth-anneal invalid block token '" + tok + "'";
        return false;
      }
      if (!addElide(k)) return false;
    } else {
      const std::string aStr = rng.substr(0, dash);
      const std::string bStr = rng.substr(dash + 1);
      int a = 0, b = 0;
      if (bStr.find('-') != std::string::npos || !parseNonNegInt(aStr, a) || !parseNonNegInt(bStr, b) || a > b) {
        err = "--depth-anneal invalid range token '" + tok + "'";
        return false;
      }
      for (int k = a; k <= b; ++k) {
        if (stride >= 2 && ((k - a) % stride == 0)) continue;  // anchor kept dense
        if (!addElide(k)) return false;
      }
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  if (outMask == 0) {
    err = "--depth-anneal spec '" + spec + "' elides zero blocks";
    return false;
  }
  return true;
}

template <class ModelT>
inline bool isProtectedJob(const ModelT& M, int n, std::string& reason) {
  auto hasAnyFlag = [&](const char* key) -> bool {
    if (!M.has(key)) return false;
    const size_t len = M.len(key);
    const int* p = M.i(key);
    if (!p) return false;
    for (size_t i = 0; i < len; ++i) {
      if (p[i] != 0) return true;
    }
    return false;
  };
  if (hasAnyFlag("batch.isLigand")) {
    reason = "ligand";
    return true;
  }
  if (hasAnyFlag("batch.isModified")) {
    reason = "modified";
    return true;
  }
  if (hasAnyFlag("batch.isDna")) {
    reason = "dna";
    return true;
  }
  if (hasAnyFlag("batch.isRna")) {
    reason = "rna";
    return true;
  }
  const char* asymKey = M.has("batch.asymId") ? "batch.asymId"
                       : (M.has("batch.features.asymId") ? "batch.features.asymId" : nullptr);
  if (asymKey && M.len(asymKey) >= (size_t)n) {
    const int* asym = M.i(asymKey);
    if (asym) {
      std::set<int> uniq;
      for (int i = 0; i < n; ++i) uniq.insert(asym[i]);
      if (uniq.size() > 1) {
        reason = "multichain";
        return true;
      }
    }
  }
  if (n < 64) {
    reason = "short";
    return true;
  }
  reason = "single_protein";
  return false;
}

}  // namespace depth_anneal
