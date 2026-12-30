// Standalone 0-ULP parity, 4-rounding-mode, FE_UNDERFLOW, and warm-ABBA benchmark
// for grad/rf3loss.h runtime x86-64 AVX-512F / AVX2+FMA exp dispatch + inline MXCSR rounding check.
// Supports --ref-digest <hex> (exits non-zero on mismatch) and --bench.
#include "rf3loss.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

static uint64_t fnvMix(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

static uint64_t canonDoubleBits(double v) noexcept {
  if (std::isnan(v)) return 0x7ff8000000000000ULL;
  uint64_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

static size_t checkBitDouble(const char* what, double got, double want, uint64_t& digest) {
  digest = fnvMix(digest, canonDoubleBits(got));
  if (std::memcmp(&got, &want, sizeof(double)) == 0) return 0;
  if (std::isnan(got) && std::isnan(want)) return 0;
  uint64_t bg = 0, bw = 0;
  std::memcpy(&bg, &got, 8);
  std::memcpy(&bw, &want, 8);
  std::fprintf(stderr, "DIFF in %s: got=0x%016llx want=0x%016llx\n",
               what, (unsigned long long)bg, (unsigned long long)bw);
  return 1;
}

static size_t checkBitVec(const char* what, const std::vector<double>& got, const std::vector<double>& want,
                          uint64_t& digest) {
  if (got.size() != want.size()) {
    std::fprintf(stderr, "SIZE MISMATCH in %s: %zu vs %zu\n", what, got.size(), want.size());
    return 1;
  }
  for (size_t i = 0; i < got.size(); ++i) {
    digest = fnvMix(digest, canonDoubleBits(got[i]));
    if (std::memcmp(&got[i], &want[i], sizeof(double)) == 0) continue;
    if (std::isnan(got[i]) && std::isnan(want[i])) continue;
    uint64_t bg = 0, bw = 0;
    std::memcpy(&bg, &got[i], 8);
    std::memcpy(&bw, &want[i], 8);
    std::fprintf(stderr, "DIFF in %s[%zu]: got=0x%016llx want=0x%016llx\n",
                 what, i, (unsigned long long)bg, (unsigned long long)bw);
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool doBench = false;
  std::string expectedDigest;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) doBench = true;
    else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) expectedDigest = argv[++i];
  }

  size_t diffs = 0;
  uint64_t digest = 14695981039346656037ULL;
  const int prevRound = std::fegetround();
  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};

  // 1. Adversarial crossEntropyFast 0-ULP parity across all 4 rounding modes,
  //    float & double, g != nullptr & nullptr, K in {1,2,3,7,8,15,16,31,32,50,64,65,128,129},
  //    including -0.0, NaN, +/-Inf, near-underflow (-708.4), and Ziv-tight values.
  const double NaN = std::numeric_limits<double>::quiet_NaN();
  const double Inf = std::numeric_limits<double>::infinity();
  for (int rm : modes) {
    if (std::fesetround(rm) != 0) continue;
    std::mt19937_64 rng(0x52463353494d44ULL ^ (uint64_t)(rm + 29));
    std::uniform_real_distribution<double> uDist(-12.0, 12.0);
    for (int K : {1, 2, 3, 7, 8, 15, 16, 31, 32, 50, 64, 65, 128, 129}) {
      if (K == 2 && rm != FE_TONEAREST) continue;  // K == 2 bypasses SIMD exp dispatch
      std::vector<double> ld((size_t)K);
      std::vector<float> lf((size_t)K);
      for (int pat = 0; pat < 8; ++pat) {
        for (int k = 0; k < K; ++k) {
          double v = uDist(rng);
          if (pat == 1) v = -800.0 + k;
          else if (pat == 2) v = 0.0;
          else if (pat == 3) v = (k == 0) ? -0.0 : +0.0;
          else if (pat == 4) v = (k == 0) ? NaN : v;
          else if (pat == 5) v = (k == K / 2) ? NaN : v;
          else if (pat == 6) v = (k == 0) ? Inf : ((k == K - 1) ? -Inf : v);
          else if (pat == 7) v = -708.3964185322641 + (k - K / 2) * 0.5;
          ld[(size_t)k] = v;
          lf[(size_t)k] = (float)v;
        }
        const int bin = K / 2;
        std::vector<double> gRefD((size_t)K, 0.125), gOptD = gRefD;
        std::vector<double> gRefF((size_t)K, 0.125), gOptF = gRefF;
        diffs += checkBitDouble("ceD", rf3::detail::crossEntropyFast(ld.data(), K, bin, 0.42, gOptD.data()),
                                of3::crossEntropy(ld.data(), K, bin, 0.42, gRefD.data()), digest);
        diffs += checkBitVec("ceD_g", gOptD, gRefD, digest);
        diffs += checkBitDouble("ceD_ng", rf3::detail::crossEntropyFast(ld.data(), K, bin, 0.42, nullptr),
                                of3::crossEntropy(ld.data(), K, bin, 0.42, nullptr), digest);
        diffs += checkBitDouble("ceF", rf3::detail::crossEntropyFast(lf.data(), K, bin, 0.42, gOptF.data()),
                                of3::crossEntropy(lf.data(), K, bin, 0.42, gRefF.data()), digest);
        diffs += checkBitVec("ceF_g", gOptF, gRefF, digest);
        diffs += checkBitDouble("ceF_ng", rf3::detail::crossEntropyFast(lf.data(), K, bin, 0.42, nullptr),
                                of3::crossEntropy(lf.data(), K, bin, 0.42, nullptr), digest);
      }
    }
  }

  // 2. Spurious FE_UNDERFLOW guard check under FE_TONEAREST.
  std::fesetround(FE_TONEAREST);
  {
    const double cases[][4] = {
        {0.0, -1e-200, 0.0, 0.0},
        {0.0, -1e-320, 0.0, 0.0},
        {0.0, -std::log(2.0) - 1e-200, 0.0, 0.0},
        {0.0, -1e-200, -1e-250, 0.0},
    };
    for (const auto& lg4 : cases) {
      for (int K : {4, 8, 50, 64, 65}) {
        std::vector<double> ld((size_t)K, 0.0), gRef((size_t)K, 0.0), gOpt((size_t)K, 0.0);
        for (int i = 0; i < 4; ++i) ld[(size_t)i] = lg4[i];
        std::feclearexcept(FE_ALL_EXCEPT);
        const double got = rf3::detail::crossEntropyFast(ld.data(), K, 0, 1.0, gOpt.data());
        if (std::fetestexcept(FE_UNDERFLOW) != 0) {
          std::fprintf(stderr, "SPURIOUS FE_UNDERFLOW (K=%d, lg1=%g)\n", K, lg4[1]);
          diffs += 1;
        }
        const double want = of3::crossEntropy(ld.data(), K, 0, 1.0, gRef.data());
        diffs += checkBitDouble("ce_no_uflow", got, want, digest);
        diffs += checkBitVec("ce_no_uflow_g", gOpt, gRef, digest);
      }
    }
  }
  std::fesetround(prevRound);

  char hexBuf[32];
  std::snprintf(hexBuf, sizeof(hexBuf), "%016llx", (unsigned long long)digest);
  std::printf("DIFFS=%zu DIGEST=%s\n", diffs, hexBuf);
  if (diffs != 0) return 1;
  if (!expectedDigest.empty() && expectedDigest != hexBuf) {
    std::fprintf(stderr, "REF DIGEST MISMATCH: got=%s expected=%s\n", hexBuf, expectedDigest.c_str());
    return 1;
  }
  if (!doBench) return 0;

  // Warm-ABBA micro-benchmark on 576x576 x {64, 65} cross-entropy batch (matches distogram/pde/pae hot loop).
  const size_t nRows = 576u * 576u;
  auto benchK = [&](int K, int reps) {
    std::vector<float> logits(nRows * (size_t)K);
    std::vector<int> bins(nRows);
    std::mt19937 rng(777u + (unsigned)K);
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    for (float& v : logits) v = u(rng);
    for (size_t r = 0; r < nRows; ++r) bins[r] = (int)(r % (size_t)K);
    std::vector<double> grad(nRows * (size_t)K, 0.0);
    auto runOnce = [&]() {
      double s = 0.0;
      for (size_t r = 0; r < nRows; ++r)
        s += rf3::detail::crossEntropyFast(logits.data() + r * (size_t)K, K, bins[r], 1e-5, grad.data() + r * (size_t)K);
      return s;
    };
    volatile double sink = runOnce();
    std::vector<double> times;
    for (int t = 0; t < 7; ++t) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int rep = 0; rep < reps; ++rep) sink = sink + runOnce();
      times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps);
    }
    std::sort(times.begin(), times.end());
    std::printf("BENCH crossEntropyFast(576x576, K=%d) median=%.4f ms (min=%.4f, sink=%.3f)\n",
                K, times[times.size() / 2], times[0], (double)sink);
  };
  benchK(65, 2);
  benchK(64, 2);
  return 0;
}
