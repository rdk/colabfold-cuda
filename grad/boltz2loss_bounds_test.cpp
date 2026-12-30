// Offline regression test for host bounds, K<=0 pointer-overflow, and NaN guards in grad/boltz2loss.h.
// Compile & run:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer -pthread
//       -I grad grad/boltz2loss_bounds_test.cpp -o /tmp/boltz2loss_bounds_test && /tmp/boltz2loss_bounds_test
#include "boltz2loss.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int gFails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++gFails;
  }
}

void encodeName(std::vector<int>& names, size_t slot, const char* s) {
  for (int q = 0; q < 4 && s[q]; ++q) names[slot * 4 + q] = (int)s[q] - 32;
}

struct Fixture {
  of3::Layout L;
  b2::Layout B;
  std::vector<double> x, xt, gm, bf;
};

Fixture makeTwoTokenFixture() {
  Fixture f;
  const int n = 2, D = 3;
  std::vector<float> exists = {1, 1, 1, 1, 1, 1};
  std::vector<int> names(n * D * 4, 0);
  encodeName(names, 0, "N"); encodeName(names, 1, "CA"); encodeName(names, 2, "C");
  encodeName(names, 3, "N"); encodeName(names, 4, "CA"); encodeName(names, 5, "C");
  std::vector<int> isDna = {0, 0}, isRna = {0, 0}, isLig = {0, 0}, asym = {0, 0};
  f.L = of3::makeLayout(n, D, exists.data(), names.data(), isDna.data(), isRna.data(),
                        isLig.data(), nullptr, asym.data(), nullptr);
  f.B = b2::makeLayout(f.L, names.data(), nullptr, nullptr);
  f.xt = {
      0, 0, 0,   1.5, 0, 0,   1.5, 1.5, 0,
      3, 0, 0,   4.5, 0, 0,   4.5, 1.5, 0,
  };
  f.x = f.xt;
  f.gm = {1, 1, 1, 1, 1, 1};
  f.bf = {20, 25, 30, 35, 40, 45};
  return f;
}

void testNegativeAndZeroK() {
  auto f = makeTwoTokenFixture();
  const double* nullLogits = nullptr;
  for (int badK : {0, -1}) {
    check(b2::distogramLoss(f.B, f.xt, f.gm, nullLogits, badK, 1.0, nullptr) == 0.0,
          "distogramLoss returns 0 for K<=0 without pointer-overflow");
    check(b2::plddtLoss(f.B, f.x, f.xt, f.gm, nullLogits, badK, 4, 1.0, nullptr) == 0.0,
          "plddtLoss returns 0 for K<=0");
    check(b2::pdeLoss(f.B, f.x, f.xt, f.gm, nullLogits, badK, 1.0, nullptr) == 0.0,
          "pdeLoss returns 0 for K<=0 without pointer-overflow");
    check(b2::paeLoss(f.B, f.x, f.xt, f.gm, nullLogits, badK, 1.0, nullptr) == 0.0,
          "paeLoss returns 0 for K<=0 without pointer-overflow");
    check(b2::bfactorLoss(f.B, f.bf, nullLogits, badK, 1.0, nullptr) == 0.0,
          "bfactorLoss returns 0 for K<=0 without pointer-overflow");
  }
}

void testEmptyAndNullLayouts() {
  b2::Layout emptyB;
  emptyB.n = 0;
  emptyB.dense = 0;
  std::vector<double> x, xt, gm, bf, logits(8, 0.0), grad(8, 0.0);
  b2::DiffusionWeights W;
  auto d = b2::diffusionLoss(emptyB, x, xt, gm, 1.0, W, &grad);
  check(d.mse == 0.0 && d.lddt == 0.0 && d.total == 0.0, "diffusionLoss handles null B.L cleanly");
  check(b2::resolvedLoss(emptyB, gm, logits.data(), 2, 1.0, grad.data()) == 0.0,
        "resolvedLoss returns 0 for B.n <= 0");
  emptyB.n = -2;
  check(b2::resolvedLoss(emptyB, gm, logits.data(), 2, 1.0, grad.data()) == 0.0,
        "resolvedLoss returns 0 for negative B.n");

  // B.dense <= 0 with ligand chains in frames() must not divide by zero.
  b2::Layout zeroDense = makeTwoTokenFixture().B;
  zeroDense.dense = 0;
  zeroDense.chains = {{0, 1, 2}};
  std::vector<std::array<int, 3>> fr;
  std::vector<char> colOk;
  b2::frames(zeroDense, makeTwoTokenFixture().x, makeTwoTokenFixture().gm, fr, colOk);
  check(colOk.size() == (size_t)zeroDense.n, "frames handles B.dense <= 0 without division by zero");
}

void testShortBufferBounds() {
  auto f = makeTwoTokenFixture();
  std::vector<double> shortGm = {1.0};
  std::vector<double> shortX = {0.0, 0.0, 0.0};
  std::vector<double> shortBf = {20.0};
  std::vector<double> logits(2 * 2 * 8, 0.0), grad(2 * 2 * 8, 0.0);

  b2::DiffusionWeights W;
  std::vector<double> dx(3, 0.0);
  auto d = b2::diffusionLoss(f.B, shortX, shortX, shortGm, 1.0, W, &dx);
  check(std::isfinite(d.total), "diffusionLoss handles short gm/x/xt/dx without OOB");

  check(std::isfinite(b2::distogramLoss(f.B, shortX, shortGm, logits.data(), 8, 1.0, grad.data())),
        "distogramLoss handles short gm/xt without OOB");
  check(std::isfinite(b2::plddtLoss(f.B, shortX, shortX, shortGm, logits.data(), 8, 8, 1.0, grad.data())),
        "plddtLoss handles short gm/x/xt without OOB");
  check(std::isfinite(b2::pdeLoss(f.B, shortX, shortX, shortGm, logits.data(), 8, 1.0, grad.data())),
        "pdeLoss handles short gm/x/xt without OOB");
  check(std::isfinite(b2::paeLoss(f.B, shortX, shortX, shortGm, logits.data(), 8, 1.0, grad.data())),
        "paeLoss handles short gm/x/xt without OOB");
  check(std::isfinite(b2::resolvedLoss(f.B, shortGm, logits.data(), 2, 1.0, grad.data())),
        "resolvedLoss handles short gm without OOB");
  check(std::isfinite(b2::bfactorLoss(f.B, shortBf, logits.data(), 8, 1.0, grad.data())),
        "bfactorLoss handles short bf without OOB");
  check(!b2::notCollinear(shortX, {0, 1, 2}), "notCollinear returns false on OOB frame indices");
}

void testDistogramExcludesNonFiniteXt() {
  auto f = makeTwoTokenFixture();
  f.xt[f.B.rep[0] * 3] = std::numeric_limits<double>::quiet_NaN();
  const int K = 8;
  std::vector<double> logits(2 * 2 * K, 0.0), grad(2 * 2 * K, 0.0);
  const double loss = b2::distogramLoss(f.B, f.xt, f.gm, logits.data(), K, 1.0, grad.data());
  check(loss == 0.0, "distogramLoss excludes token with NaN xt instead of binning into bin 0");
  bool allZeroGrad = true;
  for (double g : grad) if (g != 0.0) allZeroGrad = false;
  check(allZeroGrad, "distogramLoss emits zero gradient when NaN xt leaves < 2 valid tokens");
}

}  // namespace

int main(int argc, char** argv) {
  std::string only;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--case=", 7) == 0) only = argv[i] + 7;
  }
  auto run = [&](const char* name, auto fn) {
    if (only.empty() || only == name) fn();
  };
  run("neg-k", testNegativeAndZeroK);
  run("empty-null", testEmptyAndNullLayouts);
  run("short-bufs", testShortBufferBounds);
  run("distogram-nan", testDistogramExcludesNonFiniteXt);

  if (gFails) {
    std::cerr << "boltz2loss_bounds_test FAILED (" << gFails << " checks)\n";
    return 1;
  }
  std::cout << "boltz2loss_bounds_test PASSED\n";
  return 0;
}
