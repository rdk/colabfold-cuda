// Host stand-ins record each ldmatrix request and return distinct register words.
// Keep these fixture assertions active with release compiler flags.
#undef NDEBUG

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>

constexpr int BK = 64, BIAS_B = 8192, StageBytes = 65536;
constexpr uint32_t Poison = 0xdeadbeefu;
constexpr uint16_t NegInf = 0xfc00u;

struct Load {
  uint32_t address;
  bool transpose;
};

std::array<Load, 4> loads;
int loadsUsed = 0;

uint32_t word(int index) {
  return (0x3c00u + index) << 16 | (0x3400u + index);
}

void recordLoad(uint32_t (&out)[4], uint32_t address, bool transpose) {
  assert(loadsUsed < int(loads.size()));
  loads[loadsUsed] = {address, transpose};
  for (int i = 0; i < 4; ++i) out[i] = word(4 * loadsUsed + i);
  ++loadsUsed;
}

void ldsm4x(uint32_t (&out)[4], uint32_t address) { recordLoad(out, address, false); }
void ldsm4x_t(uint32_t (&out)[4], uint32_t address) { recordLoad(out, address, true); }

#define FL90_DEVI inline
#include "terminal_bias.inc"

template <int Width, bool Last, bool Transpose>
int check(int tile, int live, int lane, int stage, int query) {
  constexpr uint32_t base = 0x150;
  const auto panel = [](int i) {
    // Transposed panels are contiguous stripes. Standard panels toggle
    // shared-memory address bits 5 and 6 while keeping the low bits.
    return Transpose ? base + 2048u * i : 16u * ((base / 16u) ^ (2u * i));
  };
  const int tokens = tile * BK + live;
  int checked = 0;
  for (int path = 0; path < (Width == BK ? 3 : 2); ++path) {
    uint32_t bias[16];
    std::fill_n(bias, 16, Poison);
    loadsUsed = 0;
    if (path == 0) {
      loadBiasMaskXor4x4<Width, Last, StageBytes, Transpose>(tile, query, stage, tokens, lane, base, bias);
    } else if (path == 1) {
      loadBiasMask4x4<Width, Last, StageBytes, Transpose>(tile, query, stage, tokens, lane,
          panel(0), panel(1), panel(2), panel(3), bias);
    } else {
      loadBiasMask4x4<Width, Last, StageBytes, Transpose, true>(tile, query, stage, tokens, lane,
          panel(0), panel(1), panel(2), panel(3), bias);
    }

    assert(loadsUsed == Width / 16);
    for (int i = 0; i < loadsUsed; ++i) {
      assert(loads[i].address == panel(i) + stage * StageBytes + query * BIAS_B);
      assert(loads[i].transpose == Transpose);
    }
    for (int i = 0; i < 16; ++i) {
      uint32_t expected = Poison;
      if (i < Width / 4) {
        const int key = 8 * (i / 2) + 2 * lane;
        const uint32_t original = word(i);
        const uint32_t low = Last && key >= live ? NegInf : original & 0xffffu;
        const uint32_t high = Last && key + 1 >= live ? NegInf : original >> 16;
        expected = (high << 16) | low;
      }
      assert(bias[i] == expected);
      ++checked;
    }
  }
  return checked;
}

template <int Width>
int checkBucket() {
  int checked = 0;
  for (int live = Width - 15; live <= Width; ++live) {
    for (int tile : {0, 15, 63}) {
      for (int lane = 0; lane < 4; ++lane) {
        checked += check<Width, true, false>(tile, live, lane, 2, 0);
        checked += check<Width, true, true>(tile, live, lane, 1, 3);
        // Keep the same boundary input to test the masking-disabled specialization.
        checked += check<Width, false, false>(tile, live, lane, 0, 1);
        checked += check<Width, false, true>(tile, live, lane, 2, 3);
      }
    }
  }
  return checked;
}

int main() {
  const int checked = checkBucket<16>() + checkBucket<32>() + checkBucket<48>() + checkBucket<64>();
  std::printf("Hopper16 terminal bias: %d exact register-word checks across live widths 1–64\n", checked);
}
