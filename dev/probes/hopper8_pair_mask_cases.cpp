#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define __device__
#define __forceinline__ inline
#include "group.inc"

#define LF_FL_SP_SEER 1
#define LF_FL8_SP_SEER_4K 1
#define LF_FL_SEER_JOINT 1

namespace {
constexpr int heads = 4;
constexpr uint64_t bit(int key) { return uint64_t{1} << key; }
int __popcll(uint64_t value) { return __builtin_popcountll(value); }

struct Params { const uint32_t* spBuf; int rows; };

template<int PAIR8>
uint64_t read(const Params& p, int tiles, int row, int head, int queryTile, bool trip, bool pair) {
  constexpr bool SPARSE = true;
  using SpMaskT = uint64_t;
  const int qt1 = tiles;
#include "reader.inc"
  return getItemMask(64 * queryTile, row, head, trip, pair);
}

// Tag 2 has 32-bit words and a 32-slot stride; tag 3 has 64-bit words and a 64-slot stride.
template<class Word>
struct Table {
  uint32_t header[16]{};
  Word words[4][heads][8 * sizeof(Word)]{};
};

int checks = 0;
void expect(uint64_t got, uint64_t wanted, int n, int row, int head, int qt) {
  if (got != wanted) {
    std::fprintf(stderr, "N=%d row=%d head=%d qt=%d: got %llx, expected %llx\n", n, row, head, qt,
                 static_cast<unsigned long long>(got), static_cast<unsigned long long>(wanted));
    std::exit(1);
  }
  ++checks;
}

template<class Word, int PAIR8>
void check(int n) {
  static_assert(offsetof(Table<Word>, words) == 16 * sizeof(uint32_t));
  const int tiles = (n + 63) / 64, pairQt = tiles - 2;
  // A remainder-one PAIR8 has a triple immediately before the pair. Remainder two has a quad.
  constexpr bool trip = PAIR8 == 2;
  constexpr int count = trip ? 3 : 4;
  const int previousQt = pairQt - count;
  for (int rows = 13; rows <= 16; ++rows) {
    for (int row : {0, 8}) {
      for (int h = 0; h < heads; ++h) {
        Table<Word> table{};
        table.header[0] = sizeof(Word) == 4 ? 2 : 3;
        table.header[2] = tiles;
        table.header[3] = heads;
        // Poison unrelated heads, row groups and all query padding with a distinct key.
        for (auto& group : table.words)
          for (auto& head : group)
            for (auto& word : head) word = 7u | bit(3);
        auto& lo = table.words[row / 4][h];
        auto& hi = table.words[row / 4 + 1][h];
        lo[pairQt]     = 7u | bit(4);
        lo[pairQt + 1] = 7u | bit(5);
        hi[pairQt]     = 7u | bit(6);
        hi[pairQt + 1] = 7u | bit(tiles - 1);

        const Params p{table.header, rows};
        expect(read<PAIR8>(p, tiles, row, h, pairQt, false, true),
               7u | bit(4) | bit(5) | bit(6) | bit(tiles - 1), n, row, h, pairQt);

        // The preceding triple/quad uses one four-row group at a time.
        uint64_t previous = 7;
        for (int i = 0; i < count; ++i) {
          lo[previousQt + i] = 7u | bit(8 + i);
          previous |= bit(8 + i);
        }
        expect(read<PAIR8>(p, tiles, row, h, previousQt, trip, false), previous, n, row, h, previousQt);
        expect(read<PAIR8>(p, tiles, row + 4, h, previousQt, trip, false),
               7u | bit(3), n, row + 4, h, previousQt);
      }
    }
  }
}
}  // namespace

int main() {
  check<uint32_t, 2>(1056);
  check<uint64_t, 2>(1056);
  check<uint32_t, 1>(1152);
  check<uint64_t, 1>(1152);
  check<uint64_t, 2>(3872);
  check<uint64_t, 1>(3968);
  std::printf("PASS Hopper8 PAIR8 mask unions (%d checks)\n", checks);
}
