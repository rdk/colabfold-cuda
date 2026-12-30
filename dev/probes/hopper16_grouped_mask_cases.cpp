#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define __device__
#define __forceinline__ inline
#define LF_FL16_SEER_WIDE 1
namespace fl90 {
#include "groups.inc"
}
using fl90::Wide16Groups;
using std::min;
constexpr int MAX_TILES16 = 64;
int __popcll(uint64_t value) { return __builtin_popcountll(value); }
void __syncthreads() {}
struct Coordinates { int x, y; } blockIdx{};
struct Params { const uint32_t* spBuf; int rows; };
struct Shape {
  int tiles, rows, heads, offset;
  uint32_t diag;
  int groups() const { return (rows + 3) / 4; }
  int tokens() const { return tiles * 64 - 1; }
};

struct Packet {
  uint32_t header[16]{};
  std::array<uint64_t, 17 * 16 * MAX_TILES16> masks{};
};
static_assert(offsetof(Packet, masks) == 16 * sizeof(uint32_t));

#define LF_FL16_SEER_GROUPS 0
template<int PAIR8>
uint64_t legacy(Params p, int n, int heads, int qt0, int row, int h, bool trip, bool pair) {
  constexpr bool SPARSE = true, GATED = true;
  const int tiles = (n + 63) / 64, qt1 = tiles;
#include "mask_reader.inc"
  return getItemMask(qt0 * 64, row, h, trip, pair);
}
#undef LF_FL16_SEER_GROUPS
#define LF_FL16_SEER_GROUPS 1
template<int PAIR8>
uint64_t grouped(Params p, int n, int heads, int qt0, int row, int h, bool trip, bool pair) {
  constexpr bool SPARSE = true, GATED = true;
  const int tiles = (n + 63) / 64, qt1 = tiles;
#include "mask_reader.inc"
  return getItemMask(qt0 * 64, row, h, trip, pair);
}

void writeGroup(int g, int h, int tid, int rows, int heads, int tiles, int chunkRow0, uint32_t spDiag,
                const uint64_t* picked, uint32_t* spBuf) {
  const int r0 = 4 * g, rEnd = std::min(rows, r0 + 4);
  blockIdx = {g, h};
#include "layout.inc"
#include "group_writer.inc"
}

template<class Pick>
void preparePackets(Packet& query, Packet& group, Shape shape, Pick pick) {
  const auto [tiles, rows, heads, offset, diag] = shape;
  assert(size_t(shape.groups()) * heads * MAX_TILES16 <= query.masks.size());
  std::fill_n(group.header, 16, ~uint32_t{0});
  auto* queryHeader = query.header;
  queryHeader[0] = 3;
  queryHeader[1] = diag;
  queryHeader[2] = tiles;
  queryHeader[3] = heads;
  queryHeader[4] = offset;
  queryHeader[5] = rows;
  for (int g = 0; g < shape.groups(); ++g) {
    for (int h = 0; h < heads; ++h) {
      uint64_t* picked = &query.masks[(size_t(g) * heads + h) * MAX_TILES16];
      for (int qt = 0; qt < tiles; ++qt) picked[qt] = pick(g, h, qt);
      for (int tid = 0; tid <= Wide16Groups::PAIR; ++tid)
        writeGroup(g, h, tid, rows, heads, tiles, offset, diag, picked, group.header);
    }
  }
  for (int i = 0; i < 16; ++i) {
    const uint32_t expected = i == 0 ? Wide16Groups::TAG : queryHeader[i];
    if (group.header[i] != expected) {
      std::fprintf(stderr, "group header[%d]=%u, expected %u\n", i, group.header[i], expected);
      std::exit(1);
    }
  }
}

constexpr uint64_t threeKeys = (1ull << 4) | (1ull << 5) | (1ull << 6);

void checkRowPins() {
  for (bool paired : {false, true}) {
    // The quad crosses a boundary within one group. The pair crosses it between groups.
    const Shape shape = paired ? Shape{18, 8, 5, 60, 2} : Shape{16, 4, 5, 61, 2};
    Packet query, group;
    preparePackets(query, group, shape, [](int g, int, int) { return threeKeys | (g ? 1ull << 9 : 0); });
    const int qt = paired ? 16 : 0;
    const uint64_t expected = threeKeys | 3ull | (paired ? 1ull << 9 : 0);
    const auto byQuery = legacy<1>({query.header, shape.rows}, shape.tokens(), shape.heads, qt, 0, 0, false, paired);
    const auto byGroup = grouped<1>({group.header, shape.rows}, shape.tokens(), shape.heads, qt, 0, 0, false, paired);
    if (byQuery != expected || byGroup != expected) {
      std::fprintf(stderr, "%s: TAG=3=%llx TAG=4=%llx expected=%llx\n",
                   paired ? "PAIR8 second row group" : "Unaligned final row pin",
                   static_cast<unsigned long long>(byQuery), static_cast<unsigned long long>(byGroup),
                   static_cast<unsigned long long>(expected));
      std::exit(1);
    }
  }
  std::puts("Both unaligned row-pin cases passed");
}

size_t check(Shape shape) {
  const auto [tiles, rows, heads, offset, diag] = shape;
  const int groups = shape.groups(), n = shape.tokens();
  const uint64_t valid = tiles == 64 ? ~0ull : (1ull << tiles) - 1;
  Packet queryPacket, groupPacket;
  preparePackets(queryPacket, groupPacket, shape, [heads = shape.heads, valid](int g, int h, int qt) {
    const uint64_t index = (size_t(g) * heads + h) * MAX_TILES16 + qt;
    // Leave the row tiles and their neighbors absent from the input masks.
    const uint64_t sample = (0x9e3779b97f4a7c15ull * (index + 1)) & ~0xfull;
    return (sample | threeKeys) & valid;
  });
  const Params query{queryPacket.header, rows}, group{groupPacket.header, rows};
  size_t checked = 0;
  for (int slot = 0; slot <= Wide16Groups::PAIR; ++slot) {
    const bool pair = slot == Wide16Groups::PAIR;
    const bool trip = !pair && slot >= Wide16Groups::TRIP;
    const int qt = Wide16Groups::start(tiles, slot), width = pair ? 2 : trip ? 3 : 4;
    if (qt < 0 || qt + width > tiles || (pair && groups % 2 != 0)) continue;
    for (int g = 0; g < groups; g += pair ? 2 : 1) {
      for (int h = 0; h < heads; ++h) {
        const bool rem1 = tiles % 4 == 1;
        const auto expected = rem1 ? legacy<2>(query, n, heads, qt, 4 * g, h, trip, pair)
                                   : legacy<1>(query, n, heads, qt, 4 * g, h, trip, pair);
        const auto actual = rem1 ? grouped<2>(group, n, heads, qt, 4 * g, h, trip, pair)
                                 : grouped<1>(group, n, heads, qt, 4 * g, h, trip, pair);
        if (actual != expected) {
          std::fprintf(stderr, "tiles=%d rows=%d heads=%d offset=%d diag=%u g=%d h=%d slot=%d: %llx != %llx\n",
                       tiles, rows, heads, offset, diag, g, h, slot,
                       static_cast<unsigned long long>(actual), static_cast<unsigned long long>(expected));
          std::exit(1);
        }
        ++checked;
      }
    }
  }
  return checked;
}

int main() {
  checkRowPins();
  size_t checked = 0;
  for (int tiles = 16; tiles <= 64; ++tiles)
    for (int rows : {1, 4, 5, 8, 9, 65})
      for (int heads : {5, 10, 16})
        for (int offset : {0, 1, 61, 63, 64, 127})
          for (uint32_t diag : {0u, 2u, 8u, 10u})
            checked += check({tiles, rows, heads, offset, diag});
  std::printf("%zu exact TAG=3/TAG=4 mask comparisons passed\n", checked);
}
