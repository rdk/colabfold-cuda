// c++ -std=c++17 tests/scratch_release_test.cpp -o /tmp/scratch-release && /tmp/scratch-release
#undef NDEBUG  // Keep these checks active under release build flags.
#include "../af3/src/scratch_release.h"
#include <cassert>

int main() {
  // A private buffer has no slot mapping. Its name is checked directly.
  assert(scratchNameMatches("tri.a", {"tri.a"}));
  assert(!scratchNameMatches("tri.abf", {"tri.a"}));
  assert(scratchNameMatches("grid.sp.meta", {"grid.sp."}));
  assert(!scratchNameMatches("grid.spill", {"grid.sp."}));

  // grid.sp.meta and tri.a take turns in slot 0. The same release also
  // matches a different slot whose only owner is grid.sp.pbsel.
  const std::map<std::string, int> aliases = {
    {"grid.sp.meta", 0}, {"tri.a", 0}, {"grid.sp.pbsel", 1}, {"grid.spill", 2}
  };
  using Slots = std::set<std::string>;
  assert((scratchSlotsToRelease({"grid.sp."}, aliases, {}) == Slots{"slot.0", "slot.1"}));
  assert(scratchSlotsToRelease({"grid.sp."}, aliases, {0, 1}) == Slots{"slot.1"});
  assert(scratchSlotsToRelease({"tri.a"}, aliases, {0}).empty());
  assert((scratchSlotsToRelease({"grid.sp.", "tri.a"}, aliases, {0, 1}) == Slots{"slot.0", "slot.1"}));
  assert(scratchSlotsToRelease({}, aliases, {0}).empty());
}
