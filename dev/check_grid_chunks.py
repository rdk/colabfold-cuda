"""CPU check of Ada wide-pair chunk coverage, bounds and stable small-budget plans."""
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from .probes.host_cxx import compiler_command, compiler_flags
else:
    from probes.host_cxx import compiler_command, compiler_flags

ROOT = Path(__file__).resolve().parent.parent
SOURCE = r'''
// This probe's correctness checks must run with a release CXX command too.
#undef NDEBUG
#include "af3/src/grid_chunks.h"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>

std::vector<size_t> plan(size_t total, size_t budget) {
  const size_t aligned = budget / 16 * 16;
  assert(aligned >= 16);
  std::vector<size_t> chunks;
  for (size_t left = total; left;) {
    const size_t rows = adaWideChunkRows(left, aligned);
    assert(rows > 0 && rows <= left && rows <= budget);
    if (left > rows) assert(rows % 16 == 0);
    if (aligned >= 32) {
      const size_t previous = left <= aligned ? left :
                              (left - aligned < 16 ? aligned - 16 : aligned);
      assert(rows == previous);  // Existing larger-budget behavior stays exact.
    }
    chunks.push_back(rows);
    left -= rows;
  }
  return chunks;
}

int main() {
  for (size_t total = 1; total <= 4096; ++total) {
    const auto small = plan(total, 16);
    for (size_t budget = 17; budget < 32; ++budget) assert(plan(total, budget) == small);
    for (size_t budget = 32; budget <= 512; ++budget) plan(total, budget);
  }
  // Regression: a naive >=32 -> >=16 change would return zero at this tail.
  assert(adaWideChunkRows(24, 16) == 16);
  assert(adaWideChunkRows(17, 16) == 16);
  const auto regression = plan(1944, 29);
  assert(regression == plan(1944, 28));
  assert(regression.size() == 122 && regression.back() == 8);
  assert(std::all_of(regression.begin(), regression.end() - 1, [](size_t n) { return n == 16; }));
  // Exercise size_t arithmetic beyond 32-bit indexing without constructing a huge plan.
  const size_t large = (size_t(1) << 32) + 7;
  assert(adaWideChunkRows(large, 16) == 16);
  assert(adaWideChunkRows(large, 256) == 256);
  std::cout << "PASS: coverage/bounds through 4096 rows, budgets 16..512; stable 16..31; old >=32 plans unchanged\n";
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix="grid-chunks-") as directory:
        source = Path(directory) / "check.cpp"
        binary = Path(directory) / "check"
        source.write_text(SOURCE)
        command = compiler_command()
        subprocess.run([*command, *compiler_flags(command), "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-I", str(ROOT), str(source), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    main()
