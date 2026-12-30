// nvcc -std=c++17 -O3 --use_fast_math -arch=sm_80 af3/test_wide_key_tail.cu \
//   af3/src/sparsegrid80_tu.cu af3/src/sparsegrid80_s32_tu.cu -o /tmp/test-wide-key-tail
#include "src/sparsegrid80.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
namespace sg = sparsegrid80;

void check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
    std::exit(1);
  }
}

template<class T> T* allocate(size_t count) {
  T* p;
  check(cudaMallocManaged(&p, count * sizeof(T)));
  return p;
}

template<class T> void test(int n, bool transpose) {
  constexpr int rows = 3, heads = 4, width = heads * sg::D_HEAD;
  const int keep = sg::wideKKeep(n);
  const int tailStart = (n - 1) / sg::BK * sg::BK;
  const int live = n - tailStart;
  const int stride = tailStart + sg::BK;
  const size_t elements = size_t(rows) * n * width;
  auto* qkvg = allocate<half>(4 * elements);
  auto* bias = allocate<half>(size_t(heads) * n * stride);
  auto* out = allocate<T>(elements);
  auto* meta = allocate<unsigned char>(sg::metaBytesWide(n, rows, heads));
  auto* overflow = allocate<unsigned>(1);

  // Q, K and gate are zero. Only live keys in the final physical block carry V.
  // V=3 exposes one extra zero-valued key after BF16 rounding at K192/live=3 or 6.
  std::fill_n(qkvg, 4 * elements, half(0.f));
  for (int r = 0; r < rows; ++r)
    for (int k = tailStart; k < n; ++k)
      for (int c = 0; c < width; ++c)
        qkvg[((size_t(r) * n + k) * 4 + 2) * width + c] = half(float(1 + (r + c) % 3));

  // Exactly one budget of blocks wins each list. Alternate between the
  // first full blocks and replacing the last selected block with the tail.
  for (int h = 0; h < heads; ++h) {
    for (int q = 0; q < n; ++q) {
      const bool selectTail = ((h + q / sg::WIDE_QB) % 2 == 0);
      half* row = bias + (size_t(h) * n + q) * stride;
      for (int k = 0; k < stride; ++k) {
        const bool selected = selectTail ? (k < keep - sg::BK || k >= tailStart) : k < keep;
        row[k] = half(k >= n ? NAN : selected ? 0.f : -16.f);
      }
    }
  }

  std::memset(out, 0xff, elements * sizeof(T));
  *overflow = 0;
  if (!sg::launchWide<T>(qkvg, bias, stride, out, n, heads, rows, 1.f, transpose,
                         meta, overflow, nullptr)) {
    std::fprintf(stderr, "fixed WIDE declined N=%d\n", n);
    std::exit(1);
  }
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  if (*overflow) {
    std::fprintf(stderr, "fixed WIDE overflow at N=%d\n", n);
    std::exit(1);
  }

  // Every selected logit is equal and sigmoid(0) = 1/2. The denominator
  // counts only live selected keys, including an aligned block of eight.
  for (int r = 0; r < rows; ++r) {
    for (int q = 0; q < n; ++q) {
      const size_t pos = transpose ? size_t(q) * rows + r : size_t(r) * n + q;
      for (int c = 0; c < width; ++c) {
        const bool selected = ((c / sg::D_HEAD + q / sg::WIDE_QB) % 2 == 0);
        const int value = 1 + (r + c) % 3;
        const float expected = selected ? 0.5f * value * live / (keep - sg::BK + live) : 0.f;
        const float got = float(out[pos * width + c]);
        if (got != float(T(expected))) {
          std::fprintf(stderr, "N=%d K=%d tr=%d row=%d q=%d c=%d got=%g expected=%g\n",
                       n, keep, int(transpose), r, q, c, got, float(T(expected)));
          std::exit(1);
        }
      }
    }
  }
  check(cudaFree(overflow));
  check(cudaFree(meta));
  check(cudaFree(out));
  check(cudaFree(bias));
  check(cudaFree(qkvg));
}
}  // namespace

int main() {
  if (!sg::wideReady()) {
    std::fprintf(stderr, "requires fixed WIDE on SM80\n");
    return 1;
  }
  for (int first : {609, 1537}) {
    for (int n = first; n < first + sg::BK; ++n) {
      test<half>(n, false);
      test<__nv_bfloat16>(n, true);
    }
  }
  std::puts("fixed WIDE key tails passed");
}
