// nvcc -std=c++17 -O3 --use_fast_math -arch=sm_80 -DLF_SPARSE_GRID80_ADAPTIVE=1 \
//   -DLF_SPARSE_GRID80_WIDE_S32=0 -DLF_SPARSE_GRID80_WIDE_REUSE_BIAS=1 af3/test_wide_bias_reuse.cu af3/src/sparsegrid80_tu.cu -o /tmp/test-wide-bias-reuse
#include "src/sparsegrid80.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
namespace sg = sparsegrid80;

void require(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "%s\n", what);
  std::exit(1);
}

void check(cudaError_t err) {
  if (err == cudaSuccess) return;
  std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
  std::exit(1);
}

template<class T>
struct Device {
  T* ptr = nullptr;
  explicit Device(std::size_t count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
  ~Device() { check(cudaFree(ptr)); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

void pairedTimings(cudaStream_t stream, cudaGraphExec_t baseline, cudaGraphExec_t candidate) {
  constexpr int pairs = 6, replays = 5;
  cudaEvent_t start{}, stop{};
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  const auto sample = [&](cudaGraphExec_t graph) {
    check(cudaEventRecord(start, stream));
    for (int i = 0; i < replays; ++i) check(cudaGraphLaunch(graph, stream));
    check(cudaEventRecord(stop, stream));
    check(cudaEventSynchronize(stop));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop));
    return ms / replays;
  };
  for (int i = 0; i < pairs; ++i) {
    float original, reuse;
    if (i % 2 == 0) {
      original = sample(baseline);
      reuse = sample(candidate);
    } else {
      reuse = sample(candidate);
      original = sample(baseline);
    }
    std::printf("pair=%d order=%s fresh_ms=%.6f reuse_ms=%.6f ratio=%.4f\n",
                i, i % 2 == 0 ? "fresh-first" : "reuse-first", original, reuse, original / reuse);
  }
  check(cudaEventDestroy(stop));
  check(cudaEventDestroy(start));
}

template<class T>
void execute(int n, int heads, bool transpose, bool adaptive, bool timing) {
  constexpr int step = 16, total = 33;
  constexpr std::size_t guard = 128;
  const std::size_t width = heads * sg::D_HEAD;
  const std::size_t row = n * width;
  const std::size_t outBytes = total * row * sizeof(T);
  const int stride = (n + sg::BK - 1) / sg::BK * sg::BK;
  const auto metaBytes = sg::metaBytesWide(n, step, heads);
  std::vector<half> qkvg(4 * total * row, __float2half(0));
  for (std::size_t r = 0; r < total; ++r) {
    for (int k = 0; k < n; ++k) {
      const auto base = (r * n + k) * 4 * width;
      const half v = __float2half((k < n / 2 ? 0.25f : 0.75f) + (r % 5) * 0.03125f);
      std::fill_n(qkvg.data() + base + 2 * width, width, v);
    }
  }
  std::vector<half> bias(static_cast<std::size_t>(heads) * n * stride);
  Device<half> input(qkvg.size()), pairBias(bias.size());
  Device<T> out(total * row);
  Device<unsigned char> meta(metaBytes + guard);
  Device<unsigned> overflow(1);
  check(cudaMemcpy(input.ptr, qkvg.data(), qkvg.size() * sizeof(half), cudaMemcpyHostToDevice));

  cudaStream_t stream;
  check(cudaStreamCreate(&stream));

  const auto capture = [&](bool reuseBias) {
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    sg::WideBiasReuse reuse;
    if (reuseBias) reuse.retain(meta.ptr, step);
    for (int start = 0; start < total; start += step) {
      const int rows = std::min(step, total - start);
      require(sg::launchWide<T>(input.ptr + start * 4 * row, pairBias.ptr, stride, out.ptr + start * row,
                                n, heads, rows, 0.17f, transpose, meta.ptr, overflow.ptr, stream,
                                reuseBias ? &reuse : nullptr), "WIDE declined a valid chunk");
      check(cudaGetLastError());
      reuse.ready = true;
    }
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream, &graph));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    require(nodes == (LF_SPARSE_GRID80_WIDE_REUSE_BIAS && reuseBias ? 10 : 12), "unexpected number of WIDE CUDA graph nodes");

    cudaGraphExec_t exec = nullptr;
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));
    return exec;
  };

  const auto replay = [&](cudaGraphExec_t exec) {
    check(cudaMemsetAsync(meta.ptr, 0x55, metaBytes + guard, stream));
    check(cudaMemsetAsync(out.ptr, 0xff, outBytes, stream));
    check(cudaMemsetAsync(overflow.ptr, 0, sizeof(unsigned), stream));
    check(cudaGraphLaunch(exec, stream));
    check(cudaStreamSynchronize(stream));

    unsigned bad = 0;
    check(cudaMemcpy(&bad, overflow.ptr, sizeof(unsigned), cudaMemcpyDeviceToHost));
    require(bad == 0, "invalid numerical output");
    unsigned char padding[guard];
    check(cudaMemcpy(padding, meta.ptr + metaBytes, guard, cudaMemcpyDeviceToHost));
    require(std::all_of(padding, padding + guard, [](unsigned char x) { return x == 0x55; }), "workspace guard modified");
    std::vector<T> output(total * row);
    check(cudaMemcpy(output.data(), out.ptr, outBytes, cudaMemcpyDeviceToHost));
    // Both graphs start with the same NaN fill. Byte parity alone misses a store omitted by both.
    require(std::all_of(output.begin(), output.end(), [](T v) { return std::isfinite(static_cast<float>(v)); }),
            "missing or non-finite WIDE output");
    return output;
  };

  const cudaGraphExec_t baselineGraph = capture(false);
  const cudaGraphExec_t candidateGraph = capture(true);
  // Refill bias at the same address and replay the same graphs. The first
  // aggregation must run again. Compare end-to-end output in both grids.
  std::vector<T> first;
  std::vector<half> biasRow(stride);
  for (bool flip : {false, true}) {
    for (int k = 0; k < stride; ++k) {
      const bool keep = (k < n / 2) != flip;
      biasRow[k] = __float2half(k >= n ? 0.f : keep ? 0.f : -12.f);
    }
    for (std::size_t br = 0; br < static_cast<std::size_t>(heads) * n; ++br)
      std::copy_n(biasRow.data(), stride, bias.data() + br * stride);
    check(cudaMemcpy(pairBias.ptr, bias.data(), bias.size() * sizeof(half), cudaMemcpyHostToDevice));
    const auto baseline = replay(baselineGraph);
    const auto candidate = replay(candidateGraph);
    require(std::memcmp(baseline.data(), candidate.data(), outBytes) == 0, "biased chunk reuse changed output");
    if (flip) require(std::memcmp(first.data(), candidate.data(), outBytes) != 0, "fixture did not change output");
    else first = candidate;
  }
  std::printf("PASS WIDE %s N=%d H=%d %s three chunks 12 -> %d graph nodes\n",
              adaptive ? "adaptive" : "fixed", n, heads, transpose ? "transposed" : "row-major",
              LF_SPARSE_GRID80_WIDE_REUSE_BIAS ? 10 : 12);
  if (timing) pairedTimings(stream, baselineGraph, candidateGraph);
  check(cudaGraphExecDestroy(candidateGraph));
  check(cudaGraphExecDestroy(baselineGraph));
  check(cudaStreamDestroy(stream));
}
}  // namespace

int main(int argc, char** argv) {
  const bool timing = argc == 2 && std::strcmp(argv[1], "--timing") == 0;
  require(argc == 1 || timing, "usage: test-wide-bias-reuse [--timing]");
  require(sg::wideReady(), "requires a WIDE-enabled sm_80 build");
  execute<half>(201, 4, false, false, timing);
  execute<__nv_bfloat16>(1537, 16, true, false, timing);
#if LF_SPARSE_GRID80_ADAPTIVE
  require(sg::wideAdaptReady(), "requires adaptive WIDE kernels");
  sg::WIDE_ADAPT_ON = true;
  execute<__nv_bfloat16>(601, 8, true, true, timing);
#endif
}
