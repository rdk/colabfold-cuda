// Synthetic regression for the Hopper Seer box selector.
#include <src/flash90_4x4_common.cuh>
#include <src/seer_meta.cuh>

#include <algorithm>
#include <bitset>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using seer::ckCuda;
constexpr int heads = seer::SELECTOR_HEADS;
constexpr int width = seer::MAX_TILES;
constexpr int channels = heads * 32;
enum class Fixture { ranked, denseBias, nonfinite, mixedBias };

void check(bool ok, const char* message) {
  if (!ok) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
  }
}

template <typename T>
T* allocate(size_t count) {
  T* p = nullptr;
  ckCuda(cudaMalloc(&p, count * sizeof(T)));
  return p;
}

__host__ __device__ int winner(int head, int qt, int tiles) {
  return (tiles - 1 + 3 * head + 5 * qt) % tiles;
}

__host__ __device__ bool fullBias(Fixture fixture, int denseCount, int h, int qt, int tiles) {
  return fixture == Fixture::denseBias ||
         (fixture == Fixture::mixedBias && ((h * tiles + qt) * 73) % (heads * tiles) < denseCount);
}

uint32_t lowBits(int count) {
  return count > 0 ? ~uint32_t{0} >> (32 - count) : 0u;
}

__global__ void initBias(half* bias, int n, int stride, int tiles, bool transposed,
                         Fixture fixture, int denseCount, float tailBoost) {
  const size_t row = blockIdx.x;
  const int h = row / n, i = row % n;
  for (int j = threadIdx.x; j < stride; j += blockDim.x) {
    uint16_t bits = 0x7e00u;  // Padding is poisoned.
    if (j < n) {
      const int qt = (transposed ? j : i) / 64, kt = (transposed ? i : j) / 64;
      if (fixture == Fixture::nonfinite && h < 3) {
        bits = h == 0 ? 0xfc00u : (h == 1 ? 0x7c00u : 0x7e00u);
      } else {
        const float value = fullBias(fixture, denseCount, h, qt, tiles) ? (kt == tiles - 1 ? tailBoost : 0.f) :
            (kt == winner(h, qt, tiles) ? 0.f : -24.f);
        bits = __half_as_ushort(__float2half_rn(value));
      }
    }
    bias[row * stride + j] = __ushort_as_half(bits);
  }
}

uint32_t rankedMask(int k, int h, int qt, int tiles) {
  const int strongest = winner(h, qt, tiles);
  uint32_t mask = strongest < k ? lowBits(k) : lowBits(k - 1) | (1u << strongest);
  if (LF_FL_SP_DIAG & 1) mask |= 1u << qt;
  if (LF_FL_SP_DIAG & 4) {
    if (qt > 0) mask |= 1u << (qt - 1);
    if (qt + 1 < tiles) mask |= 1u << (qt + 1);
  }
  return mask;
}

uint32_t expectedBias(int h, int qt, int tiles, Fixture fixture, int denseCount) {
  if (fullBias(fixture, denseCount, h, qt, tiles) || (fixture == Fixture::nonfinite && h < 3)) return lowBits(tiles);
  // In each ranked row the winning tile is at least 18 log2 units above
  // the rest, even for a one-token key tail. No dropped tile triggers rescue.
  const int k = std::min(tiles, std::max(1, LF_FL_SP_MIN_K));
  const uint32_t mask = rankedMask(k, h, qt, tiles);
  return std::bitset<32>(mask).count() < 3 ? (mask | 7u) : mask;
}

uint32_t expected(int group, int h, int qt, int tiles, Fixture fixture, int denseCount) {
  if (fullBias(fixture, denseCount, h, qt, tiles) || (fixture == Fixture::nonfinite && (group == 0 || h < 3))) {
    return lowBits(tiles);
  }
  return rankedMask(std::min(tiles, LF_FL_SP_SEER_K), h, qt, tiles);
}

void printTiming(int n, int stride, bool transposed, const char* fixture, const cudaDeviceProp& info,
                 uint64_t hash, const std::vector<float>& elapsed) {
  int driver = 0, runtime = 0;
  ckCuda(cudaDriverGetVersion(&driver));
  ckCuda(cudaRuntimeGetVersion(&runtime));
  std::printf("{\"schema\":1,\"mode\":\"seer32\",\"n\":%d,\"param\":%d,\"stride\":%d,"
              "\"fixture\":\"%s\",\"device\":\"", n, transposed, stride, fixture);
  for (unsigned char byte : info.uuid.bytes) std::printf("%02x", unsigned(byte));
  std::printf("\",\"cc\":%d,\"driver\":%d,\"runtime\":%d,\"selection\":\"%016llx\","
              "\"output\":\"%016llx\",\"max_abs\":0,\"rel_rms\":0,\"ms\":[",
              10 * info.major + info.minor, driver, runtime, static_cast<unsigned long long>(hash),
              static_cast<unsigned long long>(hash));
  for (size_t i = 0; i < elapsed.size(); ++i) std::printf("%s%.9g", i ? "," : "", elapsed[i]);
  std::puts("]}");
}

void run(int n, int stride, bool transposed, Fixture fixture, const cudaDeviceProp& info,
         int repeats = 0, int denseCount = 0, const char* timingName = nullptr) {
  static_assert(LF_FL_SP_SEER_K >= 3 && LF_FL_SP_SEER_K >= LF_FL_SP_MIN_K,
                "fixture expects the bias floor to fit within Seer top-K");
  static_assert(LF_FL_SP_TAU_X10 > 0 && LF_FL_SP_TAU_X10 < 180 && LF_FL_SP_ROW_TILE_PCT > 0 &&
                LF_FL_SP_ROW_TILE_PCT < 100, "fixture expects the standard selector thresholds");
  const int tiles = (n + 63) / 64, groups = (n + 3) / 4;
  const size_t meta = static_cast<size_t>(n) * tiles * channels;
  const size_t maskCount = static_cast<size_t>(groups) * heads * width;
  const size_t words = 16 + maskCount + 32;
  constexpr size_t biasWords = heads * width;
  constexpr size_t rescueWords = biasWords + 32;
  half* bias = allocate<half>(static_cast<size_t>(heads) * n * stride);
  half* q = allocate<half>(meta);
  uint16_t* keys = allocate<uint16_t>(meta);
  float* lse = allocate<float>(static_cast<size_t>(heads) * n * width);
  float* maxima = allocate<float>(heads * width * width);
  uint8_t* bad = allocate<uint8_t>(heads * width * width);
  uint32_t* rescue = allocate<uint32_t>(rescueWords);
  uint32_t* masks = allocate<uint32_t>(words);
  cudaStream_t stream;
  ckCuda(cudaStreamCreate(&stream));

  const int tail = (n - 1) % 64 + 1;
  initBias<<<heads * n, 128, 0, stream>>>(bias, n, stride, tiles, transposed, fixture, denseCount,
                                         std::log2(64.f / tail));
  ckCuda(cudaGetLastError());
  ckCuda(cudaMemsetAsync(q, 0, meta * sizeof(half), stream));
  if (fixture == Fixture::nonfinite) ckCuda(cudaMemsetAsync(q, 0xff, sizeof(half), stream));
  ckCuda(cudaMemsetAsync(keys, 0, meta * sizeof(uint16_t), stream));
  std::vector<uint32_t> output(words);
  const auto launch = [&] {
    seer::launchSelectorTU(bias, transposed, n, stride, heads, q, keys, lse, maxima, bad,
                           rescue, masks, stream);
    ckCuda(cudaGetLastError());
  };
  const auto verify = [&](int poison) {
    const uint32_t guard = uint32_t(poison) * 0x01010101u;
    uint64_t hash = 14695981039346656037ull;
    ckCuda(cudaStreamSynchronize(stream));
    ckCuda(cudaMemcpy(output.data(), masks, words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    check(output[0] == 2u && output[1] == LF_FL_SP_DIAG && output[2] == uint32_t(tiles) &&
          output[3] == heads, "wrong box mask header");
    for (int i = 4; i < 16; ++i) check(output[i] == 0u, "uncleared box mask header");
    for (size_t i = 16 + maskCount; i < words; ++i)
      check(output[i] == guard, "box mask allocation guard changed");
    for (int g = 0; g < groups; ++g) {
      for (int h = 0; h < heads; ++h) {
        for (int qt = 0; qt < width; ++qt) {
          const size_t off = 16 + (static_cast<size_t>(g) * heads + h) * width + qt;
          const uint32_t want = qt < tiles ? expected(g, h, qt, tiles, fixture, denseCount) : guard;
          if (output[off] != want) {
            std::fprintf(stderr, "n=%d transposed=%d fixture=%d group=%d head=%d qt=%d got=%08x expected=%08x\n",
                         n, transposed, int(fixture), g, h, qt, output[off], want);
            std::exit(1);
          }
          if (qt < tiles) {
            for (int byte = 0; byte < 4; ++byte) {
              hash ^= (output[off] >> (8 * byte)) & 0xffu;
              hash *= 1099511628211ull;
            }
          }
        }
      }
    }
    return hash;
  };
  const auto preflight = [&](int poison) {
    ckCuda(cudaMemsetAsync(rescue, poison, rescueWords * sizeof(uint32_t), stream));
    ckCuda(cudaMemsetAsync(masks, poison, words * sizeof(uint32_t), stream));
    launch();
    const uint64_t hash = verify(poison);
    const uint32_t guard = uint32_t(poison) * 0x01010101u;
    std::vector<uint32_t> biasMasks(rescueWords);
    ckCuda(cudaMemcpy(biasMasks.data(), rescue, rescueWords * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (int h = 0; h < heads; ++h) {
      for (int qt = 0; qt < width; ++qt) {
        const uint32_t want = qt < tiles ? expectedBias(h, qt, tiles, fixture, denseCount) : guard;
        const uint32_t got = biasMasks[h * width + qt];
        if (got != want) {
          std::fprintf(stderr, "n=%d transposed=%d fixture=%d bias head=%d qt=%d got=%08x expected=%08x\n",
                       n, transposed, int(fixture), h, qt, got, want);
          std::exit(1);
        }
      }
    }
    for (size_t i = biasWords; i < rescueWords; ++i)
      check(biasMasks[i] == guard, "bias mask allocation guard changed");
    return hash;
  };
  const uint64_t first = preflight(0x5a);
  check(preflight(0xa5) == first, "box masks changed across replays");
  if (repeats) {
    for (int warm = 0; warm < 3; ++warm) launch();
    cudaEvent_t begin, end;
    ckCuda(cudaEventCreate(&begin));
    ckCuda(cudaEventCreate(&end));
    std::vector<float> elapsed(repeats);
    for (float& ms : elapsed) {
      ckCuda(cudaEventRecord(begin, stream));
      launch();
      ckCuda(cudaEventRecord(end, stream));
      ckCuda(cudaEventSynchronize(end));
      ckCuda(cudaEventElapsedTime(&ms, begin, end));
      check(std::isfinite(ms) && ms > 0.f, "invalid CUDA event time");
    }
    check(verify(0xa5) == first, "timed box masks differ from preflight");
    ckCuda(cudaEventDestroy(begin));
    ckCuda(cudaEventDestroy(end));
    printTiming(n, stride, transposed, timingName, info, first, elapsed);
  }
  ckCuda(cudaFree(masks));
  ckCuda(cudaFree(rescue));
  ckCuda(cudaFree(bad));
  ckCuda(cudaFree(maxima));
  ckCuda(cudaFree(lse));
  ckCuda(cudaFree(keys));
  ckCuda(cudaFree(q));
  ckCuda(cudaFree(bias));
  ckCuda(cudaStreamDestroy(stream));
}

int number(const char* text, int low, int high) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  check(end != text && *end == '\0' && value >= low && value <= high, "integer argument out of range");
  return static_cast<int>(value);
}

}  // namespace

int main(int argc, char** argv) {
  int device;
  cudaDeviceProp info{};
  ckCuda(cudaGetDevice(&device));
  ckCuda(cudaGetDeviceProperties(&info, device));
  check(info.major == 9 && info.minor == 0, "sm_90a Hopper is required");
  if (argc == 1) {
    run(385, 389, false, Fixture::ranked, info);
    run(1985, 1992, false, Fixture::denseBias, info);
    run(1985, 1992, true, Fixture::ranked, info);
    run(1984, 1985, false, Fixture::ranked, info);
    run(2033, 2037, false, Fixture::nonfinite, info);
    std::puts("Seer box masks passed");
  } else {
    check((argc == 6 || argc == 7) && std::strcmp(argv[1], "seer32") == 0,
          "usage: test-seer-box [seer32 N TRANSPOSED FIXTURE REPEATS [STRIDE]]");
    const int n = number(argv[2], 193, seer::MAX_N);
    const bool transposed = number(argv[3], 0, 1) != 0;
    const int repeats = number(argv[5], 1, 1000);
    const int stride = argc == 7 ? number(argv[6], n, INT_MAX - 128) : (n + 7) / 8 * 8;
    const char* label = argv[4];
    constexpr char prefix[] = "mixed-bias-";
    Fixture fixture = Fixture::ranked;
    int denseCount = 0;
    if (std::strcmp(label, "dense-bias") == 0) {
      fixture = Fixture::denseBias;
    } else if (std::strncmp(label, prefix, sizeof(prefix) - 1) == 0) {
      fixture = Fixture::mixedBias;
      denseCount = number(label + sizeof(prefix) - 1, 0, heads * ((n + 63) / 64));
    } else {
      check(std::strcmp(label, "ranked") == 0, "fixture must be ranked, dense-bias or mixed-bias-N");
    }
    run(n, stride, transposed, fixture, info, repeats, denseCount, label);
  }
}
