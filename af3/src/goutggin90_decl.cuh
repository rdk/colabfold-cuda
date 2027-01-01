// goutggin90_decl.cuh - goutggin90's parameter blocks, layouts and kernel declarations. The bodies: goutggin90_kernels.cuh, compiled in goutggin90_tu.cu alone; the launchers: goutggin90.cuh
// goutggin90.cuh - fused row goutg90K + column gin90K on Hopper (sm_90a), included inside namespace gout90 (gout90.cuh).
// Eliminates the full bf16 pair write->strided-transposed-read round trip (and 592 kernel launches + bias memsets) between
// pairAttention1 (row, tr=false) and pairAttention2 (col, tr=true):
//   - 100%-resident weights (zero weight reloads): sWout (32 KB) + sWg (32 KB) + sWqkv (96 KB) + sWb[4][128] (1 KB) = 161 KB.
//   - 2 warpgroups (256 threads, up to 255 regs/thread), each owning 16 KB sP + 16 KB sXY (sX gathered, reused as sY for Q/K/V).
//   - Double-pipelined with 1 stage via split pFull/xFull barriers: next tile's sP loads during Q/K/V WGMMAs; next tile's sX loads
//     during next tile's Phase 1a (gate LN + Wg WGMMA).
//   - EDGE mode (1 <= n % 64 <= 16, e.g. 261 tail=5, 522 tail=10): packs 4 consecutive rows of the short tail into one 64-row tile
//     ({64, 16, 4} loads/pair store, 4x {128, 1, 16}/{64, 1, 16} transposed qkvgOut stores), cutting 261-tok tiles 1305 -> 1110 (-15%).
#pragma once

struct FuseGin {
  bool want = false, done = false, swapBias = false, k8 = false, q8 = false;
  const float *gmQ = nullptr, *btQ = nullptr;
  const half *WqCol = nullptr, *WbCol = nullptr;
  half *out = nullptr, *bias = nullptr;
  int stride = 0;
  float qs = 0.f;
  float vScale = 1.f;
  bool qh = false;   // (QH: the f16 queries were written times qs)
  float vShift = 0.f;   // (V shift: the V this producer wrote is V + vShift, flash90 subtracts it - set only where the folded q|k|v rows carried it)
};

template <int RW_ = 2>
struct LayGG_ {
  static constexpr int RW = RW_, NTHR = RW * 128, HTILE = 16384;
  static constexpr int WOUT_O = 0;
  static constexpr int WG_O   = (RW == 3) ? 16384 : 32768;
  static constexpr int WQKV_O = (RW == 3) ? 32768 : 65536;
  static constexpr int P_O = WQKV_O + 3 * 32768;             // RW=2: 163,840
  static constexpr int XY_O = P_O + RW * HTILE;              // RW=2: 196,608
  static constexpr int WB_O = XY_O + RW * HTILE;             // RW=2: 229,376
  static constexpr int BAR_O = WB_O + 1024;                  // RW=2: 230,400: wBar + pFull[2] + xFull[2] = 40 B
  static constexpr int AF_O = BAR_O + (RW == 3 ? 128 : 64);  // RW=2: 230,464: sGmG + sBtG + sGmQ = 3 * 512 = 1,536 B
  static constexpr int SMEM = AF_O + 3 * 512;                // RW=2: 232,000 <= 232,448
  // #304 K136 (FOLD=true only, no sWb/sGm): Q=(0,16384), K=(32768,50176), B=(49152,66560), V=(67584,83968)
  static constexpr int K136_P_O = WQKV_O + 100352;           // RW=2: 165,888; RW=3 (GO_E8): 133,120
  static constexpr int K136_XY_O = K136_P_O + RW * HTILE;    // RW=2: 198,656; RW=3 (GO_E8): 182,272
  static constexpr int K136_BAR_O = K136_XY_O + RW * HTILE;  // RW=2: 231,424; RW=3 (GO_E8): 231,424
  static constexpr int K136_SMEM = K136_BAR_O + (RW == 3 ? 128 : 64); // RW=2: 231,488; RW=3: 231,552 <= 232,448
  static_assert((RW == 3 || SMEM <= 232448) && K136_SMEM <= 232448, "goutgGin90K shared memory");
};
using LayGG = LayGG_<2>;
struct LayGG3F16 {
  static constexpr int RW = 3, NTHR = 384, HTILE = 16384;
  static constexpr int WOUT_O = 0, WG_O = 32768, WQKV_O = 65536;
  static constexpr int K136_P_O = WQKV_O + 100352;              // 165,888
  static constexpr int K136_XY_O = K136_P_O;                    // 165,888 (shared per-WG 16 KiB buffer for P, X, Y!)
  static constexpr int K136_BAR_O = K136_P_O + RW * HTILE;      // 215,040
  static constexpr int K136_SMEM = K136_BAR_O + 128;            // 215,168 <= 232,448
  static_assert(K136_SMEM <= 232448, "LayGG3F16 shared memory");
};

struct ParamsGG {
  CUtensorMap mx;       // gathered f16 [pairs][C]: dims {C, pairs, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;       // pair bf16 [n][n][C]: dims {C, n, n}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;       // Wout_row K-major f16 [C][C]: box {64, 128, 1}, 128B swizzle
  CUtensorMap mwg;      // Wq_row K-major f16 [512][C]: gate at row 384, box {64, 128, 1}, 128B swizzle
  CUtensorMap mwqkv;    // Wq_col K-major f16 [512][C]: Q/K/V at rows 0/128/256, box {64, 128, 1}, 128B swizzle
  CUtensorMap mo;       // col qkvgOut f16 [n (b)][n (a)][512]: dims {512, n, n}, box {64, 1, 64}, 128B swizzle
  CUtensorMap mo8;      // col qkvgOut bytes [n (b)][n (a)][1024]: dims {1024, n, n}, box {128, 1, 64}, 128B swizzle
  const half* wbKm;     // kMajor(Wb_col, 128, 16): first 4 rows are [4][128] f16
  const float *gmG, *btG, *gmQ, *btQ;
  half* bias;
  int n, tilesRow, tiles, stride;
  bool swap;
  float q8s;
  float qhs = 0.f;   // QH: the f16 queries' scale (0 = unscaled; flash90.cuh's QH)
  float vs = 1.f;
  bool prePair = false;
  uint64_t xProp = 0, pOutProp = 0, qkvProp = 0;
  float pOutFrac = 0.f;
  bool evenDeal = true;   // (AF3_GG_EVEN, default on: see the deal in goutgGin90K)
  int pf = 0;   // (AF3_GG_PF: the next tile's gathered x loaded as soon as this one's is in registers, and into registers before the
                // q / k / v epilogues take its buffer - as toutGin90K's product)
  uint32_t* dynCtr = nullptr;
  float e8hg = 0.5f, e8io = 1.f; // (AF3_GOUT_E8: 0.5/swg for folded gate tanh, 1/(4*swo) for Wout residual)
  // (claude, PV8T column / AF3_PV8=4) TT: transposed tiles - a tile is 64 consecutive a at one b (ar = b, b0 = a0), through boxes
  // {.., 1, 64} / {.., 64, 1} and swapped coordinates, so the tile's V is 64 consecutive KEYS of column-attention row b and goes
  // out once more as e4m3 V^T (mv8t, toutGin90K's row layout). The bias's (i, j) roles flip with p.swap on the host
  bool tt = false, v8t = false, tto = false, v8only = false;   // (tto: TT tiles b-fastest - concurrent tiles share an a-block: AF3_GG_TTO)
  CUtensorMap mk8t;     // (K8T: e4m3 K; Blk32K when !K8: f16 [rg4*4+h][8*T][64][32] SW64)
  int k8tT = 0; bool k8tOn = false, kv8p = false, qPk = false;
  bool blk32kOn = false, blk32kOnly = false;
  uint32_t v8sc = 0x4c004c00u;
  int x8 = 0;           // (#438B: gathered input is e4m3 [rows][n][128], 8 KiB SW128 TMA, 16B private LDSM order)
  CUtensorMap mv8t;
  bool q8_16 = false;   // (#1122 BIO-RAT Q8E4: store pre-scaled 16a2 Q in E4M3, decoded to FP16 in flash90)
  uint8_t kvrnd8 = 0;   // (#1163: 8a2 QKV8 analytic scaled truncation: 0=off, 1=q1k2v0, 2=q1k2v1, 3=q1k1v1)
  unsigned* pvOvf = nullptr;
  // (#1223b Stage 2: fused XOR4/XOR8 4:1 K/V store for regular interior tiles)
  const int* tkTileSlot = nullptr;
  uint8_t* tkKvDst = nullptr;
  int tkTilesM = 0, tkRg4 = 0, tkG = 0;
  CUtensorMap mtkK;
  uint8_t* lmKvDst = nullptr;
  int lmRg4 = 0;
};

struct ParamsGGE : ParamsGG {
  CUtensorMap mxEdge;   // gathered f16 [n][n][C]: box {64, 16, 4}, 128B swizzle
  CUtensorMap mpEdge;   // pair bf16 [n][n][C]: box {64, 16, 4}, 128B swizzle
  CUtensorMap moEdge;   // col qkvgOut f16 [n][n][512]: box {64, 1, 16}, 128B swizzle
  CUtensorMap mo8Edge;  // col qkvgOut bytes [n][n][1024]: box {128, 1, 16}, 128B swizzle
  int bodyTiles;
};
template <bool K8, bool Q8, typename PT = ParamsGG, bool SM = false, bool FOLD = false, bool DYN = false, bool GO_E8 = false, bool K136 = false, int RW = 2, bool KVRND = false, bool HACC = false, bool QPK16 = false, bool TK = false, int CF = 0>
__global__ void __launch_bounds__(LayGG_<RW>::NTHR, 1) goutgGin90K(const __grid_constant__ PT p);
__global__ void foldZeroSumRowsK(const half* __restrict__ src, int ldN, int n0,
 const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst, float kshift, float vshift, int rnd = 0);
struct GgQkvS8W { const int8_t* wQkv = nullptr; const int8_t* wB = nullptr; const float* dSc = nullptr; bool permQk = false; };
