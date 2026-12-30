// ginw90pp.cuh - ginw90F16K256's 16-bit writer with 32-bit sums, its two consumer warpgroups taking turns (Hopper, sm_90a): the same
// normalised rows, products and sums, so the same bytes. (ginw90_tu.cu's: after ginw90.cuh.)
//
// ginw90F16K256's warpgroups hold 64 rows each and take every 256-column block together: both multiply, then both store, and the tensor
// cores wait for the stores. Here both read all 128 normalised rows, and take 128-column blocks alternately: one's products run
// while the other stores. (Not at 256 channels, Chai-1's and Protenix-2's: gin256F16W128K in turns is 2-5% faster alone, and no fold was.)
#pragma once
namespace ginw90 {
template <int C> struct LayPP {
  static constexpr int SLOT = 128 * 64 * 2, STGN = 2, NSL = C <= 320 ? 7 : C <= 384 ? 6 : C <= 448 ? 5 : 4;
  static constexpr int W_O = BM * C * 2, STAGE_O = W_O + NSL * SLOT, BAR_O = STAGE_O + NCWG * STGN * STG_BUF, SMEM = BAR_O + 256;
};
static_assert(LayPP<320>::SMEM <= 232448 && LayPP<384>::SMEM <= 232448 && LayPP<448>::SMEM <= 232448 && LayPP<512>::SMEM <= 232448, "ginw90 turns shared memory");

template <int C>
__global__ void __launch_bounds__(NTHR, 1) ginw90F16TurnK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayPP<C>;
  constexpr int KC = C / 64, NB = C / 32, NSL = L::NSL, STGN = L::STGN, SLOT = L::SLOT;     // (NB: 4 C columns in blocks of 128)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t *sX = smem, *sW = smem + L::W_O, *sStage = smem + L::STAGE_O;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *wFull = bars, *wEmpty = bars + NSL, *order = wEmpty + NSL;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < NSL; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4); }
    mbar_init(order, 4); mbar_init(order + 1, 4);
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if (p.bias) { prefetch_map(&p.tm_o8); }
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b)
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSL; const uint32_t u = w / NSL;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            mbar_expect(wFull + s, b == NB ? 2048u : (uint32_t)SLOT);
            tma_load_3d(sW + s * SLOT, b == NB ? &p.tm_o8 : &p.tm_w, wFull + s, 64 * kc, b == NB ? 0 : 128 * b, 0);
          }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const unsigned sgMask = 0xffu << (sg * 8);
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  uint32_t w = 0, eb = 0, item = 0, mine = 0;
  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(3, 256);      // (the rows are both warpgroups': written again once neither multiplies by them)

    // ---- 8-lane/row LDG.128 -> STS.128 fused bf16 LayerNorm (4 rows/warp in parallel)
    {
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        const size_t qq = base + u4 + sg;
        size_t src = p.q0 + qq;
        if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
        const bool ok = qq < p.rows;
        const __nv_bfloat16* rp = p.pair + src * C;
        float v[KC][8];
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const uint4 x = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
          v[sl][0] = bflo(x.x); v[sl][1] = bfhi(x.x);
          v[sl][2] = bflo(x.y); v[sl][3] = bfhi(x.y);
          v[sl][4] = bflo(x.z); v[sl][5] = bfhi(x.z);
          v[sl][6] = bflo(x.w); v[sl][7] = bfhi(x.w);
#pragma unroll
          for (int e = 0; e < 8; ++e) { s += v[sl][e]; ss = fmaf(v[sl][e], v[sl][e], ss); }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          s += __shfl_xor_sync(sgMask, s, o);
          ss += __shfl_xor_sync(sgMask, ss, o);
        }
        const float mean = s * (1.f / C);
        const float r = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * r;
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u4 + sg);
        const uint32_t off = swz128(trow, (uint32_t)(slane << 4));
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const int ch = sl * 64 + (slane << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
          const uint32_t h0 = pack_h2(fmaf(fmaf(v[sl][0], r, nmr), g0.x, b0.x), fmaf(fmaf(v[sl][1], r, nmr), g0.y, b0.y));
          const uint32_t h1 = pack_h2(fmaf(fmaf(v[sl][2], r, nmr), g0.z, b0.z), fmaf(fmaf(v[sl][3], r, nmr), g0.w, b0.w));
          const uint32_t h2 = pack_h2(fmaf(fmaf(v[sl][4], r, nmr), g1.x, b1.x), fmaf(fmaf(v[sl][5], r, nmr), g1.y, b1.y));
          const uint32_t h3 = pack_h2(fmaf(fmaf(v[sl][6], r, nmr), g1.z, b1.z), fmaf(fmaf(v[sl][7], r, nmr), g1.w, b1.w));
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(sX_u + (uint32_t)sl * 16384u + off), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(3, 256);

    // a block's products over all the channels: `one` is a 64-channel slab's, with the sums' start or without
    auto products = [&](auto one) {
      mbar_wait(order + cw, (mine & 1) ^ (cw == 0 ? 1u : 0u));
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        const int s = (w + kc) % NSL;
        mbar_wait(wFull + s, ((w + kc) / NSL) & 1);
        wgmma_fence();
        one(kc, sW_u + (uint32_t)(s * SLOT));
        wgmma_commit();
        if (kc) {
          wgmma_wait1();
          __syncwarp();
          if (lane == 0) { mbar_arrive(wEmpty + (w + kc - 1) % NSL); }
        }
      }
      if (lane == 0) { mbar_arrive(order + (1 - cw)); }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w + KC - 1) % NSL); }
      ++mine;
    };
    const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
#pragma unroll 1
    for (int b = b0; b < b1; ++b, ++item, w += KC) {
      if ((int)(item & 1) != cw) continue;
      if (b < NB) {
        float a0[64], a1[64];
        products([&](int kc, uint32_t wa) {
          const uint64_t dx0 = smem_desc128(sX_u + (uint32_t)(kc * 16384)), dx1 = smem_desc128(sX_u + (uint32_t)(kc * 16384 + 8192)), dw = smem_desc128(wa);
          if (kc == 0) { chunk128f16<1>(a0, dx0, dw); chunk128f16<1>(a1, dx1, dw); }
          else         { chunk128f16<0>(a0, dx0, dw); chunk128f16<0>(a1, dx1, dw); }
        });
#pragma unroll
        for (int i = 0; i < 64; ++i) { asm volatile("" : "+f"(a0[i]), "+f"(a1[i]) :: "memory"); }
        const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
        const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const int ch = h & 1, col0 = 128 * b + 64 * ch;
          const float (&acc)[64] = h < 2 ? a0 : a1;
          const bool gate = (p.qb != nullptr) && (col0 >= 3 * C);
          const int gateOff = col0 - 3 * C;
          const float m = (col0 >= 2 * C && col0 < 3 * C) ? p.vs : 1.f;
          uint8_t* sbuf = sStage + (cw * STGN + (eb % STGN)) * STG_BUF;
          ++eb;
          const uint32_t sb_u = smem_u32(sbuf);
          uint32_t hA[8], hB[8];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int cc = 8 * ch + c;
            float f0 = 0.f, f1 = 0.f;
            if (gate) {
              const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + 8 * c + 2 * q));
              f0 = bv.x; f1 = bv.y;
            }
            hA[c] = pack_h2(fmaf(acc[4 * cc], m, f0), fmaf(acc[4 * cc + 1], m, f1));
            hB[c] = pack_h2(fmaf(acc[4 * cc + 2], m, f0), fmaf(acc[4 * cc + 3], m, f1));
          }
          if (elect) { tma_wait_read1(); }
          named_bar_sync(bar, 128);
#pragma unroll
          for (int c2 = 0; c2 < 4; ++c2) {
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4), hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
          }
          fence_proxy_async();
          named_bar_sync(bar, 128);
          if (elect) { tma_store_3d(&p.tm_o, sbuf, col0, (int)(row0 + 64 * (h >> 1)), 0); tma_commit(); }
        }
      } else {
        float a0[8], a1[8];
        products([&](int kc, uint32_t wa) {
          const uint64_t dx0 = smem_desc128(sX_u + (uint32_t)(kc * 16384)), dx1 = smem_desc128(sX_u + (uint32_t)(kc * 16384 + 8192)), dw = smem_desc128(wa);
          if (kc == 0) { chunk16f16<1>(a0, dx0, dw); chunk16f16<1>(a1, dx1, dw); }
          else         { chunk16f16<0>(a0, dx0, dw); chunk16f16<0>(a1, dx1, dw); }
        });
#pragma unroll
        for (int i = 0; i < 8; ++i) { asm volatile("" : "+f"(a0[i]), "+f"(a1[i]) :: "memory"); }
        constexpr float L2E = 1.4426950408889634f;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const float (&acc)[8] = rr < 2 ? a0 : a1;
          const size_t row = row0 + 64 * (rr >> 1) + 16 * wiw + g + 8 * (rr & 1);
          if (row >= p.rows) { continue; }
          const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
          const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
          const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
          for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int h = 8 * c + 2 * q + e;
              if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(L2E * acc[4 * c + 2 * (rr & 1) + e]); }
            }
          }
        }
      }
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

void launchF16TurnTU(int C, unsigned grid, const Params& p, cudaStream_t stream) {
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce(ginw90F16TurnK<CC>, a, (size_t)LayPP<CC>::SMEM, "ginw90::ginw90F16TurnK<C>");
    ginw90F16TurnK<CC><<<grid, NTHR, LayPP<CC>::SMEM, stream>>>(p);
  };
  if (C == 320) go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
  else if (C == 448) go(std::integral_constant<int, 448>{});
  else go(std::integral_constant<int, 512>{});
}

// 16-bit Hopper RS-WGMMA grid-attention input projection for C=384 (both exact FP32-acc and --approx FP16-acc):
// 4-row burst-preloaded LayerNorm -> ldmatrix into A[24][4] in registers -> 2x96 KB weight ring ->
// single-burst m64n128k16 RS-WGMMA + merged 2-barrier 128-col TMA epilogue (0 register spills, byte-exact to
// ginw90F16TurnK<384> and ginw90F16K256<384, true>).
template <int C> struct LayRSH {
  static constexpr int KC = C / 64, K16 = C / 16, NB = C / 32;
  static constexpr int NSLOT = 2, SLOT = 128 * C * 2;
  static constexpr int STAGE_O = NSLOT * SLOT, BAR_O = STAGE_O + NCWG * 2 * STG_BUF, SMEM = BAR_O + 128;
};
static_assert(LayRSH<384>::SMEM <= 232448 && LayRSH<320>::SMEM <= 232448, "ginw90F16RS128K smem");

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <int OFF, int SD>
GW90_DEVI void rsMma128f32(float (&d)[64], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %68, %70;\nmov.b64 db, {lb, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, db, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %68, %70;\nmov.b64 db, {lb, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, db, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  }
}
template <int K16, int... I>
GW90_DEVI void rsProduct128F(float (&acc)[64], const uint32_t (&a)[K16][4], uint64_t db, std::integer_sequence<int, I...>) {
  ([&] {
    if constexpr (I == 0) rsMma128f32<0, 0>(acc, a[0], (uint32_t)db, (uint32_t)(db >> 32));
    else rsMma128f32<(I / 4) * 16384 + (I % 4) * 32, 1>(acc, a[I], (uint32_t)db, (uint32_t)(db >> 32));
  }(), ...);
}
GW90_DEVI void tma3McastH(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4, 0}], [%2], %5;\n"
               :: "r"(dst), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "h"(mask) : "memory");
}
GW90_DEVI void mbarArriveRemoteH(uint64_t* bar, uint32_t peer) {
  uint32_t raddr;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(raddr) : "r"(smem_u32(bar)), "r"(peer));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(raddr) : "memory");
}
template <int OFF, int SD>
GW90_DEVI void rsMma128f16h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, db, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, db, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  }
}
template <int OFF, int SD>
GW90_DEVI void rsMma16f16(float (&d)[8], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %12, %14;\nmov.b64 db, {lb, %13};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, db, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %12, %14;\nmov.b64 db, {lb, %13};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, db, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(blo),"r"(bhi),"n"(OFF >> 4));
  }
}
template <int K16, int... I>
GW90_DEVI void rsProduct128H(uint32_t (&acc)[32], const uint32_t (&a)[K16][4], uint64_t db, std::integer_sequence<int, I...>) {
  ([&] {
    if constexpr (I == 0) rsMma128f16h<0, 0>(acc, a[0], (uint32_t)db, (uint32_t)(db >> 32));
    else rsMma128f16h<(I / 4) * 16384 + (I % 4) * 32, 1>(acc, a[I], (uint32_t)db, (uint32_t)(db >> 32));
  }(), ...);
}
template <int K16, int... I>
GW90_DEVI void rsProduct16B(float (&acc)[8], const uint32_t (&a)[K16][4], uint64_t db, std::integer_sequence<int, I...>) {
  ([&] {
    if constexpr (I == 0) rsMma16f16<0, 0>(acc, a[0], (uint32_t)db, (uint32_t)(db >> 32));
    else rsMma16f16<(I / 4) * 2048 + (I % 4) * 32, 1>(acc, a[I], (uint32_t)db, (uint32_t)(db >> 32));
  }(), ...);
}
GW90_DEVI void rsFence4(uint32_t (&a)[4]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
}
GW90_DEVI void rsFence32(uint32_t (&d)[32]) {
  asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
    "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
    "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
    "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]) :: "memory");
}
#endif

template <int C, bool HACC = true, bool CL2 = false>
__global__ void __launch_bounds__(NTHR, 1) ginw90F16RS128K(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayRSH<C>;
  constexpr int KC = L::KC, K16 = L::K16, NB = L::NB, NSLOT = L::NSLOT, SLOT = L::SLOT;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sStage = smem + L::STAGE_O;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* empty = full + NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const uint32_t rank = CL2 ? ((uint32_t)blockIdx.x & 1u) : 0u;
  const uint32_t peer = rank ^ 1u;
  const int clId = CL2 ? ((int)blockIdx.x >> 1) : (int)blockIdx.x;
  const int clStride = CL2 ? ((int)gridDim.x >> 1) : (int)gridDim.x;
  const int clTiles = CL2 ? ((p.tiles + 1) / 2) : p.tiles;
  const int nIter = clTiles > clId ? (clTiles - clId + clStride - 1) / clStride : 0;
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, CL2 ? 4 : 2); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if (p.bias) { prefetch_map(&p.tm_o8); }
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  const uint32_t smU = smem_u32(smem);
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t seq = 0;
      auto nextSlot = [&](int& s, uint32_t& cyc) { s = (int)(seq & 1u); cyc = seq >> 1; ++seq; };
      for (int t = 0; t < nIter; ++t) {
        const size_t rt0 = CL2 ? ((size_t)(clId + t * clStride) * 2u) : (size_t)(clId + t * clStride);
        const bool needW = rt0 * BM < p.wRows;
        int s; uint32_t cyc;
        nextSlot(s, cyc);
        if (cyc > 0) mbar_wait(empty + s, (cyc - 1u) & 1u);
        mbar_arrive(full + s);
        if (needW) {
          for (int b = 0; b < NB; ++b) {
            nextSlot(s, cyc);
            if (cyc > 0) mbar_wait(empty + s, (cyc - 1u) & 1u);
            mbar_expect(full + s, (uint32_t)SLOT);
#pragma unroll
            for (int k = 0; k < KC; ++k) {
              if constexpr (CL2) {
                if (rank == 0u) tma3McastH(smU + (uint32_t)(s * SLOT + k * 16384), &p.tm_w, full + s, 64 * k, 128 * b, 3u);
              } else {
                tma_load_3d(smem + s * SLOT + k * 16384, &p.tm_w, full + s, 64 * k, 128 * b, 0);
              }
            }
          }
        }
        if (p.bias) {
          nextSlot(s, cyc);
          if (cyc > 0) mbar_wait(empty + s, (cyc - 1u) & 1u);
          mbar_expect(full + s, (uint32_t)(KC * 2048));
#pragma unroll
          for (int k = 0; k < KC; ++k) {
            if constexpr (CL2) {
              if (rank == 0u) tma3McastH(smU + (uint32_t)(s * SLOT + k * 2048), &p.tm_o8, full + s, 64 * k, 0, 3u);
            } else {
              tma_load_3d(smem + s * SLOT + k * 2048, &p.tm_o8, full + s, 64 * k, 0, 0);
            }
          }
        }
      }
    }
    if constexpr (CL2) {
      asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const unsigned sgMask = 0xffu << (sg * 8);
  const int bar = 1 + cw;
  const bool elect = (wiw == 0 && lane == 0);
  const unsigned n = (unsigned)p.n;
  auto arriveEmpty = [&](int s) {
    if (elect) {
      mbar_arrive(empty + s);
      if constexpr (CL2) mbarArriveRemoteH(empty + s, peer);
    }
  };
  uint32_t seq = 0;
  for (int t = 0; t < nIter; ++t) {
    const size_t rt0 = CL2 ? ((size_t)(clId + t * clStride) * 2u) : (size_t)(clId + t * clStride);
    const size_t rt = CL2 ? (rt0 + (size_t)rank) : rt0;
    const size_t row0 = rt * BM;
    const size_t wg0 = row0 + 64 * cw;
    const bool needW = rt0 * BM < p.wRows;
    const bool writeW = wg0 < p.wRows;

    const int s0First = (int)(seq & 1u);
    const uint32_t cyc0 = seq >> 1; ++seq;
    mbar_wait(full + s0First, cyc0 & 1u);
    const uint32_t s0U = smU + (uint32_t)(s0First * SLOT);
    {
      uint4 rawAll[4][KC];
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const size_t qq = base + 4 * r + sg;
        size_t src = p.q0 + qq;
        if (p.tr) { const unsigned U = (unsigned)src, a_ = U / n; src = (size_t)(U - a_ * n) * n + a_; }
        const bool ok = qq < p.rows;
        const __nv_bfloat16* rp = p.pair + src * C;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          rawAll[r][sl] = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const uint32_t wv[4] = {rawAll[r][sl].x, rawAll[r][sl].y, rawAll[r][sl].z, rawAll[r][sl].w};
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float v0 = bflo(wv[k]), v1 = bfhi(wv[k]);
            s += v0; ss = fmaf(v0, v0, ss);
            s += v1; ss = fmaf(v1, v1, ss);
          }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          s += __shfl_xor_sync(sgMask, s, o);
          ss += __shfl_xor_sync(sgMask, ss, o);
        }
        const float mean = s * (1.f / C);
        const float rv = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * rv;
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + 4 * r + sg);
        const uint32_t off = swz128(trow, (uint32_t)(slane << 4));
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const int ch = sl * 64 + (slane << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
          const uint4 x = rawAll[r][sl];
          const uint32_t h0 = pack_h2(fmaf(fmaf(bflo(x.x), rv, nmr), g0.x, b0.x), fmaf(fmaf(bfhi(x.x), rv, nmr), g0.y, b0.y));
          const uint32_t h1 = pack_h2(fmaf(fmaf(bflo(x.y), rv, nmr), g0.z, b0.z), fmaf(fmaf(bfhi(x.y), rv, nmr), g0.w, b0.w));
          const uint32_t h2 = pack_h2(fmaf(fmaf(bflo(x.z), rv, nmr), g1.x, b1.x), fmaf(fmaf(bfhi(x.z), rv, nmr), g1.y, b1.y));
          const uint32_t h3 = pack_h2(fmaf(fmaf(bflo(x.w), rv, nmr), g1.z, b1.z), fmaf(fmaf(bfhi(x.w), rv, nmr), g1.w, b1.w));
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(s0U + (uint32_t)sl * 16384u + off), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
    }
    named_bar_sync(bar, 128);
    uint32_t a[K16][4];
    {
      const int row = cw * 64 + 16 * wiw + (lane & 15);
#pragma unroll
      for (int k = 0; k < K16; ++k) {
        const uint32_t chunk = (uint32_t)(2 * (k & 3) + (lane >> 4));
        const uint32_t addr = s0U + (uint32_t)((k >> 2) * 16384) + (uint32_t)row * 128u + ((chunk ^ ((uint32_t)row & 7u)) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[k][0]), "=r"(a[k][1]), "=r"(a[k][2]), "=r"(a[k][3]) : "r"(addr) : "memory");
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);
    arriveEmpty(s0First);

    auto epilogue128H = [&](const uint32_t (&accH)[32], int b) {
      if (!writeW) return;
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
      named_bar_sync(bar, 128);
      const int colB = 128 * b;
      const bool gateB = (p.qb != nullptr) && (colB >= 3 * C);
      const uint32_t vsHB = (p.vs != 1.f && colB >= 2 * C && colB < 3 * C) ? pack_h2(p.vs, p.vs) : 0u;
#if LF_Q16_BYTES
      const bool asE4B = (p.q8s != 0.f) && (colB < C || colB >= 3 * C);
#else
      const bool asE4B = false;
#endif
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col0 = colB + 64 * h;
        bool gate = gateB;
        uint32_t vsH = vsHB;
        bool asE4 = asE4B;
        if constexpr ((C & 127) != 0) {
          gate = (p.qb != nullptr) && (col0 >= 3 * C);
          vsH = (p.vs != 1.f && col0 >= 2 * C && col0 < 3 * C) ? pack_h2(p.vs, p.vs) : 0u;
#if LF_Q16_BYTES
          asE4 = (p.q8s != 0.f) && (col0 < C || col0 >= 3 * C);
#endif
        }
        const int gateOff = col0 - 3 * C;
        uint8_t* sbuf = sStage + (cw * 2 + h) * STG_BUF;
        const uint32_t sb_u = smem_u32(sbuf);
        auto getAB = [&](int c, uint32_t& oA, uint32_t& oB) {
          const int cc = 8 * h + c;
          if (gate) {
#if LF_Q16_BYTES
            const int gc = p.q8s != 0.f ? 16 * (c >> 1) + 4 * q + 2 * (c & 1) : 8 * c + 2 * q;
#else
            const int gc = 8 * c + 2 * q;
#endif
            const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + gc));
            const uint32_t b2 = pack_h2(bv.x, bv.y);
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(oA) : "r"(accH[2 * cc]),     "r"(b2));
            asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(oB) : "r"(accH[2 * cc + 1]), "r"(b2));
          } else {
            oA = accH[2 * cc];
            oB = accH[2 * cc + 1];
            if (vsH != 0u) { asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(oA) : "r"(vsH)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(oB) : "r"(vsH)); }
          }
        };
#if LF_Q16_BYTES
        if (asE4) {
          const float s8 = col0 < C ? p.q8s : 16.f; const uint32_t qs = pack_h2(s8, s8), sw64 = (uint32_t)((srow >> 1) & 3);
          auto e4 = [&](uint32_t x0, uint32_t x1) -> uint32_t {
            uint16_t u, v;
            asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(x0) : "r"(qs)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(x1) : "r"(qs));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(u) : "r"(x0)); asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(v) : "r"(x1));
            return (uint32_t)u | ((uint32_t)v << 16);
          };
#pragma unroll
          for (int c2 = 0; c2 < 2; ++c2) {
            uint32_t a0, b0, a1, b1;
            getAB(4 * c2 + 0, a0, b0); getAB(4 * c2 + 1, a1, b1);
            const uint32_t w0 = e4(a0, a1), w1 = e4(b0, b1);
            getAB(4 * c2 + 2, a0, b0); getAB(4 * c2 + 3, a1, b1);
            const uint32_t w2 = e4(a0, a1), w3 = e4(b0, b1);
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            stsm_x4(sb_u + (uint32_t)srow * 64u + ((gran ^ sw64) << 4), w0, w1, w2, w3);
          }
          continue;
        }
#endif
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          uint32_t a0, b0, a1, b1;
          getAB(2 * c2 + 0, a0, b0); getAB(2 * c2 + 1, a1, b1);
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4), a0, b0, a1, b1);
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        uint8_t* sb0 = sStage + (cw * 2 + 0) * STG_BUF;
        uint8_t* sb1 = sStage + (cw * 2 + 1) * STG_BUF;
#if LF_Q16_BYTES
        if constexpr ((C & 127) != 0) {
          const int c0 = colB, c1 = colB + 64;
          const bool e0 = (p.q8s != 0.f) && (c0 < C || c0 >= 3 * C);
          const bool e1 = (p.q8s != 0.f) && (c1 < C || c1 >= 3 * C);
          if (e0) { tma_store_3d(&p.tm_vt, sb0, c0 < C ? c0 : (c0 + 3 * C), (int)wg0, 0); }
          else    { tma_store_3d(&p.tm_o,  sb0, c0,                         (int)wg0, 0); }
          if (e1) { tma_store_3d(&p.tm_vt, sb1, c1 < C ? c1 : (c1 + 3 * C), (int)wg0, 0); }
          else    { tma_store_3d(&p.tm_o,  sb1, c1,                         (int)wg0, 0); }
        } else if (asE4B) {
          const int c0 = colB < C ? colB : (colB + 3 * C);
          tma_store_3d(&p.tm_vt, sb0, c0,      (int)wg0, 0);
          tma_store_3d(&p.tm_vt, sb1, c0 + 64, (int)wg0, 0);
        } else
#endif
        {
          tma_store_3d(&p.tm_o, sb0, colB,      (int)wg0, 0);
          tma_store_3d(&p.tm_o, sb1, colB + 64, (int)wg0, 0);
        }
        tma_commit();
      }
    };

    auto epilogue128F = [&](const float (&acc)[64], int b) {
      if (!writeW) return;
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
      named_bar_sync(bar, 128);
      const int colB = 128 * b;
      const bool gateB = (p.qb != nullptr) && (colB >= 3 * C);
      const float mB = (colB >= 2 * C && colB < 3 * C) ? p.vs : 1.f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col0 = colB + 64 * h;
        bool gate = gateB;
        float m = mB;
        if constexpr ((C & 127) != 0) {
          gate = (p.qb != nullptr) && (col0 >= 3 * C);
          m = (col0 >= 2 * C && col0 < 3 * C) ? p.vs : 1.f;
        }
        const int gateOff = col0 - 3 * C;
        uint8_t* sbuf = sStage + (cw * 2 + h) * STG_BUF;
        const uint32_t sb_u = smem_u32(sbuf);
        auto getAB = [&](int c, uint32_t& oA, uint32_t& oB) {
          const int cc = 8 * h + c;
          float f0 = 0.f, f1 = 0.f;
          if (gate) {
            const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + 8 * c + 2 * q));
            f0 = bv.x; f1 = bv.y;
          }
          oA = pack_h2(fmaf(acc[4 * cc], m, f0), fmaf(acc[4 * cc + 1], m, f1));
          oB = pack_h2(fmaf(acc[4 * cc + 2], m, f0), fmaf(acc[4 * cc + 3], m, f1));
        };
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          uint32_t a0, b0, a1, b1;
          getAB(2 * c2 + 0, a0, b0); getAB(2 * c2 + 1, a1, b1);
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4), a0, b0, a1, b1);
        }
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        uint8_t* sb0 = sStage + (cw * 2 + 0) * STG_BUF;
        uint8_t* sb1 = sStage + (cw * 2 + 1) * STG_BUF;
        tma_store_3d(&p.tm_o, sb0, colB,      (int)wg0, 0);
        tma_store_3d(&p.tm_o, sb1, colB + 64, (int)wg0, 0);
        tma_commit();
      }
    };

    if (needW) {
#pragma unroll 1
      for (int b = 0; b < NB; ++b) {
        const int s = (int)(seq & 1u); const uint32_t cyc = seq >> 1; ++seq;
        mbar_wait(full + s, cyc & 1u);
        if constexpr (HACC) {
          uint32_t accH[32];
#pragma unroll
          for (int k = 0; k < K16; ++k) rsFence4(a[k]);
          wgmma_fence();
          rsProduct128H<K16>(accH, a, smem_desc128(smU + (uint32_t)(s * SLOT)), std::make_integer_sequence<int, K16>{});
          wgmma_commit();
          if (elect) tma_wait_all();
          wgmma_wait0();
          rsFence32(accH);
#pragma unroll
          for (int k = 0; k < K16; ++k) rsFence4(a[k]);
          arriveEmpty(s);
          epilogue128H(accH, b);
        } else {
          float acc[64];
#pragma unroll
          for (int k = 0; k < K16; ++k) rsFence4(a[k]);
          wgmma_fence();
          rsProduct128F<K16>(acc, a, smem_desc128(smU + (uint32_t)(s * SLOT)), std::make_integer_sequence<int, K16>{});
          wgmma_commit();
          if (elect) tma_wait_all();
          wgmma_wait0();
          fence_regs(acc);
#pragma unroll
          for (int k = 0; k < K16; ++k) rsFence4(a[k]);
          arriveEmpty(s);
          epilogue128F(acc, b);
        }
      }
    }

    if (p.bias) {
      float accB[8];
      const int s = (int)(seq & 1u); const uint32_t cyc = seq >> 1; ++seq;
      mbar_wait(full + s, cyc & 1u);
#pragma unroll
      for (int k = 0; k < K16; ++k) rsFence4(a[k]);
      wgmma_fence();
      rsProduct16B<K16>(accB, a, smem_desc128(smU + (uint32_t)(s * SLOT)), std::make_integer_sequence<int, K16>{});
      wgmma_commit();
      wgmma_wait0();
      fence_regs(accB);
#pragma unroll
      for (int k = 0; k < K16; ++k) rsFence4(a[k]);
      arriveEmpty(s);
      constexpr float L2E = 1.4426950408889634f;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) { continue; }
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a_ = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a_, jj = p.swap ? a_ : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(L2E * accB[4 * c + 2 * rr + e]); }
          }
        }
      }
    }
  }
  if (elect) tma_wait_all();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

template <int CC, bool HACC, bool CL2>
static void launchRS128One(int sms, const Params& p, cudaStream_t stream) {
  constexpr size_t sm = (size_t)LayRSH<CC>::SMEM;
  if constexpr (CL2) {
    static LF_TLS bool readyCl = false;
    lf_tu::setSmemOnce((ginw90F16RS128K<CC, HACC, true>), readyCl, sm, "ginw90::ginw90F16RS128K<C,CL2>");
    const int clTiles = (p.tiles + 1) / 2;
    const unsigned grid = (unsigned)std::min(clTiles * 2, sms & ~1);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(NTHR);
    cfg.dynamicSmemBytes = sm; cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, (ginw90F16RS128K<CC, HACC, true>), p);
    if (e != cudaSuccess) { fprintf(stderr, "ginw90F16RS128K<%d,CL2> launch failed: %s\n", CC, cudaGetErrorString(e)); exit(1); }
  } else {
    static LF_TLS bool ready = false;
    lf_tu::setSmemOnce((ginw90F16RS128K<CC, HACC, false>), ready, sm, "ginw90::ginw90F16RS128K<C>");
    const unsigned grid = (unsigned)std::min(p.tiles, sms);
    ginw90F16RS128K<CC, HACC, false><<<grid, NTHR, sm, stream>>>(p);
  }
}

void launchF16RS128TU(int C, bool hacc, int sms, const Params& p, cudaStream_t stream) {
#if LF_GINW16_RS320
  if (C == 320 && (!hacc || LF_GINW16_RS320_HACC)) {
    static const bool clOk320 = [] {
      int dev = 0, cl = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&cl, cudaDevAttrClusterLaunch, dev);
      return cl != 0;
    }();
    if (!hacc) {
      if (clOk320 && p.tiles >= 2) { launchRS128One<320, false, true>(sms, p, stream); }
      else                         { launchRS128One<320, false, false>(sms, p, stream); }
      return;
    }
#if LF_GINW16_RS320_HACC
    if (clOk320 && p.tiles >= 2) { launchRS128One<320, true, true>(sms, p, stream); }
    else                         { launchRS128One<320, true, false>(sms, p, stream); }
    return;
#endif
  }
#endif
  if (C != 384) {
    fprintf(stderr, "ginw90::launchF16RS128TU: unsupported width C=%d (hacc=%d)\n", C, (int)hacc);
    exit(1);
  }
  if (hacc) {
    launchRS128One<384, true, false>(sms, p, stream);
    return;
  }
  static const bool clOk = [] {
    int dev = 0, cl = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cl, cudaDevAttrClusterLaunch, dev);
    return cl != 0;
  }();
  if (clOk && p.tiles >= 2) launchRS128One<384, false, true>(sms, p, stream);
  else                      launchRS128One<384, false, false>(sms, p, stream);
}
}  // namespace ginw90
