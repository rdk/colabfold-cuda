// Host dispatch glue for Chai-1 shared-weight single-pass triOutDualTrans90{,F16}K.
// Included inside af3/src/pairtrack.cuh after ef2/src/pair90.cuh; active when LF_CHAI_SHARED_TRIOUT=1 (16b) or LF_CHAI_SHARED_TRIOUT8=1 (8b).
#pragma once
#if (LF_CHAI_SHARED_TRIOUT || LF_CHAI_SHARED_TRIOUT8) && defined(LF_AF3_MAIN_TU)

namespace chai_dt90 {

inline bool sharedWeightsOk(const std::string& Tn1, const std::string& Tn2) {
  static LF_TLS std::map<std::tuple<int, std::string, std::string>, bool> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { cache.clear(); });
    hooked = true;
  }
  int dev = 0;
  CK(cudaGetDevice(&dev));
  const auto key = std::make_tuple(dev, Tn1, Tn2);
  const auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return false;
  // The eager probe can borrow a scratch word until its D2H copy completes.
  auto* diff = scratch<uint32_t>("chai.dt90.diff." + std::to_string(dev), 1, false);
  if (!diff) return false;
  verifySharedDeviceWeights(
      TRI90_F(Tn1 + "leftNormInputScale"),  TRI90_F(Tn2 + "leftNormInputScale"),
      TRI90_F(Tn1 + "leftNormInputOffset"), TRI90_F(Tn2 + "leftNormInputOffset"),
      TRI90_F(Tn1 + "centerNormScale"),     TRI90_F(Tn2 + "centerNormScale"),
      TRI90_F(Tn1 + "centerNormOffset"),    TRI90_F(Tn2 + "centerNormOffset"),
      TRI90_FH(Tn1 + "gatingLinear"),       TRI90_FH(Tn2 + "gatingLinear"),
      TRI90_FH(Tn1 + "outputProjection"),   TRI90_FH(Tn2 + "outputProjection"),
      diff, STREAM);
  CK(cudaGetLastError());
  uint32_t hDiff = 1u;
  CK(cudaMemcpyAsync(&hDiff, diff, sizeof(hDiff), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  const bool ok = hDiff == 0u;
  cache[key] = ok;
  return ok;
}

#if LF_CHAI_SHARED_TRIOUT
inline bool triOutDualTrans16(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
                              int L, int Lp, const std::string& Tn1, const std::string& Tn2, const std::string& TrN) {
  // Isolate to 16-bit (--no-fp8) jobs so 8-bit (--fp8) jobs keep their confidence pass untouched.
  if (!(LF_TRIOUT_DUAL_TRANS16 && !fp8Asked90() && PAIR16 && hopperKernels() && tri90::use(L) && tri90::smCount() >= 114 &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD)) return false;
  if (!sharedWeightsOk(Tn1, Tn2)) return false;
  if (!capturingNow()) (void)fl90::pvOvfDev();
  unsigned* pvOvf = fl90::pvOvfSlot();
  if (!pvOvf) return false;
  constexpr int TIK = 512;
  const tri90::TriOutW& tw = tri90::getTriOutW(Tn1, false);
  const tri90::TransW& trw = tri90::getTransW(TrN, TIK, false);
  const tri90::Grid gd = tri90::grid(L, Lp);
  if (!launch16(prod1, prod2, pair, output, tw.wp, trw.w1, trw.w2,
                TRI90_F(Tn1 + "leftNormInputScale"), TRI90_F(Tn1 + "leftNormInputOffset"),
                TRI90_F(Tn1 + "centerNormScale"), TRI90_F(Tn1 + "centerNormOffset"),
                TRI90_F(TrN + "inputLayerNormScale"), TRI90_F(TrN + "inputLayerNormOffset"),
                pvOvf, gd.nr, gd.nc, gd.pr, gd.pc, tri90::smCount(), STREAM))
    return false;
  CK(cudaGetLastError());
  fl90::PV_HACC_USED = true;
  return true;
}
#endif

#if LF_CHAI_SHARED_TRIOUT8
inline bool triOutDualTrans8(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
                             int L, int Lp, const std::string& Tn1, const std::string& Tn2, const std::string& TrN) {
  if (!(PAIR16 && fp8TriHopper() && tri90::outputMode(L) == 1 && tri90::smCount() >= 114 &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD)) return false;
  if (!sharedWeightsOk(Tn1, Tn2)) return false;
  if (!capturingNow()) (void)fl90::pvOvfDev();
  unsigned* pvOvf = fl90::pvOvfSlot();
  if (!pvOvf) return false;
  constexpr int TIK = 512;
  const tri90::TriOutW& tw = tri90::getTriOutW(Tn1, true);
  const tri90::TransW& trw = tri90::getTransW(TrN, TIK, true);
  const tri90::Grid gd = tri90::grid(L, Lp);
  if (!launch8(prod1, prod2, pair, output, tw.wp, tw.w8, trw.w1e, trw.w2e, tw.sg, trw.s1, trw.s2,
               TRI90_F(Tn1 + "leftNormInputScale"), TRI90_F(Tn1 + "leftNormInputOffset"),
               TRI90_F(Tn1 + "centerNormScale"), TRI90_F(Tn1 + "centerNormOffset"),
               TRI90_F(TrN + "inputLayerNormScale"), TRI90_F(TrN + "inputLayerNormOffset"),
               pvOvf, gd.nr, gd.nc, gd.pr, gd.pc, tri90::smCount(), STREAM))
    return false;
  CK(cudaGetLastError());
  fl90::PV_HACC_USED = true;
  return true;
}
#endif

}  // namespace chai_dt90
#endif
