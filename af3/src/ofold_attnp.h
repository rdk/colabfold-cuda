#pragma once
#include <cuda_fp16.h>

namespace ofo {

// o[b, i, h, :] = softmax_j(q[b,i,h,:].k[b,j,h,:] / sqrt(D) + bias[b % bP, h, i, j], key mask) v[b, j, h, :]
// masked keys are -inf; a row with no unmasked key gives zero (OFold's multihead_attention).
struct AttnP {
  const float *q, *k, *v; float* o;
  int B, Lq, Lk, H, D;
  long long ldq, ldk, ldv, ldo;            // per position (row) strides; head h at +h*D
  const float* bias; int bP; long long bB, bH, bQ, bK;
  const half* biasH;                       // (or the bias in f16: the token refiner's, on the default path)
  const float* mask; int mP; long long mB, mQ, mK;   // 1 keep, 0 masked
};

}  // namespace ofo
