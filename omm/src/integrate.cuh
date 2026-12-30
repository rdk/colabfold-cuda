// Langevin "middle" integration (OpenMM's LangevinMiddleIntegrator), mixed precision: positions and velocities double,
// forces float. A step:
//   v += dt f/m;  constrain v
//   x' = x + v dt/2;  v = a v + sqrt(kT (1 - a^2)/m) N(0,1);  x' += v dt/2     (a = exp(-gamma dt))
//   constrain x' (against x);  v += (x'_constrained - x'_unconstrained)/dt;  x = x'
// (the thermostatted v is kept: v = (x' - x)/dt would average the velocities either side of the kick and cool the
// system to half its temperature - which is how it showed)
//   remove the centre-of-mass momentum (OpenMM's CMMotionRemover, every step)
// Constraints: clusters (a water; a heavy atom with its hydrogens) of up to 4 atoms and 3 constraints, a thread a cluster.
// Velocities: the constraint equations are linear, so each cluster's (up to 3x3) system is solved exactly, once.
// Positions: SETTLE for a water (analytic, Miyamoto & Kollman 1992, as GROMACS and OpenMM), iterated SHAKE to a relative
// tolerance for the rest. (Iterated RATTLE and SHAKE on every cluster were 41 + 30 us a step on DHFR.)
// Random numbers: Philox-4x32-10 counter-based on (seed, atom, step) - no state, so a captured graph replays correctly.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

#ifndef LF_OMM_LEAN_STEP
#define LF_OMM_LEAN_STEP 0
#endif

namespace omm {

// water: atom[0] is the oxygen, atom[1..2] the hydrogens, dOH and dHH its distances (SETTLE); otherwise SHAKE
struct Cluster { int atom[4]; int na, nc; int ca[3], cb[3]; float d2[3]; int water; double dOH, dHH; };

__device__ __forceinline__ uint4 philox(uint4 ctr, uint2 key) {
#pragma unroll
    for (int r = 0; r < 10; r++) {
        unsigned long long p0 = (unsigned long long)0xD2511F53u * ctr.x, p1 = (unsigned long long)0xCD9E8D57u * ctr.z;
        uint4 n = make_uint4((unsigned)(p1 >> 32) ^ ctr.y ^ key.x, (unsigned)p1, (unsigned)(p0 >> 32) ^ ctr.w ^ key.y, (unsigned)p0);
        ctr = n; key.x += 0x9E3779B9u; key.y += 0xBB67AE85u;
    }
    return ctr;
}
// three standard normals by Box-Muller in single precision (the noise needs to be Gaussian, not to 1e-16; in double the
// logarithms and sines were most of the step kernel)
__device__ __forceinline__ double3 gauss3(unsigned seed, int atom, unsigned long long step) {
    uint4 r = philox(make_uint4((unsigned)atom, (unsigned)step, (unsigned)(step >> 32), 0x6f6d6du), make_uint2(seed, 0x5eedu));
    const float s = 2.3283064365386963e-10f;    // 2^-32
    float u1 = (r.x + 0.5f) * s, u2 = (r.y + 0.5f) * s, u3 = (r.z + 0.5f) * s, u4 = (r.w + 0.5f) * s;
    float m1 = sqrtf(-2.f * __logf(u1)), m2 = sqrtf(-2.f * __logf(u3)), s1, c1, s2, c2;
    sincospif(2.f * u2, &s1, &c1); sincospif(2.f * u4, &s2, &c2);
    return make_double3(m1 * c1, m1 * s1, m2 * c2);
}

struct IntegratorConsts { double dt, inv_dt, a, kT, L[3], invL[3]; unsigned seed; float tol; double off[3]; };   // (off: a triclinic box's b_x, c_x, c_y)
__constant__ IntegratorConsts IC;

__device__ __forceinline__ double wrapd(double d, int k) { return d - IC.L[k] * rint(d * IC.invL[k]); }   // (a double divide was a quarter of the step kernel's instructions)
// a displacement's nearest image, OpenMM's z-then-y-then-x reduction (a triclinic box's; a rectangular one's is wrapd's)
__device__ __forceinline__ double3 wrapv(double x, double y, double z) {
    double s = rint(z * IC.invL[2]); z -= s * IC.L[2]; y -= s * IC.off[2]; x -= s * IC.off[1];
    s = rint(y * IC.invL[1]); y -= s * IC.L[1]; x -= s * IC.off[0];
    return make_double3(x - IC.L[0] * rint(x * IC.invL[0]), y, z);
}

__global__ void kick(int n, const float4* f, const double* invm, double3* v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    double w = invm[i]; if (w == 0) return;
    float4 g = f[i]; double3 u = v[i];
    u.x += IC.dt * g.x * w; u.y += IC.dt * g.y * w; u.z += IC.dt * g.z * w; v[i] = u;
}
// the velocity constraints exactly: corrections v_a += w_a sum_l g_l s_la r_l (s_la = +1 at p_l, -1 at q_l, r_l = x_p - x_q)
// with r_k . (v'_pk - v'_qk) = 0 for every k - a linear system of at most 3, by Cramer's rule
__global__ void constrainVelocities(int nc, const Cluster* cl, const double3* x, const double* invm, double3* v) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= nc) return;
    Cluster C = cl[c];
    double3 xr[4], vr[4]; double w[4];
    for (int a = 0; a < C.na; a++) { xr[a] = x[C.atom[a]]; vr[a] = v[C.atom[a]]; w[a] = invm[C.atom[a]]; }
    double3 r[3]; double rhs[3], A[3][3];
    for (int k = 0; k < C.nc; k++) {
        int p = C.ca[k], q = C.cb[k];
        r[k] = wrapv(xr[p].x - xr[q].x, xr[p].y - xr[q].y, xr[p].z - xr[q].z);
        rhs[k] = -(r[k].x * (vr[p].x - vr[q].x) + r[k].y * (vr[p].y - vr[q].y) + r[k].z * (vr[p].z - vr[q].z));
    }
    for (int k = 0; k < C.nc; k++) for (int l = 0; l < C.nc; l++) {
        int pk = C.ca[k], qk = C.cb[k], pl = C.ca[l], ql = C.cb[l];
        double spk = (pk == pl ? 1 : 0) - (pk == ql ? 1 : 0), sqk = (qk == pl ? 1 : 0) - (qk == ql ? 1 : 0);
        double rr = r[k].x * r[l].x + r[k].y * r[l].y + r[k].z * r[l].z;
        A[k][l] = rr * (w[pk] * spk - w[qk] * sqk);
    }
    double g[3] = {0, 0, 0};
    if (C.nc == 1) g[0] = rhs[0] / A[0][0];
    else if (C.nc == 2) { double d = A[0][0] * A[1][1] - A[0][1] * A[1][0];
        g[0] = (rhs[0] * A[1][1] - A[0][1] * rhs[1]) / d; g[1] = (A[0][0] * rhs[1] - rhs[0] * A[1][0]) / d; }
    else {
        double d = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        for (int k = 0; k < 3; k++) {
            double M[3][3];
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) M[i][j] = j == k ? rhs[i] : A[i][j];
            g[k] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / d;
        }
    }
    for (int l = 0; l < C.nc; l++) {
        int p = C.ca[l], q = C.cb[l];
        vr[p].x += w[p] * g[l] * r[l].x; vr[p].y += w[p] * g[l] * r[l].y; vr[p].z += w[p] * g[l] * r[l].z;
        vr[q].x -= w[q] * g[l] * r[l].x; vr[q].y -= w[q] * g[l] * r[l].y; vr[q].z -= w[q] * g[l] * r[l].z;
    }
    for (int a = 0; a < C.na; a++) v[C.atom[a]] = vr[a];
}
__global__ void drift(int n, const double3* x, const double* invm, double3* v, double3* xp, double3* xu, const unsigned long long* step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    double w = invm[i]; double3 u = v[i], p = x[i];
    if (w == 0) { xp[i] = p; xu[i] = p; return; }
    double h = 0.5 * IC.dt;
    p.x += u.x * h; p.y += u.y * h; p.z += u.z * h;
    double3 g = gauss3(IC.seed, i, *step);
    double b = sqrt(IC.kT * (1 - IC.a * IC.a) * w);
    u.x = IC.a * u.x + b * g.x; u.y = IC.a * u.y + b * g.y; u.z = IC.a * u.z + b * g.z;
    p.x += u.x * h; p.y += u.y * h; p.z += u.z * h;
    v[i] = u; xp[i] = p; xu[i] = p;
}
// Position constraints: waters by SETTLE below; X-H stars by shakeStar (tolerance 2 * tol * d^2 on |r'|^2)
// SETTLE (GROMACS's csettle): old positions a0, b0, c0 obey the constraints; a1, b1, c1 are the new, unconstrained ones
__device__ void settle(const Cluster& C, const double3* x, const double* invm, double3* xp) {
    const double mO = 1 / invm[C.atom[0]], mH = 1 / invm[C.atom[1]], M = mO + 2 * mH;
    const double rc = 0.5 * C.dHH, h = sqrt(C.dOH * C.dOH - rc * rc), ra = 2 * mH * h / M, rb = h - ra;
    double3 A0 = x[C.atom[0]], B0 = x[C.atom[1]], C0 = x[C.atom[2]];
    double3 A1 = xp[C.atom[0]], B1 = xp[C.atom[1]], C1 = xp[C.atom[2]];
    auto sub = [](double3 p, double3 q) { return make_double3(p.x - q.x, p.y - q.y, p.z - q.z); };
    auto crs = [](double3 p, double3 q) { return make_double3(p.y * q.z - p.z * q.y, p.z * q.x - p.x * q.z, p.x * q.y - p.y * q.x); };
    auto dt3 = [](double3 p, double3 q) { return p.x * q.x + p.y * q.y + p.z * q.z; };
    auto nrm = [&](double3 p) { double l = sqrt(dt3(p, p)); return make_double3(p.x / l, p.y / l, p.z / l); };
    double3 b0 = sub(B0, A0), c0 = sub(C0, A0);
    b0 = wrapv(b0.x, b0.y, b0.z); c0 = wrapv(c0.x, c0.y, c0.z);
    double3 b1 = sub(B1, A1), c1 = sub(C1, A1);
    b1 = wrapv(b1.x, b1.y, b1.z); c1 = wrapv(c1.x, c1.y, c1.z);
    // new centre of mass, relative to A1; the new positions relative to it
    double3 com = make_double3((mH * (b1.x + c1.x)) / M, (mH * (b1.y + c1.y)) / M, (mH * (b1.z + c1.z)) / M);
    double3 a1 = make_double3(-com.x, -com.y, -com.z), bb1 = sub(b1, com), cc1 = sub(c1, com);
    // frame: z normal to the old plane, x orthogonal to z and a1
    double3 ez = nrm(crs(b0, c0)), ex = nrm(crs(a1, ez)), ey = crs(ez, ex);
    double xb0d = dt3(ex, b0), yb0d = dt3(ey, b0), xc0d = dt3(ex, c0), yc0d = dt3(ey, c0);
    double za1d = dt3(ez, a1), xb1d = dt3(ex, bb1), yb1d = dt3(ey, bb1), zb1d = dt3(ez, bb1), xc1d = dt3(ex, cc1), yc1d = dt3(ey, cc1), zc1d = dt3(ez, cc1);
    double sinphi = za1d / ra, cosphi = sqrt(fmax(0.0, 1 - sinphi * sinphi));
    double sinpsi = (zb1d - zc1d) / (2 * rc * cosphi), cospsi = sqrt(fmax(0.0, 1 - sinpsi * sinpsi));
    double ya2d = ra * cosphi, xb2d = -rc * cospsi, t1 = -rb * cosphi, t2 = rc * sinpsi * sinphi;
    double yb2d = t1 - t2, yc2d = t1 + t2;
    double alpha = xb2d * (xb0d - xc0d) + yb0d * yb2d + yc0d * yc2d;
    double beta = xb2d * (yc0d - yb0d) + xb0d * yb2d + xc0d * yc2d;
    double gamma = xb0d * yb1d - xb1d * yb0d + xc0d * yc1d - xc1d * yc0d;
    double al2be2 = alpha * alpha + beta * beta;
    double sintheta = (alpha * gamma - beta * sqrt(fmax(0.0, al2be2 - gamma * gamma))) / al2be2, costheta = sqrt(fmax(0.0, 1 - sintheta * sintheta));
    double xa3d = -ya2d * sintheta, ya3d = ya2d * costheta, za3d = za1d;
    double xb3d = xb2d * costheta - yb2d * sintheta, yb3d = xb2d * sintheta + yb2d * costheta, zb3d = zb1d;
    double xc3d = -xb2d * costheta - yc2d * sintheta, yc3d = -xb2d * sintheta + yc2d * costheta, zc3d = zc1d;
    auto back = [&](double xd, double yd, double zd) { return make_double3(A1.x + com.x + ex.x * xd + ey.x * yd + ez.x * zd,
                                                                          A1.y + com.y + ex.y * xd + ey.y * yd + ez.y * zd,
                                                                          A1.z + com.z + ex.z * xd + ey.z * yd + ez.z * zd); };
    xp[C.atom[0]] = back(xa3d, ya3d, za3d); xp[C.atom[1]] = back(xb3d, yb3d, zb3d); xp[C.atom[2]] = back(xc3d, yc3d, zc3d);
}
// SETTLE on a cluster's own registers (stepUnits; X-H stars use shakeStar below): x0 the old positions, w the inverse masses, xq in/out
__device__ void settleLocal(const Cluster& C, const double3* x0, const double* w, double3* xq) {
    const double mO = 1 / w[0], mH = 1 / w[1], M = mO + 2 * mH;
    const double rc = 0.5 * C.dHH, h = sqrt(C.dOH * C.dOH - rc * rc), ra = 2 * mH * h / M, rb = h - ra;
    auto sub = [](double3 p, double3 q) { return make_double3(p.x - q.x, p.y - q.y, p.z - q.z); };
    auto crs = [](double3 p, double3 q) { return make_double3(p.y * q.z - p.z * q.y, p.z * q.x - p.x * q.z, p.x * q.y - p.y * q.x); };
    auto dt3 = [](double3 p, double3 q) { return p.x * q.x + p.y * q.y + p.z * q.z; };
    auto nrm = [&](double3 p) { double l = rsqrt(dt3(p, p)); return make_double3(p.x * l, p.y * l, p.z * l); };
    auto wr = [](double3 p) { return wrapv(p.x, p.y, p.z); };
    double3 b0 = wr(sub(x0[1], x0[0])), c0 = wr(sub(x0[2], x0[0]));
    double3 A1 = xq[0], b1 = wr(sub(xq[1], A1)), c1 = wr(sub(xq[2], A1));
    double3 com = make_double3((mH * (b1.x + c1.x)) / M, (mH * (b1.y + c1.y)) / M, (mH * (b1.z + c1.z)) / M);
    double3 a1 = make_double3(-com.x, -com.y, -com.z), bb1 = sub(b1, com), cc1 = sub(c1, com);
    double3 ez = nrm(crs(b0, c0)), ex = nrm(crs(a1, ez)), ey = crs(ez, ex);
    double xb0d = dt3(ex, b0), yb0d = dt3(ey, b0), xc0d = dt3(ex, c0), yc0d = dt3(ey, c0);
    double za1d = dt3(ez, a1), xb1d = dt3(ex, bb1), yb1d = dt3(ey, bb1), zb1d = dt3(ez, bb1), xc1d = dt3(ex, cc1), yc1d = dt3(ey, cc1), zc1d = dt3(ez, cc1);
    double sinphi = za1d / ra, cosphi = sqrt(fmax(0.0, 1 - sinphi * sinphi));
    double sinpsi = (zb1d - zc1d) / (2 * rc * cosphi), cospsi = sqrt(fmax(0.0, 1 - sinpsi * sinpsi));
    double ya2d = ra * cosphi, xb2d = -rc * cospsi, t1 = -rb * cosphi, t2 = rc * sinpsi * sinphi;
    double yb2d = t1 - t2, yc2d = t1 + t2;
    double alpha = xb2d * (xb0d - xc0d) + yb0d * yb2d + yc0d * yc2d;
    double beta = xb2d * (yc0d - yb0d) + xb0d * yb2d + xc0d * yc2d;
    double gamma = xb0d * yb1d - xb1d * yb0d + xc0d * yc1d - xc1d * yc0d;
    double al2be2 = alpha * alpha + beta * beta;
    double sintheta = (alpha * gamma - beta * sqrt(fmax(0.0, al2be2 - gamma * gamma))) / al2be2, costheta = sqrt(fmax(0.0, 1 - sintheta * sintheta));
    double xa3d = -ya2d * sintheta, ya3d = ya2d * costheta, za3d = za1d;
    double xb3d = xb2d * costheta - yb2d * sintheta, yb3d = xb2d * sintheta + yb2d * costheta, zb3d = zb1d;
    double xc3d = -xb2d * costheta - yc2d * sintheta, yc3d = -xb2d * sintheta + yc2d * costheta, zc3d = zc1d;
    auto back = [&](double xd, double yd, double zd) { return make_double3(A1.x + com.x + ex.x * xd + ey.x * yd + ez.x * zd,
                                                                          A1.y + com.y + ex.y * xd + ey.y * yd + ez.y * zd,
                                                                          A1.z + com.z + ex.z * xd + ey.z * yd + ez.z * zd); };
    xq[0] = back(xa3d, ya3d, za3d); xq[1] = back(xb3d, yb3d, zb3d); xq[2] = back(xc3d, yc3d, zc3d);
}
// v += (x'_c - x'_u)/dt, x = x'_c, the float copy the forces read; and the momentum sum for the centre-of-mass removal
__global__ void finish(int n, double3* x, const double3* xp, const double3* xu, double3* v, const double* mass, const double* q, float4* posq,
                       double* mom, unsigned long long* step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double mx = 0, my = 0, mz = 0;
    if (i < n) {
        double3 b = xp[i], c = xu[i], u = v[i];
        u.x += (b.x - c.x) * IC.inv_dt; u.y += (b.y - c.y) * IC.inv_dt; u.z += (b.z - c.z) * IC.inv_dt;
        x[i] = b; v[i] = u;
        posq[i] = make_float4((float)b.x, (float)b.y, (float)b.z, (float)q[i]);
        mx = mass[i] * u.x; my = mass[i] * u.y; mz = mass[i] * u.z;
    }
    for (int o = 16; o; o >>= 1) { mx += __shfl_xor_sync(0xffffffffu, mx, o); my += __shfl_xor_sync(0xffffffffu, my, o); mz += __shfl_xor_sync(0xffffffffu, mz, o); }
    if ((threadIdx.x & 31) == 0) { atomicAdd(&mom[0], mx); atomicAdd(&mom[1], my); atomicAdd(&mom[2], mz); }
    if (i == 0) *step += 1;
}
__global__ void kinetic(int n, const double3* v, const double* mass, double* ke) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    if (i < n) { double3 u = v[i]; e = 0.5 * mass[i] * (u.x * u.x + u.y * u.y + u.z * u.z); }
    for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(ke, e);
}

// The whole integration step in one kernel, a thread a UNIT - a water (O, H, H: SETTLE), a STAR (a centre atom, local 0,
// and up to three atoms bonded to it, locals 1..3: SHAKE), or an atom on its own:
//   v -= P_prev / M (the centre-of-mass removal of the step before);  v += dt (f + f_slot)/m;  the velocity constraints
//   (exactly: a linear system of at most 3);  the drift with the thermostat;  SETTLE or SHAKE;  v += (x'_c - x'_u)/dt;
//   x = x';  the float copy;  this step's momentum into P_next;  the flags for the next step's relist and the drift.
// Every array index is a compile-time constant (the bond pairs of each shape are fixed; loops unrolled to 4 under a
// predicate): indexed by values read from memory, the arrays were 704 bytes of local memory a thread and the kernel
// 66 us on ApoA1.
// the fused step's units, compact: a unit's atoms and its shape - one of a few tens (a water; a star of each bond
// length and mass) in a table every warp has in cache - where a Cluster a unit and an inverse mass an atom were 30 and
// 8 bytes an atom of a kernel bound by the bytes it moves
struct Unit { int atom[4]; int shape; };   // (atoms past the unit's count repeat the first: loaded, not used)
struct UnitShape {
    int na, nc, water; float d2[3]; double dOH, dHH, w[4];
#if LF_OMM_LEAN_STEP
    double m[4];
    float wf[4];
    float dOH2f, dHH2f;
#endif
};
struct StepArgs {
    int nunits; const Unit* units; const UnitShape* shapes; double3 *x, *v; const float4 *f, *fslot; const int* slotOf;
    float4* posq; const float4* ref; float limit2; int* moved; const double* Pprev; double* Pnext; double invM; const unsigned long long* step;
    const float4* sortRef; unsigned* driftBits;     // the largest drift since the atoms were sorted into columns
    int ovCap;                                      // overflow atoms a step at most (past it: a relist)
    const double4* fslotD = nullptr; double4* posqD = nullptr; const double4* fD = nullptr;   // (fD: a double context's force sums, in f's place)   // the engine in double (stepUnitsD..): its slots' forces, and the positions it takes, in double
    const double* nhScale = nullptr; double* keBins = nullptr;   // Nose-Hoover's two passes (stepUnitsKick, stepUnitsRest): the velocities' scale, the kinetic energy's bins
    int* blown = nullptr; float far2 = 3e38f;       // a position not finite, or past sqrt(far2) from the list's reference: *blown set
                                                    // and the engine given the reference in its place (Nonbonded::checkFlags fails)
};
// the bond pairs of a shape: water (0,1) (0,2) (1,2); star (0,1) (0,2) (0,3)
template <bool WATER> __device__ __forceinline__ int pa(int c) { return WATER ? (c == 2 ? 1 : 0) : 0; }
template <bool WATER> __device__ __forceinline__ int pb(int c) { return WATER ? (c == 2 ? 2 : c + 1) : c + 1; }
template <bool WATER, int NC>
__device__ __forceinline__ void velocityConstraints(const double3* x0, double3* v0, const double* w_) {
    // in double: in single precision (relative vectors, and SETTLE's) the step lost energy, -1240 to -1580 kJ/mol/ns on
    // DHFR without a thermostat against +260 to +630 in double (stock OpenMM: +200 Verlet, -45 LangevinMiddle) - and at the
    // same speed
    double3 r[NC]; double rhs[NC], M_[NC][NC], w[4];
#pragma unroll
    for (int a = 0; a < 4; a++) w[a] = w_[a];
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const int p = pa<WATER>(c), q = pb<WATER>(c);
        r[c] = wrapv(x0[p].x - x0[q].x, x0[p].y - x0[q].y, x0[p].z - x0[q].z);
        rhs[c] = -(r[c].x * (v0[p].x - v0[q].x) + r[c].y * (v0[p].y - v0[q].y) + r[c].z * (v0[p].z - v0[q].z));
    }
#pragma unroll
    for (int a = 0; a < NC; a++)
#pragma unroll
        for (int b = 0; b < NC; b++) {
            const int pk = pa<WATER>(a), qk = pb<WATER>(a), pl = pa<WATER>(b), ql = pb<WATER>(b);
            const double spk = (pk == pl ? 1 : 0) - (pk == ql ? 1 : 0), sqk = (qk == pl ? 1 : 0) - (qk == ql ? 1 : 0);
            M_[a][b] = (r[a].x * r[b].x + r[a].y * r[b].y + r[a].z * r[b].z) * (w[pk] * spk - w[qk] * sqk);
        }
    double g[NC];
    if (NC == 1) g[0] = rhs[0] / M_[0][0];
    else if (NC == 2) { double d = M_[0][0] * M_[1][1] - M_[0][1] * M_[1][0];
        g[0] = (rhs[0] * M_[1][1] - M_[0][1] * rhs[NC - 1]) / d; g[NC - 1] = (M_[0][0] * rhs[NC - 1] - rhs[0] * M_[NC - 1][0]) / d; }
    else {
        const double (*m)[NC] = M_;
        auto det3 = [&](int k) {      // the determinant with column k replaced by rhs
            double a00 = k == 0 ? rhs[0] : m[0][0], a01 = k == 1 ? rhs[0] : m[0][NC > 1 ? 1 : 0], a02 = k == 2 ? rhs[0] : m[0][NC > 2 ? 2 : 0];
            double a10 = k == 0 ? rhs[NC > 1 ? 1 : 0] : m[NC > 1 ? 1 : 0][0], a11 = k == 1 ? rhs[NC > 1 ? 1 : 0] : m[NC > 1 ? 1 : 0][NC > 1 ? 1 : 0], a12 = k == 2 ? rhs[NC > 1 ? 1 : 0] : m[NC > 1 ? 1 : 0][NC > 2 ? 2 : 0];
            double a20 = k == 0 ? rhs[NC > 2 ? 2 : 0] : m[NC > 2 ? 2 : 0][0], a21 = k == 1 ? rhs[NC > 2 ? 2 : 0] : m[NC > 2 ? 2 : 0][NC > 1 ? 1 : 0], a22 = k == 2 ? rhs[NC > 2 ? 2 : 0] : m[NC > 2 ? 2 : 0][NC > 2 ? 2 : 0];
            return a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
        };
        double d = det3(-1);
#pragma unroll
        for (int k = 0; k < NC; k++) g[k] = det3(k) / d;
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const int p = pa<WATER>(c), q = pb<WATER>(c);
        v0[p].x += w[p] * g[c] * r[c].x; v0[p].y += w[p] * g[c] * r[c].y; v0[p].z += w[p] * g[c] * r[c].z;
        v0[q].x -= w[q] * g[c] * r[c].x; v0[q].y -= w[q] * g[c] * r[c].y; v0[q].z -= w[q] * g[c] * r[c].z;
    }
}
// SHAKE on a star of NC bonds (0, k+1), static indices
template <int NC>
__device__ __forceinline__ void shakeStar(const Cluster& C, const double3* x0, const double* w, double3* pr) {
    double3 r0[NC];
#pragma unroll
    for (int k = 0; k < NC; k++) r0[k] = wrapv(x0[0].x - x0[k + 1].x, x0[0].y - x0[k + 1].y, x0[0].z - x0[k + 1].z);
    for (int it = 0; it < 200; it++) {
        bool done = true;
#pragma unroll
        for (int k = 0; k < NC; k++) {
            const double3 rv_ = wrapv(pr[0].x - pr[k + 1].x, pr[0].y - pr[k + 1].y, pr[0].z - pr[k + 1].z); double rx = rv_.x, ry = rv_.y, rz = rv_.z;
            double diff = C.d2[k] - (rx * rx + ry * ry + rz * rz);
            if (fabs(diff) > 2.0 * IC.tol * C.d2[k]) done = false;
            double g = diff / (2.0 * (rx * r0[k].x + ry * r0[k].y + rz * r0[k].z) * (w[0] + w[k + 1]));
            pr[0].x += g * w[0] * r0[k].x; pr[0].y += g * w[0] * r0[k].y; pr[0].z += g * w[0] * r0[k].z;
            pr[k + 1].x -= g * w[k + 1] * r0[k].x; pr[k + 1].y -= g * w[k + 1] * r0[k].y; pr[k + 1].z -= g * w[k + 1] * r0[k].z;
        }
        if (done) break;
    }
}
// PH 0: the whole Langevin step. Nose-Hoover's two passes, the chain between them (the plugin's ommChain): 1 - the kick
// and the velocities' constraints alone, the velocities stored and their kinetic energy summed into keBins (PBINS of
// them); 2 - the rest of the step from those velocities, scaled by *nhScale where the Langevin step has its friction and noise

#if LF_OMM_LEAN_STEP
__device__ __forceinline__ float3 gauss3f(unsigned seed, int atom, unsigned long long step) {
    uint4 r = philox(make_uint4((unsigned)atom, (unsigned)step, (unsigned)(step >> 32), 0x6f6d6du), make_uint2(seed, 0x5eedu));
    const float s = 2.3283064365386963e-10f;
    float u1 = (r.x + 0.5f) * s, u2 = (r.y + 0.5f) * s, u3 = (r.z + 0.5f) * s, u4 = (r.w + 0.5f) * s;
    float m1 = sqrtf(-2.f * __logf(u1)), m2 = sqrtf(-2.f * __logf(u3)), s1, c1, s2, c2;
    sincospif(2.f * u2, &s1, &c1); sincospif(2.f * u4, &s2, &c2);
    return make_float3(m1 * c1, m1 * s1, m2 * c2);
}

// Pure INT32 IEEE-754 high-word bound for |x| < 0.25*L: zero FP64 or F2F ops on the fast path.
// Exact for rectangular, OpenMM-reduced triclinic, non-periodic (L==0), and NaN/Inf inputs.
__device__ __forceinline__ unsigned halfQuarterHi(double L) {
    const unsigned hi = (unsigned)__double2hiint(L);
    return (hi > 0x00200000u && hi < 0x7ff00000u) ? (hi - 0x00200000u) : 0u;
}
__device__ __forceinline__ double3 wrapvFast(double x, double y, double z) {
    if ((((unsigned)__double2hiint(x) & 0x7fffffffu) < halfQuarterHi(IC.L[0])) &&
        (((unsigned)__double2hiint(y) & 0x7fffffffu) < halfQuarterHi(IC.L[1])) &&
        (((unsigned)__double2hiint(z) & 0x7fffffffu) < halfQuarterHi(IC.L[2])))
        return make_double3(x, y, z);
    return wrapv(x, y, z);
}

__device__ __forceinline__ bool invert2x2f(
    float a00, float a01, float a10, float a11,
    float& i00, float& i01, float& i10, float& i11) {
    const float det = a00 * a11 - a01 * a10;
    if (!(fabsf(det) > 1e-30f)) return false;
    const float inv = __fdividef(1.f, det);
    i00 = a11 * inv;
    i01 = -a01 * inv;
    i10 = -a10 * inv;
    i11 = a00 * inv;
    return true;
}

__device__ __forceinline__ bool solve2x2f(
    float a00, float a01, float a10, float a11,
    float b0, float b1,
    float& x0, float& x1) {
    float i00, i01, i10, i11;
    if (!invert2x2f(a00, a01, a10, a11, i00, i01, i10, i11)) return false;
    x0 = i00 * b0 + i01 * b1;
    x1 = i10 * b0 + i11 * b1;
    return true;
}

__device__ __forceinline__ bool invert3x3f(
    float a00, float a01, float a02,
    float a10, float a11, float a12,
    float a20, float a21, float a22,
    float& i00, float& i01, float& i02,
    float& i10, float& i11, float& i12,
    float& i20, float& i21, float& i22) {
    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = -(a10 * a22 - a12 * a20);
    const float c02 = a10 * a21 - a11 * a20;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (!(fabsf(det) > 1e-30f)) return false;
    const float inv = __fdividef(1.f, det);
    i00 = c00 * inv;
    i01 = -(a01 * a22 - a02 * a21) * inv;
    i02 = (a01 * a12 - a02 * a11) * inv;
    i10 = c01 * inv;
    i11 = (a00 * a22 - a02 * a20) * inv;
    i12 = -(a00 * a12 - a02 * a10) * inv;
    i20 = c02 * inv;
    i21 = -(a00 * a21 - a01 * a20) * inv;
    i22 = (a00 * a11 - a01 * a10) * inv;
    return true;
}

__device__ __forceinline__ bool solve3x3f(
    float a00, float a01, float a02,
    float a10, float a11, float a12,
    float a20, float a21, float a22,
    float b0, float b1, float b2,
    float& x0, float& x1, float& x2) {
    float i00, i01, i02, i10, i11, i12, i20, i21, i22;
    if (!invert3x3f(a00, a01, a02, a10, a11, a12, a20, a21, a22,
                    i00, i01, i02, i10, i11, i12, i20, i21, i22)) return false;
    x0 = i00 * b0 + i01 * b1 + i02 * b2;
    x1 = i10 * b0 + i11 * b1 + i12 * b2;
    x2 = i20 * b0 + i21 * b1 + i22 * b2;
    return true;
}

struct LeanVelFallbackArg { double3 x0[4], v0[4]; double w[4]; };
struct LeanPosFallbackArg { Cluster C; double3 x0[4], xq[4]; double w[4]; };

__noinline__ __device__ void velocityConstraintsFallbackAny(int water, int nc, LeanVelFallbackArg& arg) {
    if (water) velocityConstraints<true, 3>(arg.x0, arg.v0, arg.w);
    else if (nc == 1) velocityConstraints<false, 1>(arg.x0, arg.v0, arg.w);
    else if (nc == 2) velocityConstraints<false, 2>(arg.x0, arg.v0, arg.w);
    else if (nc == 3) velocityConstraints<false, 3>(arg.x0, arg.v0, arg.w);
}

__noinline__ __device__ void posConstraintsFallbackAny(int water, int nc, LeanPosFallbackArg& arg) {
    if (water) settleLocal(arg.C, arg.x0, arg.w, arg.xq);
    else if (nc == 1) shakeStar<1>(arg.C, arg.x0, arg.w, arg.xq);
    else if (nc == 2) shakeStar<2>(arg.C, arg.x0, arg.w, arg.xq);
    else if (nc == 3) shakeStar<3>(arg.C, arg.x0, arg.w, arg.xq);
}

// Unified mixed-precision linear velocity constraint solver (water and X-H stars).
// Uses pre-wrapped bond vectors r, pre-stored float inverse masses wf, FP32 solve,
// single DP residual check, and fused per-atom FP32-promoted refinement.
// No vSave array: if Pass 1 is finite and well-scaled, projecting v0_1 in DP gives P v0.
template <bool WATER, int NC>
__device__ __forceinline__ void velocityConstraintsLean(
    const double3* r, double3* v0, const double* w, const float* wf) {
    constexpr int NA = WATER ? 3 : NC + 1;
    float rx[NC], ry[NC], rz[NC], bf[NC];
    float3 vf[NA];
#pragma unroll
    for (int a = 0; a < NA; a++) vf[a] = make_float3((float)v0[a].x, (float)v0[a].y, (float)v0[a].z);
#pragma unroll
    for (int c = 0; c < NC; c++) {
        rx[c] = (float)r[c].x; ry[c] = (float)r[c].y; rz[c] = (float)r[c].z;
        const int p = pa<WATER>(c), q = pb<WATER>(c);
        bf[c] = -(rx[c] * (vf[p].x - vf[q].x) + ry[c] * (vf[p].y - vf[q].y) + rz[c] * (vf[p].z - vf[q].z));
    }

    float minv[NC][NC];
    bool ok = true;
    if constexpr (NC == 1) {
        const float m00 = (rx[0] * rx[0] + ry[0] * ry[0] + rz[0] * rz[0]) * (wf[0] + wf[1]);
        if (fabsf(m00) > 1e-30f) minv[0][0] = __fdividef(1.f, m00);
        else { minv[0][0] = 0.f; ok = false; }
    } else if constexpr (NC == 2) {
        const float m00 = (rx[0] * rx[0] + ry[0] * ry[0] + rz[0] * rz[0]) * (wf[0] + wf[1]);
        const float m11 = (rx[1] * rx[1] + ry[1] * ry[1] + rz[1] * rz[1]) * (wf[0] + wf[2]);
        const float m01 = (rx[0] * rx[1] + ry[0] * ry[1] + rz[0] * rz[1]) * wf[0];
        ok = invert2x2f(m00, m01, m01, m11, minv[0][0], minv[0][1], minv[1][0], minv[1][1]);
    } else {
        const float m00 = (rx[0] * rx[0] + ry[0] * ry[0] + rz[0] * rz[0]) * (wf[0] + wf[1]);
        const float m11 = (rx[1] * rx[1] + ry[1] * ry[1] + rz[1] * rz[1]) * (wf[0] + wf[2]);
        const float m22 = WATER
            ? (rx[2] * rx[2] + ry[2] * ry[2] + rz[2] * rz[2]) * (wf[1] + wf[2])
            : (rx[2] * rx[2] + ry[2] * ry[2] + rz[2] * rz[2]) * (wf[0] + wf[3]);
        const float m01 = (rx[0] * rx[1] + ry[0] * ry[1] + rz[0] * rz[1]) * wf[0];
        const float m02 = WATER
            ? -(rx[0] * rx[2] + ry[0] * ry[2] + rz[0] * rz[2]) * wf[1]
            : (rx[0] * rx[2] + ry[0] * ry[2] + rz[0] * rz[2]) * wf[0];
        const float m12 = WATER
            ? (rx[1] * rx[2] + ry[1] * ry[2] + rz[1] * rz[2]) * wf[2]
            : (rx[1] * rx[2] + ry[1] * ry[2] + rz[1] * rz[2]) * wf[0];
        ok = invert3x3f(m00, m01, m02, m01, m11, m12, m02, m12, m22,
                        minv[0][0], minv[0][1], minv[0][2],
                        minv[1][0], minv[1][1], minv[1][2],
                        minv[2][0], minv[2][1], minv[2][2]);
    }

    if (ok) {
        float gf[NC];
#pragma unroll
        for (int a = 0; a < NC; a++) {
            float acc = 0.f;
#pragma unroll
            for (int b = 0; b < NC; b++) acc += minv[a][b] * bf[b];
            gf[a] = acc;
            ok = ok && isfinite(acc) && fabsf(acc) < 1e8f;
        }
        if (ok) {
            double3 v1[NA];
#pragma unroll
            for (int a = 0; a < NA; a++) v1[a] = v0[a];
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const int p = pa<WATER>(c), q = pb<WATER>(c);
                const double gc = (double)gf[c];
                const double pg = w[p] * gc, qg = w[q] * gc;
                v1[p].x += pg * r[c].x; v1[p].y += pg * r[c].y; v1[p].z += pg * r[c].z;
                v1[q].x -= qg * r[c].x; v1[q].y -= qg * r[c].y; v1[q].z -= qg * r[c].z;
            }

            float ef[NC];
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const int p = pa<WATER>(c), q = pb<WATER>(c);
                const double e = -(r[c].x * (v1[p].x - v1[q].x) + r[c].y * (v1[p].y - v1[q].y) + r[c].z * (v1[p].z - v1[q].z));
                ok = ok && isfinite(e) && fabs(e) <= 1e-4 * fmax(1.0, (double)fabsf(bf[c]));
                ef[c] = (float)e;
            }

            if (ok) {
                float dg[NC];
#pragma unroll
                for (int a = 0; a < NC; a++) {
                    float acc = 0.f;
#pragma unroll
                    for (int b = 0; b < NC; b++) acc += minv[a][b] * ef[b];
                    ok = ok && isfinite(acc);
                    dg[a] = acc;
                }
                if (ok) {
                    float3 dvf[NA];
#pragma unroll
                    for (int a = 0; a < NA; a++) dvf[a] = make_float3(0.f, 0.f, 0.f);
#pragma unroll
                    for (int c = 0; c < NC; c++) {
                        const int p = pa<WATER>(c), q = pb<WATER>(c);
                        const float pg = wf[p] * dg[c], qg = wf[q] * dg[c];
                        dvf[p].x += pg * rx[c]; dvf[p].y += pg * ry[c]; dvf[p].z += pg * rz[c];
                        dvf[q].x -= qg * rx[c]; dvf[q].y -= qg * ry[c]; dvf[q].z -= qg * rz[c];
                    }
#pragma unroll
                    for (int a = 0; a < NA; a++) {
                        ok = ok && isfinite(dvf[a].x) && isfinite(dvf[a].y) && isfinite(dvf[a].z);
                    }
                    if (ok) {
#pragma unroll
                        for (int a = 0; a < NA; a++) {
                            v0[a].x = v1[a].x + (double)dvf[a].x;
                            v0[a].y = v1[a].y + (double)dvf[a].y;
                            v0[a].z = v1[a].z + (double)dvf[a].z;
                        }
                    }
                }
            }
        }
    }

    if (!ok) {
        LeanVelFallbackArg arg;
        arg.x0[0] = make_double3(0.0, 0.0, 0.0);
#pragma unroll
        for (int k = 0; k < NA - 1; k++) arg.x0[k + 1] = make_double3(-r[k].x, -r[k].y, -r[k].z);
#pragma unroll
        for (int a = 0; a < NA; a++) { arg.v0[a] = v0[a]; arg.w[a] = w[a]; }
        velocityConstraintsFallbackAny(WATER ? 1 : 0, NC, arg);
#pragma unroll
        for (int a = 0; a < NA; a++) v0[a] = arg.v0[a];
    }
}

// Mixed-precision Newton-SHAKE for water in lambda-space along pre-wrapped old bond vectors.
// Updates x0 and v0 in place using dx = x_c - x_u to avoid cancellation.
__device__ __forceinline__ void settleLeanNewton(
    const Cluster& C, const UnitShape& S, const double3* r0, const double3* ru,
    const double* w, double3* x0, double3* v0) {
    const double3 r2 = r0[2];
    const double w0 = w[0], w1 = w[1], w2 = w[2];
    const double d0_2 = S.dOH * S.dOH, d2_2 = S.dHH * S.dHH;

    const float r0x = (float)r0[0].x, r0y = (float)r0[0].y, r0z = (float)r0[0].z;
    const float r1x = (float)r0[1].x, r1y = (float)r0[1].y, r1z = (float)r0[1].z;
    const float r2x = r1x - r0x, r2y = r1y - r0y, r2z = r1z - r0z;
    const float ru0x = (float)ru[0].x, ru0y = (float)ru[0].y, ru0z = (float)ru[0].z;
    const float ru1x = (float)ru[1].x, ru1y = (float)ru[1].y, ru1z = (float)ru[1].z;
    const float w0f = S.wf[0], w1f = S.wf[1], w2f = S.wf[2];
    const float a00 = w0f + w1f, a11 = w0f + w2f, a22 = w1f + w2f;
    const float d0_2f = S.dOH2f, d2_2f = S.dHH2f;

    float l0 = 0.f, l1 = 0.f, l2 = 0.f;
    bool ok = true;
#pragma unroll 1
    for (int it = 0; it < 3; it++) {
        const float rp0x = ru0x + a00 * l0 * r0x + w0f * l1 * r1x - w1f * l2 * r2x;
        const float rp0y = ru0y + a00 * l0 * r0y + w0f * l1 * r1y - w1f * l2 * r2y;
        const float rp0z = ru0z + a00 * l0 * r0z + w0f * l1 * r1z - w1f * l2 * r2z;
        const float rp1x = ru1x + w0f * l0 * r0x + a11 * l1 * r1x + w2f * l2 * r2x;
        const float rp1y = ru1y + w0f * l0 * r0y + a11 * l1 * r1y + w2f * l2 * r2y;
        const float rp1z = ru1z + w0f * l0 * r0z + a11 * l1 * r1z + w2f * l2 * r2z;
        const float rp2x = rp1x - rp0x, rp2y = rp1y - rp0y, rp2z = rp1z - rp0z;
        const float rhs0 = 0.5f * (d0_2f - (rp0x * rp0x + rp0y * rp0y + rp0z * rp0z));
        const float rhs1 = 0.5f * (d0_2f - (rp1x * rp1x + rp1y * rp1y + rp1z * rp1z));
        const float rhs2 = 0.5f * (d2_2f - (rp2x * rp2x + rp2y * rp2y + rp2z * rp2z));
        float dl0 = 0.f, dl1 = 0.f, dl2 = 0.f;
        ok = ok && solve3x3f(
            a00 * (rp0x * r0x + rp0y * r0y + rp0z * r0z),  w0f * (rp0x * r1x + rp0y * r1y + rp0z * r1z), -w1f * (rp0x * r2x + rp0y * r2y + rp0z * r2z),
            w0f * (rp1x * r0x + rp1y * r0y + rp1z * r0z),  a11 * (rp1x * r1x + rp1y * r1y + rp1z * r1z),  w2f * (rp1x * r2x + rp1y * r2y + rp1z * r2z),
           -w1f * (rp2x * r0x + rp2y * r0y + rp2z * r0z),  w2f * (rp2x * r1x + rp2y * r1y + rp2z * r1z),  a22 * (rp2x * r2x + rp2y * r2y + rp2z * r2z),
            rhs0, rhs1, rhs2, dl0, dl1, dl2);
        l0 += dl0; l1 += dl1; l2 += dl2;
    }

    double3 dx[3];
    if (ok) {
        const double l0D = (double)l0, l1D = (double)l1, l2D = (double)l2;
        const double3 l0r0 = make_double3(l0D * r0[0].x, l0D * r0[0].y, l0D * r0[0].z);
        const double3 l1r1 = make_double3(l1D * r0[1].x, l1D * r0[1].y, l1D * r0[1].z);
        const double3 l2r2 = make_double3(l2D * r2.x, l2D * r2.y, l2D * r2.z);
        dx[0] = make_double3(w0 * (l0r0.x + l1r1.x), w0 * (l0r0.y + l1r1.y), w0 * (l0r0.z + l1r1.z));
        dx[1] = make_double3(w1 * (-l0r0.x + l2r2.x), w1 * (-l0r0.y + l2r2.y), w1 * (-l0r0.z + l2r2.z));
        dx[2] = make_double3(w2 * (-l1r1.x - l2r2.x), w2 * (-l1r1.y - l2r2.y), w2 * (-l1r1.z - l2r2.z));
        const double3 rp0D = make_double3(ru[0].x + (dx[0].x - dx[1].x), ru[0].y + (dx[0].y - dx[1].y), ru[0].z + (dx[0].z - dx[1].z));
        const double3 rp1D = make_double3(ru[1].x + (dx[0].x - dx[2].x), ru[1].y + (dx[0].y - dx[2].y), ru[1].z + (dx[0].z - dx[2].z));
        const double3 rp2D = make_double3(rp1D.x - rp0D.x, rp1D.y - rp0D.y, rp1D.z - rp0D.z);
        const double rhs0D = 0.5 * (d0_2 - (rp0D.x * rp0D.x + rp0D.y * rp0D.y + rp0D.z * rp0D.z));
        const double rhs1D = 0.5 * (d0_2 - (rp1D.x * rp1D.x + rp1D.y * rp1D.y + rp1D.z * rp1D.z));
        const double rhs2D = 0.5 * (d2_2 - (rp2D.x * rp2D.x + rp2D.y * rp2D.y + rp2D.z * rp2D.z));
        ok = isfinite(rhs0D) && isfinite(rhs1D) && isfinite(rhs2D) &&
             fabs(rhs0D) <= 2e-6 * d0_2 && fabs(rhs1D) <= 2e-6 * d0_2 && fabs(rhs2D) <= 2e-6 * d2_2;
        if (ok) {
            const float rp0x = (float)rp0D.x, rp0y = (float)rp0D.y, rp0z = (float)rp0D.z;
            const float rp1x = (float)rp1D.x, rp1y = (float)rp1D.y, rp1z = (float)rp1D.z;
            const float rp2x = rp1x - rp0x, rp2y = rp1y - rp0y, rp2z = rp1z - rp0z;
            float dl0 = 0.f, dl1 = 0.f, dl2 = 0.f;
            ok = solve3x3f(
                a00 * (rp0x * r0x + rp0y * r0y + rp0z * r0z),  w0f * (rp0x * r1x + rp0y * r1y + rp0z * r1z), -w1f * (rp0x * r2x + rp0y * r2y + rp0z * r2z),
                w0f * (rp1x * r0x + rp1y * r0y + rp1z * r0z),  a11 * (rp1x * r1x + rp1y * r1y + rp1z * r1z),  w2f * (rp1x * r2x + rp1y * r2y + rp1z * r2z),
               -w1f * (rp2x * r0x + rp2y * r0y + rp2z * r0z),  w2f * (rp2x * r1x + rp2y * r1y + rp2z * r1z),  a22 * (rp2x * r2x + rp2y * r2y + rp2z * r2z),
                (float)rhs0D, (float)rhs1D, (float)rhs2D, dl0, dl1, dl2);
            ok = ok && isfinite(dl0) && isfinite(dl1) && isfinite(dl2);
            if (ok) {
                const float3 ddx[3] = {
                    make_float3(w0f * (dl0 * r0x + dl1 * r1x), w0f * (dl0 * r0y + dl1 * r1y), w0f * (dl0 * r0z + dl1 * r1z)),
                    make_float3(w1f * (-dl0 * r0x + dl2 * r2x), w1f * (-dl0 * r0y + dl2 * r2y), w1f * (-dl0 * r0z + dl2 * r2z)),
                    make_float3(w2f * (-dl1 * r1x - dl2 * r2x), w2f * (-dl1 * r1y - dl2 * r2y), w2f * (-dl1 * r1z - dl2 * r2z))
                };
#pragma unroll
                for (int a = 0; a < 3; a++) {
                    ok = ok && isfinite(ddx[a].x) && isfinite(ddx[a].y) && isfinite(ddx[a].z);
                }
                if (ok) {
#pragma unroll
                    for (int a = 0; a < 3; a++) {
                        dx[a].x += (double)ddx[a].x;
                        dx[a].y += (double)ddx[a].y;
                        dx[a].z += (double)ddx[a].z;
                    }
                }
            }
        }
    }

    if (!ok) {
        LeanPosFallbackArg arg;
        arg.C = C;
        arg.x0[0] = make_double3(0.0, 0.0, 0.0);
        arg.xq[0] = make_double3(0.0, 0.0, 0.0);
        arg.w[0] = w[0];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            arg.x0[k + 1] = make_double3(-r0[k].x, -r0[k].y, -r0[k].z);
            arg.xq[k + 1] = make_double3(-ru[k].x, -ru[k].y, -ru[k].z);
            arg.w[k + 1] = w[k + 1];
        }
        posConstraintsFallbackAny(1, 3, arg);
        dx[0] = arg.xq[0];
#pragma unroll
        for (int k = 0; k < 2; k++)
            dx[k + 1] = make_double3(arg.xq[k + 1].x + ru[k].x, arg.xq[k + 1].y + ru[k].y, arg.xq[k + 1].z + ru[k].z);
    }

#pragma unroll
    for (int a = 0; a < 3; a++) {
        x0[a].x += dx[a].x; x0[a].y += dx[a].y; x0[a].z += dx[a].z;
        v0[a].x += dx[a].x * IC.inv_dt; v0[a].y += dx[a].y * IC.inv_dt; v0[a].z += dx[a].z * IC.inv_dt;
    }
}

// Mixed-precision Newton-SHAKE for X-H star clusters (NC = 1, 2, 3 bonds (0, k+1)).
template <int NC>
__device__ __forceinline__ void shakeStarLean(
    const Cluster& C, const UnitShape& S, const double3* r0, const double3* ru,
    const double* w, double3* x0, double3* v0) {
    constexpr int NA = NC + 1;
    float r0x[NC], r0y[NC], r0z[NC], rux[NC], ruy[NC], ruz[NC];
    double d2D[NC];
    float d2f[NC], wf[NA];
#pragma unroll
    for (int a = 0; a < NA; a++) wf[a] = S.wf[a];
#pragma unroll
    for (int k = 0; k < NC; k++) {
        r0x[k] = (float)r0[k].x; r0y[k] = (float)r0[k].y; r0z[k] = (float)r0[k].z;
        rux[k] = (float)ru[k].x; ruy[k] = (float)ru[k].y; ruz[k] = (float)ru[k].z;
        d2f[k] = C.d2[k];
        d2D[k] = (double)d2f[k];
    }

    float l[NC];
#pragma unroll
    for (int k = 0; k < NC; k++) l[k] = 0.f;
    bool ok = true;
#pragma unroll 1
    for (int it = 0; it < 3; it++) {
        float lr0x = 0.f, lr0y = 0.f, lr0z = 0.f;
#pragma unroll
        for (int j = 0; j < NC; j++) {
            lr0x += l[j] * r0x[j]; lr0y += l[j] * r0y[j]; lr0z += l[j] * r0z[j];
        }
        float rpx[NC], rpy[NC], rpz[NC], rhs[NC];
#pragma unroll
        for (int k = 0; k < NC; k++) {
            rpx[k] = rux[k] + wf[0] * lr0x + wf[k + 1] * l[k] * r0x[k];
            rpy[k] = ruy[k] + wf[0] * lr0y + wf[k + 1] * l[k] * r0y[k];
            rpz[k] = ruz[k] + wf[0] * lr0z + wf[k + 1] * l[k] * r0z[k];
            rhs[k] = 0.5f * (d2f[k] - (rpx[k] * rpx[k] + rpy[k] * rpy[k] + rpz[k] * rpz[k]));
        }
        float dl[NC];
#pragma unroll
        for (int k = 0; k < NC; k++) dl[k] = 0.f;
        if constexpr (NC == 1) {
            const float j00 = (wf[0] + wf[1]) * (rpx[0] * r0x[0] + rpy[0] * r0y[0] + rpz[0] * r0z[0]);
            if (fabsf(j00) > 1e-30f) dl[0] = __fdividef(rhs[0], j00);
            else ok = false;
        } else if constexpr (NC == 2) {
            ok = ok && solve2x2f(
                (wf[0] + wf[1]) * (rpx[0] * r0x[0] + rpy[0] * r0y[0] + rpz[0] * r0z[0]),
                 wf[0]          * (rpx[0] * r0x[1] + rpy[0] * r0y[1] + rpz[0] * r0z[1]),
                 wf[0]          * (rpx[1] * r0x[0] + rpy[1] * r0y[0] + rpz[1] * r0z[0]),
                (wf[0] + wf[2]) * (rpx[1] * r0x[1] + rpy[1] * r0y[1] + rpz[1] * r0z[1]),
                rhs[0], rhs[1], dl[0], dl[1]);
        } else {
            ok = ok && solve3x3f(
                (wf[0] + wf[1]) * (rpx[0] * r0x[0] + rpy[0] * r0y[0] + rpz[0] * r0z[0]),
                 wf[0]          * (rpx[0] * r0x[1] + rpy[0] * r0y[1] + rpz[0] * r0z[1]),
                 wf[0]          * (rpx[0] * r0x[2] + rpy[0] * r0y[2] + rpz[0] * r0z[2]),
                 wf[0]          * (rpx[1] * r0x[0] + rpy[1] * r0y[0] + rpz[1] * r0z[0]),
                (wf[0] + wf[2]) * (rpx[1] * r0x[1] + rpy[1] * r0y[1] + rpz[1] * r0z[1]),
                 wf[0]          * (rpx[1] * r0x[2] + rpy[1] * r0y[2] + rpz[1] * r0z[2]),
                 wf[0]          * (rpx[2] * r0x[0] + rpy[2] * r0y[0] + rpz[2] * r0z[0]),
                 wf[0]          * (rpx[2] * r0x[1] + rpy[2] * r0y[1] + rpz[2] * r0z[1]),
                (wf[0] + wf[3]) * (rpx[2] * r0x[2] + rpy[2] * r0y[2] + rpz[2] * r0z[2]),
                rhs[0], rhs[1], rhs[2], dl[0], dl[1], dl[2]);
        }
#pragma unroll
        for (int k = 0; k < NC; k++) l[k] += dl[k];
    }

    double3 dx[NA];
    if (ok) {
        double3 sumLr = make_double3(0.0, 0.0, 0.0);
#pragma unroll
        for (int k = 0; k < NC; k++) {
            const double lk = (double)l[k];
            const double3 lr = make_double3(lk * r0[k].x, lk * r0[k].y, lk * r0[k].z);
            sumLr.x += lr.x; sumLr.y += lr.y; sumLr.z += lr.z;
            dx[k + 1] = make_double3(-w[k + 1] * lr.x, -w[k + 1] * lr.y, -w[k + 1] * lr.z);
        }
        dx[0] = make_double3(w[0] * sumLr.x, w[0] * sumLr.y, w[0] * sumLr.z);

        float rpx[NC], rpy[NC], rpz[NC];
        double rhsD[NC];
#pragma unroll
        for (int k = 0; k < NC; k++) {
            const double3 rpD = make_double3(
                ru[k].x + (dx[0].x - dx[k + 1].x),
                ru[k].y + (dx[0].y - dx[k + 1].y),
                ru[k].z + (dx[0].z - dx[k + 1].z));
            rhsD[k] = 0.5 * (d2D[k] - (rpD.x * rpD.x + rpD.y * rpD.y + rpD.z * rpD.z));
            ok = ok && isfinite(rhsD[k]) && fabs(rhsD[k]) <= 2e-6 * d2D[k];
            rpx[k] = (float)rpD.x; rpy[k] = (float)rpD.y; rpz[k] = (float)rpD.z;
        }

        if (ok) {
            float dl[NC];
#pragma unroll
            for (int k = 0; k < NC; k++) dl[k] = 0.f;
            if constexpr (NC == 1) {
                const float j00 = (wf[0] + wf[1]) * (rpx[0] * r0x[0] + rpy[0] * r0y[0] + rpz[0] * r0z[0]);
                if (fabsf(j00) > 1e-30f) dl[0] = __fdividef((float)rhsD[0], j00);
                else ok = false;
            } else if constexpr (NC == 2) {
                ok = solve2x2f(
                    (wf[0] + wf[1]) * (rpx[0] * r0x[0] + rpy[0] * r0y[0] + rpz[0] * r0z[0]),
                     wf[0]          * (rpx[0] * r0x[1] + rpy[0] * r0y[1] + rpz[0] * r0z[1]),
                     wf[0]          * (rpx[1] * r0x[0] + rpy[1] * r0y[0] + rpz[1] * r0z[0]),
                    (wf[0] + wf[2]) * (rpx[1] * r0x[1] + rpy[1] * r0y[1] + rpz[1] * r0z[1]),
                    (float)rhsD[0], (float)rhsD[1], dl[0], dl[1]);
            } else {
                ok = solve3x3f(
                    (wf[0] + wf[1]) * (rpx[0] * r0x[0] + rpy[0] * r0y[0] + rpz[0] * r0z[0]),
                     wf[0]          * (rpx[0] * r0x[1] + rpy[0] * r0y[1] + rpz[0] * r0z[1]),
                     wf[0]          * (rpx[0] * r0x[2] + rpy[0] * r0y[2] + rpz[0] * r0z[2]),
                     wf[0]          * (rpx[1] * r0x[0] + rpy[1] * r0y[0] + rpz[1] * r0z[0]),
                    (wf[0] + wf[2]) * (rpx[1] * r0x[1] + rpy[1] * r0y[1] + rpz[1] * r0z[1]),
                     wf[0]          * (rpx[1] * r0x[2] + rpy[1] * r0y[2] + rpz[1] * r0z[2]),
                     wf[0]          * (rpx[2] * r0x[0] + rpy[2] * r0y[0] + rpz[2] * r0z[0]),
                     wf[0]          * (rpx[2] * r0x[1] + rpy[2] * r0y[1] + rpz[2] * r0z[1]),
                    (wf[0] + wf[3]) * (rpx[2] * r0x[2] + rpy[2] * r0y[2] + rpz[2] * r0z[2]),
                    (float)rhsD[0], (float)rhsD[1], (float)rhsD[2], dl[0], dl[1], dl[2]);
            }
#pragma unroll
            for (int k = 0; k < NC; k++) ok = ok && isfinite(dl[k]);
            if (ok) {
                float3 ddx[NA];
                float dsumx = 0.f, dsumy = 0.f, dsumz = 0.f;
#pragma unroll
                for (int k = 0; k < NC; k++) {
                    const float lx = dl[k] * r0x[k], ly = dl[k] * r0y[k], lz = dl[k] * r0z[k];
                    dsumx += lx; dsumy += ly; dsumz += lz;
                    ddx[k + 1] = make_float3(-wf[k + 1] * lx, -wf[k + 1] * ly, -wf[k + 1] * lz);
                }
                ddx[0] = make_float3(wf[0] * dsumx, wf[0] * dsumy, wf[0] * dsumz);
#pragma unroll
                for (int a = 0; a < NA; a++) {
                    ok = ok && isfinite(ddx[a].x) && isfinite(ddx[a].y) && isfinite(ddx[a].z);
                }
                if (ok) {
#pragma unroll
                    for (int a = 0; a < NA; a++) {
                        dx[a].x += (double)ddx[a].x;
                        dx[a].y += (double)ddx[a].y;
                        dx[a].z += (double)ddx[a].z;
                    }
                }
            }
        }
    }

    if (!ok) {
        LeanPosFallbackArg arg;
        arg.C = C;
        arg.x0[0] = make_double3(0.0, 0.0, 0.0);
        arg.xq[0] = make_double3(0.0, 0.0, 0.0);
        arg.w[0] = w[0];
#pragma unroll
        for (int k = 0; k < NC; k++) {
            arg.x0[k + 1] = make_double3(-r0[k].x, -r0[k].y, -r0[k].z);
            arg.xq[k + 1] = make_double3(-ru[k].x, -ru[k].y, -ru[k].z);
            arg.w[k + 1] = w[k + 1];
        }
        posConstraintsFallbackAny(0, NC, arg);
        dx[0] = arg.xq[0];
#pragma unroll
        for (int k = 0; k < NC; k++)
            dx[k + 1] = make_double3(arg.xq[k + 1].x + ru[k].x, arg.xq[k + 1].y + ru[k].y, arg.xq[k + 1].z + ru[k].z);
    }

#pragma unroll
    for (int a = 0; a < NA; a++) {
        x0[a].x += dx[a].x; x0[a].y += dx[a].y; x0[a].z += dx[a].z;
        v0[a].x += dx[a].x * IC.inv_dt; v0[a].y += dx[a].y * IC.inv_dt; v0[a].z += dx[a].z * IC.inv_dt;
    }
}
#endif

#if LF_OMM_LEAN_STEP
template <int PH, bool DBL = false, bool LEAN = false>
#else
template <int PH, bool DBL = false>
#endif
__device__ __forceinline__ void stepUnitsBody(StepArgs& A) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    double px = 0, py = 0, pz = 0, ke = 0; bool mv = false; float drift = 0.f;
    if (u < A.nunits) {
        const Unit U = A.units[u];
#if LF_OMM_LEAN_STEP
        double3 x0[4], v0[4]; double w[4];
        double3 r0[3];
#else
        double3 x0[4], v0[4], xp[4]; double w[4];
#endif
        const double cx = A.Pprev[0] * A.invM, cy = A.Pprev[1] * A.invM, cz = A.Pprev[2] * A.invM;
        const unsigned long long st = *A.step;
        // The kernel is latency-bound: its registers leave 12-16 warps an SM, and a warp waiting on a load has nothing
        // else to run (88% of scheduler cycles had no warp to issue). So the loads come in four rounds, not an atom at a
        // time behind a branch or a store (22 waits a unit): the unit, its atoms' state, their slot forces, and - after
        // the stores - the list's references. And the registers are kept down: no copy of the unconstrained positions
        // (the velocity carries -xu/dt through the constraints), no charge (posq.w is left as it is).
        int ia[4]; float4 fg[4]; int so[4];
#pragma unroll
        for (int a = 0; a < 4; a++) ia[a] = U.atom[a];
#pragma unroll
        for (int a = 0; a < 4; a++) { const int i = ia[a]; x0[a] = A.x[i]; v0[a] = A.v[i]; if (PH != 2) { fg[a] = A.f[i]; so[a] = A.slotOf[i]; } }
        const UnitShape S = A.shapes[U.shape];
        Cluster C; C.na = S.na; C.nc = S.nc; C.water = S.water; C.dOH = S.dOH; C.dHH = S.dHH;
#pragma unroll
        for (int a = 0; a < 4; a++) { C.atom[a] = ia[a]; w[a] = S.w[a]; }
#pragma unroll
        for (int k = 0; k < 3; k++) C.d2[k] = S.d2[k];
#pragma unroll
        for (int a = 0; a < 4; a++) { if (PH == 2 || DBL) continue; const float4 h = A.fslot[so[a]]; fg[a].x += h.x; fg[a].y += h.y; fg[a].z += h.z; }
        double fd[4][3];
#pragma unroll
        for (int a = 0; a < 4; a++) { if (PH == 2 || !DBL) continue; const double4 h = A.fslotD[so[a]]; double4 b = make_double4(fg[a].x, fg[a].y, fg[a].z, 0); if (A.fD) b = A.fD[ia[a]]; fd[a][0] = b.x + h.x; fd[a][1] = b.y + h.y; fd[a][2] = b.z + h.z; }
#pragma unroll
        for (int a = 0; a < 4; a++) {
            if (a >= C.na) { w[a] = 0; x0[a] = v0[a] = make_double3(0, 0, 0); continue; }
            if (PH == 2) continue;
            double3 vv = v0[a];
            if (w[a] != 0) { vv.x -= cx; vv.y -= cy; vv.z -= cz; }
            if (DBL) { vv.x += IC.dt * fd[a][0] * w[a]; vv.y += IC.dt * fd[a][1] * w[a]; vv.z += IC.dt * fd[a][2] * w[a]; }
#if LF_OMM_LEAN_STEP
            else if constexpr (LEAN) {
                const double dtw = IC.dt * w[a];
                vv.x += dtw * fg[a].x; vv.y += dtw * fg[a].y; vv.z += dtw * fg[a].z;
            }
#endif
            else { vv.x += IC.dt * fg[a].x * w[a]; vv.y += IC.dt * fg[a].y * w[a]; vv.z += IC.dt * fg[a].z * w[a]; }   // (w 0: no force)
            v0[a] = vv;
        }
#if LF_OMM_LEAN_STEP
        if constexpr (LEAN) {
            if (C.nc >= 1) r0[0] = wrapvFast(x0[0].x - x0[1].x, x0[0].y - x0[1].y, x0[0].z - x0[1].z);
            if (C.nc >= 2) r0[1] = wrapvFast(x0[0].x - x0[2].x, x0[0].y - x0[2].y, x0[0].z - x0[2].z);
            if (C.nc == 3) r0[2] = C.water ? make_double3(r0[1].x - r0[0].x, r0[1].y - r0[0].y, r0[1].z - r0[0].z)
                                           : wrapvFast(x0[0].x - x0[3].x, x0[0].y - x0[3].y, x0[0].z - x0[3].z);
        }
#endif
        if (PH != 2) {
#if LF_OMM_LEAN_STEP
        if constexpr (LEAN) {
            if (C.water) velocityConstraintsLean<true, 3>(r0, v0, w, S.wf);
            else if (C.nc == 1) velocityConstraintsLean<false, 1>(r0, v0, w, S.wf);
            else if (C.nc == 2) velocityConstraintsLean<false, 2>(r0, v0, w, S.wf);
            else if (C.nc == 3) velocityConstraintsLean<false, 3>(r0, v0, w, S.wf);
        } else
#endif
        {
            if (C.water) velocityConstraints<true, 3>(x0, v0, w);
            else if (C.nc == 1) velocityConstraints<false, 1>(x0, v0, w);
            else if (C.nc == 2) velocityConstraints<false, 2>(x0, v0, w);
            else if (C.nc == 3) velocityConstraints<false, 3>(x0, v0, w);
        }
        }
        if (PH == 1) {
#pragma unroll
            for (int a = 0; a < 4; a++) {
                if (a >= C.na) continue;
                A.v[ia[a]] = v0[a];
#if LF_OMM_LEAN_STEP
                if constexpr (LEAN) {
                    if (S.m[a] != 0.0) ke += 0.5 * (v0[a].x * v0[a].x + v0[a].y * v0[a].y + v0[a].z * v0[a].z) * S.m[a];
                } else
#endif
                {
                    if (w[a] != 0) ke += 0.5 * (v0[a].x * v0[a].x + v0[a].y * v0[a].y + v0[a].z * v0[a].z) / w[a];
                }
            }
        } else {
        const double hdt = 0.5 * IC.dt;
#if LF_OMM_LEAN_STEP
        double3 xp[LEAN ? 1 : 4];
        const float ktNoise = (LEAN && PH == 0) ? (float)(IC.kT * (1.0 - IC.a * IC.a)) : 0.f;
#endif
#pragma unroll
        for (int a = 0; a < 4; a++) {   // the drift and the thermostat
            if (a >= C.na) continue;
            double3 p = x0[a], vv = v0[a];
            if (w[a] != 0) {
                p.x += vv.x * hdt; p.y += vv.y * hdt; p.z += vv.z * hdt;
                if (PH == 2) { const double sc = *A.nhScale; vv.x *= sc; vv.y *= sc; vv.z *= sc; }
                else {
#if LF_OMM_LEAN_STEP
                if constexpr (LEAN) {
                    const float3 gn = gauss3f(IC.seed, C.atom[a], st);
                    const float bf = sqrtf(ktNoise * S.wf[a]);
                    vv.x = IC.a * vv.x + (double)(bf * gn.x);
                    vv.y = IC.a * vv.y + (double)(bf * gn.y);
                    vv.z = IC.a * vv.z + (double)(bf * gn.z);
                } else
#endif
                {
                    double3 gn = gauss3(IC.seed, C.atom[a], st);
                    double b = sqrt(IC.kT * (1 - IC.a * IC.a) * w[a]);
                    vv.x = IC.a * vv.x + b * gn.x; vv.y = IC.a * vv.y + b * gn.y; vv.z = IC.a * vv.z + b * gn.z;
                }
                }
                p.x += vv.x * hdt; p.y += vv.y * hdt; p.z += vv.z * hdt;
            }
#if LF_OMM_LEAN_STEP
            if constexpr (LEAN) {
                x0[a] = p;
                v0[a] = vv;
            } else
#endif
            {
                // the constraints' velocity correction is (xp - xu) / dt: -xu / dt now, + xp / dt after them (in double
                // the cancellation costs ~1e-12 nm/ps)
                xp[a] = p; v0[a] = make_double3(vv.x - p.x * IC.inv_dt, vv.y - p.y * IC.inv_dt, vv.z - p.z * IC.inv_dt);
            }
        }
#if LF_OMM_LEAN_STEP
        if constexpr (LEAN) {
            double3 ru[3];
            if (C.nc >= 1) ru[0] = wrapvFast(x0[0].x - x0[1].x, x0[0].y - x0[1].y, x0[0].z - x0[1].z);
            if (C.nc >= 2) ru[1] = wrapvFast(x0[0].x - x0[2].x, x0[0].y - x0[2].y, x0[0].z - x0[2].z);
            if (C.nc == 3 && !C.water) ru[2] = wrapvFast(x0[0].x - x0[3].x, x0[0].y - x0[3].y, x0[0].z - x0[3].z);
            if (C.water) settleLeanNewton(C, S, r0, ru, w, x0, v0);
            else if (C.nc == 1) shakeStarLean<1>(C, S, r0, ru, w, x0, v0);
            else if (C.nc == 2) shakeStarLean<2>(C, S, r0, ru, w, x0, v0);
            else if (C.nc == 3) shakeStarLean<3>(C, S, r0, ru, w, x0, v0);
        } else
#endif
        {
            if (C.water) settleLocal(C, x0, w, xp);
            else if (C.nc == 1) shakeStar<1>(C, x0, w, xp);
            else if (C.nc == 2) shakeStar<2>(C, x0, w, xp);
            else if (C.nc == 3) shakeStar<3>(C, x0, w, xp);
        }
        float3 pf[4];
#pragma unroll
        for (int a = 0; a < 4; a++) {
            if (a >= C.na) continue;
            const int i = ia[a];
#if LF_OMM_LEAN_STEP
            double3 po, vv;
            if constexpr (LEAN) {
                po = x0[a];
                vv = v0[a];
            } else {
                po = xp[a];
                vv = make_double3(v0[a].x + xp[a].x * IC.inv_dt, v0[a].y + xp[a].y * IC.inv_dt, v0[a].z + xp[a].z * IC.inv_dt);
            }
            A.x[i] = po; A.v[i] = vv;
            pf[a] = make_float3((float)po.x, (float)po.y, (float)po.z);
            float4* q4 = A.posq + i; q4->x = pf[a].x; q4->y = pf[a].y; q4->z = pf[a].z;
            if (DBL) { double4* qd = A.posqD + i; qd->x = po.x; qd->y = po.y; qd->z = po.z; }
            const double m = LEAN ? S.m[a] : (w[a] != 0 ? 1 / w[a] : 0);
#else
            const double3 vv = make_double3(v0[a].x + xp[a].x * IC.inv_dt, v0[a].y + xp[a].y * IC.inv_dt, v0[a].z + xp[a].z * IC.inv_dt);
            A.x[i] = xp[a]; A.v[i] = vv;
            pf[a] = make_float3((float)xp[a].x, (float)xp[a].y, (float)xp[a].z);
            float4* q4 = A.posq + i; q4->x = pf[a].x; q4->y = pf[a].y; q4->z = pf[a].z;
            if (DBL) { double4* qd = A.posqD + i; qd->x = xp[a].x; qd->y = xp[a].y; qd->z = xp[a].z; }
            const double m = w[a] != 0 ? 1 / w[a] : 0;
#endif
            px += m * vv.x; py += m * vv.y; pz += m * vv.z;
        }
        if (A.ref) {   // (a pair list's bookkeeping; none in the sorted layout)
            float4 r0[4], r1[4]; float hsk[4];
#pragma unroll
            for (int a = 0; a < 4; a++) { const int i = ia[a]; r0[a] = A.ref[i]; r1[a] = A.sortRef[i]; hsk[a] = r0[a].w; }   // (ref.w: the atom's half skin)
#pragma unroll
            for (int a = 0; a < 4; a++) {
                if (a >= C.na) continue;
                float dx = pf[a].x - r0[a].x, dy = pf[a].y - r0[a].y, dz = pf[a].z - r0[a].z;
                if (!(dx * dx + dy * dy + dz * dz < A.far2)) {   // (a blown run: a NaN or a far position indexed past the engine's arrays)
                    if (A.blown) *A.blown = 1;
                    pf[a] = make_float3(r0[a].x, r0[a].y, r0[a].z); float4* q4 = A.posq + ia[a]; q4->x = pf[a].x; q4->y = pf[a].y; q4->z = pf[a].z; dx = dy = dz = 0.f;
                    if (DBL) { double4* qd = A.posqD + ia[a]; qd->x = pf[a].x; qd->y = pf[a].y; qd->z = pf[a].z; }
                }
                if (dx * dx + dy * dy + dz * dz > hsk[a] * hsk[a]) {   // past its half skin: an overflow atom next step (moved[1] the
                    const int k = atomicAdd(A.moved + 1, 1);           // count, from moved[2]), or a relist past ovCap
                    if (k < A.ovCap) A.moved[2 + k] = ia[a]; else mv = true;
                }
                const float ex = pf[a].x - r1[a].x, ey = pf[a].y - r1[a].y, ez = pf[a].z - r1[a].z;
                drift = fmaxf(drift, ex * ex + ey * ey + ez * ez);
            }
        }
        }
    }
    if (PH == 1) {
        for (int o = 16; o; o >>= 1) ke += __shfl_xor_sync(0xffffffffu, ke, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(A.keBins + ((u >> 5) & (PBINS - 1)), ke);
        return;
    }
    for (int o = 16; o; o >>= 1) { px += __shfl_xor_sync(0xffffffffu, px, o); py += __shfl_xor_sync(0xffffffffu, py, o); pz += __shfl_xor_sync(0xffffffffu, pz, o); }
    if ((threadIdx.x & 31) == 0) {   // (into a bin: every warp adding into one total was 14,000 atomics on three addresses, 30 us of Cellulose's 140)
        double* q = A.Pnext + 4 * ((u >> 5) & (PBINS - 1)); atomicAdd(q, px); atomicAdd(q + 1, py); atomicAdd(q + 2, pz); }
    if (__any_sync(0xffffffffu, mv) && (threadIdx.x & 31) == 0) atomicOr(A.moved, 1);
    for (int o = 16; o; o >>= 1) drift = fmaxf(drift, __shfl_xor_sync(0xffffffffu, drift, o));
    if ((threadIdx.x & 31) == 0 && drift > 0.f) atomicMax(A.driftBits, __float_as_uint(sqrtf(drift)));
}
__global__ void stepUnits(StepArgs A) { stepUnitsBody<0>(A); }
__global__ void stepUnitsKick(StepArgs A) { stepUnitsBody<1>(A); }
__global__ void stepUnitsRest(StepArgs A) { stepUnitsBody<2>(A); }
__global__ void stepUnitsD(StepArgs A) { stepUnitsBody<0, true>(A); }
__global__ void stepUnitsKickD(StepArgs A) { stepUnitsBody<1, true>(A); }
__global__ void stepUnitsRestD(StepArgs A) { stepUnitsBody<2, true>(A); }
#if LF_OMM_LEAN_STEP
__global__ void stepUnitsLean(StepArgs A) { stepUnitsBody<0, false, true>(A); }
__global__ void stepUnitsKickLean(StepArgs A) { stepUnitsBody<1, false, true>(A); }
__global__ void stepUnitsRestLean(StepArgs A) { stepUnitsBody<2, false, true>(A); }
#endif

// the largest relative constraint violation, |r^2 - d^2| / d^2, into *err (float bits, atomicMax on non-negatives)
__global__ void constraintError(int nc, const Cluster* cl, const double3* x, unsigned* err) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= nc) return;
    Cluster C = cl[c]; float worst = 0;
    for (int k = 0; k < C.nc; k++) {
        double3 a = x[C.atom[C.ca[k]]], b = x[C.atom[C.cb[k]]];
        const double3 rv_ = wrapv(a.x - b.x, a.y - b.y, a.z - b.z); double rx = rv_.x, ry = rv_.y, rz = rv_.z;
        worst = fmaxf(worst, (float)(fabs(rx * rx + ry * ry + rz * rz - C.d2[k]) / C.d2[k]));
    }
    atomicMax(err, __float_as_uint(worst));
}

}  // namespace omm
