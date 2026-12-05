# SPDX-License-Identifier: Apache-2.0
"""CuPy GPU backend for `prover.fpn_prover.backend.field`."""
from __future__ import annotations

import numpy as np
import cupy as cp

from .field import ONE, P, hsub, pow_table, rand_field

PRE = r"""
typedef unsigned long long u64;
#define PP 0xFFFFFFFF00000001ULL
__device__ __forceinline__ u64 red128(u64 lo, u64 hi){
  u64 hh = hi >> 32, hl = hi & 0xFFFFFFFFULL;
  u64 t = lo - hh; if (lo < hh) t -= 0xFFFFFFFFULL;
  u64 m = hl * 0xFFFFFFFFULL;
  u64 r = t + m; if (r < t) r += 0xFFFFFFFFULL;
  if (r >= PP) r -= PP;
  return r;
}
__device__ __forceinline__ u64 mulm(u64 a, u64 b){ return red128(a*b, __umul64hi(a,b)); }
__device__ __forceinline__ u64 addm(u64 a, u64 b){ u64 r = a + b; if (r < a || r >= PP) r -= PP; return r; }
__device__ __forceinline__ u64 subm(u64 a, u64 b){ return a >= b ? a - b : a + (PP - b); }
__device__ __forceinline__ u64 fromi(long long v){ return v >= 0 ? (u64)v : PP - (u64)(-v); }
__device__ __forceinline__ u64 powm(u64 b, u64 e){ u64 r = 1; while (e) { if (e & 1ULL) r = mulm(r, b); b = mulm(b, b); e >>= 1; } return r; }
struct E3 { u64 a, b, c; };
__device__ __forceinline__ E3 e_add(E3 x, E3 y){ E3 r = { addm(x.a, y.a), addm(x.b, y.b), addm(x.c, y.c) }; return r; }
__device__ __forceinline__ E3 e_sub(E3 x, E3 y){ E3 r = { subm(x.a, y.a), subm(x.b, y.b), subm(x.c, y.c) }; return r; }
__device__ __forceinline__ E3 e_mul(E3 x, E3 y){
  u64 t0 = addm(mulm(x.b, y.c), mulm(x.c, y.b));
  u64 c0 = addm(mulm(x.a, y.a), addm(t0, t0));
  u64 t1 = mulm(x.c, y.c);
  u64 c1 = addm(addm(mulm(x.a, y.b), mulm(x.b, y.a)), addm(t1, t1));
  u64 c2 = addm(addm(mulm(x.a, y.c), mulm(x.b, y.b)), mulm(x.c, y.a));
  E3 r = { c0, c1, c2 }; return r;
}
"""

_mul = cp.ElementwiseKernel("uint64 a, uint64 b", "uint64 c", "c = mulm(a, b)", "fpn_mul", preamble=PRE)
_add = cp.ElementwiseKernel("uint64 a, uint64 b", "uint64 c", "c = addm(a, b)", "fpn_add", preamble=PRE)
_sub = cp.ElementwiseKernel("uint64 a, uint64 b", "uint64 c", "c = subm(a, b)", "fpn_sub", preamble=PRE)
_fromi = cp.ElementwiseKernel("int64 a", "uint64 c", "c = fromi(a)", "fpn_fromi", preamble=PRE)
_sum = cp.ReductionKernel("uint64 x", "uint64 y", "x", "addm(a, b)", "y = a", "0", "fpn_sum", preamble=PRE)
_emul = cp.ElementwiseKernel(
    "uint64 a0, uint64 a1, uint64 a2, uint64 b0, uint64 b1, uint64 b2",
    "uint64 c0, uint64 c1, uint64 c2",
    "E3 r = e_mul({a0, a1, a2}, {b0, b1, b2}); c0 = r.a; c1 = r.b; c2 = r.c;",
    "fpn_emul", preamble=PRE,
)
_eadd = cp.ElementwiseKernel(
    "uint64 a0, uint64 a1, uint64 a2, uint64 b0, uint64 b1, uint64 b2",
    "uint64 c0, uint64 c1, uint64 c2",
    "c0 = addm(a0, b0); c1 = addm(a1, b1); c2 = addm(a2, b2);",
    "fpn_eadd", preamble=PRE,
)
_esub = cp.ElementwiseKernel(
    "uint64 a0, uint64 a1, uint64 a2, uint64 b0, uint64 b1, uint64 b2",
    "uint64 c0, uint64 c1, uint64 c2",
    "c0 = subm(a0, b0); c1 = subm(a1, b1); c2 = subm(a2, b2);",
    "fpn_esub", preamble=PRE,
)
_eaxpy = cp.ElementwiseKernel(
    "uint64 w0, uint64 w1, uint64 w2, uint64 m0, uint64 m1, uint64 m2",
    "uint64 d0, uint64 d1, uint64 d2",
    "E3 r = e_mul({w0, w1, w2}, {m0, m1, m2}); d0 = addm(d0, r.a); d1 = addm(d1, r.b); d2 = addm(d2, r.c);",
    "fpn_eaxpy", preamble=PRE,
)
_dot0 = cp.ReductionKernel("uint64 a0, uint64 a1, uint64 a2, uint64 b0, uint64 b1, uint64 b2", "uint64 y",
                           "e_mul({a0, a1, a2}, {b0, b1, b2}).a", "addm(a, b)", "y = a", "0", "fpn_dot0", preamble=PRE)
_dot1 = cp.ReductionKernel("uint64 a0, uint64 a1, uint64 a2, uint64 b0, uint64 b1, uint64 b2", "uint64 y",
                           "e_mul({a0, a1, a2}, {b0, b1, b2}).b", "addm(a, b)", "y = a", "0", "fpn_dot1", preamble=PRE)
_dot2 = cp.ReductionKernel("uint64 a0, uint64 a1, uint64 a2, uint64 b0, uint64 b1, uint64 b2", "uint64 y",
                           "e_mul({a0, a1, a2}, {b0, b1, b2}).c", "addm(a, b)", "y = a", "0", "fpn_dot2", preamble=PRE)
_einv = cp.ElementwiseKernel(
    "uint64 a0, uint64 a1, uint64 a2", "uint64 c0, uint64 c1, uint64 c2",
    """u64 a1a2 = mulm(a1, a2);
       u64 t0 = subm(mulm(a0, a0), addm(a1a2, a1a2));
       u64 a2a2 = mulm(a2, a2);
       u64 t1 = subm(addm(a2a2, a2a2), mulm(a0, a1));
       u64 t2 = subm(mulm(a1, a1), mulm(a0, a2));
       u64 s = addm(mulm(a2, t1), mulm(a1, t2));
       u64 n = addm(mulm(a0, t0), addm(s, s));
       u64 r = n ? powm(n, PP - 2) : 0ULL;
       c0 = mulm(t0, r); c1 = mulm(t1, r); c2 = mulm(t2, r);""",
    "fpn_einv", preamble=PRE,
)
_epow = cp.ElementwiseKernel(
    "uint64 a0, uint64 a1, uint64 a2, int32 e", "uint64 c0, uint64 c1, uint64 c2",
    """E3 r = {1ULL, 0ULL, 0ULL}, b = {a0, a1, a2}; int k = e;
       while (k) { if (k & 1) r = e_mul(r, b);
                   k >>= 1; if (k) b = e_mul(b, b); }
       c0 = r.a; c1 = r.b; c2 = r.c;""",
    "fpn_epow", preamble=PRE,
)

_SRC = PRE + r"""
extern "C" __global__ void ntt_stage(u64* __restrict__ a, const u64* __restrict__ tw, long long n, int half, int twstride, long long nrows){
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long per = n >> 1; if (t >= per * nrows) return;
  long long row = t / per, k = t % per;
  long long blk = k / half, off = k % half;
  long long i = row * n + blk * 2 * half + off, j = i + half;
  u64 w = tw[(long long)off * twstride];
  u64 x = a[i], y = mulm(a[j], w);
  a[i] = addm(x, y); a[j] = subm(x, y);
}
extern "C" __global__ void fold_table(const u64* T, long long ld, long long n, u64 a0, u64 a1, u64 a2, u64* out){
  long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x; long long h = n / 2; if (i >= h) return;
  E3 al = { a0, a1, a2 };
  E3 lo = { T[2*i], T[ld + 2*i], T[2*ld + 2*i] }, hi = { T[2*i+1], T[ld + 2*i+1], T[2*ld + 2*i+1] };
  E3 r = e_add(lo, e_mul(al, e_sub(hi, lo))); out[i] = r.a; out[h + i] = r.b; out[2*h + i] = r.c;
}
extern "C" __global__ void fold_table_batch(const u64* T, long long B, long long n, const u64* rs, u64* out){
  long long h = n / 2;
  long long idx = blockDim.x * (long long)blockIdx.x + threadIdx.x;
  if (idx >= B * h) return;
  long long b = idx / h, i = idx % h;
  const u64* Tb = T + b * 3 * n;
  u64* Ob = out + b * 3 * h;
  E3 al = { rs[3*b], rs[3*b + 1], rs[3*b + 2] };
  E3 lo = { Tb[2*i], Tb[n + 2*i], Tb[2*n + 2*i] };
  E3 hi = { Tb[2*i + 1], Tb[n + 2*i + 1], Tb[2*n + 2*i + 1] };
  E3 r = e_add(lo, e_mul(al, e_sub(hi, lo)));
  Ob[i] = r.a; Ob[h + i] = r.b; Ob[2*h + i] = r.c;
}
extern "C" __global__ void halve_rows_batch(const u64* T, long long B, long long n, const u64* rs, u64* out){
  long long h = n / 2;
  long long idx = blockDim.x * (long long)blockIdx.x + threadIdx.x;
  if (idx >= B * h) return;
  long long b = idx / h, i = idx % h;
  const u64* Tb = T + (b * n + 2 * i) * 3;
  u64* Ob = out + (b * h + i) * 3;
  E3 al = { rs[3*b], rs[3*b + 1], rs[3*b + 2] };
  E3 lo = { Tb[0], Tb[1], Tb[2] }, hi = { Tb[3], Tb[4], Tb[5] };
  E3 r = e_add(lo, e_mul(al, e_sub(hi, lo)));
  Ob[0] = r.a; Ob[1] = r.b; Ob[2] = r.c;
}
extern "C" __global__ void fold4_rows_batch(const u64* C, long long B, long long q, u64 inv_omega, u64 inv_iota, u64 inv4, const u64* ch, u64* out){
  long long idx = blockDim.x * (long long)blockIdx.x + threadIdx.x;
  if (idx >= B * q) return;
  long long b = idx / q, p = idx % q;
  const u64* Cb = C + b * (4 * q) * 3;
  const u64* v0p = Cb + p * 3;
  const u64* v1p = Cb + (q + p) * 3;
  const u64* v2p = Cb + (2 * q + p) * 3;
  const u64* v3p = Cb + (3 * q + p) * 3;
  E3 v0 = { v0p[0], v0p[1], v0p[2] }, v1 = { v1p[0], v1p[1], v1p[2] };
  E3 v2 = { v2p[0], v2p[1], v2p[2] }, v3 = { v3p[0], v3p[1], v3p[2] };
  E3 a = e_sub(v0, v2), d13 = e_sub(v1, v3);
  E3 tb = { mulm(d13.a, inv_iota), mulm(d13.b, inv_iota), mulm(d13.c, inv_iota) };
  E3 s0 = e_add(e_add(v0, v1), e_add(v2, v3));
  E3 s1 = e_add(a, tb);
  E3 s2 = e_sub(e_add(v0, v2), e_add(v1, v3));
  E3 s3 = e_sub(a, tb);
  u64 xinv = powm(inv_omega, (u64)p);
  u64 c0 = inv4, c1 = mulm(c0, xinv), c2 = mulm(c1, xinv), c3 = mulm(c2, xinv);
  E3 f0 = { mulm(s0.a, c0), mulm(s0.b, c0), mulm(s0.c, c0) };
  E3 f1 = { mulm(s1.a, c1), mulm(s1.b, c1), mulm(s1.c, c1) };
  E3 f2 = { mulm(s2.a, c2), mulm(s2.b, c2), mulm(s2.c, c2) };
  E3 f3 = { mulm(s3.a, c3), mulm(s3.b, c3), mulm(s3.c, c3) };
  const u64* cb = ch + b * 9;
  E3 ra = { cb[0], cb[1], cb[2] }, rb = { cb[3], cb[4], cb[5] }, rab = { cb[6], cb[7], cb[8] };
  E3 res = e_add(e_add(f0, e_mul(ra, f1)), e_add(e_mul(rb, f2), e_mul(rab, f3)));
  u64* Op = out + (b * q + p) * 3;
  Op[0] = res.a; Op[1] = res.b; Op[2] = res.c;
}
extern "C" __global__ void fold_code(const u64* C, long long n, const u64* inv2x, long long xs, u64 inv2, u64 a0, u64 a1, u64 a2, u64* out){
  long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x; long long h = n / 2; if (i >= h) return;
  E3 al = { a0, a1, a2 };
  E3 a = { C[i], C[n + i], C[2*n + i] }, b = { C[h + i], C[n + h + i], C[2*n + h + i] };
  E3 s = e_add(a, b), d = e_sub(a, b);
  u64 w = inv2x[i * xs];
  E3 pe = { mulm(s.a, inv2), mulm(s.b, inv2), mulm(s.c, inv2) };
  E3 po = { mulm(d.a, w), mulm(d.b, w), mulm(d.c, w) };
  E3 r = e_add(pe, e_mul(al, e_sub(po, pe))); out[i] = r.a; out[h + i] = r.b; out[2*h + i] = r.c;
}
extern "C" __global__ void bitrev_pad(const u64* __restrict__ a, long long na, u64* __restrict__ X, long long n, int k){
  long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x; if (i >= n) return;
  long long j = (long long)(__brevll((unsigned long long)i) >> (64 - k));
  X[i] = j < na ? a[j] : 0ULL;
}
extern "C" __global__ void eq_level(u64* T, long long ld, long long h, u64 r0, u64 r1, u64 r2, u64 s0, u64 s1, u64 s2){
  long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x; if (i >= h) return;
  E3 v = { T[i], T[ld + i], T[2*ld + i] }; E3 r = { r0, r1, r2 }, s = { s0, s1, s2 };
  E3 a = e_mul(v, r), b = e_mul(v, s);
  T[h + i] = a.a; T[ld + h + i] = a.b; T[2*ld + h + i] = a.c;
  T[i] = b.a; T[ld + i] = b.b; T[2*ld + i] = b.c;
}
#define SC_MAXD 15
#define SC_MAXF 8
#define SC_TH 128
#define SC_DW 24
extern "C" __global__ void sc_multi(const u64* __restrict__ desc, const int* __restrict__ bjob, int D, u64* part){
  int job = bjob[blockIdx.x];
  const u64* dj = desc + (long long)job * SC_DW;
  const u64* Ap[SC_MAXF]; long long Ald[SC_MAXF]; int Apw[SC_MAXF];
  int nf = (int)dj[17]; long long npairs = (long long)dj[18];
  u64 pws = dj[16];
  for (int f = 0; f < SC_MAXF; f++) { Ap[f] = (const u64*)dj[f]; Ald[f] = (long long)dj[8 + f]; Apw[f] = (int)((pws >> (4 * f)) & 15ULL); }
  long long lb = (long long)blockIdx.x - (long long)dj[22], nb = (long long)dj[23];
  E3 acc[SC_MAXD + 1];
  for (int X = 0; X <= D; X++) { acc[X].a = 0; acc[X].b = 0; acc[X].c = 0; }
  for (long long i = lb * blockDim.x + threadIdx.x; i < npairs; i += nb * blockDim.x) {
    E3 v[SC_MAXF], d[SC_MAXF];
    for (int f = 0; f < nf; f++) {
      const u64* T = Ap[f]; long long ld = Ald[f];
      E3 lo = { T[2*i], T[ld + 2*i], T[2*ld + 2*i] }, hi = { T[2*i+1], T[ld + 2*i+1], T[2*ld + 2*i+1] };
      v[f] = lo; d[f] = e_sub(hi, lo);
    }
    for (int X = 0; X <= D; X++) {
      E3 prod = { 1ULL, 0ULL, 0ULL };
      for (int f = 0; f < nf; f++) {
        E3 t = v[f]; E3 q = t;
        for (int k = 1; k < Apw[f]; k++) q = e_mul(q, t);
        prod = e_mul(prod, q);
        v[f] = e_add(v[f], d[f]);
      }
      acc[X] = e_add(acc[X], prod);
    }
  }
  __shared__ u64 sh[SC_TH * 3];
  E3 cc = { dj[19], dj[20], dj[21] };
  for (int X = 0; X <= D; X++) {
    E3 a = e_mul(acc[X], cc);
    sh[3*threadIdx.x] = a.a; sh[3*threadIdx.x+1] = a.b; sh[3*threadIdx.x+2] = a.c;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
      if (threadIdx.x < s) {
        sh[3*threadIdx.x]   = addm(sh[3*threadIdx.x],   sh[3*(threadIdx.x+s)]);
        sh[3*threadIdx.x+1] = addm(sh[3*threadIdx.x+1], sh[3*(threadIdx.x+s)+1]);
        sh[3*threadIdx.x+2] = addm(sh[3*threadIdx.x+2], sh[3*(threadIdx.x+s)+2]);
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) { long long o = ((long long)blockIdx.x * (D + 1) + X) * 3; part[o] = sh[0]; part[o+1] = sh[1]; part[o+2] = sh[2]; }
    __syncthreads();
  }
}
__device__ __forceinline__ u64 p2_sbox(u64 x){ u64 x2 = mulm(x, x); u64 x3 = mulm(x2, x); u64 x6 = mulm(x3, x3); return mulm(x6, x); }
__device__ __forceinline__ u64 lin4(u64 a, u64 ca, u64 b, u64 cb, u64 c, u64 cc, u64 d, u64 cd){
  u64 lo = 0, hi = 0, t;
  t = a * ca; hi += __umul64hi(a, ca); lo += t; hi += (lo < t);
  t = b * cb; hi += __umul64hi(b, cb); lo += t; hi += (lo < t);
  t = c * cc; hi += __umul64hi(c, cc); lo += t; hi += (lo < t);
  t = d * cd; hi += __umul64hi(d, cd); lo += t; hi += (lo < t);
  return red128(lo, hi);
}
__device__ __forceinline__ void p2_ext(u64* s){
  u64 t[12];
  for (int c = 0; c < 3; c++) {
    u64 a = s[4*c], b = s[4*c+1], cc = s[4*c+2], d = s[4*c+3];
    t[4*c]   = lin4(a, 2, b, 3, cc, 1, d, 1);
    t[4*c+1] = lin4(a, 1, b, 2, cc, 3, d, 1);
    t[4*c+2] = lin4(a, 1, b, 1, cc, 2, d, 3);
    t[4*c+3] = lin4(a, 3, b, 1, cc, 1, d, 2);
  }
  for (int i = 0; i < 4; i++) { u64 tot = addm(addm(t[i], t[4+i]), t[8+i]); s[i] = addm(tot, t[i]); s[4+i] = addm(tot, t[4+i]); s[8+i] = addm(tot, t[8+i]); }
}
__device__ __forceinline__ void p2_perm_inreg(u64* s, const u64* __restrict__ cst){
  p2_ext(s);
  for (int k = 0; k < 30; k++) {
    if (k < 4 || k >= 26) {
      for (int l = 0; l < 12; l++) s[l] = p2_sbox(addm(s[l], cst[12*k + l]));
      p2_ext(s);
    } else {
      s[0] = p2_sbox(addm(s[0], cst[12*k]));
      u64 sm = 0; for (int l = 0; l < 12; l++) sm = addm(sm, s[l]);
      for (int l = 0; l < 12; l++) s[l] = addm(sm, mulm(cst[360 + l], s[l]));
    }
  }
}
extern "C" __global__ void p2_perm(const u64* __restrict__ state, long long n, const u64* __restrict__ cst, u64* __restrict__ out, u64* __restrict__ trace){
  long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x; if (i >= n) return;
  u64 s[12];
  for (int l = 0; l < 12; l++) s[l] = state[l * n + i];
  if (!trace) {
    p2_perm_inreg(s, cst);
    for (int l = 0; l < 12; l++) out[l * n + i] = s[l];
    return;
  }
  p2_ext(s);
  int xr = 0;
  for (int k = 0; k < 30; k++) {
    if (k < 4 || k >= 26) {
      for (int l = 0; l < 12; l++) s[l] = p2_sbox(addm(s[l], cst[12*k + l]));
      p2_ext(s);
    } else {
      s[0] = addm(s[0], cst[12*k]);
      trace[(48 + xr) * n + i] = s[0];
      xr++;
      s[0] = p2_sbox(s[0]);
      u64 sm = 0; for (int l = 0; l < 12; l++) sm = addm(sm, s[l]);
      for (int l = 0; l < 12; l++) s[l] = addm(sm, mulm(cst[360 + l], s[l]));
    }
    int row = -1;
    if (k < 4) row = 12 * k; else if (k >= 25) row = 70 + 12 * (k - 25);
    if (row >= 0) for (int l = 0; l < 12; l++) trace[(row + l) * n + i] = s[l];
  }
  for (int l = 0; l < 12; l++) out[l * n + i] = s[l];
}
extern "C" __global__ void p2_sponge_batch_k(const u64* __restrict__ words, long long n, int n_blk,
                                             u64 domain, u64 tag, const u64* __restrict__ cst, u64* __restrict__ out){
  long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x; if (i >= n) return;
  u64 s[12];
  for (int l = 0; l < 10; l++) s[l] = 0ULL;
  s[10] = domain >= PP ? (domain % PP) : domain;
  s[11] = tag >= PP ? (tag % PP) : tag;
  long long stride = (long long)n_blk * 8LL;
  const u64* row = words + i * stride;
  for (int b = 0; b < n_blk; b++) {
    const u64* blk = row + (long long)b * 8LL;
    for (int l = 0; l < 8; l++) {
      u64 v = blk[l];
      if (v >= PP) v %= PP;
      s[l] = addm(s[l], v);
    }
    p2_perm_inreg(s, cst);
  }
  for (int l = 0; l < 4; l++) out[i * 4LL + l] = s[l];
}
extern "C" __global__ void p2_pack4_i15_k(const short* __restrict__ inp, long long n, int k_real, int k_sub,
                                          int out_stride, u64* __restrict__ out){
  int m4 = k_sub >> 2;
  long long tid = blockDim.x * (long long)blockIdx.x + threadIdx.x;
  long long tot = n * (long long)m4;
  if (tid >= tot) return;
  long long r = tid / m4;
  int j = (int)(tid % m4);
  int c = j << 2;
  const short* row = inp + r * (long long)k_real;
  u64 v0 = (u64)((c     < k_real ? (int)row[c]     : 0) + 16384);
  u64 v1 = (u64)((c + 1 < k_real ? (int)row[c + 1] : 0) + 16384);
  u64 v2 = (u64)((c + 2 < k_real ? (int)row[c + 2] : 0) + 16384);
  u64 v3 = (u64)((c + 3 < k_real ? (int)row[c + 3] : 0) + 16384);
  out[r * (long long)out_stride + j] = v0 | (v1 << 15) | (v2 << 30) | (v3 << 45);
}
extern "C" __global__ void p2_merkle_level_k(const u64* __restrict__ cur, long long n_par, u64 tag_node,
                                             const u64* __restrict__ cst, u64* __restrict__ nxt){
  long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x; if (i >= n_par) return;
  u64 s[12];
  long long base = i * 8LL;
  for (int l = 0; l < 4; l++) s[l] = cur[base + l];
  for (int l = 0; l < 4; l++) s[4 + l] = cur[base + 4 + l];
  s[8] = 0ULL; s[9] = 0ULL; s[10] = 0ULL; s[11] = tag_node;
  p2_perm_inreg(s, cst);
  for (int l = 0; l < 4; l++) nxt[i * 4LL + l] = s[l];
}
__device__ __forceinline__ u64 tw2(const u64* __restrict__ lo, const u64* __restrict__ hi, int lob, long long e){
  return mulm(lo[e & ((1LL << lob) - 1)], hi[e >> lob]);
}
extern "C" __global__ void ntt_stage2(u64* __restrict__ a, const u64* __restrict__ lo, const u64* __restrict__ hi, int lob,
                                      long long n, int hb, long long twstride){
  long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (n >> 1)) return;
  long long half = 1LL << hb;
  long long blk = t >> hb, off = t & (half - 1);
  long long i = (blk << (hb + 1)) + off, j = i + half;
  u64 w = tw2(lo, hi, lob, off * twstride);
  u64 x = a[i], y = mulm(a[j], w);
  a[i] = addm(x, y); a[j] = subm(x, y);
}
extern "C" __global__ void ntt_smem(u64* __restrict__ a, const u64* __restrict__ lo, const u64* __restrict__ hi, int lob,
                                    long long n, int K){
  extern __shared__ u64 sh[];
  long long base = (long long)blockIdx.x << K;
  int S = 1 << K;
  for (int t = threadIdx.x; t < S; t += blockDim.x) sh[t] = a[base + t];
  __syncthreads();
  for (int s = 0; s < K; s++) {
    int half = 1 << s;
    long long twstride = n >> (s + 1);
    for (int t = threadIdx.x; t < (S >> 1); t += blockDim.x) {
      int blk = t >> s, off = t & (half - 1);
      int i = (blk << (s + 1)) + off, j = i + half;
      u64 w = tw2(lo, hi, lob, (long long)off * twstride);
      u64 x = sh[i], y = mulm(sh[j], w);
      sh[i] = addm(x, y); sh[j] = subm(x, y);
    }
    __syncthreads();
  }
  for (int t = threadIdx.x; t < S; t += blockDim.x) a[base + t] = sh[t];
}
extern "C" __global__ void pow_fill(u64* __restrict__ out, long long n, const u64* __restrict__ lo, const u64* __restrict__ hi,
                                    int lob, u64 scale){
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  out[i] = mulm(tw2(lo, hi, lob, i), scale);
}
// C4: ONE launch folds every sumcheck table of a batched round (descriptor per table: src, dst, n);
// element e -> (table j via offsets, request b, pair i); identical arithmetic to fold_table_batch.
extern "C" __global__ void fold_multi(const u64* __restrict__ desc, const long long* __restrict__ offs,
                                      long long njobs, long long B, const u64* __restrict__ rs, long long total){
  long long e = blockDim.x * (long long)blockIdx.x + threadIdx.x; if (e >= total) return;
  long long lo_j = 0, hi_j = njobs - 1, j = 0;
  while (lo_j <= hi_j) { long long mid = (lo_j + hi_j) >> 1; if (offs[mid] <= e) { j = mid; lo_j = mid + 1; } else { hi_j = mid - 1; } }
  const u64* dj = desc + 3 * j;
  const u64* T = (const u64*)dj[0]; u64* out = (u64*)dj[1]; long long n = (long long)dj[2], h = n / 2;
  long long loc = e - offs[j], b = loc / h, i = loc % h;
  const u64* Tb = T + b * 3 * n; u64* Ob = out + b * 3 * h;
  E3 al = { rs[3*b], rs[3*b + 1], rs[3*b + 2] };
  E3 lo = { Tb[2*i], Tb[n + 2*i], Tb[2*n + 2*i] };
  E3 hi = { Tb[2*i + 1], Tb[n + 2*i + 1], Tb[2*n + 2*i + 1] };
  E3 r = e_add(lo, e_mul(al, e_sub(hi, lo)));
  Ob[i] = r.a; Ob[h + i] = r.b; Ob[2*h + i] = r.c;
}
// C4: eq-table level for B points at once: T (B, 3, n); rs / ss (B, 3) = r_j / (1 - r_j) per request.
extern "C" __global__ void eq_level_batch(u64* T, long long n, long long h, const u64* rs, const u64* ss, long long B){
  long long idx = blockDim.x * (long long)blockIdx.x + threadIdx.x; if (idx >= B * h) return;
  long long b = idx / h, i = idx % h; u64* Tb = T + b * 3 * n;
  E3 v = { Tb[i], Tb[n + i], Tb[2*n + i] };
  E3 r = { rs[3*b], rs[3*b + 1], rs[3*b + 2] }, s = { ss[3*b], ss[3*b + 1], ss[3*b + 2] };
  E3 a = e_mul(v, r), c = e_mul(v, s);
  Tb[h + i] = a.a; Tb[n + h + i] = a.b; Tb[2*n + h + i] = a.c;
  Tb[i] = c.a; Tb[n + i] = c.b; Tb[2*n + i] = c.c;
}
"""

_mod = cp.RawModule(code=_SRC, options=("-std=c++14",))
_k_foldt = _mod.get_function("fold_table")
_k_foldtb = _mod.get_function("fold_table_batch")
_k_foldmulti = _mod.get_function("fold_multi")
_k_eqlvb = _mod.get_function("eq_level_batch")
_k_halverb = _mod.get_function("halve_rows_batch")
_k_fold4rb = _mod.get_function("fold4_rows_batch")
_k_foldc = _mod.get_function("fold_code")
_k_ntt = _mod.get_function("ntt_stage")
_k_ntt2 = _mod.get_function("ntt_stage2")
_k_ntts = _mod.get_function("ntt_smem")
_k_powf = _mod.get_function("pow_fill")
_k_eqlv = _mod.get_function("eq_level")
_k_brp = _mod.get_function("bitrev_pad")
_k_scm = _mod.get_function("sc_multi")
_k_p2 = _mod.get_function("p2_perm")
_k_p2_sponge = _mod.get_function("p2_sponge_batch_k")
_k_p2_pack4 = _mod.get_function("p2_pack4_i15_k")
_k_p2_merkle = _mod.get_function("p2_merkle_level_k")
_P2C: dict = {}
SC_MAXD, SC_MAXF, SC_TH = 15, 8, 128
_XCH = 1 << 23


def _h2d(a, dtype=np.uint64):
    if isinstance(a, cp.ndarray):
        return a.astype(dtype, copy=False)
    a = np.asarray(a)
    if a.dtype != dtype:
        a = a.astype(dtype)
    if a.nbytes <= (_XCH << 3):
        return cp.asarray(a)
    a = np.ascontiguousarray(a)
    out = cp.empty(a.shape, dtype=dtype)
    fa = a.reshape(-1)
    fo = out.reshape(-1)
    for a0 in range(0, fa.size, _XCH):
        fo[a0:a0 + _XCH].set(fa[a0:a0 + _XCH])
    return out


def _d2h(x):
    if not isinstance(x, cp.ndarray):
        return np.asarray(x)
    if x.nbytes <= (_XCH << 3):
        return cp.asnumpy(x)
    x = cp.ascontiguousarray(x)
    out = np.empty(x.shape, dtype=x.dtype)
    fx = x.reshape(-1)
    fo = out.reshape(-1)
    for a0 in range(0, fx.size, _XCH):
        fx[a0:a0 + _XCH].get(out=fo[a0:a0 + _XCH])
    return out


class GpuBackend:
    name = "cupy"
    xp = cp
    _warmed = False

    def __init__(self):
        if not GpuBackend._warmed:
            GpuBackend.warmup_kernels()

    @classmethod
    def warmup_kernels(cls):
        """Pre-compile CuPy NVRTC elementwise/reduction kernels once at backend startup."""
        if cls._warmed:
            return
        z = cp.ones(2, dtype=cp.uint64)
        zi = cp.ones(2, dtype=cp.int64)
        o = cp.empty(2, dtype=cp.uint64)
        _mul(z, z); _add(z, z); _sub(z, z); _fromi(zi); _sum(z)
        _emul(z, z, z, z, z, z, o, o, o)
        _eadd(z, z, z, z, z, z, o, o, o)
        _esub(z, z, z, z, z, z, o, o, o)
        _eaxpy(z, z, z, z, z, z, o, o, o)
        _dot0(z, z, z, z, z, z); _dot1(z, z, z, z, z, z); _dot2(z, z, z, z, z, z)
        _einv(z, z, z, o, o, o)
        _epow(z, z, z, np.int32(2), o, o, o)
        cp.cuda.Stream.null.synchronize()
        cls._warmed = True

    @staticmethod
    def mul(a, b): return _mul(cp.asarray(a, dtype=cp.uint64), cp.asarray(b, dtype=cp.uint64))
    @staticmethod
    def add(a, b): return _add(cp.asarray(a, dtype=cp.uint64), cp.asarray(b, dtype=cp.uint64))
    @staticmethod
    def sub(a, b): return _sub(cp.asarray(a, dtype=cp.uint64), cp.asarray(b, dtype=cp.uint64))

    @staticmethod
    def fromi(v):
        if isinstance(v, np.ndarray) and v.dtype == object:
            return cp.asarray(np.array([int(x) % P for x in v.ravel()], dtype=np.uint64).reshape(v.shape))
        return _fromi(cp.asarray(v).astype(cp.int64, copy=False))

    @staticmethod
    def bsum(a): return int(_sum(a))

    @staticmethod
    def emul(a, b):
        out = cp.empty((3, max(a.shape[1], b.shape[1])), dtype=cp.uint64)
        _emul(a[0], a[1], a[2], b[0], b[1], b[2], out[0], out[1], out[2])
        return out

    @staticmethod
    def eadd(a, b):
        out = cp.empty((3, max(a.shape[1], b.shape[1])), dtype=cp.uint64)
        _eadd(a[0], a[1], a[2], b[0], b[1], b[2], out[0], out[1], out[2])
        return out

    @staticmethod
    def esub(a, b):
        out = cp.empty((3, max(a.shape[1], b.shape[1])), dtype=cp.uint64)
        _esub(a[0], a[1], a[2], b[0], b[1], b[2], out[0], out[1], out[2])
        return out

    @staticmethod
    def escale(a, c):
        out = cp.empty((3, a.shape[1]), dtype=cp.uint64)
        _emul(a[0], a[1], a[2], cp.uint64(c[0]), cp.uint64(c[1]), cp.uint64(c[2]), out[0], out[1], out[2])
        return out

    @staticmethod
    def eaddc(a, c):
        out = cp.empty((3, a.shape[1]), dtype=cp.uint64)
        _eadd(a[0], a[1], a[2], cp.uint64(c[0]), cp.uint64(c[1]), cp.uint64(c[2]), out[0], out[1], out[2])
        return out

    @staticmethod
    def eaxpy_(dst, w, c):
        _eaxpy(w[0], w[1], w[2], cp.uint64(c[0]), cp.uint64(c[1]), cp.uint64(c[2]), dst[0], dst[1], dst[2])

    @staticmethod
    def esum(a):
        r = cp.stack([_sum(a[0]), _sum(a[1]), _sum(a[2])]).get()
        return (int(r[0]), int(r[1]), int(r[2]))

    @staticmethod
    def edot_dev(a, w):
        return cp.stack([
            _dot0(a[0], a[1], a[2], w[0], w[1], w[2]),
            _dot1(a[0], a[1], a[2], w[0], w[1], w[2]),
            _dot2(a[0], a[1], a[2], w[0], w[1], w[2]),
        ])

    @staticmethod
    def fetch_pairs(lst):
        if not lst:
            return []
        r = cp.stack(lst).get()
        return [(int(x[0]), int(x[1]), int(x[2])) for x in r]

    @staticmethod
    def epow(a, e):
        out = cp.empty((3, a.shape[1]), dtype=cp.uint64)
        _epow(a[0], a[1], a[2], np.int32(e), out[0], out[1], out[2])
        return out

    @staticmethod
    def einv(a):
        out = cp.empty((3, a.shape[1]), dtype=cp.uint64)
        _einv(a[0], a[1], a[2], out[0], out[1], out[2])
        return out

    @staticmethod
    def ext(a):
        a = cp.asarray(a, dtype=cp.uint64)
        z = cp.zeros_like(a)
        return cp.stack([a, z, z])

    @staticmethod
    def zeros_e(n): return cp.zeros((3, n), dtype=cp.uint64)

    @staticmethod
    def rand_e(n):
        return _h2d(rand_field(3 * n).reshape(3, n))

    @staticmethod
    def asarray(a, dtype=np.uint64): return _h2d(a, dtype)

    @staticmethod
    def tonumpy(a): return _d2h(a)

    @staticmethod
    def fold_batch(arr, rs):
        """Fused 1-launch GPU fold of `(B, 3, 2h)` -> `(B, 3, h)` with per-request Fp3 challenges `rs`."""
        arr = cp.ascontiguousarray(arr, dtype=cp.uint64)
        B, _, n = arr.shape
        h = n // 2
        out = cp.empty((B, 3, h), dtype=cp.uint64)
        rs_d = cp.asarray(np.asarray([[int(x) % P for x in r] for r in rs], dtype=np.uint64).reshape(-1))
        tot = B * h
        _k_foldtb(((tot + 255) // 256,), (256,), (arr, np.int64(B), np.int64(n), rs_d, out))
        return out

    @staticmethod
    def fold_multi(arrs, rs):
        """Fold every `(B, 3, n_j)` table of a round with per-request challenges `rs` in ONE launch (outputs are
        contiguous views into one buffer; same values as `fold_batch` per table)."""
        arrs = [cp.ascontiguousarray(a, dtype=cp.uint64) for a in arrs]
        if not arrs:
            return []
        B = int(arrs[0].shape[0])
        hs = [int(a.shape[2]) // 2 for a in arrs]
        sizes = [B * 3 * h for h in hs]
        buf = cp.empty(int(sum(sizes)), dtype=cp.uint64)
        outs, desc, offs, pos, tot = [], np.empty((len(arrs), 3), dtype=np.uint64), np.empty(len(arrs), dtype=np.int64), 0, 0
        for j, (a, h, sz) in enumerate(zip(arrs, hs, sizes)):
            o = buf[pos:pos + sz].reshape(B, 3, h)
            outs.append(o)
            desc[j] = (a.data.ptr, o.data.ptr, a.shape[2])
            offs[j] = tot
            tot += B * h
            pos += sz
        rs_d = cp.asarray(np.asarray([[int(x) % P for x in r] for r in rs], dtype=np.uint64).reshape(-1))
        d_desc, d_offs = cp.asarray(desc.reshape(-1)), cp.asarray(offs)
        _k_foldmulti(((tot + 255) // 256,), (256,), (d_desc, d_offs, np.int64(len(arrs)), np.int64(B), rs_d, np.int64(tot)))
        del arrs
        return outs

    @staticmethod
    def eq_table_batch(points):
        """eq(r_b, x) tables for B points of equal length k -> (B, 3, 2^k) with ONE launch per variable."""
        B = len(points)
        k = len(points[0]) if B else 0
        n = 1 << k
        t = cp.zeros((B, 3, n), dtype=cp.uint64)
        t[:, 0, 0] = 1
        h = 1
        for j in range(k):
            r = np.asarray([[int(x) % P for x in p[j]] for p in points], dtype=np.uint64)
            sv = np.asarray([list(hsub(ONE, tuple(int(x) for x in p[j]))) for p in points], dtype=np.uint64)
            _k_eqlvb((((B * h) + 255) // 256,), (256,), (t, np.int64(n), np.int64(h), cp.asarray(r.reshape(-1)),
                                                     cp.asarray(sv.reshape(-1)), np.int64(B)))
            h *= 2
        return t

    @staticmethod
    def halve_rows_batch(arr, rs):
        """Fused 1-launch GPU halve of `(B, 2h, 3)` -> `(B, h, 3)` with per-request Fp3 challenges `rs`."""
        arr = cp.ascontiguousarray(arr, dtype=cp.uint64)
        B, n, _ = arr.shape
        h = n // 2
        out = cp.empty((B, h, 3), dtype=cp.uint64)
        rs_d = cp.asarray(np.asarray([[int(x) % P for x in r] for r in rs], dtype=np.uint64).reshape(-1))
        tot = B * h
        _k_halverb(((tot + 255) // 256,), (256,), (arr, np.int64(B), np.int64(n), rs_d, out))
        return out

    @staticmethod
    def fold4_rows_batch(codes, inv_omega, inv_iota, ra, rb):
        """Fused 1-launch GPU coset-4 fold of `(B, 4q, 3)` -> `(B, q, 3)` with per-request `(ra, rb)`."""
        from .field import hmul as _hmul
        codes = cp.ascontiguousarray(codes, dtype=cp.uint64)
        B, L, _ = codes.shape
        q = L // 4
        out = cp.empty((B, q, 3), dtype=cp.uint64)
        ch = np.empty((B, 9), dtype=np.uint64)
        for b, (a_, b_) in enumerate(zip(ra, rb)):
            ab = _hmul(tuple(int(x) for x in a_), tuple(int(x) for x in b_))
            ch[b, 0:3] = [int(x) % P for x in a_]
            ch[b, 3:6] = [int(x) % P for x in b_]
            ch[b, 6:9] = [int(x) % P for x in ab]
        ch_d = cp.asarray(ch.reshape(-1))
        inv4 = pow(4, P - 2, P)
        tot = B * q
        _k_fold4rb(((tot + 255) // 256,), (256,), (
            codes, np.int64(B), np.int64(q), np.uint64(int(inv_omega) % P),
            np.uint64(int(inv_iota) % P), np.uint64(inv4), ch_d, out,
        ))
        return out

    @classmethod
    def eq_table(cls, r):
        n = 1 << len(r)
        t = cp.empty((3, n), dtype=cp.uint64)
        t[0, 0] = 1
        t[1, 0] = 0
        t[2, 0] = 0
        h = 1
        for ri in r:
            s = hsub(ONE, ri)
            _k_eqlv(((h + 255) // 256,), (256,), (
                t, np.int64(n), np.int64(h),
                np.uint64(ri[0]), np.uint64(ri[1]), np.uint64(ri[2]),
                np.uint64(s[0]), np.uint64(s[1]), np.uint64(s[2]),
            ))
            h *= 2
        return t

    @staticmethod
    def _p2_cst(rc, diag):
        key = "c"
        if key not in _P2C:
            _P2C[key] = cp.asarray(np.concatenate([rc, diag]).astype(np.uint64))
        return _P2C[key]

    @classmethod
    def p2_permute(cls, st, rc, diag, trace=False):
        cst = cls._p2_cst(rc, diag)
        n = st.shape[1]
        out = cp.empty((12, n), dtype=cp.uint64)
        tr = cp.empty((130, n), dtype=cp.uint64) if trace else None
        if n:
            _k_p2(((n + 127) // 128,), (128,), (st, np.int64(n), cst, out, tr if trace else np.uint64(0)))
        return out, tr

    @classmethod
    def p2_sponge_batch(cls, words_2d, rc, diag, domain: int, tag: int):
        """Fused single-kernel GPU Poseidon2 sponge over `(N, n_blk * 8)` uint64 (host or device) -> `(N, 4)` uint64 numpy."""
        cst = cls._p2_cst(rc, diag)
        if isinstance(words_2d, cp.ndarray):
            if words_2d.dtype != cp.uint64 or words_2d.ndim != 2:
                raise ValueError(f"p2_sponge_batch expects 2D uint64 cp.ndarray, got shape={words_2d.shape} dtype={words_2d.dtype}")
            w_d = words_2d if words_2d.flags.c_contiguous else cp.ascontiguousarray(words_2d)
        else:
            arr_np = np.ascontiguousarray(words_2d, dtype=np.uint64)
            if arr_np.ndim != 2:
                raise ValueError(f"p2_sponge_batch expects 2D array, got shape={arr_np.shape}")
            w_d = cp.asarray(arr_np)
        n, nw = int(w_d.shape[0]), int(w_d.shape[1])
        if nw % 8 != 0:
            raise ValueError(f"p2_sponge_batch requires width multiple of 8, got {nw}")
        n_blk = nw // 8
        out_d = cp.empty((n, 4), dtype=cp.uint64)
        if n:
            _k_p2_sponge(
                ((n + 127) // 128,), (128,),
                (w_d, np.int64(n), np.int32(n_blk), np.uint64(domain % P), np.uint64(tag % P), cst, out_d),
            )
        return out_d.get()

    @classmethod
    def p2_sponge_into_dev(cls, words_d, rc, diag, domain: int, tag: int, out_d):
        """Fused GPU Poseidon2 sponge writing `(N, 4)` uint64 digests directly into device slice `out_d` (0 D2H copy!)."""
        cst = cls._p2_cst(rc, diag)
        if not isinstance(words_d, cp.ndarray) or words_d.dtype != cp.uint64 or words_d.ndim != 2:
            raise ValueError(
                f"p2_sponge_into_dev expects 2D uint64 cp.ndarray words_d, got shape={getattr(words_d, 'shape', None)} dtype={getattr(words_d, 'dtype', None)}"
            )
        w_d = words_d if words_d.flags.c_contiguous else cp.ascontiguousarray(words_d)
        n, nw = int(w_d.shape[0]), int(w_d.shape[1])
        if nw % 8 != 0:
            raise ValueError(f"p2_sponge_into_dev expects word width multiple of 8, got {nw}")
        if (
            not isinstance(out_d, cp.ndarray)
            or out_d.dtype != cp.uint64
            or out_d.ndim != 2
            or int(out_d.shape[0]) < n
            or int(out_d.shape[1]) != 4
            or not out_d.flags.c_contiguous
        ):
            raise ValueError(
                f"p2_sponge_into_dev destination out_d shape={getattr(out_d, 'shape', None)} "
                f"dtype={getattr(out_d, 'dtype', None)} insufficient for ({n}, 4) contiguous uint64"
            )
        if n:
            _k_p2_sponge(
                ((n + 127) // 128,), (128,),
                (w_d, np.int64(n), np.int32(nw // 8), np.uint64(domain % P), np.uint64(tag % P), cst, out_d),
            )

    @classmethod
    def p2_merkle_root_only(cls, leaves_d, depth: int, rc, diag, tag_node: int) -> tuple[int, int, int, int]:
        """Compute depth-`depth` Poseidon2 Merkle root strictly on GPU, copying ONLY the final 32B root to host!"""
        cst = cls._p2_cst(rc, diag)
        cur_d = leaves_d if (isinstance(leaves_d, cp.ndarray) and leaves_d.flags.c_contiguous) else cp.ascontiguousarray(cp.asarray(leaves_d, dtype=cp.uint64))
        for _d in range(depth):
            n_par = int(cur_d.shape[0]) // 2
            nxt_d = cp.empty((n_par, 4), dtype=cp.uint64)
            _k_p2_merkle(
                ((n_par + 127) // 128,), (128,),
                (cur_d, np.int64(n_par), np.uint64(tag_node), cst, nxt_d),
            )
            cur_d = nxt_d
        r4 = cur_d[0].get()
        return (int(r4[0]), int(r4[1]), int(r4[2]), int(r4[3]))

    @classmethod
    def p2_pack4_i15_into(cls, arr_i16, k_sub: int, out_d):
        """Pack `(N, k_real)` int16 array (zero-padded to `k_sub`) directly into GPU uint64 buffer `out_d[:, :k_sub//4]`."""
        if isinstance(arr_i16, cp.ndarray):
            if arr_i16.dtype != cp.int16:
                raise TypeError(f"p2_pack4_i15_into requires int16 device array, got {arr_i16.dtype}")
            a_d = arr_i16
        else:
            raw = np.asarray(arr_i16)
            if not np.issubdtype(raw.dtype, np.integer):
                raise TypeError(f"p2_pack4_i15_into requires integer host array, got {raw.dtype}")
            if raw.size:
                lo_h, hi_h = int(raw.min()), int(raw.max())
                if lo_h < -16384 or hi_h >= 16384:
                    raise ValueError(f"signed values [{lo_h}, {hi_h}] exceed 15-bit pack bias ±16384")
            a_d = cp.asarray(np.ascontiguousarray(raw, dtype=np.int16))
        if not a_d.flags.c_contiguous:
            a_d = cp.ascontiguousarray(a_d)
        if a_d.ndim != 2:
            raise ValueError(f"p2_pack4_i15_into requires 2D array, got shape {a_d.shape}")
        n, k_real = int(a_d.shape[0]), int(a_d.shape[1])
        if k_real > int(k_sub) or int(k_sub) % 4 != 0:
            raise ValueError(f"p2_pack4_i15_into requires k_real({k_real}) <= k_sub({k_sub}) and k_sub % 4 == 0")
        if a_d.size:
            lo = int(a_d.min().item())
            hi = int(a_d.max().item())
            if lo < -16384 or hi >= 16384:
                raise ValueError(f"signed values [{lo}, {hi}] exceed 15-bit pack bias ±16384")
        m4 = int(k_sub) // 4
        if not isinstance(out_d, cp.ndarray) or out_d.dtype != cp.uint64 or not out_d.flags.c_contiguous:
            raise TypeError(f"p2_pack4_i15_into requires contiguous uint64 CuPy out_d, got {type(out_d).__name__}")
        if out_d.ndim != 2 or int(out_d.shape[0]) < n or int(out_d.shape[1]) < m4:
            raise ValueError(f"p2_pack4_i15_into out_d shape {out_d.shape} too small for ({n}, {m4})")
        tot = n * m4
        if tot:
            _k_p2_pack4(
                ((tot + 255) // 256,), (256,),
                (a_d, np.int64(n), np.int32(k_real), np.int32(k_sub), np.int32(out_d.shape[1]), out_d),
            )

    @classmethod
    def p2_merkle_tree(cls, leaves_u64: np.ndarray, depth: int, rc, diag, tag_node: int) -> list[np.ndarray]:
        """Build full depth-`depth` Poseidon2 Merkle tree on GPU while streaming each level back to host
        immediately (freeing the previous GPU level so peak VRAM is bounded by a single level + half-level)."""
        cst = cls._p2_cst(rc, diag)
        lf = np.ascontiguousarray(leaves_u64, dtype=np.uint64)
        cur_d = cp.asarray(lf)
        host_levels = [lf]
        for _d in range(depth):
            n_par = int(cur_d.shape[0]) // 2
            nxt_d = cp.empty((n_par, 4), dtype=cp.uint64)
            _k_p2_merkle(
                ((n_par + 127) // 128,), (128,),
                (cur_d, np.int64(n_par), np.uint64(tag_node), cst, nxt_d),
            )
            del cur_d
            host_levels.append(nxt_d.get())
            cur_d = nxt_d
        del cur_d
        return host_levels

    @staticmethod
    def sc_round(jobs, D):
        assert 0 <= D <= SC_MAXD, D
        nj = len(jobs)
        if nj == 0:
            return [(0, 0, 0)] * (D + 1)
        desc = np.zeros((nj, 24), dtype=np.uint64)
        nbl = np.empty(nj, dtype=np.int64)
        for q, (c, fs, npairs) in enumerate(jobs):
            assert len(fs) <= SC_MAXF, len(fs)
            row = desc[q]
            pws = 0
            for k, (arr, st, pw) in enumerate(fs):
                assert 1 <= pw <= 15, pw
                row[k] = arr.data.ptr + 8 * st
                row[8 + k] = arr.shape[1]
                pws |= pw << (4 * k)
            row[16] = pws
            row[17] = len(fs)
            row[18] = npairs
            row[19] = c[0] % P
            row[20] = c[1] % P
            row[21] = c[2] % P
            nbl[q] = min(max(1, (npairs + SC_TH - 1) // SC_TH), 512)
        offs = np.concatenate([[0], np.cumsum(nbl)[:-1]])
        desc[:, 22] = offs.astype(np.uint64)
        desc[:, 23] = nbl.astype(np.uint64)
        tot = int(nbl.sum())
        bjob = np.repeat(np.arange(nj, dtype=np.int32), nbl)
        part = cp.empty((tot, D + 1, 3), dtype=cp.uint64)
        _k_scm((tot,), (SC_TH,), (cp.asarray(desc), cp.asarray(bjob), np.int32(D), part))
        s0 = _sum(part[:, :, 0], axis=0)
        s1 = _sum(part[:, :, 1], axis=0)
        s2 = _sum(part[:, :, 2], axis=0)
        r = cp.stack([s0, s1, s2], axis=1).get()
        return [(int(r[X, 0]), int(r[X, 1]), int(r[X, 2])) for X in range(D + 1)]

    @staticmethod
    def fold(T, a):
        n = T.shape[1]
        h = n // 2
        if not T.flags.c_contiguous:
            T = cp.ascontiguousarray(T)
        out = cp.empty((3, h), dtype=cp.uint64)
        _k_foldt(((h + 255) // 256,), (256,), (
            T, np.int64(n), np.int64(n),
            np.uint64(a[0]), np.uint64(a[1]), np.uint64(a[2]), out,
        ))
        return out

    @staticmethod
    def fold_code(C, a, inv2x, inv2, xs=1, inplace=False):
        n = C.shape[1]
        h = n // 2
        C = cp.ascontiguousarray(C)
        out = C.reshape(-1)[:3 * h].reshape(3, h) if inplace else cp.empty((3, h), dtype=cp.uint64)
        _k_foldc(((h + 255) // 256,), (256,), (
            C, np.int64(n), inv2x, np.int64(xs), np.uint64(inv2),
            np.uint64(a[0]), np.uint64(a[1]), np.uint64(a[2]), out,
        ))
        return out

    _tw: dict = {}
    LOB = 12
    NTT_K = 11

    @classmethod
    def _tw2(cls, w, emax):
        nh = ((max(1, int(emax)) - 1) >> cls.LOB) + 1
        key = (int(w), nh)
        if key not in cls._tw:
            lo = pow_table(int(w), 1 << cls.LOB)
            hi = pow_table(pow(int(w), 1 << cls.LOB, P), nh)
            cls._tw[key] = (cp.asarray(lo), cp.asarray(hi))
        return cls._tw[key]

    @classmethod
    def pow_dev(cls, w, n, scale=1):
        lo, hi = cls._tw2(w, n)
        out = cp.empty(n, dtype=cp.uint64)
        if n:
            _k_powf(((n + 255) // 256,), (256,), (
                out, np.int64(n), lo, hi, np.int32(cls.LOB), np.uint64(scale % P),
            ))
        return out

    @classmethod
    def ntt(cls, a, n, out=None):
        lo, hi = cls._tw2(pow(7, (P - 1) // n, P), max(1, n // 2))
        a = cp.ascontiguousarray(cp.asarray(a, dtype=cp.uint64))
        X = cp.empty(n, dtype=cp.uint64) if out is None else out
        lg = n.bit_length() - 1
        _k_brp(((n + 255) // 256,), (256,), (a, np.int64(a.shape[0]), X, np.int64(n), np.int32(lg)))
        K = min(cls.NTT_K, lg)
        if K >= 1:
            _k_ntts(
                (n >> K,), (min(512, 1 << (K - 1)),),
                (X, lo, hi, np.int32(cls.LOB), np.int64(n), np.int32(K)),
                shared_mem=8 << K,
            )
        th = 256
        tot = n // 2
        for hb in range(K, lg):
            _k_ntt2(((tot + th - 1) // th,), (th,), (
                X, lo, hi, np.int32(cls.LOB), np.int64(n), np.int32(hb), np.int64(n >> (hb + 1)),
            ))
        return X

    @classmethod
    def encode(cls, f, rate):
        n0 = rate * f.shape[1]
        out = cp.empty((3, n0), dtype=cp.uint64)
        for limb in (0, 1, 2):
            cls.ntt(cp.ascontiguousarray(f[limb]), n0, out=out[limb])
        return out

    @classmethod
    def clear_caches(cls):
        cls._tw.clear()
        cp.get_default_memory_pool().free_all_blocks()
