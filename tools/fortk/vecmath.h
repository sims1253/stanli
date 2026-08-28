/* F-5 vecmath: AVX2 (Zen 3, no AVX-512) vectorized double exp / log1p.
 * Accuracy target: <= 2 ulp vs 50-digit mpmath over the model ranges
 * (exp args up to |45| + documented extremes; log1p args in (0, 1e9] incl.
 * tiny ~1e-18; negatives in (-1, -0.375] supported).
 * No external deps; no fast-math; FMA written explicitly via intrinsics so
 * -ffp-contract=off is irrelevant to contraction. Deterministic, lane-wise:
 * no lane depends on another lane's value (slow lanes fixed per-lane).
 *
 * Algorithms:
 *  vexp_pd: classic table-free hi/lo argument reduction
 *      k = rne(x*invln2); r = x - k*ln2_hi - k*ln2_lo  (r1 exact: Sterbenz,
 *      ln2_hi has 29 trailing zero bits); Taylor deg-14 minimax-free poly
 *      (truncation r^15/15! ~ 1e-19); result = p * 2^k (scale via bit shift).
 *      Fast path |x| < 708 (k in [-1022, 1022], no over/underflow of scale).
 *      Slow lanes: overflow (x >= 709.782712893384 -> inf), underflow
 *      (x <= -745.1332191019412 -> 0, incl. tie-to-even), else two-part
 *      scaling (p*2^k1)*2^k2 = single final rounding (subnormals, the
 *      k=1023/1024 overflow boundary region).
 *  vlog1p_pd: two paths blended by |x| <= 0.3125, exact-residual correction.
 *      B (|x| <= 0.3125): log1p(x) = 2*atanh(s), s = x/(2+x) (|s| <= 0.185
 *         on the negative side where |s| = |x|/(2-|x|));
 *         Q(z) = sum_{i=0..9} 2/(2i+3) z^i (covers 2*s^21/21, dropped
 *         2*s^23/23 ~ 1.3e-18 abs); y = fma(s*z, Q, s+s). Tiny x (<= 2^-53):
 *         algebra collapses to exactly x (verified: 1e-18 -> bit-exact).
 *      C (|x| > 0.3125): u = fl(1+x); um1 = u-1 recovered EXACT (x>=0.3125
 *         via 2*(u/2 - 1/2), all power-of-2 exact ops; x<=-0.3125 via
 *         Sterbenz u-1); e = x - um1 exact residual; log1p(x) = log(u) + e/u with
 *         log(u) = (m+h)*ln2 + 2*atanh(s_w), w = normalized u (or u/2) into
 *         [sqrt(.5), sqrt(2)) via exponent bit surgery (|s_w| <= 0.1716,
 *         same Q); 1/u approximated by (1-s)(1+z+z^2)*2^-(m+h) (rel err
 *         <= 2.6e-5; the e/u term is <= 2^-53 so the approximation error is
 *         ~3e-21 = invisible).
 *      Special lanes (NaN, +inf, x <= -1, u subnormal) -> per-lane scalar
 *      fixup (exact 2^40-step normalization for subnormal u).
 */
#ifndef F5_VECMATH_H
#define F5_VECMATH_H

#include <immintrin.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 4-lane kernels. Input in doubles; behavior documented above. */
__m256d vexp_pd(__m256d x);
__m256d vlog1p_pd(__m256d x);

/* Array forms: n arbitrary (blocks of 4 + tail through a stack buffer, so
 * tail lanes go through the identical vector kernel). */
void vexp_arr(const double *in, double *out, int n);
void vlog1p_arr(const double *in, double *out, int n);

#ifdef __cplusplus
}
#endif
#endif /* F5_VECMATH_H */
