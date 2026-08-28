/* F-5 vecmath implementation. See vecmath.h for the algorithm notes.
 * Build: clang -std=c99 -O2 -march=native -ffp-contract=off */
#include "vecmath.h"

#include <math.h>
#include <stdint.h>

/* ln2 hi/lo split: ln2_hi has 29 trailing zero bits so k*ln2_hi (k 11 bits)
 * is exact in the FMA; ln2_hi + ln2_lo = ln2 - 1.2e-26. */
#define LN2_HI 0x1.62e42fee00000p-1   /*  6.93147180559945286227e-01 */
#define LN2_LO 0x1.a39ef35793c76p-33  /*  1.90821492927058770002e-10 */
#define INV_LN2 0x1.71547652b82fep+0  /*  1.44269504088896338700e+00 */
#define SQRT2 0x1.6a09e667f3bcdp+0
#define MIN_NORMAL 2.2250738585072014e-308

/* exp: Taylor 1/k!, k=0..14 (nearest doubles; truncation at r=ln2/2:
 * r^15/15! ~ 1.3e-19 = 0.001 ulp). */
static const double EC[15] = {
    1.0,
    1.0,
    0.5,
    0.16666666666666666,
    0.041666666666666664,
    0.008333333333333333,
    0.001388888888888889,
    0.0001984126984126984,
    2.48015873015873e-05,
    2.7557319223985893e-06,
    2.755731922398589e-07,
    2.505210838544172e-08,
    2.08767569878681e-09,
    1.6059043836821613e-10,
    1.1470745597729725e-11,
};

/* log1p atanh coefficient: Q(z) = sum_{i=0..9} 2/(2i+3) z^i */
static const double LQ[10] = {
    0.6666666666666666,
    0.4,
    0.2857142857142857,
    0.2222222222222222,
    0.18181818181818182,
    0.15384615384615385,
    0.13333333333333333,
    0.11764705882352941,
    0.10526315789473684,
    0.09523809523809523,
};

/* log1p tiny-arg Taylor: log1p(x) = x + x^2 * LT(x), |x| <= 0.01,
 * LT = sum_{m=0..9} (-1)^(m+1) x^m / (m+2); dropped term x^11/12 ~ 1e-23. */
static const double LT[10] = {
    -0.5,
    0.3333333333333333,
    -0.25,
    0.2,
    -0.16666666666666666,
    0.14285714285714285,
    -0.125,
    0.1111111111111111,
    -0.1,
    0.09090909090909091,
};

static inline double exp_poly_s(double r)
{
    const double *c = EC;
    double p = c[14];
    for (int i = 13; i >= 0; --i) p = fma(r, p, c[i]);
    return p;
}

static inline double q_poly_s(double z)
{
    const double *q = LQ;
    double p = q[9];
    for (int i = 8; i >= 0; --i) p = fma(z, p, q[i]);
    return p;
}

static inline uint64_t bits_of_pow2(int e) /* 2^e, e in [-1022, 1023] */
{
    union { uint64_t u; double d; } v;
    v.u = (uint64_t)(e + 1023) << 52;
    return v.u;
}

static inline double pow2(int e)
{
    union { uint64_t u; double d; } v;
    v.u = bits_of_pow2(e);
    return v.d;
}

/* ------------------------------------------------------------------ exp */

static inline __m256d vexp_core_pd(__m256d x)
{
    const __m256d invln2 = _mm256_set1_pd(INV_LN2);
    const __m256d ln2hi = _mm256_set1_pd(LN2_HI);
    const __m256d ln2lo = _mm256_set1_pd(LN2_LO);
    const __m256d one = _mm256_set1_pd(1.0);

    __m128i ki = _mm256_cvtpd_epi32(_mm256_mul_pd(x, invln2)); /* rne */
    __m256d k = _mm256_cvtepi32_pd(ki);
    __m256d r = _mm256_fnmadd_pd(k, ln2hi, x); /* exact */
    r = _mm256_fnmadd_pd(k, ln2lo, r);

    /* Taylor degree 14, memory-operand FMAs (coeff array above). */
    __m256d p = _mm256_broadcast_sd(&EC[14]);
    for (int i = 13; i >= 1; --i)
        p = _mm256_fmadd_pd(r, p, _mm256_broadcast_sd(&EC[i]));
    p = _mm256_fmadd_pd(r, p, one);

    /* scale = 2^k via exponent bits (valid |k| <= 1022 on the fast path). */
    __m256i kb = _mm256_slli_epi64(
        _mm256_add_epi64(_mm256_cvtepi32_epi64(ki), _mm256_set1_epi64x(1023)),
        52);
    return _mm256_mul_pd(p, _mm256_castsi256_pd(kb));
}

static double vexp_fixup_s(double x)
{
    if (x != x) return x + x;
    if (x > 709.782712893384) return INFINITY;  /* fl(ln midV): finite below,
                                                   inf from 709.7827128933841 */
    if (x <= -745.1332191019412) return 0.0;    /* ln(2^-1075), tie->0 */
    int k = _mm_cvtsi128_si32(_mm_cvtpd_epi32(_mm_set_sd(x * INV_LN2)));
    double kd = (double)k;
    double r = fma(-kd, LN2_HI, x);
    r = fma(-kd, LN2_LO, r);
    double p = exp_poly_s(r);
    int k1 = k >> 1, k2 = k - k1;
    return (p * pow2(k1)) * pow2(k2); /* p*2^k1 exact; single final rounding */
}

__m256d vexp_pd(__m256d x)
{
    const __m256d absmask =
        _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    __m256d ax = _mm256_and_pd(x, absmask);
    __m256d fast = _mm256_cmp_pd(ax, _mm256_set1_pd(708.0), _CMP_LT_OQ);
    if (_mm256_movemask_pd(fast) == 0xF) return vexp_core_pd(x);

    __m256d y = vexp_core_pd(x);
    double xin[4] __attribute__((aligned(32)));
    double yin[4] __attribute__((aligned(32)));
    _mm256_store_pd(xin, x);
    _mm256_store_pd(yin, y);
    unsigned slow = (unsigned)(_mm256_movemask_pd(fast) ^ 0xF);
    if (slow & 1) yin[0] = vexp_fixup_s(xin[0]);
    if (slow & 2) yin[1] = vexp_fixup_s(xin[1]);
    if (slow & 4) yin[2] = vexp_fixup_s(xin[2]);
    if (slow & 8) yin[3] = vexp_fixup_s(xin[3]);
    return _mm256_load_pd(yin);
}

/* ---------------------------------------------------------------- log1p */

static inline __m256d q_horner_pd(__m256d z)
{
    __m256d q = _mm256_broadcast_sd(&LQ[9]);
    for (int i = 8; i >= 0; --i)
        q = _mm256_fmadd_pd(z, q, _mm256_broadcast_sd(&LQ[i]));
    return q;
}

static double vlog1p_fixup_s(double x); /* fwd: defined below core */

static inline __m256d vlog1p_core_pd(__m256d x)
{
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d quarter = _mm256_set1_pd(0.25);
    const __m256d eighth = _mm256_set1_pd(0.125);
    const __m256d bthr = _mm256_set1_pd(0.3125);
    const __m256d tthr = _mm256_set1_pd(0.01);
    const __m256d sqrt2 = _mm256_set1_pd(SQRT2);
    const __m256d minnorm = _mm256_set1_pd(MIN_NORMAL);
    const __m256d infv = _mm256_set1_pd(INFINITY);
    const __m256d ln2hi = _mm256_set1_pd(LN2_HI);
    const __m256d ln2lo = _mm256_set1_pd(LN2_LO);

    /* ---- path T (|x| <= 0.01): direct Taylor, division-free ---- */
    __m256d x2 = _mm256_mul_pd(x, x);
    __m256d pT = _mm256_broadcast_sd(&LT[9]);
    for (int i = 8; i >= 0; --i)
        pT = _mm256_fmadd_pd(x, pT, _mm256_broadcast_sd(&LT[i]));
    __m256d yT = _mm256_fmadd_pd(x2, pT, x);

    /* ---- unified path U (|x| > 0.01): u = 1+x exact-residual reduction ----
     * Valid for ALL |x| > 0.01 down to the Taylor threshold: for u < 1.5,
     * u-1 is exact (mantissa has headroom), so e captures the 1+x rounding
     * exactly; w-normalization bounds |s| <= 0.1716; ONE division/vector. */
    __m256d u = _mm256_add_pd(one, x);
    __m256d pos = _mm256_cmp_pd(x, bthr, _CMP_GE_OQ); /* x >= 0.3125 */
    __m256d v = _mm256_mul_pd(u, half);                /* exact */
    __m256d um1 = _mm256_blendv_pd(
        _mm256_sub_pd(u, one),                         /* u-1: exact in-domain */
        _mm256_mul_pd(_mm256_sub_pd(v, half), two),    /* 2*(v-0.5): exact */
        pos);
    __m256d e = _mm256_sub_pd(x, um1);                 /* exact residual */
    __m256d y = _mm256_blendv_pd(u, v, pos);           /* y = u or u/2 */

    /* normalize y -> w in [sqrt(.5), sqrt(2)); raw exponent field -> m+h */
    __m256i by = _mm256_castpd_si256(y);
    __m256i expm = _mm256_set1_epi64x(0x7ff0000000000000LL);
    __m256i mantm = _mm256_set1_epi64x(0x000fffffffffffffLL);
    __m256i bits3ff = _mm256_set1_epi64x(0x3ff0000000000000LL);
    __m256i me = _mm256_srli_epi64(_mm256_and_si256(by, expm), 52);
    __m256d w = _mm256_castsi256_pd(
        _mm256_or_si256(_mm256_and_si256(by, mantm), bits3ff)); /* [1,2) */
    __m256d big = _mm256_cmp_pd(w, sqrt2, _CMP_GE_OQ);
    w = _mm256_blendv_pd(w, _mm256_mul_pd(w, half), big);
    /* m+h = raw_exp - 1023 + 1(x>=bthr: y=u/2) + 1(w halved) */
    __m256i ones = _mm256_set1_epi64x(1);
    __m256i adj = _mm256_add_epi64(
        _mm256_and_si256(_mm256_castpd_si256(pos), ones),
        _mm256_and_si256(_mm256_castpd_si256(big), ones));
    __m256i me_h = _mm256_add_epi64(me, adj);

    /* s = (w-1)/(w+1) with FMA quotient correction (w-1 exact; g = fl(w+1);
     * dg = w - (g-1) exact; rcpC crude 3-term ~0.9% — dq ~ 2^-53*q0 so its
     * own error is invisible). */
    __m256d aC = _mm256_sub_pd(w, one);                   /* exact */
    __m256d g = _mm256_add_pd(w, one);                    /* g = fl(w+1) */
    __m256d dg = _mm256_sub_pd(w, _mm256_sub_pd(g, one)); /* exact */
    __m256d qc = _mm256_div_pd(aC, g);
    __m256d nc = _mm256_fnmadd_pd(qc, g, aC);             /* exact */
    __m256d rcpC = _mm256_fmadd_pd(_mm256_mul_pd(aC, eighth), aC,
                                   _mm256_sub_pd(half,
                                                 _mm256_mul_pd(aC, quarter)));
    __m256d sC = _mm256_add_pd(qc, _mm256_mul_pd(
        _mm256_fnmadd_pd(qc, dg, nc), rcpC));
    __m256d zC = _mm256_mul_pd(sC, sC);
    __m256d lw =
        _mm256_fmadd_pd(_mm256_mul_pd(sC, zC), q_horner_pd(zC),
                        _mm256_add_pd(sC, sC)); /* log(w) */
    /* ru ~ 1/u = (1-s)(1+z+z^2) * 2^-(m+h); m+h = me_h - 1023 */
    __m256d rscale = _mm256_castsi256_pd(_mm256_sub_epi64(
        _mm256_set1_epi64x(2046LL << 52), _mm256_slli_epi64(me_h, 52)));
    __m256d ru = _mm256_mul_pd(
        _mm256_mul_pd(_mm256_sub_pd(one, sC),
                      _mm256_fmadd_pd(zC, _mm256_add_pd(zC, one), one)),
        rscale);
    __m128i mh32 = _mm_sub_epi32(
        _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
            me_h, _mm256_setr_epi32(0, 2, 4, 6, 7, 7, 7, 7))),
        _mm_set1_epi32(1023));
    __m256d mh = _mm256_cvtepi32_pd(mh32); /* m+h as double */
    __m256d yU = _mm256_add_pd(_mm256_mul_pd(mh, ln2hi),
                               _mm256_fmadd_pd(mh, ln2lo,
                                               _mm256_fmadd_pd(e, ru, lw)));

    /* ---- blend ---- */
    __m256d istiny = _mm256_cmp_pd(
        _mm256_and_pd(x, _mm256_castsi256_pd(
                          _mm256_set1_epi64x(0x7fffffffffffffffLL))),
        tthr, _CMP_LE_OQ);
    __m256d yv = _mm256_blendv_pd(yU, yT, istiny);

    /* ---- special lanes: NaN, +inf, x <= -1, u subnormal ---- */
    __m256d ok = _mm256_and_pd(_mm256_cmp_pd(x, _mm256_set1_pd(-1.0),
                                             _CMP_GT_OQ),
                               _mm256_cmp_pd(x, infv, _CMP_LT_OQ));
    ok = _mm256_and_pd(ok, _mm256_cmp_pd(u, minnorm, _CMP_GE_OQ));
    if (_mm256_movemask_pd(ok) == 0xF) return yv;

    double xin[4] __attribute__((aligned(32)));
    double yin[4] __attribute__((aligned(32)));
    _mm256_store_pd(xin, x);
    _mm256_store_pd(yin, yv);
    unsigned bad = (unsigned)(_mm256_movemask_pd(ok) ^ 0xF);
    if (bad & 1) yin[0] = vlog1p_fixup_s(xin[0]);
    if (bad & 2) yin[1] = vlog1p_fixup_s(xin[1]);
    if (bad & 4) yin[2] = vlog1p_fixup_s(xin[2]);
    if (bad & 8) yin[3] = vlog1p_fixup_s(xin[3]);
    return _mm256_load_pd(yin);
}

static double vlog1p_fixup_s(double x)
{
    if (x != x) return x + x;
    if (x == INFINITY) return x;
    if (x < -1.0) return NAN;
    if (x == -1.0) return -INFINITY;
    /* u = 1+x subnormal (exact by Sterbenz for x in (-1, -1+2^-1021]). */
    double u = 1.0 + x;
    int m = 0;
    while (u < 1.0) {
        u *= 1099511627776.0; /* 2^40, exact incl. subnormals */
        m -= 40;
    }
    while (u >= 2.0) {
        u *= 0.5;
        m += 1;
    }
    double w = u;
    if (w >= SQRT2) {
        w *= 0.5;
        m += 1;
    }
    double s = (w - 1.0) / (w + 1.0);
    double z = s * s;
    double lw = fma(s * z, q_poly_s(z), s + s);
    return m * LN2_HI + fma((double)m, LN2_LO, lw); /* e = 0 exactly here */
}

__m256d vlog1p_pd(__m256d x) { return vlog1p_core_pd(x); }

/* ------------------------------------------------------------ array forms */

void vexp_arr(const double *in, double *out, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8) { /* 2-vector unroll for FMA ILP */
        __m256d a = vexp_pd(_mm256_loadu_pd(in + i));
        __m256d b = vexp_pd(_mm256_loadu_pd(in + i + 4));
        _mm256_storeu_pd(out + i, a);
        _mm256_storeu_pd(out + i + 4, b);
    }
    for (; i + 4 <= n; i += 4)
        _mm256_storeu_pd(out + i, vexp_pd(_mm256_loadu_pd(in + i)));
    if (i < n) { /* tail through the same kernel (lane-consistent) */
        double buf[4] __attribute__((aligned(32)));
        int r = n - i;
        for (int t = 0; t < r; ++t) buf[t] = in[i + t];
        __m256d y = vexp_pd(_mm256_load_pd(buf));
        _mm256_store_pd(buf, y);
        for (int t = 0; t < r; ++t) out[i + t] = buf[t];
    }
}

void vlog1p_arr(const double *in, double *out, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256d a = vlog1p_pd(_mm256_loadu_pd(in + i));
        __m256d b = vlog1p_pd(_mm256_loadu_pd(in + i + 4));
        _mm256_storeu_pd(out + i, a);
        _mm256_storeu_pd(out + i + 4, b);
    }
    for (; i + 4 <= n; i += 4)
        _mm256_storeu_pd(out + i, vlog1p_pd(_mm256_loadu_pd(in + i)));
    if (i < n) {
        double buf[4] __attribute__((aligned(32)));
        int r = n - i;
        for (int t = 0; t < r; ++t) buf[t] = in[i + t];
        __m256d y = vlog1p_pd(_mm256_load_pd(buf));
        _mm256_store_pd(buf, y);
        for (int t = 0; t < r; ++t) out[i + t] = buf[t];
    }
}
