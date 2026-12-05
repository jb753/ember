/* Stage 1 of the viscous tau/q producer, in C (EXPERIMENT).
 *
 * One chunk of up to S1W cells of one (j, k) cell row: the cell metrics and
 * the Gauss velocity gradients, written to a fixed-width row buffer that the
 * Fortran stage 2 (tau, mixing length, q) reads back. All three producers call
 * it -- set_visc_force's interior (visc_force_tile), set_tau_q_faces' j/k-face
 * rows (tau_q_rows) and its i-face cells (tau_q_at_cell) -- so they share one
 * stage 1. It replaced visc_force_tile's stage-1 i loop, which was 42% of
 * set_visc_force and had three codegen problems under gfortran:
 *
 *  - the face areas dAi/dAj/dAk are stored (3, ...), xyz interleaved, and each
 *    of Vx, Vr, Vt re-deinterleaved all six face vectors through a vpermd /
 *    vblendps network (90 shuffles per 8 cells). Here each is deinterleaved
 *    once per 8 cells with the 5-shuffle SSE 4x3 pattern, run per 128-bit lane;
 *  - 32 corner divides per cell: one per velocity component, and Vt's
 *    second by r. Here one reciprocal per corner, q = 1/(rho r), serves all
 *    three: 1/rho = q r, and Vt = c4 q - Omega r. (The Fortran divided per
 *    component to work around gfortran's register pressure and an
 *    auto-vectorizer fault, neither of which applies to hand-written
 *    intrinsics.) A node at r = 0 now NaNs Vx and Vr as well as Vt, but the
 *    per-component form already NaN'd this cell's Vt gradient there;
 *  - about 30 arrays live in the loop, so gfortran reloaded base pointers from
 *    the stack (12% of the loop's instructions) and spilled 64 ymm values. The
 *    16 outputs here share one base pointer and a compile-time row stride.
 *
 * Summation order follows the Fortran source corner for corner, but the
 * shared reciprocal rounds differently: results agree to float32 round-off,
 * not bitwise. All indices are 0-based.
 *
 * Output slots, each a row of S1W floats (Fortran s1(S1W, 16)):
 *   0 ivr = 0.25/vol      1 rcr  (cell-mean r)     2 rhoc   3 cpc   4 muc
 *   5 kac                 6-8 grad Vx (x, r, t)    9-11 grad Vr
 *   12-14 grad Vt         15 vct (cell-mean Vt)
 */
#include <math.h>
#include <stdint.h>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("Ofast")
#if defined(__x86_64__) || defined(_M_X64)
#pragma GCC target("avx2,fma")
#endif
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define EMBER_AVX 1
#else
#define EMBER_AVX 0
#endif

/* Row width of the stage-1 buffer: VISC_S1W in viscous.f90. Keep in step. */
#define S1W 512

/* The stage-1 body for one lane group at chunk offset ii. T is the value type
 * (__m256 or float), LD(p) a load of T at p, and da[18] the face areas: xyz of
 * dAi at i and i+1, dAj at j and j+1, dAk at k and k+1, in that order. Corner
 * c = (di, dj, dk) is at node offset D[c], in the Fortran's v1..v8 order. */
/* The cell metrics (slots 0-5), declaring v[], rr[], iv and rc for GRAD. */
#define METRICS(T, LD, ST)                                                         \
    T v[8], rr[8];                                                                 \
    for (int c = 0; c < 8; c++)                                                    \
        rr[c] = LD(pr + ii + D[c]);                                                \
    const T iv = 0.25f / LD(pv + ii);                                              \
    const T rc = 0.125f * (rr[0] + rr[1] + rr[2] + rr[3] + rr[4] + rr[5] +         \
                           rr[6] + rr[7]);                                         \
    ST(0, iv);                                                                     \
    ST(1, rc);                                                                     \
    ST(2, MEAN8(c1));                                                              \
    ST(3, MEAN8(pc));                                                              \
    ST(4, MEAN8(pm));                                                              \
    ST(5, MEAN8(pk))

/* Stage 1 from the planes of node velocities: corner c of velocity m is
 * vb[m][c >> 2] (node plane k or k+1) at in-plane offset Dp[c & 3]. */
#define STAGE1VEL(T, LD, ST)                                                       \
    do {                                                                           \
        METRICS(T, LD, ST);                                                        \
        for (int m = 0; m < 3; m++) {                                              \
            for (int c = 0; c < 8; c++)                                            \
                v[c] = LD(vb[m][c >> 2] + ii + Dp[c & 3]);                         \
            if (m == 0)                                                            \
                GRAD(T, 6, 0);                                                     \
            else if (m == 1)                                                       \
                GRAD(T, 9, 0);                                                     \
            else                                                                   \
                GRAD(T, 12, 1);                                                    \
        }                                                                          \
    } while (0)

#define STAGE1(T, LD, ST)                                                          \
    do {                                                                           \
        METRICS(T, LD, ST);                                                        \
        T q[8], g[8];                                                              \
        for (int c = 0; c < 8; c++) {                                              \
            q[c] = 1.0f / (LD(c1 + ii + D[c]) * rr[c]);                            \
            g[c] = q[c] * rr[c];                                                   \
        }                                                                          \
        for (int c = 0; c < 8; c++)                                                \
            v[c] = LD(c2 + ii + D[c]) * g[c];                                      \
        GRAD(T, 6, 0);                                                             \
        for (int c = 0; c < 8; c++)                                                \
            v[c] = LD(c3 + ii + D[c]) * g[c];                                      \
        GRAD(T, 9, 0);                                                             \
        for (int c = 0; c < 8; c++)                                                \
            v[c] = FMS(LD(c4 + ii + D[c]), q[c], om * rr[c]);                      \
        GRAD(T, 12, 1);                                                            \
    } while (0)

/* a*b - c with one rounding, spelled out so the vector and scalar bodies
 * contract Vt's c4 q - Omega r the same way (left to the compiler, two
 * expansions of STAGE1 were seen to choose differently). */
#define FMSV(a, b, c) _mm256_fmsub_ps((a), (b), (c))
#define FMSS(a, b, c) fmaf((a), (b), -(c))

#define MEAN8(p)                                                                   \
    (0.125f * (LD(p + ii + D[0]) + LD(p + ii + D[1]) + LD(p + ii + D[2]) +         \
               LD(p + ii + D[3]) + LD(p + ii + D[4]) + LD(p + ii + D[5]) +         \
               LD(p + ii + D[6]) + LD(p + ii + D[7])))

/* Face sums of v[] and the Gauss gradient into slots s..s+2; with vt set,
 * also the cell-mean (f1 + f2)/8 into slot 15. */
#define GRAD(T, s, vt)                                                             \
    do {                                                                           \
        const T f1 = v[0] + v[2] + v[4] + v[6], f2 = v[1] + v[3] + v[5] + v[7];    \
        const T f3 = v[0] + v[1] + v[4] + v[5], f4 = v[2] + v[3] + v[6] + v[7];    \
        const T f5 = v[0] + v[1] + v[2] + v[3], f6 = v[4] + v[5] + v[6] + v[7];    \
        if (vt)                                                                    \
            ST(15, (f1 + f2) * 0.125f);                                            \
        const T g1 = -(f1 * da[0] - f2 * da[3] + f3 * da[6] - f4 * da[9] +         \
                       f5 * da[12] - f6 * da[15]);                                 \
        const T g2 = -(f1 * da[1] - f2 * da[4] + f3 * da[7] - f4 * da[10] +        \
                       f5 * da[13] - f6 * da[16]);                                 \
        const T g3 = -(f1 * da[2] - f2 * da[5] + f3 * da[8] - f4 * da[11] +        \
                       f5 * da[14] - f6 * da[17]);                                 \
        ST((s), g1 * iv);                                                          \
        ST((s) + 2, g3 * iv);                                                      \
        ST((s) + 1, g2 * iv - 0.125f * (f1 + f2) / rc);                            \
    } while (0)

#if EMBER_AVX
/* xyz of 8 consecutive (3,)-vectors at p into x, y, z: lane 0 holds vectors
 * 0-3, lane 1 vectors 4-7, each deinterleaved as SSE's 4x3. */
static inline __attribute__((always_inline)) void deint3(const float *p, __m256 *x,
                                                         __m256 *y, __m256 *z)
{
    const __m256 a = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p)),
                                          _mm_loadu_ps(p + 12), 1);
    const __m256 b = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p + 4)),
                                          _mm_loadu_ps(p + 16), 1);
    const __m256 c = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p + 8)),
                                          _mm_loadu_ps(p + 20), 1);
    const __m256 xy = _mm256_shuffle_ps(b, c, _MM_SHUFFLE(2, 1, 3, 2));
    const __m256 yz = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(1, 0, 2, 1));
    *x = _mm256_shuffle_ps(a, xy, _MM_SHUFFLE(2, 0, 3, 0));
    *y = _mm256_shuffle_ps(yz, xy, _MM_SHUFFLE(3, 1, 2, 0));
    *z = _mm256_shuffle_ps(yz, c, _MM_SHUFFLE(3, 0, 3, 1));
}
#endif

/* cons(ni,nj,nk,5), r/cp/mu/kappa(ni,nj,nk), vol(ni-1,nj-1,nk-1),
 * dAi(3,ni,nj-1,nk-1), dAj(3,ni-1,nj,nk-1), dAk(3,ni-1,nj-1,nk); i0, j, k are
 * 1-based (the Fortran's), nw cells from i0; s1 is (lds, 16), with lds = S1W
 * whenever nw >= 8. */
void ember_visc_stage1(const float *cons, const float *r, const float *cp,
                       const float *mu, const float *kappa, const float *vol,
                       const float *dAi, const float *dAj, const float *dAk, float om,
                       int32_t ni, int32_t nj, int32_t nk, int32_t i0, int32_t j,
                       int32_t k, int32_t nw, int32_t lds, float *s1)
{
    /* The vector path stores at the compile-time stride S1W; the scalar path
     * takes any stride, so a single cell (tau_q_at_cell) needs no S1W buffer. */
    if (nw > lds || (nw >= 8 && lds != S1W))
        __builtin_trap();
    const int64_t i = i0 - 1, jj = j - 1, kk = k - 1;
    const int64_t pl = (int64_t)ni * nj, nt = pl * nk;
    const int64_t n0 = i + ni * (jj + (int64_t)nj * kk);
    const int64_t D[8] = {0, 1, ni, ni + 1, pl, pl + 1, pl + ni, pl + ni + 1};
    const float *c1 = cons + n0, *c2 = c1 + nt, *c3 = c2 + nt, *c4 = c3 + nt;
    const float *pr = r + n0, *pc = cp + n0, *pm = mu + n0, *pk = kappa + n0;
    const int64_t cell = i + (int64_t)(ni - 1) * (jj + (int64_t)(nj - 1) * kk);
    const float *pv = vol + cell;
    const float *ai = dAi + 3 * (i + ni * (jj + (int64_t)(nj - 1) * kk));
    const float *aj0 = dAj + 3 * (i + (int64_t)(ni - 1) * (jj + (int64_t)nj * kk));
    const float *aj1 = aj0 + 3 * (int64_t)(ni - 1);
    const float *ak0 = dAk + 3 * cell;
    const float *ak1 = ak0 + 3 * (int64_t)(ni - 1) * (nj - 1);

    int32_t ii = 0;
#if EMBER_AVX
    {
#define LDV(p) _mm256_loadu_ps(p)
#define STV(s, x) _mm256_storeu_ps(s1 + (s) * S1W + ii, (x))
        for (; ii + 8 <= nw; ii += 8) {
            __m256 da[18];
            const int64_t o = 3 * (int64_t)ii;
            deint3(ai + o, &da[0], &da[1], &da[2]);
            deint3(ai + o + 3, &da[3], &da[4], &da[5]);
            deint3(aj0 + o, &da[6], &da[7], &da[8]);
            deint3(aj1 + o, &da[9], &da[10], &da[11]);
            deint3(ak0 + o, &da[12], &da[13], &da[14]);
            deint3(ak1 + o, &da[15], &da[16], &da[17]);
#define LD LDV
#define ST STV
#define FMS FMSV
            STAGE1(__m256, LDV, STV);
#undef FMS
#undef ST
#undef LD
        }
#undef LDV
#undef STV
    }
#endif
#define LDS(p) (*(p))
#define STS(s, x) (s1[(s) * (int64_t)lds + ii] = (x))
    for (; ii < nw; ii++) {
        float da[18];
        const int64_t o = 3 * (int64_t)ii;
        for (int c = 0; c < 3; c++) {
            da[c] = ai[o + c];
            da[3 + c] = ai[o + 3 + c];
            da[6 + c] = aj0[o + c];
            da[9 + c] = aj1[o + c];
            da[12 + c] = ak0[o + c];
            da[15 + c] = ak1[o + c];
        }
#define LD LDS
#define ST STS
#define FMS FMSS
        STAGE1(float, LDS, STS);
#undef FMS
#undef ST
#undef LD
    }
#undef LDS
#undef STS
}

/* As ember_visc_stage1, with the corner velocities read from set_visc_force's
 * node-velocity planes: vel(ni, njv, 3, 3), panel-sized, node row j in row
 * j - jo, velocity m of node plane kk in slot 1 + mod(kk-1, 3); sa and sb
 * (1-based) are the slots of node planes k and k+1. cons supplies rho only. Interior producer only: the boundary
 * producers walk scattered rows and form velocities from cons. */
void ember_visc_stage1_vel(const float *cons, const float *r, const float *cp,
                           const float *mu, const float *kappa, const float *vol,
                           const float *dAi, const float *dAj, const float *dAk,
                           const float *vel, int32_t sa, int32_t sb, int32_t njv,
                           int32_t jo, int32_t ni,
                           int32_t nj, int32_t nk, int32_t i0, int32_t j, int32_t k,
                           int32_t nw, int32_t lds, float *s1)
{
    if (nw > lds || (nw >= 8 && lds != S1W))
        __builtin_trap();
    (void)nk;
    const int64_t i = i0 - 1, jj = j - 1, kk = k - 1;
    const int64_t pl = (int64_t)ni * nj;
    const int64_t n0 = i + ni * (jj + (int64_t)nj * kk);
    const int64_t D[8] = {0, 1, ni, ni + 1, pl, pl + 1, pl + ni, pl + ni + 1};
    const int64_t Dp[4] = {0, 1, ni, ni + 1};
    const float *c1 = cons + n0;
    const float *pr = r + n0, *pc = cp + n0, *pm = mu + n0, *pk = kappa + n0;
    const int64_t cell = i + (int64_t)(ni - 1) * (jj + (int64_t)(nj - 1) * kk);
    const float *pv = vol + cell;
    const float *ai = dAi + 3 * (i + ni * (jj + (int64_t)(nj - 1) * kk));
    const float *aj0 = dAj + 3 * (i + (int64_t)(ni - 1) * (jj + (int64_t)nj * kk));
    const float *aj1 = aj0 + 3 * (int64_t)(ni - 1);
    const float *ak0 = dAk + 3 * cell;
    const float *ak1 = ak0 + 3 * (int64_t)(ni - 1) * (nj - 1);
    const int64_t plv = (int64_t)ni * njv, nin = i + ni * (jj - jo);
    const float *vb[3][2];
    for (int m = 0; m < 3; m++) {
        vb[m][0] = vel + (sa - 1) * 3 * plv + m * plv + nin;
        vb[m][1] = vel + (sb - 1) * 3 * plv + m * plv + nin;
    }

    int32_t ii = 0;
#if EMBER_AVX
#define LDV(p) _mm256_loadu_ps(p)
#define STV(s, x) _mm256_storeu_ps(s1 + (s) * S1W + ii, (x))
    for (; ii + 8 <= nw; ii += 8) {
        __m256 da[18];
        const int64_t o = 3 * (int64_t)ii;
        deint3(ai + o, &da[0], &da[1], &da[2]);
        deint3(ai + o + 3, &da[3], &da[4], &da[5]);
        deint3(aj0 + o, &da[6], &da[7], &da[8]);
        deint3(aj1 + o, &da[9], &da[10], &da[11]);
        deint3(ak0 + o, &da[12], &da[13], &da[14]);
        deint3(ak1 + o, &da[15], &da[16], &da[17]);
#define LD LDV
#define ST STV
        STAGE1VEL(__m256, LDV, STV);
#undef ST
#undef LD
    }
#undef LDV
#undef STV
#endif
#define LDS(p) (*(p))
#define STS(s, x) (s1[(s) * (int64_t)lds + ii] = (x))
    for (; ii < nw; ii++) {
        float da[18];
        const int64_t o = 3 * (int64_t)ii;
        for (int c = 0; c < 3; c++) {
            da[c] = ai[o + c];
            da[3 + c] = ai[o + 3 + c];
            da[6 + c] = aj0[o + c];
            da[9 + c] = aj1[o + c];
            da[12 + c] = ak0[o + c];
            da[15 + c] = ak1[o + c];
        }
#define LD LDS
#define ST STS
        STAGE1VEL(float, LDS, STS);
#undef ST
#undef LD
    }
#undef LDS
#undef STS
}
