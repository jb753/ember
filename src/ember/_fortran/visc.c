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

/* ===================================================================== *
 * Stage 2 of the interior producer: tau, the mixing-length viscosity and
 * q, for the chunk stage 1 just filled. Reads s1 (stride S1W), T, wdist and
 * fac_lam at the cell's 8 corners and the 6 face areas; writes mu_turb and
 * the nine tau/q components of the rolling pair (component stride ldt).
 * The Fortran it replaces is the stage-2 loop of visc_force_tile; the
 * boundary producers keep their Fortran copies.
 * ===================================================================== */
#define STAGE2(T, LD, SQRT, MAX, MIN)                                              \
    do {                                                                           \
        const T iv = LD(s1 + 0 * S1W + ii), rc = LD(s1 + 1 * S1W + ii);            \
        const T rho = LD(s1 + 2 * S1W + ii), cpc = LD(s1 + 3 * S1W + ii);          \
        const T muc = LD(s1 + 4 * S1W + ii), kac = LD(s1 + 5 * S1W + ii);          \
        const T gx1 = LD(s1 + 6 * S1W + ii), gx2 = LD(s1 + 7 * S1W + ii);          \
        const T gx3 = LD(s1 + 8 * S1W + ii), gr1 = LD(s1 + 9 * S1W + ii);          \
        const T gr2 = LD(s1 + 10 * S1W + ii), gr3 = LD(s1 + 11 * S1W + ii);        \
        const T gt1 = LD(s1 + 12 * S1W + ii), gt2 = LD(s1 + 13 * S1W + ii);        \
        const T gt3 = LD(s1 + 14 * S1W + ii), vct = LD(s1 + 15 * S1W + ii);        \
        const T t4 = gx2 + gr1, t5 = gx3 + gt1;                                    \
        const T t6 = gr3 + gt2 - vct / rc;                                         \
        const T w1 = gt2 - gr3 + vct / rc, w2 = gx3 - gt1, w3 = gr1 - gx2;         \
        const T vm = SQRT(w1 * w1 + w2 * w2 + w3 * w3);                            \
        const T ws = SUM8(pw), ls = SUM8(pf);                                      \
        const T lim = 3000.0f * muc;                                               \
        const T mut = (1.0f - 0.125f * ls) *                                       \
                      MAX(zero, MIN(rho * (xlen * ws * ws) * vm, lim));            \
        STO(mt, mut);                                                              \
        const T fac = muc + mut;                                                   \
        STO(tqo[0], gx1 * fac);                                                    \
        STO(tqo[1], gr2 * fac);                                                    \
        STO(tqo[2], gt3 * fac);                                                    \
        STO(tqo[3], t4 * fac);                                                     \
        STO(tqo[4], t5 * fac);                                                     \
        STO(tqo[5], t6 * fac);                                                     \
        const T lam = kac + mut * cpc / prt;                                       \
        T v[8];                                                                    \
        for (int c = 0; c < 8; c++)                                                \
            v[c] = LD(pt + ii + D[c]);                                             \
        const T f1 = v[0] + v[2] + v[4] + v[6], f2 = v[1] + v[3] + v[5] + v[7];    \
        const T f3 = v[0] + v[1] + v[4] + v[5], f4 = v[2] + v[3] + v[6] + v[7];    \
        const T f5 = v[0] + v[1] + v[2] + v[3], f6 = v[4] + v[5] + v[6] + v[7];    \
        STO(tqo[6], (f1 * da[0] - f2 * da[3] + f3 * da[6] - f4 * da[9] +           \
                     f5 * da[12] - f6 * da[15]) * (iv * lam));                     \
        STO(tqo[8], (f1 * da[2] - f2 * da[5] + f3 * da[8] - f4 * da[11] +          \
                     f5 * da[14] - f6 * da[17]) * (iv * lam));                     \
        STO(tqo[7], ((f1 * da[1] - f2 * da[4] + f3 * da[7] - f4 * da[10] +         \
                      f5 * da[13] - f6 * da[16]) * iv +                            \
                     0.125f * (f1 + f2) / rc) * lam);                              \
    } while (0)

#define SUM8(p)                                                                    \
    (LD(p + ii + D[0]) + LD(p + ii + D[1]) + LD(p + ii + D[2]) + LD(p + ii + D[3]) + \
     LD(p + ii + D[4]) + LD(p + ii + D[5]) + LD(p + ii + D[6]) + LD(p + ii + D[7]))

/* T, wdist, fac_lam nodal (ni,nj,nk); dA as for stage 1; mu_turb (ni,nj,nk);
 * tq points at tq(i0+1, j+1, 1, tb) of the (ni+1, nj+1, 9, 2) pair, ldt its
 * component stride; s1 as stage 1 left it (stride S1W). */
void ember_visc_stage2(const float *s1, const float *Tn, const float *wdist,
                       const float *fac_lam, const float *dAi, const float *dAj,
                       const float *dAk, float prt, float xlen, int32_t ni, int32_t nj,
                       int32_t nk, int32_t i0, int32_t j, int32_t k, int32_t nw,
                       float *mu_turb, float *tq, int32_t ldt)
{
    (void)nk;
    if (nw > S1W)
        __builtin_trap();
    const int64_t i = i0 - 1, jj = j - 1, kk = k - 1;
    const int64_t pl = (int64_t)ni * nj;
    const int64_t n0 = i + ni * (jj + (int64_t)nj * kk);
    const int64_t D[8] = {0, 1, ni, ni + 1, pl, pl + 1, pl + ni, pl + ni + 1};
    const float *pt = Tn + n0, *pw = wdist + n0, *pf = fac_lam + n0;
    float *mt0 = mu_turb + n0;
    const int64_t cell = i + (int64_t)(ni - 1) * (jj + (int64_t)(nj - 1) * kk);
    const float *ai = dAi + 3 * (i + ni * (jj + (int64_t)(nj - 1) * kk));
    const float *aj0 = dAj + 3 * (i + (int64_t)(ni - 1) * (jj + (int64_t)nj * kk));
    const float *aj1 = aj0 + 3 * (int64_t)(ni - 1);
    const float *ak0 = dAk + 3 * cell;
    const float *ak1 = ak0 + 3 * (int64_t)(ni - 1) * (nj - 1);
    float *tq0[9];
    for (int c = 0; c < 9; c++)
        tq0[c] = tq + c * (int64_t)ldt;

    int32_t ii = 0;
#if EMBER_AVX
    {
        const __m256 zero = _mm256_setzero_ps();
#define LD(p) _mm256_loadu_ps(p)
#define STO(p, x) _mm256_storeu_ps((p) + ii, (x))
#define SQRTV(x) _mm256_sqrt_ps(x)
        for (; ii + 8 <= nw; ii += 8) {
            __m256 da[18];
            const int64_t o = 3 * (int64_t)ii;
            deint3(ai + o, &da[0], &da[1], &da[2]);
            deint3(ai + o + 3, &da[3], &da[4], &da[5]);
            deint3(aj0 + o, &da[6], &da[7], &da[8]);
            deint3(aj1 + o, &da[9], &da[10], &da[11]);
            deint3(ak0 + o, &da[12], &da[13], &da[14]);
            deint3(ak1 + o, &da[15], &da[16], &da[17]);
            float *mt = mt0;
            float *const *tqo = tq0;
            STAGE2(__m256, LD, SQRTV, _mm256_max_ps, _mm256_min_ps);
        }
#undef LD
#undef STO
#undef SQRTV
    }
#endif
    {
        const float zero = 0.0f;
#define LD(p) (*(p))
#define STO(p, x) ((p)[ii] = (x))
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
            float *mt = mt0;
            float *const *tqo = tq0;
            STAGE2(float, LD, sqrtf, fmaxf, fminf);
        }
#undef LD
#undef STO
    }
}

/* ===================================================================== *
 * One row of viscous face flows, for any of the three face directions:
 * tauf and qf the mean of two tau/q cells (ta, tb; component stride ldt),
 * the face velocity and radius the mean of four corner nodes (v1..v4 from
 * the node-velocity planes, component stride ldv; r1..r4), dA the face's
 * interleaved area vectors. Writes the four flows (component stride ldo):
 *   tau . dA (x, r), r (tau . dA)_t, (V . tau - q) . dA.
 * The Fortran k-face, j-face and i-face loops of visc_force_tile, which
 * differ only in which cells, corners, areas and output they take.
 * ===================================================================== */
/* Keep a running pointer opaque, so GCC cannot split it back into one
 * induction pointer per component: in the face loop that turned 34 streams
 * into 34 pointers, most of them reloaded from the stack every iteration. */
#if defined(__GNUC__)
#define OPAQUE(p) __asm__("" : "+r"(p))
#else
#define OPAQUE(p) ((void)0)
#endif

#define FACE(T, LD, ST)                                                            \
    do {                                                                           \
        T tf[9];                                                                   \
        const float *pt = ta + ii;                                                 \
        for (int c = 0; c < 9; c++) {                                              \
            tf[c] = (LD(pt) + LD(pt + dtb)) * 0.5f;                                \
            pt += ldt;                                                             \
            OPAQUE(pt);                                                            \
        }                                                                          \
        T vf[3];                                                                   \
        const float *pv = v1 + ii;                                                 \
        for (int m = 0; m < 3; m++) {                                              \
            vf[m] = (LD(pv) + LD(pv + d2) + LD(pv + d3) + LD(pv + d4)) * 0.25f;     \
            pv += ldv;                                                             \
            OPAQUE(pv);                                                            \
        }                                                                          \
        const T rf = (LD(r1 + ii) + LD(r1 + ii + e2) + LD(r1 + ii + e3) +          \
                      LD(r1 + ii + e4)) * 0.25f;                                   \
        const T va = vf[2] + om * rf;                                              \
        float *po = out; /* ST adds ii */                                     \
        ST(po, tf[0] * dx + tf[3] * dy + tf[4] * dz);                              \
        po += ldo;                                                                 \
        OPAQUE(po);                                                                \
        ST(po, tf[3] * dx + tf[1] * dy + tf[5] * dz);                              \
        po += ldo;                                                                 \
        OPAQUE(po);                                                                \
        ST(po, (tf[4] * dx + tf[5] * dy + tf[2] * dz) * rf);                       \
        po += ldo;                                                                 \
        OPAQUE(po);                                                                \
        const T w1 = vf[0] * tf[0] + vf[1] * tf[3] + va * tf[4];                   \
        const T w2 = vf[0] * tf[3] + vf[1] * tf[1] + va * tf[5];                   \
        const T w3 = vf[0] * tf[4] + vf[1] * tf[5] + va * tf[2];                   \
        ST(po, (w1 - tf[6]) * dx + (w2 - tf[7]) * dy + (w3 - tf[8]) * dz);         \
    } while (0)

void ember_visc_face_row(int32_t n, const float *ta, const float *tb, int32_t ldt,
                         const float *v1, const float *v2, const float *v3,
                         const float *v4, int32_t ldv, const float *r1, const float *r2,
                         const float *r3, const float *r4, const float *dA, float om,
                         float *out, int32_t ldo)
{
    /* Every operand as one base plus fixed offsets: the second tau/q cell
     * at dtb from the first, the corners at d2..d4 from v1 (and e2..e4 from
     * r1), components at multiples of the strides. */
    const int64_t dtb = tb - ta, d2 = v2 - v1, d3 = v3 - v1, d4 = v4 - v1;
    const int64_t e2 = r2 - r1, e3 = r3 - r1, e4 = r4 - r1;

    int32_t ii = 0;
#if EMBER_AVX
#define LD(p) _mm256_loadu_ps(p)
#define ST(p, x) _mm256_storeu_ps((p) + ii, (x))
    for (; ii + 8 <= n; ii += 8) {
        __m256 dx, dy, dz;
        deint3(dA + 3 * (int64_t)ii, &dx, &dy, &dz);
        FACE(__m256, LD, ST);
    }
#undef LD
#undef ST
#endif
#define LD(p) (*(p))
#define ST(p, x) ((p)[ii] = (x))
    for (; ii < n; ii++) {
        const float dx = dA[3 * (int64_t)ii], dy = dA[3 * (int64_t)ii + 1];
        const float dz = dA[3 * (int64_t)ii + 2];
        FACE(float, LD, ST);
    }
#undef LD
#undef ST
}

/* ===================================================================== *
 * fvisc for one row of cells: the i-face difference of the i-face flows
 * (ri), plus the j-face (rows sb, sa) and k-face (planes pb, pa)
 * differences, association ((x + hi) - lo) left to right as the Fortran
 * had it. Component strides: ldr for the rows, ldp for the planes, ldf for
 * fvisc. Component-outer, so each inner loop streams six arrays.
 * ===================================================================== */
void ember_visc_accum(int32_t n, const float *ri, const float *rb, const float *ra,
                      int32_t ldr, const float *pb, const float *pa, int32_t ldp,
                      float *f, int64_t ldf)
{
    for (int m = 0; m < 4; m++) {
        const float *xi = ri + m * (int64_t)ldr, *xb = rb + m * (int64_t)ldr;
        const float *xa = ra + m * (int64_t)ldr;
        const float *yb = pb + m * (int64_t)ldp, *ya = pa + m * (int64_t)ldp;
        float *fm = f + m * ldf;
        for (int32_t i = 0; i < n; i++)
            fm[i] = (xi[i + 1] - xi[i]) + xb[i] - xa[i] + yb[i] - ya[i];
    }
}
