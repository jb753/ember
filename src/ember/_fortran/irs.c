/* IRS i-direction Thomas solve on one (k, m) plane, in C (EXPERIMENT).
 *
 * Drop-in for smooth_residual_tri_tiled's gather / irs_tile_solve / scatter
 * over all j-blocks of a plane. The recurrence runs along the unit-stride i
 * axis, so lines are solved IRS_BJ = 32 at a time across vector lanes, as in
 * the Fortran -- four independent 8-lane chains hide the FMA latency -- but:
 *
 *  - each 8x8 block is transposed in registers with the standard 24-shuffle
 *    AVX2 network (gfortran's blocked copies became a vpermd/blend network
 *    plus scalar inserts: ~65% of the i-solve's cycles);
 *  - the forward sweep is fused into the gather and the back substitution
 *    into the scatter, so the tile is written once and read once.
 *
 * Same operations per element as irs_tile_solve:
 *   x_1 *= minv_1;  x_i = (x_i + e x_{i-1}) minv_i;  x_i -= cp_i x_{i+1}.
 * Lines left over after whole groups of 8 are solved one at a time along i.
 * `tile` holds >= 32*nci floats (the caller's IRS_BJ x nci pad).
 */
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

#define BJ 32

/* One line, contiguous along i. */
static void line_solve(float *x, int32_t n, float e, const float *cp, const float *minv)
{
    x[0] *= minv[0];
    for (int32_t i = 1; i < n; i++)
        x[i] = (x[i] + e * x[i - 1]) * minv[i];
    for (int32_t i = n - 2; i >= 0; i--)
        x[i] = x[i] - cp[i] * x[i + 1];
}

#if EMBER_AVX
static inline __attribute__((always_inline)) void tr8(__m256 r[8])
{
    __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
    __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
    __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
    __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
    __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    r[0] = _mm256_permute2f128_ps(u0, u4, 0x20);
    r[1] = _mm256_permute2f128_ps(u1, u5, 0x20);
    r[2] = _mm256_permute2f128_ps(u2, u6, 0x20);
    r[3] = _mm256_permute2f128_ps(u3, u7, 0x20);
    r[4] = _mm256_permute2f128_ps(u0, u4, 0x31);
    r[5] = _mm256_permute2f128_ps(u1, u5, 0x31);
    r[6] = _mm256_permute2f128_ps(u2, u6, 0x31);
    r[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
}

/* ng (1..4) groups of 8 lines, group g's first line at xg[g], its lines nci
 * apart. The groups need not be adjacent: the fused residual tile hands in
 * groups from different components to fill all four chains. */
static void group_solve(float *const *xg0, int32_t nci, int32_t ng, float e,
                        const float *cp, const float *minv, float *tile)
{
    const int32_t nfull = nci & ~7;
    const __m256 ve = _mm256_set1_ps(e);
    __m256 prev[4];

    /* Gather + forward sweep. */
    for (int32_t ib = 0; ib < nci; ib += 8) {
        for (int32_t g = 0; g < ng; g++) {
            const float *xg = xg0[g];
            __m256 r[8];
            if (ib < nfull) {
                for (int q = 0; q < 8; q++)
                    r[q] = _mm256_loadu_ps(xg + (int64_t)nci * q + ib);
                tr8(r);
            } else {
                for (int32_t ii = 0; ii < nci - ib; ii++) {
                    float v[8];
                    for (int q = 0; q < 8; q++)
                        v[q] = xg[(int64_t)nci * q + ib + ii];
                    r[ii] = _mm256_loadu_ps(v);
                }
            }
            const int32_t nii = ib < nfull ? 8 : nci - ib;
            for (int32_t ii = 0; ii < nii; ii++) {
                const int32_t i = ib + ii;
                const __m256 m = _mm256_set1_ps(minv[i]);
                __m256 t = i == 0 ? _mm256_mul_ps(r[ii], m)
                                  : _mm256_mul_ps(_mm256_fmadd_ps(ve, prev[g], r[ii]), m);
                prev[g] = t;
                _mm256_storeu_ps(tile + (int64_t)i * BJ + 8 * g, t);
            }
        }
    }

    /* Back substitution + scatter, descending. */
    __m256 next[4];
    for (int32_t g = 0; g < ng; g++)
        next[g] = _mm256_loadu_ps(tile + (int64_t)(nci - 1) * BJ + 8 * g);
    const int32_t ilast = nfull == nci ? nci - 8 : nfull;
    for (int32_t ib = ilast; ib >= 0; ib -= 8) {
        const int32_t nii = ib < nfull ? 8 : nci - ib;
        for (int32_t g = 0; g < ng; g++) {
            float *xg = xg0[g];
            __m256 r[8];
            for (int32_t ii = nii - 1; ii >= 0; ii--) {
                const int32_t i = ib + ii;
                __m256 t = _mm256_loadu_ps(tile + (int64_t)i * BJ + 8 * g);
                if (i < nci - 1)
                    t = _mm256_fnmadd_ps(_mm256_set1_ps(cp[i]), next[g], t);
                next[g] = t;
                r[ii] = t;
            }
            if (ib < nfull) {
                tr8(r);
                for (int q = 0; q < 8; q++)
                    _mm256_storeu_ps(xg + (int64_t)nci * q + ib, r[q]);
            } else {
                for (int32_t ii = 0; ii < nii; ii++) {
                    float v[8];
                    _mm256_storeu_ps(v, r[ii]);
                    for (int q = 0; q < 8; q++)
                        xg[(int64_t)nci * q + ib + ii] = v[q];
                }
            }
        }
    }
}
#endif

void ember_irs_iplane(float *x, int32_t nci, int32_t ncj, float e, const float *cp,
                      const float *minv, float *tile)
{
    int32_t j = 0;
#if EMBER_AVX
    for (; j + 8 <= ncj; j += BJ) {
        int32_t ng = (ncj - j) / 8;
        if (ng > BJ / 8)
            ng = BJ / 8;
        float *xg[BJ / 8];
        for (int32_t g = 0; g < ng; g++)
            xg[g] = x + (int64_t)nci * (j + 8 * g);
        group_solve(xg, nci, ng, e, cp, minv, tile);
        if (ng < BJ / 8) {
            j += 8 * ng;
            break;
        }
    }
#endif
    for (; j < ncj; j++)
        line_solve(x + (int64_t)nci * j, nci, e, cp, minv);
}

/* The i-lines of a panel layer across components: rows 0..nrow-1 of each of
 * ncomp components, the rows of a component nci apart and the components
 * cstride apart. Within one component a 16-row panel holds only two groups
 * of 8, which leaves two of group_solve's four chains idle and the
 * recurrence latency-bound; pooling the groups of every component keeps all
 * four busy. Rows past the last whole group of a component are solved one
 * line at a time. Same operations per line as ember_irs_iplane. */
void ember_irs_panel(float *x, int64_t cstride, int32_t nci, int32_t nrow,
                     int32_t ncomp, float e, const float *cp, const float *minv,
                     float *tile)
{
    int32_t nfull = 0;
#if EMBER_AVX
    nfull = nrow & ~7;
    float *xg[BJ / 8];
    int32_t ng = 0;
    for (int32_t m = 0; m < ncomp; m++)
        for (int32_t j = 0; j < nfull; j += 8) {
            xg[ng++] = x + cstride * m + (int64_t)nci * j;
            if (ng == BJ / 8) {
                group_solve(xg, nci, ng, e, cp, minv, tile);
                ng = 0;
            }
        }
    if (ng)
        group_solve(xg, nci, ng, e, cp, minv, tile);
#endif
    for (int32_t m = 0; m < ncomp; m++)
        for (int32_t j = nfull; j < nrow; j++)
            line_solve(x + cstride * m + (int64_t)nci * j, nci, e, cp, minv);
}
