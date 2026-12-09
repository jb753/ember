/* Multigrid fine-grid plane kernels, in C (EXPERIMENT).
 *
 * The two places the multigrid stage touches the fine grid, called one plane
 * at a time from scree.f90, which keeps the OpenMP decomposition:
 *
 *  - level-1 restriction (ember_restrict_q_plane, ember_restrict_dt_plane):
 *    2x2x2 block sums. gfortran deinterleaves the stride-2 i pairs with a
 *    vpermd/vshufps/vblendps network plus scalar adds; here the four fine rows
 *    are added vertically first and the i pairs by one hadd and a lane fix.
 *  - the scatter's increment assembly (ember_fine_assemble):
 *    rbuf = scale dt q + src((i+1)/2, (j+1)/2). gfortran reads the injected
 *    coarse value with vgatherdps; here 4 coarse values are loaded and each
 *    duplicated across 2 lanes by one vpermps.
 *
 * Denton (scree) mode forms the fine quantity q = 2 r - h on the fly from the
 * residual r and the history h, instead of materialising it in h beforehand
 * (scree_form_q), and the scatter can roll the history (h = r) as it goes,
 * instead of in a separate pass (scree_roll). 2 r is exact, so q is the value
 * scree_form_q stored, to the bit.
 *
 * Restriction sums are added in a different order from the Fortran: results
 * agree to float32 round-off, not bitwise. The assembly is the same operations
 * in the same order as the Fortran's codegen. All indices are 0-based; every
 * plane is contiguous with leading dimension nfi (fine) or nci/ldc (coarse).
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

/* Fine value at p: r, or 2 r - h in Denton mode. */
#define FQ(r, h, p, den) ((den) ? ((r)[p] + (r)[p]) - (h)[p] : (r)[p])

#if EMBER_AVX
/* 8 fine values of q at offset p, Denton or not. */
static inline __attribute__((always_inline)) __m256
ldq(const float *r, const float *h, int64_t p, int32_t den)
{
    __m256 v = _mm256_loadu_ps(r + p);
    if (den)
        v = _mm256_sub_ps(_mm256_add_ps(v, v), _mm256_loadu_ps(h + p));
    return v;
}

/* Pairwise sums of 16 consecutive values held in a (0..7) and b (8..15). */
static inline __attribute__((always_inline)) __m256 pairsum(__m256 a, __m256 b)
{
    __m256 s = _mm256_hadd_ps(a, b); /* a01 a23 b01 b23 | a45 a67 b45 b67 */
    return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(s), 0xD8));
}
#endif

/* One coarse plane of the level-1 restriction of q, from fine planes
 * (nfi, nfj, 2) of r (and h in Denton mode) into raw (leading dim ldc). */
static void restrict_q(const float *r, const float *h, float *raw, int32_t nfi,
                       int32_t nfj, int32_t ldc, int32_t nib, int32_t njb, int32_t den)
{
    const int64_t pl = (int64_t)nfi * nfj;
    for (int32_t jb = 0; jb < njb; jb++) {
        const int64_t o0 = (int64_t)nfi * 2 * jb, o1 = o0 + nfi;
        const int64_t o2 = o0 + pl, o3 = o1 + pl;
        float *out = raw + (int64_t)ldc * jb;
        int32_t ib = 0;
#if EMBER_AVX
        for (; ib + 8 <= nib; ib += 8) {
            const int64_t i = 2 * (int64_t)ib;
            __m256 a = _mm256_add_ps(_mm256_add_ps(ldq(r, h, o0 + i, den), ldq(r, h, o1 + i, den)),
                                     _mm256_add_ps(ldq(r, h, o2 + i, den), ldq(r, h, o3 + i, den)));
            __m256 b = _mm256_add_ps(
                _mm256_add_ps(ldq(r, h, o0 + i + 8, den), ldq(r, h, o1 + i + 8, den)),
                _mm256_add_ps(ldq(r, h, o2 + i + 8, den), ldq(r, h, o3 + i + 8, den)));
            _mm256_storeu_ps(out + ib, pairsum(a, b));
        }
#endif
        for (; ib < nib; ib++) {
            const int64_t i = 2 * (int64_t)ib;
            float s = 0.0f;
            for (int64_t d = 0; d < 2; d++)
                s += (FQ(r, h, o0 + i + d, den) + FQ(r, h, o1 + i + d, den)) +
                     (FQ(r, h, o2 + i + d, den) + FQ(r, h, o3 + i + d, den));
            out[ib] = s;
        }
    }
}

void ember_restrict_q_plane(const float *r, const float *h, float *raw, int32_t nfi,
                            int32_t nfj, int32_t ldc, int32_t nib, int32_t njb,
                            int32_t denton)
{
    /* Two instantiations, so neither inner loop tests the mode. */
    if (denton)
        restrict_q(r, h, raw, nfi, nfj, ldc, nib, njb, 1);
    else
        restrict_q(r, h, raw, nfi, nfj, ldc, nib, njb, 0);
}

/* One coarse plane of the level-1 dt restriction: sdt = sum(vol/dt_vol),
 * sv = sum(vol), dtblk = sv/sdt, the volume-weighted harmonic mean. */
void ember_restrict_dt_plane(const float *vol, const float *dtv, float *sdt, float *sv,
                             float *dtblk, int32_t nfi, int32_t nfj, int32_t ldc,
                             int32_t nib, int32_t njb)
{
    const int64_t pl = (int64_t)nfi * nfj;
    for (int32_t jb = 0; jb < njb; jb++) {
        const int64_t o[4] = {(int64_t)nfi * 2 * jb, (int64_t)nfi * (2 * jb + 1),
                              (int64_t)nfi * 2 * jb + pl, (int64_t)nfi * (2 * jb + 1) + pl};
        float *odt = sdt + (int64_t)ldc * jb, *ov = sv + (int64_t)ldc * jb;
        float *ob = dtblk + (int64_t)ldc * jb;
        int32_t ib = 0;
#if EMBER_AVX
        for (; ib + 8 <= nib; ib += 8) {
            const int64_t i = 2 * (int64_t)ib;
            __m256 va = _mm256_setzero_ps(), vb = _mm256_setzero_ps();
            __m256 wa = _mm256_setzero_ps(), wb = _mm256_setzero_ps();
            for (int q = 0; q < 4; q++) {
                __m256 v0 = _mm256_loadu_ps(vol + o[q] + i);
                __m256 v1 = _mm256_loadu_ps(vol + o[q] + i + 8);
                va = _mm256_add_ps(va, v0);
                vb = _mm256_add_ps(vb, v1);
                wa = _mm256_add_ps(wa, _mm256_div_ps(v0, _mm256_loadu_ps(dtv + o[q] + i)));
                wb = _mm256_add_ps(wb, _mm256_div_ps(v1, _mm256_loadu_ps(dtv + o[q] + i + 8)));
            }
            __m256 s_v = pairsum(va, vb), s_dt = pairsum(wa, wb);
            _mm256_storeu_ps(ov + ib, s_v);
            _mm256_storeu_ps(odt + ib, s_dt);
            _mm256_storeu_ps(ob + ib, _mm256_div_ps(s_v, s_dt));
        }
#endif
        for (; ib < nib; ib++) {
            const int64_t i = 2 * (int64_t)ib;
            float s_v = 0.0f, s_dt = 0.0f;
            for (int q = 0; q < 4; q++)
                for (int64_t d = 0; d < 2; d++) {
                    s_v += vol[o[q] + i + d];
                    s_dt += vol[o[q] + i + d] / dtv[o[q] + i + d];
                }
            ov[ib] = s_v;
            odt[ib] = s_dt;
            ob[ib] = s_v / s_dt;
        }
    }
}

/* rb = scale dt q + src((i+1)/2, (j+1)/2) over one fine plane (nfi, nfj),
 * src a coarse plane with leading dimension nci. mode 0: q = r; mode 1:
 * q = 2 r - h; mode 2: as 1, then h = r. */
static void assemble(float *rb, const float *dt, const float *r, float *h,
                     const float *src, float scale, int32_t nfi, int32_t nfj,
                     int32_t nci, int32_t den, int32_t roll)
{
#if EMBER_AVX
    const __m256 vs = _mm256_set1_ps(scale);
    const __m256i dup = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
#endif
    for (int32_t j = 0; j < nfj; j++) {
        const int64_t o = (int64_t)nfi * j;
        const float *srow = src + (int64_t)nci * (j / 2);
        int32_t i = 0;
#if EMBER_AVX
        for (; i + 8 <= nfi; i += 8) {
            __m256 c = _mm256_permutevar8x32_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(srow + i / 2)), dup);
            __m256 rv = _mm256_loadu_ps(r + o + i);
            __m256 qv = rv;
            if (den)
                qv = _mm256_sub_ps(_mm256_add_ps(rv, rv), _mm256_loadu_ps(h + o + i));
            __m256 t = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(dt + o + i), qv), vs, c);
            _mm256_storeu_ps(rb + o + i, t);
            if (roll)
                _mm256_storeu_ps(h + o + i, rv);
        }
#endif
        for (; i < nfi; i++) {
            const float rv = r[o + i];
            const float qv = den ? (rv + rv) - h[o + i] : rv;
            rb[o + i] = dt[o + i] * qv * scale + srow[i / 2];
            if (roll)
                h[o + i] = rv;
        }
    }
}

void ember_fine_assemble(float *rb, const float *dt, const float *r, float *h,
                         const float *src, float scale, int32_t nfi, int32_t nfj,
                         int32_t nci, int32_t mode)
{
    /* One instantiation per mode, so no inner loop tests it. */
    if (mode == 2)
        assemble(rb, dt, r, h, src, scale, nfi, nfj, nci, 1, 1);
    else if (mode == 1)
        assemble(rb, dt, r, h, src, scale, nfi, nfj, nci, 1, 0);
    else
        assemble(rb, dt, r, h, src, scale, nfi, nfj, nci, 0, 0);
}
