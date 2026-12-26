/* The loops of the unstructured solver that visit the neighbours of each node.
 *
 * Every item is eight floats, one vector. unstructured.f90 has the layout and
 * hands these a range of nodes at a time, first to last, counting from one as
 * it does. The index lists count from zero.
 *
 * Sums over neighbours run in two chains, as one waits on the latency of each
 * addition. The vector types are those of GCC and clang, on any processor. Only
 * the edge fluxes, taken two at a time, have a version in AVX2.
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

/* Aligned to a float only, as nothing here needs more */
typedef float vec8 __attribute__((vector_size(32), aligned(4), may_alias));

#define AT(x, i) (*(const vec8 *)((x) + 8 * (int64_t)(i)))
#define PUT(x, i) (*(vec8 *)((x) + 8 * (int64_t)(i)))

/* Sum of the items k0 to k1 - 1 of the list i_item */
#define GATHER(total, x, i_item, k0, k1)                                           \
    do {                                                                           \
        vec8 even = {0}, odd = {0};                                                \
        int32_t k = (k0);                                                          \
        for (; k + 1 < (k1); k += 2) {                                             \
            even += AT(x, (i_item)[k]);                                            \
            odd += AT(x, (i_item)[k + 1]);                                         \
        }                                                                          \
        if (k < (k1))                                                              \
            even += AT(x, (i_item)[k]);                                            \
        (total) = even + odd;                                                      \
    } while (0)

/* Residual of nodes i0 to i1 from the edges within a part, and the source,
 * starting from zero. Row i holds the edges from i to nodes above it, with the
 * area out of the other end. */
void ember_us_edge_range(const float *restrict q, const float *restrict source,
                         const int32_t *restrict start, const int32_t *restrict i_other,
                         const float *restrict S, float *restrict resid, int32_t i0,
                         int32_t i1)
{
    for (int64_t i = 8 * (int64_t)(i0 - 1); i < 8 * (int64_t)i1; i++)
        resid[i] = 0.0f;
    for (int32_t i = i0 - 1; i < i1; i++) {
        const float *qi = q + 8 * (int64_t)i;
        float *Ri = resid + 8 * (int64_t)i;
        int32_t k = start[i];
        const int32_t end = start[i + 1];
#if EMBER_AVX
        const __m128 half = _mm_set1_ps(0.5f);
        const __m128 li = _mm_loadu_ps(qi), hi = _mm_loadu_ps(qi + 4);
        const __m256 li2 = _mm256_set_m128(li, li), hi2 = _mm256_set_m128(hi, hi);
        __m256 total2 = _mm256_setzero_ps(), mass2 = total2;
        for (; k + 1 < end; k += 2) {
            const int64_t a = 8 * (int64_t)i_other[k], b = 8 * (int64_t)i_other[k + 1];
            const __m256 s = _mm256_loadu_ps(S + 4 * (int64_t)k);
            const __m256 lo = _mm256_add_ps(
                li2, _mm256_loadu2_m128(q + b, q + a));
            const __m256 up = _mm256_add_ps(
                hi2, _mm256_loadu2_m128(q + b + 4, q + a + 4));
            /* The mass flow, in every lane */
            const __m256 mdot = _mm256_dp_ps(up, s, 0x7F);
            const __m256 P = _mm256_permute_ps(up, 0xFF);
            const __m256 f = _mm256_fmadd_ps(
                _mm256_mul_ps(_mm256_set1_ps(0.5f), mdot), lo, _mm256_mul_ps(P, s));
            const __m128 fa = _mm256_castps256_ps128(f), fb = _mm256_extractf128_ps(f, 1);
            const __m128 ma = _mm256_castps256_ps128(mdot);
            const __m128 mb = _mm256_extractf128_ps(mdot, 1);
            total2 = _mm256_add_ps(total2, f);
            mass2 = _mm256_add_ps(mass2, mdot);
            _mm_storeu_ps(resid + a + 1, _mm_sub_ps(_mm_loadu_ps(resid + a + 1), fa));
            _mm_store_ss(resid + a, _mm_sub_ss(_mm_load_ss(resid + a), ma));
            _mm_storeu_ps(resid + b + 1, _mm_sub_ps(_mm_loadu_ps(resid + b + 1), fb));
            _mm_store_ss(resid + b, _mm_sub_ss(_mm_load_ss(resid + b), mb));
        }
        __m128 total = _mm_add_ps(_mm256_castps256_ps128(total2),
                                  _mm256_extractf128_ps(total2, 1));
        __m128 mass = _mm_add_ps(_mm256_castps256_ps128(mass2),
                                 _mm256_extractf128_ps(mass2, 1));
        if (k < end) {
            const int64_t a = 8 * (int64_t)i_other[k];
            const __m128 s = _mm_loadu_ps(S + 4 * (int64_t)k);
            const __m128 lo = _mm_add_ps(li, _mm_loadu_ps(q + a));
            const __m128 up = _mm_add_ps(hi, _mm_loadu_ps(q + a + 4));
            const __m128 mdot = _mm_dp_ps(up, s, 0x7F);
            const __m128 P = _mm_permute_ps(up, 0xFF);
            const __m128 f =
                _mm_fmadd_ps(_mm_mul_ps(half, mdot), lo, _mm_mul_ps(P, s));
            total = _mm_add_ps(total, f);
            mass = _mm_add_ps(mass, mdot);
            _mm_storeu_ps(resid + a + 1, _mm_sub_ps(_mm_loadu_ps(resid + a + 1), f));
            _mm_store_ss(resid + a, _mm_sub_ss(_mm_load_ss(resid + a), mdot));
        }
        _mm_storeu_ps(Ri + 1, _mm_add_ps(_mm_loadu_ps(Ri + 1), total));
        _mm_store_ss(Ri, _mm_add_ss(_mm_load_ss(Ri), mass));
#else
        float total[4] = {0}, mass = 0.0f;
        for (; k < end; k++) {
            const float *qj = q + 8 * (int64_t)i_other[k], *s = S + 4 * (int64_t)k;
            float *Rj = resid + 8 * (int64_t)i_other[k];
            const float mdot = (qi[4] + qj[4]) * s[0] + (qi[5] + qj[5]) * s[1] +
                               (qi[6] + qj[6]) * s[2];
            const float w = 0.5f * mdot, P = qi[7] + qj[7];
            for (int m = 0; m < 4; m++) {
                const float f = w * (qi[m] + qj[m]) + P * s[m];
                total[m] += f;
                Rj[m + 1] -= f;
            }
            mass += mdot;
            Rj[0] -= mdot;
        }
        for (int m = 0; m < 4; m++)
            Ri[m + 1] += total[m];
        Ri[0] += mass;
#endif
        Ri[2] += source[i];
    }
}

/* Flow through quadrilateral faces f0 to f1, in the direction of their areas */
void ember_us_face_range(const float *restrict q, const int32_t *restrict i_face,
                         const float *restrict S, float *restrict flow, int32_t f0,
                         int32_t f1)
{
    for (int32_t f = f0 - 1; f < f1; f++) {
        const int32_t *i = i_face + 4 * (int64_t)f;
        const float *s = S + 4 * (int64_t)f;
        float *out = flow + 8 * (int64_t)f;
        const vec8 total = (AT(q, i[0]) + AT(q, i[1])) + (AT(q, i[2]) + AT(q, i[3]));
#if EMBER_AVX
        const __m256 t = (__m256)total;
        const __m128 lo = _mm256_castps256_ps128(t), up = _mm256_extractf128_ps(t, 1);
        const __m128 area = _mm_loadu_ps(s), quarter = _mm_set1_ps(0.25f);
        const __m128 mdot = _mm_mul_ps(quarter, _mm_dp_ps(up, area, 0x7F));
        const __m128 P = _mm_permute_ps(up, 0xFF);
        const __m128 rest = _mm_mul_ps(
            quarter, _mm_fmadd_ps(mdot, lo, _mm_mul_ps(P, area)));
        /* Whole items, so that cells can load what is stored here in one piece */
        const __m256i turn = _mm256_setr_epi32(4, 0, 1, 2, 3, 5, 5, 5);
        const __m256 joined = _mm256_set_m128(_mm_set_ss(_mm_cvtss_f32(mdot)), rest);
        _mm256_storeu_ps(out, _mm256_permutevar8x32_ps(joined, turn));
#else
        const float mdot = 0.25f * (total[4] * s[0] + total[5] * s[1] + total[6] * s[2]);
        out[0] = mdot;
        for (int m = 0; m < 4; m++)
            out[m + 1] = 0.25f * (mdot * total[m] + total[7] * s[m]);
#endif
    }
}

/* Net flow into hexahedral cells c0 to c1. A face counts from one, and is
 * negative if it points out of the cell. */
void ember_us_cell_range(const float *restrict flow, const int32_t *restrict i_cell_face,
                         float *restrict resid, int32_t c0, int32_t c1)
{
    for (int32_t c = c0 - 1; c < c1; c++) {
        const int32_t *face = i_cell_face + 6 * (int64_t)c;
        vec8 way[6];
        for (int k = 0; k < 6; k++) {
            const int32_t f = face[k];
            way[k] = (f > 0 ? 1.0f : -1.0f) * AT(flow, (f > 0 ? f : -f) - 1);
        }
        PUT(resid, c) = ((way[0] + way[1]) + (way[2] + way[3])) + (way[4] + way[5]);
    }
}

/* Nodal residuals from those of the cells round each node, and the source */
void ember_us_node_sum_range(const float *restrict resid_cell,
                             const float *restrict source, const int32_t *restrict start,
                             const int32_t *restrict i_cell, float *restrict resid,
                             int32_t i0, int32_t i1)
{
    for (int32_t i = i0 - 1; i < i1; i++) {
        vec8 total;
        GATHER(total, resid_cell, i_cell, start[i], start[i + 1]);
        PUT(resid, i) = total;
        resid[8 * (int64_t)i + 2] += source[i];
    }
}

/* One Jacobi sweep of y - sf*(mean of y over the neighbours - y) = b, from x */
void ember_us_implicit_range(const float *restrict b, const float *restrict x,
                             const int32_t *restrict start,
                             const int32_t *restrict i_other, float sf,
                             float *restrict y, int32_t i0, int32_t i1)
{
    const float w = 1.0f / (1.0f + sf);
    for (int32_t i = i0 - 1; i < i1; i++) {
        vec8 total;
        GATHER(total, x, i_other, start[i], start[i + 1]);
        PUT(y, i) = w * AT(b, i) + (w * sf / (float)(start[i + 1] - start[i])) * total;
    }
}

/* First pass of the filter. Store in the first five components of g the difference
 * d L x, with L x the mean over the neighbours less the value here and d the gain on
 * it, and in the sixth the second-order factor. Store in off the sum of the second
 * differences straight off each boundary patch the node is on.
 *
 * With a sensor the factor is the larger of that on the pressure and that on the
 * temperature, which are in components 6 and 7 of x. */
void ember_us_second_diff_range(const float *restrict x, const int32_t *restrict start,
                                const int32_t *restrict i_node,
                                const float *restrict gain, float sf2_P, float sf2_T,
                                float s2_max, int32_t adaptive, float *restrict g,
                                float *restrict off, int32_t i0, int32_t i1)
{
    for (int32_t i = i0 - 1; i < i1; i++) {
        const int32_t *at = start + 4 * (int64_t)i;
        const float d = at[1] > at[0] ? gain[i] : 0.0f;
        float *gi = g + 8 * (int64_t)i;
        float s2 = sf2_P;
        vec8 t;
        GATHER(t, x, i_node, at[0], at[1]);
        t = d * (t / fmaxf((float)(at[1] - at[0]), 1.0f) - AT(x, i));
        if (adaptive) {
            /* The sums are of values above zero in the structured smoother, but for a
             * mean over neighbours need a floor. */
            const float P = x[8 * (int64_t)i + 5], T = x[8 * (int64_t)i + 6];
            s2 = fmaxf(sf2_P * fabsf(t[5]) / fmaxf(2.0f * P + t[5], P),
                       sf2_T * fabsf(t[6]) / fmaxf(2.0f * T + t[6], T));
            s2 = fminf(s2, s2_max);
        }
        PUT(gi, 0) = t;
        gi[5] = s2;
        if (at[3] < 0) continue;
        t = (vec8){0};
        for (int32_t k = at[1]; k < at[2]; k += 2)
            t += AT(x, i) - 2.0f * AT(x, i_node[k]) + AT(x, i_node[k + 1]);
        PUT(off, at[3]) = t;
    }
}

/* Second pass: the second-order term, and the fourth-order one from the same
 * difference of g. A node on a boundary has those off it too, and the sensor of the
 * node straight off it if larger. The last three components of x end as zero. */
void ember_us_fourth_diff_range(const float *restrict g, const float *restrict off,
                                const int32_t *restrict start,
                                const int32_t *restrict i_node,
                                const float *restrict gain, const float *restrict rate,
                                float sf4, int32_t adaptive, float *restrict x,
                                int32_t i0, int32_t i1)
{
    const vec8 flow = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t i = i0 - 1; i < i1; i++) {
        const int32_t *at = start + 4 * (int64_t)i;
        const vec8 D = AT(g, i);
        float s2 = D[5];
        vec8 t;
        GATHER(t, g, i_node, at[0], at[1]);
        t = gain[i] * (t / fmaxf((float)(at[1] - at[0]), 1.0f) - D);
        for (int32_t k = at[1]; k < at[2]; k += 2)
            s2 = fmaxf(s2, g[8 * (int64_t)i_node[k] + 5]);
        const float s4 = (adaptive ? fmaxf(sf4 - s2, 0.0f) : sf4) / 1.5f;
        t = s2 * D - s4 * t;
        if (at[3] >= 0) t -= (s2 + 0.25f * s4) * AT(off, at[3]);
        PUT(x, i) = (AT(x, i) + rate[i] * t) * flow;
    }
}
