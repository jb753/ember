/* One residual tile, hand-written in C.
 *
 * Called by residual.f90's residual_tile, with rolling buffers for the
 * flows -- k-face planes for face rows jp0..jp1 in two slots,
 * j-face rows in two slots, the i-face row, then the dU row sum. Fortran
 * keeps set_residual's tiling and OpenMP. With
 * irs_fuse set, each finished k-layer of the panel also gets the IRS
 * i-solve (irs.c's ember_irs_panel, all five components together) while
 * it is still cached.
 *
 * Every face, in every direction, is the same computation over its 4 corner
 * nodes {0, oa, ob, oa+ob} (node offsets from the face's first corner):
 *
 *   per corner: g = 1/rho, dp = P - P_offset
 *   pm = 0.25 * sum(c2 g, c3 g, c4 g, (c5+P) g, dp, r dp)
 *   mf = 0.25 * wall * sum(c2, c3, c4/r - Omega c1 r)
 *   mdot = mf . dA, flows = (mdot, pm1 mdot + pm5 dA1, pm2 mdot + pm5 dA2,
 *                            pm3 mdot + pm6 dA3, pm4 mdot + Omega pm6 dA3)
 *
 * It is written corner-outer into 9 running sums to keep few values live, and
 * every nodal read is base[i + offset], so a field needs one base register.
 * All indices here are 0-based.
 */
#include <stdint.h>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("Ofast")
#if defined(__x86_64__) || defined(_M_X64)
#pragma GCC target("avx2,fma")
#endif
#endif

#define INLINE static inline __attribute__((always_inline))

typedef float v8 __attribute__((vector_size(32), aligned(4), may_alias));
typedef int32_t v8i __attribute__((vector_size(32)));

#define LDV(p) (*(const v8 *)(p))
#define STV(p, x) (*(v8 *)(p) = (x))
#define LDS(p) (*(p))
#define STS(p, x) (*(p) = (x))

#define CORNER(T, LD, o)                                                   \
    do {                                                                   \
        T c1 = LD(b1 + (o)), c2 = LD(b2 + (o)), c3 = LD(b3 + (o));         \
        T c4 = LD(b4 + (o)), c5 = LD(b5 + (o));                            \
        T pp = LD(bp + (o)), rr = LD(br + (o));                            \
        T g = 1.0f / c1;                                                   \
        T dp = pp - poff;                                                  \
        sp1 += c2 * g;                                                     \
        sp2 += c3 * g;                                                     \
        sp3 += c4 * g;                                                     \
        sp4 += (c5 + pp) * g;                                              \
        sp5 += dp;                                                         \
        sp6 += rr * dp;                                                    \
        sm1 += c2;                                                         \
        sm2 += c3;                                                         \
        sm3 += c4 / rr - om * c1 * rr;                                     \
    } while (0)

/* Finish corners 1-2 before corners 3-4 start. Without it GCC hoists all
 * four corners' loads together, spilling ~40 vectors per 8 faces; the spill
 * stores then 4K-alias with the streaming field loads. Pinning the 9 sums
 * and barring memory here cut spills by a quarter, alias events by a
 * quarter, and the kernel by 3-5% serial (1M cells, Haswell). "+x" is an
 * x86 vector register; elsewhere the barrier is untested, so it is a no-op. */
#if defined(__x86_64__) || defined(_M_X64)
#define PAIR_BARRIER()                                                     \
    __asm__ volatile(""                                                    \
                     : "+x"(sp1), "+x"(sp2), "+x"(sp3), "+x"(sp4),         \
                       "+x"(sp5), "+x"(sp6), "+x"(sm1), "+x"(sm2),         \
                       "+x"(sm3)                                           \
                     :                                                     \
                     : "memory")
#else
#define PAIR_BARRIER() ((void)0)
#endif

/* Flows of the face(s) at index i: corners at node i + {0, oa, ob, oa+ob},
 * dA components a1..a3, wall weight w (scales mf only). */
#define FACE(T, LD, ST, A1, A2, A3, W)                                     \
    do {                                                                   \
        T sp1 = (T){0}, sp2 = (T){0}, sp3 = (T){0}, sp4 = (T){0};          \
        T sp5 = (T){0}, sp6 = (T){0};                                      \
        T sm1 = (T){0}, sm2 = (T){0}, sm3 = (T){0};                        \
        CORNER(T, LD, i);                                                  \
        CORNER(T, LD, i + oa);                                             \
        PAIR_BARRIER();                                                    \
        CORNER(T, LD, i + ob);                                             \
        CORNER(T, LD, i + oa + ob);                                        \
        T a1 = (A1), a2 = (A2), a3 = (A3);                                 \
        T mdot = (0.25f * (W)) * (sm1 * a1 + sm2 * a2 + sm3 * a3);         \
        T pm5 = 0.25f * sp5, pm6 = 0.25f * sp6;                            \
        ST(o1 + i, mdot);                                                  \
        ST(o2 + i, 0.25f * sp1 * mdot + pm5 * a1);                         \
        ST(o3 + i, 0.25f * sp2 * mdot + pm5 * a2);                         \
        ST(o4 + i, 0.25f * sp3 * mdot + pm6 * a3);                         \
        ST(o5 + i, 0.25f * sp4 * mdot + om * pm6 * a3);                    \
    } while (0)

/* Nodal fields at one node offset, and the constants every face needs. */
typedef struct {
    const float *cons, *P, *r;
    int64_t ncell;
    float poff, om;
} fields_t;

/* Faces 0..n-1 of a run: face i's first corner is node `node0 + i`, its dA
 * is da[3i..3i+2], its flows go to out[i + m*ostride]. `wall` is a per-face
 * weight array, or NULL for weight `wscal` on every face. */
INLINE void face_run(const fields_t *f, int64_t node0, int64_t oa, int64_t ob,
                     int32_t n, const float *da, const float *wall, float wscal,
                     float *out, int64_t ostride)
{
    const float *b1 = f->cons + node0, *b2 = b1 + f->ncell, *b3 = b2 + f->ncell;
    const float *b4 = b3 + f->ncell, *b5 = b4 + f->ncell;
    const float *bp = f->P + node0, *br = f->r + node0;
    const float poff = f->poff, om = f->om;
    float *o1 = out, *o2 = o1 + ostride, *o3 = o2 + ostride;
    float *o4 = o3 + ostride, *o5 = o4 + ostride;
    int32_t i = 0;
    if (n >= 8) {
        /* x, y, z of 8 faces from the 24 interleaved floats at da + 3i.
         * GCC takes the masks as vectors, clang only as literal indices. */
#ifdef __clang__
#define SHUF3(d0, d1, d2, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7) \
    __builtin_shufflevector(__builtin_shufflevector(d0, d1, a0, a1, a2, a3, a4, a5, a6, a7), \
                            d2, b0, b1, b2, b3, b4, b5, b6, b7)
#else
#define SHUF3(d0, d1, d2, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7) \
    __builtin_shuffle(__builtin_shuffle(d0, d1, (v8i){a0, a1, a2, a3, a4, a5, a6, a7}), \
                      d2, (v8i){b0, b1, b2, b3, b4, b5, b6, b7})
#endif
        for (;;) {
            if (i + 8 > n)
                i = n - 8; /* last vector overlaps the previous one */
            v8 d0 = LDV(da + 3 * i), d1 = LDV(da + 3 * i + 8), d2 = LDV(da + 3 * i + 16);
            v8 w = (v8){0} + wscal;
            if (wall)
                w = LDV(wall + i);
            FACE(v8, LDV, STV,
                 SHUF3(d0, d1, d2, 0, 3, 6, 9, 12, 15, 0, 0, 0, 1, 2, 3, 4, 5, 10, 13),
                 SHUF3(d0, d1, d2, 1, 4, 7, 10, 13, 0, 0, 0, 0, 1, 2, 3, 4, 8, 11, 14),
                 SHUF3(d0, d1, d2, 2, 5, 8, 11, 14, 0, 0, 0, 0, 1, 2, 3, 4, 9, 12, 15), w);
            i += 8;
            if (i >= n)
                break;
        }
    } else {
        for (; i < n; i++) {
            float w = wall ? wall[i] : wscal;
            FACE(float, LDS, STS, da[3 * i], da[3 * i + 1], da[3 * i + 2], w);
        }
    }
}

/* One face at index `i0` of a run, scalar: the wall-masked i-face ends. */
INLINE void face_one(const fields_t *f, int64_t node0, int64_t oa, int64_t ob,
                     const float *da, float w, float *out, int64_t ostride)
{
    const float *b1 = f->cons + node0, *b2 = b1 + f->ncell, *b3 = b2 + f->ncell;
    const float *b4 = b3 + f->ncell, *b5 = b4 + f->ncell;
    const float *bp = f->P + node0, *br = f->r + node0;
    const float poff = f->poff, om = f->om;
    float *o1 = out, *o2 = o1 + ostride, *o3 = o2 + ostride;
    float *o4 = o3 + ostride, *o5 = o4 + ostride;
    const int32_t i = 0;
    FACE(float, LDS, STS, da[0], da[1], da[2], w);
}

/* irs.c: the IRS i-solve of a panel layer's i-lines, across components. */
void ember_irs_panel(float *x, int64_t cstride, int32_t nci, int32_t nrow,
                     int32_t ncomp, float e, const float *cp, const float *minv,
                     float *tile);

void ember_residual_tile(const float *P, float poff, const float *r, const float *cons,
                         float om, const float *dAi, const float *dAj, const float *dAk,
                         const float *f_body,
                         const float *walli1, const float *wallni,
                         const float *wallj1, const float *wallnj,
                         const float *wallk1, const float *wallnk,
                         float *dU, float *planes, float *rows,
                         int32_t jp0, int32_t jp1, int32_t k0, int32_t k1,
                         int32_t njp, int32_t ni, int32_t nj, int32_t nk,
                         int32_t irs_fuse, float e, const float *cp, const float *minv,
                         float *itile)
{
    const fields_t f = {cons, P, r, (int64_t)ni * nj * nk, poff, om};
    const int64_t nij = (int64_t)ni * nj;
    const int64_t ncu = (int64_t)(ni - 1) * (nj - 1) * (nk - 1); /* dU component */
    const int64_t pcomp = (int64_t)ni * njp;                     /* planes component */
    const int32_t j0 = jp0 - 1, j1 = jp1 - 1;                    /* face rows, 0-based */

    /* k-face plane kf (0-based node plane), rows j0..j1, into slot s. */
#define KPLANE(kf, s)                                                          \
    do {                                                                       \
        const float *wk = (kf) == 0 ? wallk1 : (kf) == nk - 1 ? wallnk : 0;    \
        for (int32_t j = j0; j <= j1; j++)                                     \
            face_run(&f, (int64_t)ni * j + nij * (kf), 1, ni, ni - 1,          \
                     dAk + 3 * (int64_t)(ni - 1) * (j + (int64_t)(nj - 1) * (kf)), \
                     wk ? wk + (int64_t)(ni - 1) * j : 0, 1.0f,                \
                     planes + (int64_t)ni * j + pcomp * 5 * (s), pcomp);       \
    } while (0)

    /* j-face row jf (0-based node row) of cell layer k, into rows slot s. */
#define JROW(jf, k, s)                                                         \
    do {                                                                       \
        const float *wj = (jf) == 0 ? wallj1 : (jf) == nj - 1 ? wallnj : 0;    \
        face_run(&f, (int64_t)ni * (jf) + nij * (k), 1, nij, ni - 1,           \
                 dAj + 3 * (int64_t)(ni - 1) * ((jf) + (int64_t)nj * (k)),     \
                 wj ? wj + (int64_t)(ni - 1) * (k) : 0, 1.0f,                  \
                 rows + (int64_t)ni * 5 * (s), ni);                            \
    } while (0)

    int32_t pa = (k0 - 1) % 2, pb = 1 - pa; /* slot of face k, as in residual.f90 */
    KPLANE(k0 - 1, pa);
    for (int32_t k = k0 - 1; k <= k1 - 1; k++) {
        int32_t ja = 1, jb = 2;
        JROW(j0, k, ja);
        KPLANE(k + 1, pb);
        for (int32_t j = j0; j <= j1; j++) {
            /* i-face row (j, k): all ni faces, then the two wall-masked ends. */
            const int64_t node = (int64_t)ni * j + nij * k;
            const float *dai = dAi + 3 * (int64_t)ni * (j + (int64_t)(nj - 1) * k);
            const int64_t wix = j + (int64_t)(nj - 1) * k;
            face_run(&f, node, ni, nij, ni, dai, 0, 1.0f, rows, ni);
            face_one(&f, node, ni, nij, dai, walli1[wix], rows, ni);
            face_one(&f, node + ni - 1, ni, nij, dai + 3 * (ni - 1), wallni[wix],
                     rows + ni - 1, ni);
            JROW(j + 1, k, jb);

            /* dU(i,j,k,m) = i-flux difference + body + j-flux + k-flux. */
            for (int32_t m = 0; m < 5; m++) {
                const float *ri = rows + (int64_t)ni * m;
                const float *rja = rows + (int64_t)ni * (m + 5 * ja);
                const float *rjb = rows + (int64_t)ni * (m + 5 * jb);
                const float *ppa = planes + (int64_t)ni * j + pcomp * (m + 5 * pa);
                const float *ppb = planes + (int64_t)ni * j + pcomp * (m + 5 * pb);
                const int64_t cu = (int64_t)(ni - 1) * (j + (int64_t)(nj - 1) * k) + ncu * m;
                const float *fb = f_body + cu;
                float *du = dU + cu;
                for (int32_t i = 0; i < ni - 1; i++)
                    du[i] = ri[i] - ri[i + 1] + fb[i] + rja[i] - rjb[i] + ppa[i] - ppb[i];
            }
            int32_t t = ja;
            ja = jb;
            jb = t;
        }
        /* Fused IRS i-solve: every dU row of this layer's panel is final now
         * and still cached, so smooth its i-lines here instead of in a
         * separate pass over the whole volume (smooth_residual_tri_tiled
         * then runs only its j+k solves). All five components in one
         * call, so their groups of 8 lines fill the solve's four chains. */
        if (irs_fuse)
            ember_irs_panel(dU + (int64_t)(ni - 1) * (j0 + (int64_t)(nj - 1) * k), ncu,
                            ni - 1, j1 - j0 + 1, 5, e, cp, minv, itile);
        int32_t t = pa;
        pa = pb;
        pb = t;
    }
#undef KPLANE
#undef JROW
}

/* Unmasked pm1, pm2, pm5 of one k-face (corners node0 + {0, 1, ni, ni+1}),
 * for the seam averages. Nothing has to reproduce these exactly. */
INLINE void face_pm(const fields_t *f, int64_t node0, int64_t ni, float pm[6])
{
    const int64_t off[4] = {0, 1, ni, ni + 1};
    float s[6] = {0.0f};
    for (int c = 0; c < 4; c++) {
        const int64_t n = node0 + off[c];
        const float g = 1.0f / f->cons[n], dp = f->P[n] - f->poff;
        s[0] += f->cons[n + f->ncell] * g;
        s[1] += f->cons[n + 2 * f->ncell] * g;
        s[2] += f->cons[n + 3 * f->ncell] * g;
        s[3] += (f->cons[n + 4 * f->ncell] + f->P[n]) * g;
        s[4] += dp;
        s[5] += f->r[n] * dp;
    }
    for (int m = 0; m < 6; m++)
        pm[m] = 0.25f * s[m];
}

/* Correct the residual for the cusp k-face coupling (matching Multall).
 *
 * Runs over the (i, j) rectangle the cusp patch covers: j is bounded rather
 * than the full extent because a blade that stops short of the casing or hub
 * leaves a gap with no trailing edge to cut, whose k faces are a periodic
 * seam needing no correction.
 *
 * Mass: the mean of the two raw fluxes. Axial and radial momentum: both faces
 * rebuilt from seam-averaged mdot, velocity and pressure, with per-face dAk
 * only. Angular momentum and energy: seam-averaged mdot times seam-averaged
 * rVt and ho, and the mean moment of pressure, the same on both faces. The
 * mean of the two raw fluxes would add 0.25*(mdot_lo - mdot_hi)*(ho_lo -
 * ho_hi), which moves energy with no net mass. Where the flow leaves the cusp
 * on both sides that is from the cold side to the hot, so a difference grows
 * until the pressure is negative.
 *
 * Deferred: the seam couples the k=1 and k=nk faces, whose flows are long
 * gone from the rolling buffers, so the walk leaves the raw (wall-masked)
 * one-sided fluxes in the two seam cells and this adds corrected minus raw.
 * The raw fluxes are recomputed by the SAME vector face_run, over the same
 * whole face rows, so they cancel the tile's contribution exactly; the wall
 * mask weights the mass flux alone, never the per-mass factors. nk=2, where
 * the two seam cells coincide, must be excluded by the caller. `scratch`
 * holds 4 rows of 5*(ni-1) floats: raw and unmasked, at k=1 and k=nk. */
void ember_correct_cusp(const float *P, float poff, const float *r, const float *cons,
                        float om, const float *dAk,
                        const float *wallk1, const float *wallnk, float *dU,
                        int32_t ics, int32_t ice, int32_t jcs, int32_t jce,
                        int32_t ni, int32_t nj, int32_t nk, float *scratch)
{
    const fields_t f = {cons, P, r, (int64_t)ni * nj * nk, poff, om};
    const int64_t nij = (int64_t)ni * nj;
    const int64_t nf = ni - 1;
    const int64_t ncu = (int64_t)(ni - 1) * (nj - 1) * (nk - 1);
    float *raw_lo = scratch, *raw_hi = scratch + 5 * nf;
    float *unm_lo = scratch + 10 * nf, *unm_hi = scratch + 15 * nf;
    const int32_t kf_hi = nk - 1;

    for (int32_t j = jcs - 1; j <= jce - 2; j++) {
        const float *da_lo = dAk + 3 * nf * j;
        const float *da_hi = dAk + 3 * nf * (j + (int64_t)(nj - 1) * kf_hi);
        const int64_t node_lo = (int64_t)ni * j, node_hi = node_lo + nij * kf_hi;
        face_run(&f, node_lo, 1, ni, ni - 1, da_lo, wallk1 + nf * j, 1.0f, raw_lo, nf);
        face_run(&f, node_hi, 1, ni, ni - 1, da_hi, wallnk + nf * j, 1.0f, raw_hi, nf);
        face_run(&f, node_lo, 1, ni, ni - 1, da_lo, 0, 1.0f, unm_lo, nf);
        face_run(&f, node_hi, 1, ni, ni - 1, da_hi, 0, 1.0f, unm_hi, nf);

        for (int32_t i = ics - 1; i <= ice - 2; i++) {
            float pl[6], ph[6];
            face_pm(&f, node_lo + i, ni, pl);
            face_pm(&f, node_hi + i, ni, ph);
            const float vx = 0.5f * (pl[0] + ph[0]);
            const float vr = 0.5f * (pl[1] + ph[1]);
            const float rvt = 0.5f * (pl[2] + ph[2]);
            const float ho = 0.5f * (pl[3] + ph[3]);
            const float pav = 0.5f * (pl[4] + ph[4]);
            const float torque = 0.5f * (pl[5] * da_lo[3 * i + 2] + ph[5] * da_hi[3 * i + 2]);
            const float mdot = 0.5f * (unm_lo[i] + unm_hi[i]);
            float rl[5], rh[5], cl[5], ch[5];
            for (int m = 0; m < 5; m++) {
                rl[m] = raw_lo[m * nf + i];
                rh[m] = raw_hi[m * nf + i];
            }
            cl[0] = ch[0] = 0.5f * (rl[0] + rh[0]);
            cl[1] = mdot * vx + pav * da_lo[3 * i];
            ch[1] = mdot * vx + pav * da_hi[3 * i];
            cl[2] = mdot * vr + pav * da_lo[3 * i + 1];
            ch[2] = mdot * vr + pav * da_hi[3 * i + 1];
            cl[3] = ch[3] = mdot * rvt + torque;
            cl[4] = ch[4] = mdot * ho + om * torque;
            /* k=1 cell reads face 1 with + sign, k=nk-1 cell face nk with -. */
            const int64_t c_lo = nf * j + i;
            const int64_t c_hi = c_lo + nf * (nj - 1) * (int64_t)(nk - 2);
            for (int m = 0; m < 5; m++) {
                dU[c_lo + ncu * m] += cl[m] - rl[m];
                dU[c_hi + ncu * m] -= ch[m] - rh[m];
            }
        }
    }
}
