/* The viscous force on the cells of a block, with the mixing length model of turbulence and
 * the wall function. Called by _visc.py through ctypes.
 *
 * In each cell the gradients of the velocity, relative to the block, and of temperature are
 * the sums of the face means over its faces, by Gauss. The derivative along r takes the same
 * sums as the others and a correction for the whole cell, -<x>/r. From them
 *
 *   tau_xr = (mu + mu_t) (dVx/dr + dVr/dx) and so on,   q = -(kappa + mu_t cp / Pr_t) grad T
 *   mu_t = (1 - f) min(rho (0.41 d)^2 |curl V|, 3000 mu)
 *
 * with d the distance to the wall and f the laminar fraction, or mu_t is given. The normal stresses are only
 * (mu + mu_t) dVx/dx, dVr/dr and dVt/(r dt): the solver has always left out their factor of
 * 2, Vr/r and -2/3 div V, which are small in a thin shear layer. A face has the mean tau and q of the cells beside it, and the flows through it are
 *
 *   F = tau . dA,   (Fx, Fr, r Ft, V . F - q . dA)
 *
 * with the absolute velocity in the last. As tau is symmetric the work needs no more of it
 * than F. dA points up the grid lines, inwards at the low end of the block.
 *
 * Beyond the block, tau is that of the neighbour where there is one, for which the caller
 * has the edge cells of every block from shell() first. Elsewhere it is that of the cell
 * inside times 2 w - 1, where w is 0 on any solid surface and 1 where there is none. So
 * nothing goes through a surface with slip. At a wall without, the wall function then gives
 * the flow, from the velocity at the first nodes off it.
 *
 * The walk goes up in k over a panel of j rows. A cell has its stress and the flows through
 * its near faces along j and k formed together, as all share the sums over the corners.
 * What is carried up from one layer to the next is a record for each cell: tau and q, the
 * sums over the corners of the far k face, its area, and the force so far. The depth of the
 * panel bounds that to what the cache holds. A panel repeats the stress in the row at each
 * side of it, and a chunk of k that in a layer.
 *
 * All indices are from 0 and arrays are in Fortran order, components last, but for areas.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_max_threads(void) { return 1; }
static int omp_get_thread_num(void) { return 0; }
#endif

#define INLINE static inline __attribute__((always_inline))
#define NOINLINE static __attribute__((noinline))

typedef int64_t i64;
typedef int32_t v8i __attribute__((vector_size(32)));
typedef float v8 __attribute__((vector_size(32), aligned(4), may_alias));
typedef float v4 __attribute__((vector_size(16), aligned(4), may_alias));

#ifndef WI
#define WI 32 /* cells along i in a run */
#endif
#define WP (WI + 8) /* nodes of a run, to whole vectors */
#ifndef AREA
#define AREA 4400 /* cells in a layer of a panel */
#endif
#ifndef JMIN
#define JMIN 16
#endif
#ifndef FN
#define FN 32 /* cells ahead to fetch what is on the nodes, */
#endif
#ifndef FA
#define FA 32 /* the areas of the faces, */
#endif
#ifndef FC
#define FC 32 /* and what is on the cells */
#endif
#define KMIN 4 /* least layers in a chunk */
#define OMP_MIN 4096

#define LD(p) (*(const v8 *)(p))
#define ST(p, x) (*(v8 *)(p) = (x))
#define GET(p) __builtin_prefetch(p, 0, 3)
#define SHUF(a, b, ...) __builtin_shufflevector(a, b, __VA_ARGS__)
#define EACH(m, n) _Pragma("GCC unroll 16") for (int m = 0; m < (n); m++)

INLINE i64 imin(i64 a, i64 b) { return a < b ? a : b; }
INLINE i64 imax(i64 a, i64 b) { return a > b ? a : b; }

INLINE v8 choose(v8i m, v8 a, v8 b) { return (v8)((m & (v8i)a) | (~m & (v8i)b)); }
INLINE v8 larger(v8 a, v8 b) { return choose(a > b, a, b); }
INLINE v8 lesser(v8 a, v8 b) { return choose(a < b, a, b); }

INLINE v8 root(v8 x)
{
#ifdef __AVX__
    typedef float whole __attribute__((vector_size(32)));
    return (v8)__builtin_ia32_sqrtps256((whole)x);
#else
    EACH(l, 8) x[l] = sqrtf(x[l]);
    return x;
#endif
}

/* The first n of the lanes of x to p, all if there are more. */
INLINE void put(float *p, v8 x, i64 n)
{
    if (__builtin_expect(n >= 8, 1)) {
        ST(p, x);
        return;
    }
    float t[8];
    ST(t, x);
    for (i64 l = 0; l < n; l++)
        p[l] = t[l];
}

/* The components of eight areas from (3, 8) at p, by four in each half. */
INLINE void areas(const float *p, v8 a[3])
{
    const v4 *q = (const v4 *)p;
    const v8 u = SHUF(q[0], q[3], 0, 1, 2, 3, 4, 5, 6, 7);
    const v8 v = SHUF(q[1], q[4], 0, 1, 2, 3, 4, 5, 6, 7);
    const v8 w = SHUF(q[2], q[5], 0, 1, 2, 3, 4, 5, 6, 7);
    const v8 xy = SHUF(v, w, 2, 3, 9, 10, 6, 7, 13, 14);
    const v8 yz = SHUF(u, v, 1, 2, 8, 9, 5, 6, 12, 13);
    a[0] = SHUF(u, xy, 0, 3, 8, 10, 4, 7, 12, 14);
    a[1] = SHUF(yz, xy, 0, 2, 9, 11, 4, 6, 13, 15);
    a[2] = SHUF(yz, w, 1, 3, 8, 11, 5, 7, 12, 15);
}

enum { RHO, CP, MU, KAPPA, DIST, LAM, NMEAN }; /* what a cell needs only the mean of */
enum { VX, VR, VT, TEMP, RAD, NNODE };         /* what it needs on its faces */

typedef struct {
    i64 ni, nj, nk;
    const float *cons, *T, *r, *mean[NMEAN], *vol, *dA[3];
    float om, prt;
    /* On the faces at each end along i, j and k: 0 on walls without slip, 0 on those with it too,
     * and the spin of the walls */
    const float *wall[6], *solid[6], *spin[6];
    i64 law;
    float *halo[6]; /* tau and q beside the ends, (m, 9, n, 2): inside, then beyond */
    float *mut, *f;
    i64 given; /* whether mut is, and is not to be found */
} Block;

/* p, or where n numbers from it would pass the end of an array, a copy of those there are. */
INLINE const float *within(const float *p, const float *end, i64 n, float *tmp)
{
    if (__builtin_expect(p + n <= end, 1))
        return p;
    memset(tmp, 0, 4 * n);
    if (p < end)
        memcpy(tmp, p, 4 * (end - p));
    return tmp;
}

/* What the cells need of the n + 1 nodes from n0. To N[NNODE][WP] the velocity relative to the
 * block, the temperature and the radius, and to E[NMEAN][WP] sums over the pairs i, i + 1. */
NOINLINE void nodes(const Block *g, i64 n0, i64 n, float *restrict N, float *restrict E)
{
    const i64 nn = g->ni * g->nj * g->nk;
    const float *x[NMEAN + 2], *c1 = g->cons + nn + n0, *c2 = c1 + nn, *c3 = c2 + nn;
    float tmp[NMEAN + 2][WP + 8];
    for (int m = 0; m < NMEAN + 2; m++) {
        x[m] = (m < NMEAN ? g->mean[m] : m == NMEAN ? g->T : g->r) + n0;
        if (__builtin_expect(n0 + WP + 1 > nn, 0)) { /* whole vectors may pass the end */
            for (i64 i = 0; i < WP + 8; i++)
                tmp[m][i] = x[m][imin(i, n)];
            x[m] = tmp[m];
        }
    }
    for (i64 i = 0; i <= n; i += 8) {
        if (FN && i % 16 == 0) {
            GET(c1 + i + FN);
            GET(c2 + i + FN);
            GET(c3 + i + FN);
            EACH(m, NMEAN + 2) GET(x[m] + i + FN);
        }
        const v8 rho = LD(x[RHO] + i), r = LD(x[NMEAN + 1] + i), q = 1.0f / (rho * r), v = q * r;
        ST(N + VX * WP + i, LD(c1 + i) * v);
        ST(N + VR * WP + i, LD(c2 + i) * v);
        ST(N + VT * WP + i, LD(c3 + i) * q - g->om * r);
        ST(N + TEMP * WP + i, LD(x[NMEAN] + i));
        ST(N + RAD * WP + i, r);
        ST(E + RHO * WP + i, rho + LD(x[RHO] + i + 1));
        EACH(m, NMEAN - 1) ST(E + (m + 1) * WP + i, LD(x[m + 1] + i) + LD(x[m + 1] + i + 1));
    }
}

/* The record of eight cells has a vector of each of these: tau and q, the sums E over the
 * corners of the far k face, the areas of both k faces, by whether k is odd, and of the
 * near j face, and the force so far. */
enum { TAU = 0, SUM = 9, AK = SUM + NMEAN, AJ = AK + 6, PART = AJ + 3, NREC = PART + 4 };
#define AT(p, m) ((p) + 8 * (m))
#define SIDE (WP + 8)

/* What the loops over a run of cells hand on to each other. Each loop is short, for the
 * processor to work on several of its steps at once. */
#define T(m) (w->t[m] + 8)
typedef struct {
    float A[3][WP + 8];           /* areas of the near i faces, and of that after the last */
    float M[NMEAN][WP];           /* sums over the corners of the cells */
    float all[NNODE][WP];         /* the same */
    float face[3][NNODE][WP];     /* and of their near i, j and k faces */
    float G[4][3][WP];            /* gradients times 4 vol, without -<x>/r */
    float z[WP], visc[WP], cond[WP]; /* 1/2 vol / <r>, (mu + mu_t) / 4 vol, and that of heat */
    float t[9][SIDE];                /* tau and q, after 8 of which the last is of the cell before */
} Work;

/* Sums over corners of the variable m, and its gradient if it is wanted. N are the rows of
 * nodes (j, k), (j + 1, k), (j, k + 1) and (j + 1, k + 1). */
INLINE void gradient(const float *const N[4], const float *restrict rec, i64 row, int odd, i64 n, Work *restrict w,
                     int m, int want)
{
    const float *n0 = N[0] + m * WP, *n1 = N[1] + m * WP, *n2 = N[2] + m * WP, *n3 = N[3] + m * WP;
    for (i64 i = 0; i < n; i += 8, rec += 8 * NREC) {
        const v8 a0 = LD(n0 + i), a1 = LD(n0 + i + 1), b0 = LD(n1 + i), b1 = LD(n1 + i + 1);
        const v8 c0 = LD(n2 + i), c1 = LD(n2 + i + 1), d0 = LD(n3 + i), d1 = LD(n3 + i + 1);
        const v8 a = a0 + a1, b = b0 + b1, c = c0 + c1, d = d0 + d1;
        const v8 i0 = (a0 + b0) + (c0 + d0), j0 = a + c, k0 = a + b, k1 = c + d;
        if (m != TEMP) {
            ST(w->face[0][m] + i, i0);
            ST(w->face[1][m] + i, j0);
            ST(w->face[2][m] + i, k0);
        }
        ST(w->all[m] + i, k0 + k1);
        if (want) {
            const v8 i1 = (a1 + b1) + (c1 + d1), j1 = b + d;
            EACH(x, 3)
            {
                v8 G = i1 * LD(w->A[x] + i + 1) - i0 * LD(w->A[x] + i);
                G += j1 * LD(AT(rec + row, AJ + x)) - j0 * LD(AT(rec, AJ + x));
                G += k1 * LD(AT(rec, AK + 3 * !odd + x)) - k0 * LD(AT(rec, AK + 3 * odd + x));
                ST(w->G[m][x] + i, G);
            }
        }
    }
}
NOINLINE void gradients(const float *const N[4], const float *rec, i64 row, int odd, i64 n, Work *w)
{
    gradient(N, rec, row, odd, n, w, VX, 1);
    gradient(N, rec, row, odd, n, w, VR, 1);
    gradient(N, rec, row, odd, n, w, VT, 1);
    gradient(N, rec, row, odd, n, w, TEMP, 1);
    gradient(N, rec, row, odd, n, w, RAD, 0);
}

/* The sums E over the far k faces of a run of cells, from those along the rows at each side,
 * to their record. With M, those over the cells are found as well. */
INLINE void means(const float *restrict E0, const float *restrict E1, i64 n, float *restrict rec, float *restrict M)
{
    for (i64 i = 0; i < n; i += 8, rec += 8 * NREC)
        EACH(m, NMEAN)
        {
            const v8 e = LD(E0 + m * WP + i) + LD(E1 + m * WP + i);
            if (M)
                ST(M + m * WP + i, LD(AT(rec, SUM + m)) + e);
            ST(AT(rec, SUM + m), e);
        }
}

/* tau (xx, rr, tt, xr, xt, rt) and q of a run of cells, and their turbulent viscosity, which
 * is read if it is given. */
NOINLINE void stress(const Block *g, const float *restrict vols, i64 n, Work *restrict w, float *restrict mut)
{
    const float len = 0.41f * 0.125f, prt = g->prt;
#define G(m, x) LD(w->G[m][x] + i)
#define MEAN(m) (0.125f * LD(w->M[m] + i))
    for (i64 i = 0; i < n; i += 8) {
        if (FC && i % 16 == 0) {
            GET(vols + i + FC);
            GET(mut + i + FC);
        }
        const v8 vol = LD(vols + i), r8 = LD(w->all[RAD] + i), q = 1.0f / (r8 * vol);
        const v8 ivol = 0.25f * q * r8, z = 4.0f * q * vol * vol, zero = {0};
        const v8 xr = G(VX, 1) - z * LD(w->all[VX] + i);
        const v8 w1 = G(VT, 1) - G(VR, 2), w2 = G(VX, 2) - G(VT, 0), w3 = G(VR, 0) - xr;
        const v8 curl = ivol * root(w1 * w1 + w2 * w2 + w3 * w3), d = LD(w->M[DIST] + i), mu = MEAN(MU);
        v8 mt;
        if (g->given) {
            mt = LD(mut + i);
        } else {
            mt = (1.0f - MEAN(LAM)) * larger(zero, lesser(MEAN(RHO) * (len * len * d * d) * curl, 3000.0f * mu));
            put(mut + i, mt, n - i);
        }
        ST(w->z + i, z);
        ST(w->visc + i, ivol * (mu + mt));
        ST(w->cond + i, -ivol * (MEAN(KAPPA) + mt * MEAN(CP) * prt));
    }
    for (i64 i = 0; i < n; i += 8) {
        const v8 e = LD(w->visc + i), l = LD(w->cond + i), z = LD(w->z + i);
        ST(T(0) + i, e * G(VX, 0));
        ST(T(1) + i, e * (G(VR, 1) - z * LD(w->all[VR] + i)));
        ST(T(2) + i, e * G(VT, 2));
        ST(T(3) + i, e * (G(VX, 1) - z * LD(w->all[VX] + i) + G(VR, 0)));
        ST(T(4) + i, e * (G(VX, 2) + G(VT, 0)));
        ST(T(5) + i, e * (G(VR, 2) + G(VT, 1) - 2.0f * z * LD(w->all[VT] + i)));
        ST(T(6) + i, l * G(TEMP, 0));
        ST(T(7) + i, l * (G(TEMP, 1) - z * LD(w->all[TEMP] + i)));
        ST(T(8) + i, l * G(TEMP, 2));
    }
#undef G
#undef MEAN
}

/* Flows through faces from the sums of tau and q over the two cells, and of the velocity and
 * the radius over the four corners. */
INLINE void flows(const v8 s[9], const v8 d[3], const v8 V[3], v8 r, float om, v8 F[4])
{
    F[0] = 0.5f * (s[0] * d[0] + s[3] * d[1] + s[4] * d[2]);
    F[1] = 0.5f * (s[3] * d[0] + s[1] * d[1] + s[5] * d[2]);
    const v8 u = 0.5f * (s[4] * d[0] + s[5] * d[1] + s[2] * d[2]);
    F[2] = 0.25f * r * u;
    F[3] = 0.25f * (V[0] * F[0] + V[1] * F[1] + V[2] * u) + om * F[2] -
           0.5f * (s[6] * d[0] + s[7] * d[1] + s[8] * d[2]);
}

/* The flows through the near k faces of a run of cells. They end the force on the cells below,
 * which goes to f, and begin that on these, whose tau goes to their record. */
NOINLINE void near_k(const Work *restrict w, i64 n, float *restrict rec, int odd, float om, float *restrict f, i64 nf)
{
    for (i64 i = 0; i < n; i += 8, rec += 8 * NREC) {
        v8 s[9], d[3], v[3], F[4];
        EACH(m, 9)
        {
            const v8 t = LD(T(m) + i);
            s[m] = LD(AT(rec, TAU + m)) + t;
            ST(AT(rec, TAU + m), t);
        }
        EACH(x, 3) d[x] = LD(AT(rec, AK + 3 * odd + x));
        EACH(m, 3) v[m] = LD(w->face[2][m] + i);
        flows(s, d, v, LD(w->face[2][RAD] + i), om, F);
        if (FC && i % 16 == 0)
            EACH(m, 4) GET(f + m * nf + i + FC);
        EACH(m, 4)
        {
            put(f + m * nf + i, LD(AT(rec, PART + m)) + F[m], n - i);
            ST(AT(rec, PART + m), -F[m]);
        }
    }
}

/* Without them: tau to the record, and no force so far. */
NOINLINE void no_k(const Work *restrict w, i64 n, float *restrict rec)
{
    for (i64 i = 0; i < n; i += 8, rec += 8 * NREC) {
        EACH(m, 9) ST(AT(rec, TAU + m), LD(T(m) + i));
        EACH(m, 4) ST(AT(rec, PART + m), (v8){0});
    }
}

/* The flows through the near j faces of a run of cells, out of the row before into this. */
NOINLINE void near_j(const Work *restrict w, i64 n, float *rec, i64 row, float om)
{
    for (i64 i = 0; i < n; i += 8, rec += 8 * NREC) {
        v8 s[9], d[3], v[3], F[4];
        float *before = rec - row;
        EACH(m, 9) s[m] = LD(AT(before, TAU + m)) + LD(T(m) + i);
        EACH(x, 3) d[x] = LD(AT(rec, AJ + x));
        EACH(m, 3) v[m] = LD(w->face[1][m] + i);
        flows(s, d, v, LD(w->face[1][RAD] + i), om, F);
        EACH(m, 4)
        {
            ST(AT(before, PART + m), LD(AT(before, PART + m)) + F[m]);
            ST(AT(rec, PART + m), LD(AT(rec, PART + m)) - F[m]);
        }
    }
}

/* Flows out[4][WP] through n faces at an end of the block, from tau of the cells on both
 * sides, in records of ra and rb vectors, and that of the areas, and the corners N + i. */
NOINLINE void end_faces(i64 n, const float *a, i64 ra, const float *b, i64 rb, const float *d3,
                        const float *const N[4], float om, float *restrict out)
{
    for (i64 i = 0; i < n; i += 8) {
        v8 s[9], d[3], v[NNODE], F[4];
        EACH(m, 9) s[m] = LD(AT(a + i * ra, m)) + LD(AT(b + i * rb, m));
        EACH(x, 3) d[x] = LD(AT(d3 + i * NREC, x));
        EACH(m, NNODE) v[m] = (LD(N[0] + m * WP + i) + LD(N[1] + m * WP + i)) + (LD(N[2] + m * WP + i) + LD(N[3] + m * WP + i));
        flows(s, d, v, v[RAD], om, F);
        EACH(m, 4) ST(out + m * WP + i, F[m]);
    }
}

/* Flows out[4][WP] of the n faces along i before the cells of a run, and of the one after if
 * it is the last. */
NOINLINE void near_i(const Work *restrict w, i64 n, float om, float *restrict out)
{
    for (i64 i = 0; i < n; i += 8) {
        v8 s[9], d[3], v[3], F[4];
        EACH(m, 9) s[m] = LD(T(m) + i - 1) + LD(T(m) + i);
        EACH(x, 3) d[x] = LD(w->A[x] + i);
        EACH(m, 3) v[m] = LD(w->face[0][m] + i);
        flows(s, d, v, LD(w->face[0][RAD] + i), om, F);
        EACH(m, 4) ST(out + m * WP + i, F[m]);
    }
}

/* ---- The wall function. The friction factor is that at the Reynolds number rho V d / mu,
 * with V the slip at the first nodes off the wall, d the thickness of the cell, from the
 * fit of Multall, the law of Reichardt or that of Spalart and Allmaras. All are at least 0,
 * which the fit would pass at a Reynolds number of e^24, as a face of no area has. */

INLINE float friction_fit(float Re)
{
    const float x = 1.0f / logf(Re);
    const float cf = Re < 127.53373025f ? 2.0f / Re : -1.767e-3f + x * (3.177e-2f + x * 2.5614e-1f);
    return cf > 0.0f ? cf : 0.0f;
}

/* u+ = ln(1 + 0.41 y+) / 0.41 + 7.8 (1 - exp(-y+/11) - y+/11 exp(-y+/3)), solved for
 * y+ u+ = Re by two steps of Newton from the fit: they leave 4e-6 of it. */
INLINE float friction_reichardt(float Re)
{
    const float cf = friction_fit(Re), k = 0.41f;
    float s = Re * sqrtf(0.5f * (cf > 2e-4f ? cf : 2e-4f));
    for (int n = 0; n < 2; n++) {
        const float a = expf(-s / 11.0f), b = expf(-s / 3.0f);
        const float u = logf(1.0f + k * s) / k + 7.8f * (1.0f - a - s / 11.0f * b);
        const float du = 1.0f / (1.0f + k * s) + 7.8f * (a / 11.0f - b / 11.0f + s / 33.0f * b);
        s -= (s * u - Re) / (u + s * du);
    }
    return 2.0f * (s / Re) * (s / Re);
}

/* The integral of du+/dy+ = 1 / (1 + x fv1), with x = 0.41 y+ and fv1 = x^3 / (x^3 + 7.1^3), in
 * the closed form of Allmaras, Johnson and Spalart (2012). Solved as the law above is, but for
 * three steps, which leave 3e-6 of it. Below Re = 1 it is u+ = y+ to 2e-5, and its terms cancel. */
INLINE float friction_spalart(float Re)
{
    const float a1 = 8.1482216f, a2 = -6.9287094f, b1 = 7.4600876f, b2 = 7.4681458f;
    const float c1 = 2.5496774f, c2 = 1.3301652f, c3 = 3.5994591f, c4 = 3.6397532f;
    const float cf = friction_fit(Re);
    float s = Re * sqrtf(0.5f * (cf > 2e-4f ? cf : 2e-4f));
    for (int n = 0; n < 3; n++) {
        const float p = s + a1, q = s + a2, P = 1.0f / (p * p + b1 * b1), Q = 1.0f / (q * q + b2 * b2);
        const float turn = c3 * atanf(b1 / p) + c4 * (1.57079633f - atanf(q / b2));
        const float u = 5.0333909f - c1 * logf(P) + c2 * logf(Q) - turn;
        const float du = (2.0f * c1 * p + c3 * b1) * P - (2.0f * c2 * q - c4 * b2) * Q;
        s -= (s * u - Re) / (u + s * du);
    }
    return Re < 1.0f ? 2.0f / Re : 2.0f * (s / Re) * (s / Re);
}

/* The same for the SST model of Menter, which has no closed form: ln y+ by ln Re, in equal steps
 * from Re of 1 to 1e8, from the solution in tests/test_menter_sst.py. Below that u+ is y+. */
#define SST_STEP (18.42068074f / 159)
static const float SST_LN_Y[160] = {
    0.000000f, 0.057924f, 0.115852f, 0.173781f, 0.231711f, 0.289641f, 0.347573f, 0.405507f, 0.463443f, 0.521383f,
    0.579327f, 0.637277f, 0.695236f, 0.753205f, 0.811190f, 0.869195f, 0.927227f, 0.985295f, 1.043411f, 1.101591f,
    1.159855f, 1.218230f, 1.276751f, 1.335460f, 1.394413f, 1.453671f, 1.513322f, 1.573450f, 1.634175f, 1.695605f,
    1.757872f, 1.821119f, 1.885472f, 1.951059f, 2.017996f, 2.086377f, 2.156293f, 2.227782f, 2.300844f, 2.375398f,
    2.451482f, 2.529110f, 2.608290f, 2.689014f, 2.771256f, 2.854991f, 2.940167f, 3.026691f, 3.114390f, 3.203198f,
    3.293042f, 3.383854f, 3.475572f, 3.568135f, 3.661487f, 3.755573f, 3.850344f, 3.945756f, 4.041765f, 4.138331f,
    4.235418f, 4.332993f, 4.431024f, 4.529485f, 4.628347f, 4.727590f, 4.827188f, 4.927124f, 5.027377f, 5.127931f,
    5.228770f, 5.329880f, 5.431246f, 5.532858f, 5.634704f, 5.736771f, 5.839052f, 5.941536f, 6.044216f, 6.147084f,
    6.250132f, 6.353353f, 6.456741f, 6.560291f, 6.663997f, 6.767852f, 6.871854f, 6.975996f, 7.080276f, 7.184687f,
    7.289228f, 7.393894f, 7.498682f, 7.603589f, 7.708611f, 7.813746f, 7.918991f, 8.024344f, 8.129801f, 8.235360f,
    8.341020f, 8.446777f, 8.552631f, 8.658578f, 8.764618f, 8.870747f, 8.976965f, 9.083269f, 9.189658f, 9.296131f,
    9.402685f, 9.509320f, 9.616034f, 9.722825f, 9.829692f, 9.936634f, 10.043650f, 10.150738f, 10.257898f, 10.365127f,
    10.472425f, 10.579792f, 10.687224f, 10.794723f, 10.902286f, 11.009913f, 11.117603f, 11.225354f, 11.333166f, 11.441038f,
    11.548970f, 11.656959f, 11.765006f, 11.873110f, 11.981269f, 12.089483f, 12.197752f, 12.306074f, 12.414449f, 12.522876f,
    12.631354f, 12.739883f, 12.848461f, 12.957090f, 13.065766f, 13.174491f, 13.283264f, 13.392083f, 13.500948f, 13.609859f,
    13.718815f, 13.827816f, 13.936860f, 14.045948f, 14.155078f, 14.264251f, 14.373466f, 14.482722f, 14.592019f, 14.701356f};

INLINE float friction_sst(float Re)
{
    const float x = logf(Re > 1.0f ? Re : 1.0f) * (1.0f / SST_STEP);
    const int i = x < 158.0f ? (int)x : 158;
    const float s = expf(SST_LN_Y[i] + (x - i) * (SST_LN_Y[i + 1] - SST_LN_Y[i]));
    return Re < 1.0f ? 2.0f / Re : 2.0f * (s / Re) * (s / Re);
}

enum { FIT, REICHARDT, SPALART, SST };

void friction(i64 law, i64 n, const float *restrict Re, float *restrict cf)
{
    if (law == SPALART)
        for (i64 t = 0; t < n; t++)
            cf[t] = friction_spalart(Re[t]);
    else if (law == SST)
        for (i64 t = 0; t < n; t++)
            cf[t] = friction_sst(Re[t]);
    else if (law == REICHARDT)
        for (i64 t = 0; t < n; t++)
            cf[t] = friction_reichardt(Re[t]);
    else
        for (i64 t = 0; t < n; t++)
            cf[t] = friction_fit(Re[t]);
}

/* A set of wall faces, one every `step` nodes from `node`, whose other corners are at a, b
 * and a + b from that. The nodes off the wall are `off` from these. */
typedef struct {
    i64 node, step, a, b, off;
    const float *vol, *dA, *spin;
    i64 step_cell, step_area;
} Wall;

typedef struct {
    float V[3][WP]; /* of the nodes off the wall relative to the block, then to the wall */
    float speed[WP], rho[WP], r[WP], area[WP], Re[WP], cf[WP];
} Slip;

INLINE void slip_as(const Block *g, const Wall *w, i64 n, i64 step, i64 a, i64 step_cell, i64 step_area, Slip *restrict o)
{
    const i64 b = w->b;
    const float *rho = g->cons + w->node + w->off, *mu = g->mean[MU] + w->node + w->off;
    const float *r = g->r + w->node, *f = g->mean[LAM] + w->node, om = g->om;
    float lam[WP];
#define FOUR(x) (0.25f * ((x[t * step] + x[t * step + a]) + (x[t * step + b] + x[t * step + a + b])))
    for (i64 t = 0; t < n; t++) {
        const float *d = w->dA + t * step_area;
        o->r[t] = FOUR(r);
        o->rho[t] = FOUR(rho);
        lam[t] = FOUR(f);
        o->V[2][t] -= (w->spin[t] - om) * o->r[t];
        o->speed[t] = sqrtf(o->V[0][t] * o->V[0][t] + o->V[1][t] * o->V[1][t] + o->V[2][t] * o->V[2][t] + 1e-9f);
        o->area[t] = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        /* The least area is for a collapsed face, which has none, and so no force */
        const float least = o->area[t] > 1e-20f ? o->area[t] : 1e-20f;
        o->Re[t] = o->rho[t] * o->speed[t] * (w->vol[t * step_cell] / least) / FOUR(mu);
    }
    friction(g->law, n, o->Re, o->cf);
    for (i64 t = 0; t < n; t++)
        o->cf[t] = lam[t] * (2.0f / o->Re[t]) + (1.0f - lam[t]) * o->cf[t];
}
NOINLINE void slip(const Block *g, const Wall *w, i64 n, Slip *restrict o)
{
    if (w->step == 1)
        slip_as(g, w, n, 1, 1, 1, 3, o);
    else
        slip_as(g, w, n, w->step, w->a, w->step_cell, w->step_area, o);
}

/* Put the flows of the wall function in F[4][WP] as far as the weights allow, from the nodes
 * off the wall at the corners N + i. */
static void wall_flows(const Block *g, Wall w, i64 n, const float *weight, const float *const N[4], float *F)
{
    float least = 1.0f;
    for (i64 t = 0; t < n; t++)
        least = weight[t] < least ? weight[t] : least;
    if (least == 1.0f)
        return;
    const float sign = w.off > 0 ? 1.0f : -1.0f;
    Slip s;
    for (int m = 0; m < 3; m++)
        for (i64 t = 0; t < n; t++)
            s.V[m][t] = 0.25f * ((N[0][m * WP + t] + N[1][m * WP + t]) + (N[2][m * WP + t] + N[3][m * WP + t]));
    slip(g, &w, n, &s);
    for (i64 t = 0; t < n; t++) {
        const float x = weight[t], y = (1.0f - x) * sign;
        const float tau = y * 0.5f * s.cf[t] * s.rho[t] * s.speed[t] * s.area[t], Ft = tau * s.V[2][t] * s.r[t];
        F[t] = x * F[t] + tau * s.V[0][t];
        F[WP + t] = x * F[WP + t] + tau * s.V[1][t];
        F[2 * WP + t] = x * F[2 * WP + t] + Ft;
        F[3 * WP + t] = x * F[3 * WP + t] + w.spin[t] * Ft;
    }
}

/* The wall faces of an end of the block from (a, b) along it, going along a. */
INLINE Wall wall_at(const Block *g, int end, i64 a, i64 b)
{
    const i64 ni = g->ni, nj = g->nj, nk = g->nk, nij = ni * nj, nci = ni - 1, ncj = nj - 1;
    const int far = end & 1;
    if (end < 2) {
        const i64 i = far ? ni - 1 : 0;
        return (Wall){i + ni * a + nij * b, ni, ni, nij, far ? -1 : 1, g->vol + (i - far) + nci * (a + ncj * b),
                      g->dA[0] + 3 * (i + ni * (a + ncj * b)), g->spin[end] + a + ncj * b, nci, 3 * ni};
    }
    if (end < 4) {
        const i64 j = far ? nj - 1 : 0;
        return (Wall){a + ni * j + nij * b, 1, 1, nij, far ? -ni : ni, g->vol + a + nci * ((j - far) + ncj * b),
                      g->dA[1] + 3 * (a + nci * (j + nj * b)), g->spin[end] + a + nci * b, 1, 3};
    }
    const i64 k = far ? nk - 1 : 0;
    return (Wall){a + ni * b + nij * k, 1, 1, ni, far ? -nij : nij, g->vol + a + nci * (b + ncj * (k - far)),
                  g->dA[2] + 3 * (a + nci * (b + ncj * k)), g->spin[end] + a + nci * b, 1, 3};
}

/* Tau beyond an end of the block for n cells from (a, b) along it, to the vectors 0 to 8 of
 * records of nine: the neighbour's, or that of the cells inside, at t, times 2 w - 1. */
static void beyond(const Block *g, int end, i64 a, i64 b, i64 n, const float *t, float *out)
{
    const i64 na = end < 2 ? g->nj - 1 : g->ni - 1, nb = end < 4 ? g->nk - 1 : g->nj - 1;
    const float *w = g->solid[end] + a + na * b, *h = g->halo[end];
    if (h)
        h += a + na * 9 * (b + nb);
    for (i64 i = 0; i < n; i++)
        for (int m = 0; m < 9; m++)
            out[i / 8 * 72 + 8 * m + i % 8] = h ? h[i + na * m] : (2.0f * w[i] - 1.0f) * t[i / 8 * 8 * NREC + 8 * m + i % 8];
}

/* Add x times F[4][WP] to the force so far. */
INLINE void add_flows(float *rec, const float *F, float x, i64 n)
{
    for (i64 i = 0; i < n; i += 8, rec += 8 * NREC)
        EACH(m, 4) ST(AT(rec, PART + m), LD(AT(rec, PART + m)) + x * LD(F + m * WP + i));
}

static i64 panel(i64 ni, i64 nj, i64 most) { return imin(nj - 1, most ? most : imax(JMIN, AREA / ni)); }
static i64 runs(i64 ni) { return (ni - 1 + WI - 1) / WI; }

static i64 walk_len(i64 ni, i64 w)
{
    /* The records, with a spare row, what nodes() gives on two planes and on two rows, and
     * the flows at the end of a run */
    return runs(ni) * ((w + 3) * WI * NREC + 2 * (w + 3) * NNODE * WP + 2 * NMEAN * WP) + 32;
}

/* The force on the cells of rows j0 to j1 in layers k0 to k1. */
static void walk(const Block *g, i64 j0, i64 j1, i64 k0, i64 k1, float *scr)
{
    const i64 ni = g->ni, nj = g->nj, nk = g->nk, nij = ni * nj;
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nij_c = nci * ncj, nc = nij_c * nck;
    const i64 lo = imax(0, j0 - 1), hi = imin(ncj, j1 + 1), nb = runs(ni), row = nb * WI * NREC, nr = j1 - j0 + 3;
    scr += (64 - (uintptr_t)scr % 64) % 64 / 4;
    float *recs = scr, *Ns = recs + row * nr, *Es = Ns + 2 * nr * nb * NNODE * WP;
    Work u, *const w = &u;
    float F[4 * WP], Fi[4 * SIDE], none[4 * WP], far[9 * WP], last[13] = {0};
    float tv[WP], tm[WP], tA[3][3 * WP];
#define REC(j) (recs + row * ((j)-j0 + 1) + i0 * NREC)
#define NODE(j, k) (Ns + NNODE * WP * (b + nb * ((j)-j0 + 1 + ((k)&1) * nr)))
#define PAIR(j) (Es + NMEAN * WP * (b + nb * ((j)&1)))
#define NODES(j, k) nodes(g, i0 + ni * (j) + nij * (k), n, NODE(j, k), PAIR(j))
/* Where a run of cells has its turbulent viscosity, or is to put it if it is `own` */
#define MUT(own) (g->given ? (float *)within(g->mut + cell, g->mut + nc, WP, tm) : (own) ? g->mut + cell : none)
#define EACH_RUN for (i64 b = 0, i0 = 0, n; n = imin(WI, nci - i0), i0 < nci; i0 += WI, b++)
#define AREAS(x, at, count, tmp) within(g->dA[x] + 3 * (at), g->dA[x] + 3 * (count), 3 * WP, tmp)
#define AREA_I(j) AREAS(0, i0 + ni * ((j) + ncj * k), ni * ncj * nck, tA[0])
#define AREA_J(j) AREAS(1, i0 + nci * ((j) + nj * k), nci * nj * nck, tA[1])
#define AREA_K(j, k) AREAS(2, i0 + nci * ((j) + ncj * (k)), nij_c * nk, tA[2])
#define KEEP(rec, which, p) \
    for (i64 i = 0; i < n; i += 8) { \
        v8 a_[3]; \
        if (FA) \
            GET((p) + 3 * (i + FA)); \
        areas((p) + 3 * i, a_); \
        EACH(x, 3) ST(AT((rec) + i * NREC, which + x), a_[x]); \
    }

    const i64 first = imax(0, k0 - 1);
    EACH_RUN NODES(lo, first);
    for (i64 j = lo; j < hi; j++)
        EACH_RUN {
            float *rec = REC(j);
            NODES(j + 1, first);
            KEEP(rec, AK + 3 * (first & 1), AREA_K(j, first))
            means(PAIR(j), PAIR(j + 1), n, rec, 0);
        }

    for (i64 k = first; k < imin(nck, k1 + 1); k++) {
        const int inside = k >= k0 && k < k1; /* or else only tau is wanted, or the flows below */
        const i64 a = k < k1 ? lo : j0, z = k < k1 ? hi : j1;
        EACH_RUN {
            NODES(a, k + 1);
            KEEP(REC(a), AJ, AREA_J(a))
        }
        for (i64 j = a; j < z; j++)
            EACH_RUN {
                const int mine = j >= j0 && j < j1, own = inside && mine, store = k > k0 && mine;
                const i64 cell = i0 + nci * (j + ncj * k);
                const int odd = k & 1;
                const float *const N[4] = {NODE(j, k), NODE(j + 1, k), NODE(j, k + 1), NODE(j + 1, k + 1)};
                float *rec = REC(j);
                NODES(j + 1, k + 1);
                KEEP(rec + row, AJ, AREA_J(j + 1))
                KEEP(rec, AK + 3 * !odd, AREA_K(j, k + 1))
                const float *Ai = AREA_I(j);
                for (i64 i = 0; i <= n; i += 8) {
                    v8 d[3];
                    if (FA)
                        GET(Ai + 3 * (i + FA));
                    areas(Ai + 3 * i, d);
                    EACH(x, 3) ST(w->A[x] + i, d[x]);
                }
                means(PAIR(j), PAIR(j + 1), n, rec, w->M[0]);
                gradients(N, rec, row, odd, n, w);
                stress(g, within(g->vol + cell, g->vol + nc, WP, tv), n, w, MUT(own));
                if (mine && k > 0 && k >= k0)
                    near_k(w, n, rec, odd, g->om, store ? g->f + cell - nij_c : none, store ? nc : WP);
                else
                    no_k(w, n, rec);
                if (inside && j >= j0 && j > 0)
                    near_j(w, n, rec, row, g->om);
                if (!own)
                    continue;

#define ALONG(x, y) (const float *const[4]){x, (x) + 1, y, (y) + 1}
                if (k == 0) {
                    beyond(g, 4, i0, j, n, rec, far);
                    end_faces(n, far, 9, rec, NREC, AT(rec, AK), ALONG(N[0], N[1]), g->om, F);
                    wall_flows(g, wall_at(g, 4, i0, j), n, g->wall[4] + i0 + nci * j, ALONG(N[2], N[3]), F);
                    add_flows(rec, F, -1.0f, n);
                }
                for (int up = 0; up < 2; up++)
                    if (j == (up ? ncj - 1 : 0)) {
                        beyond(g, 2 + up, i0, k, n, rec, far);
                        end_faces(n, far, 9, rec, NREC, AT(up ? rec + row : rec, AJ), ALONG(N[up], N[2 + up]), g->om, F);
                        wall_flows(g, wall_at(g, 2 + up, i0, k), n, g->wall[2 + up] + i0 + nci * k, ALONG(N[1 - up], N[3 - up]), F);
                        add_flows(rec, F, up ? 1.0f : -1.0f, n);
                    }

                /* Faces along i. Of the run before, tau and the last flows are kept in `last`,
                 * whose cell has still to take the first flows of this */
                const int ends = i0 + n == nci;
                const float *N0 = N[0], *N1 = N[1], *N2 = N[2], *N3 = N[3];
#define ACROSS(i) (const float *const[4]){N0 + (i), N1 + (i), N2 + (i), N3 + (i)}
                float one[72], next[4];
                if (i0 == 0)
                    beyond(g, 0, j, k, 1, rec, one);
                for (int m = 0; m < 9; m++)
                    T(m)[-1] = i0 ? last[m] : one[8 * m];
                if (ends) {
                    float in[9 * 8];
                    for (int m = 0; m < 9; m++)
                        in[8 * m] = T(m)[n - 1];
                    beyond(g, 1, j, k, 1, in, one);
                    for (int m = 0; m < 9; m++)
                        T(m)[n] = one[8 * m];
                    for (int m = 0; m < NNODE; m++)
                        w->face[0][m][n] = (N0[m * WP + n] + N1[m * WP + n]) + (N2[m * WP + n] + N3[m * WP + n]);
                }
                near_i(w, n + ends, g->om, Fi);
                if (i0 == 0)
                    wall_flows(g, wall_at(g, 0, j, k), 1, g->wall[0] + j + ncj * k, ACROSS(1), Fi);
                if (ends)
                    wall_flows(g, wall_at(g, 1, j, k), 1, g->wall[1] + j + ncj * k, ACROSS(n - 1), Fi + n);
                for (int m = 0; m < 4; m++) {
                    float *x = Fi + m * WP;
                    if (i0)
                        rec[-8 * NREC + 8 * (PART + m) + 7] += x[0] - last[9 + m];
                    next[m] = x[n - 1];
                    if (!ends)
                        x[n] = x[n - 1]; /* the last cell waits for the next run */
                }
                for (i64 i = 0; i < n; i += 8)
                    EACH(m, 4) {
                        float *y = AT(rec + i * NREC, PART + m);
                        ST(y, LD(y) + (LD(Fi + m * WP + i + 1) - LD(Fi + m * WP + i)));
                    }
                for (int m = 0; m < 9; m++)
                    last[m] = T(m)[n - 1];
                memcpy(last + 9, next, sizeof next);
            }
    }

    if (k1 == nck)
        for (i64 j = j0; j < j1; j++)
            EACH_RUN {
                float *rec = REC(j), *f = g->f + i0 + nci * (j + ncj * (nck - 1));
                beyond(g, 5, i0, j, n, rec, far);
                end_faces(n, rec, NREC, far, 9, AT(rec, AK + 3 * (nck & 1)), ALONG(NODE(j, nck), NODE(j + 1, nck)), g->om, F);
                wall_flows(g, wall_at(g, 5, i0, j), n, g->wall[5] + i0 + nci * j, ALONG(NODE(j, nck - 1), NODE(j + 1, nck - 1)), F);
                for (i64 i = 0; i < n; i += 8)
                    EACH(m, 4) put(f + m * nc + i, LD(AT(rec + i * NREC, PART + m)) + LD(F + m * WP + i), n - i);
            }
}

/* ---- The stress in the cells at the ends of the block, which the neighbours need. */

/* A run of n cells from (i0, j, k), to out[9][WP]. */
NOINLINE void shell_run(const Block *g, i64 i0, i64 j, i64 k, i64 n, float *out)
{
    const i64 ni = g->ni, nci = ni - 1, ncj = g->nj - 1, nck = g->nk - 1, cell = i0 + nci * (j + ncj * k);
    float N[4][NNODE * WP], E[4][NMEAN * WP], tA[3 * WP], tv[WP], tm[WP], rec[2 * WP * NREC], none[WP];
    const float *const rows[4] = {N[0], N[1], N[2], N[3]};
    const i64 row = WP * NREC, nij_c = nci * ncj, nc = nij_c * nck;
    Work u, *const w = &u;
    for (int l = 0; l < 4; l++)
        nodes(g, i0 + ni * (j + (l & 1)) + ni * g->nj * (k + (l >> 1)), n, N[l], E[l]);
    means(E[0], E[1], n, rec, 0);
    means(E[2], E[3], n, rec, w->M[0]);
    KEEP(rec, AJ, AREAS(1, i0 + nci * (j + g->nj * k), nci * g->nj * nck, tA))
    KEEP(rec + row, AJ, AREAS(1, i0 + nci * (j + 1 + g->nj * k), nci * g->nj * nck, tA))
    KEEP(rec, AK, AREAS(2, cell, nij_c * g->nk, tA))
    KEEP(rec, AK + 3, AREAS(2, cell + nij_c, nij_c * g->nk, tA))
    const float *Ai = AREAS(0, i0 + ni * (j + ncj * k), ni * ncj * nck, tA);
    for (i64 i = 0; i <= n; i += 8) {
        v8 d[3];
        if (FA)
            GET(Ai + 3 * (i + FA));
        areas(Ai + 3 * i, d);
        EACH(x, 3) ST(w->A[x] + i, d[x]);
    }
    gradients(rows, rec, row, 0, n, w);
    stress(g, within(g->vol + cell, g->vol + nc, WP, tv), n, w, MUT(0));
    for (int m = 0; m < 9; m++)
        memcpy(out + m * WP, T(m), 4 * n);
}

/* ---- The force at a cusp, where the first and last k face of the block are one: each cell
 * beside it takes the mean of the flows that the two give. */
static void cusp(const Block *g, const i64 at[4])
{
    const i64 ni = g->ni, nj = g->nj, nk = g->nk, nij = ni * nj, nn = nij * nk;
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nc = nci * ncj * nck;
    if (at[0] < 1 || nk < 3)
        return;
    for (i64 j = at[2] - 1; j < at[3] - 1; j++)
        for (i64 i = at[0] - 1; i < at[1] - 1; i++) {
            v8 F[2][4];
            for (int far = 0; far < 2; far++) {
                const i64 n0 = i + ni * j + (far ? nij * nck : 0), e[4] = {n0, n0 + 1, n0 + ni, n0 + ni + 1};
                v8 s[9], d[3], V[3] = {{0}}, r = {0};
                for (int m = 0; m < 9; m++) {
                    const float *h = g->halo[4 + far] + i + nci * (m + 9 * j);
                    s[m] = (v8){h[0] + h[nci * 9 * ncj]};
                }
                for (int x = 0; x < 3; x++)
                    d[x] = (v8){g->dA[2][3 * (i + nci * (j + (far ? ncj * nck : 0))) + x]};
                for (int l = 0; l < 4; l++) {
                    const float *c = g->cons + e[l];
                    const float rl = g->r[e[l]];
                    V[0] += (v8){c[nn] / c[0]};
                    V[1] += (v8){c[2 * nn] / c[0]};
                    V[2] += (v8){c[3 * nn] / c[0] / rl - g->om * rl};
                    r += (v8){rl};
                }
                flows(s, d, V, r, g->om, F[far]);
            }
            for (int m = 0; m < 4; m++) {
                const float x = 0.5f * (F[0][m][0] - F[1][m][0]);
                float *f = g->f + m * nc + i + nci * j;
                f[0] += x;
                f[nci * ncj * (nck - 1)] += x;
            }
        }
}

/* How to share ncj rows by nck layers among nt threads: panels of *w rows, at most what the
 * cache allows, by *nch chunks of k. A chunk repeats a layer and a panel two rows, so of the
 * splits by chunks take that whose busiest thread has least to do. */
static void split(i64 ncj, i64 nck, i64 nt, i64 *w, i64 *np, i64 *nch)
{
    const i64 cap = *w;
    i64 best = INT64_MAX;
    *np = (ncj + cap - 1) / cap;
    *nch = 1;
    if (nt < 2)
        return;
    for (i64 c = 1; c <= imax(1, imin(nt, nck / KMIN)); c++) {
        i64 n = imax((ncj + cap - 1) / cap, (nt + c - 1) / c);
        const i64 v = imax((ncj + n - 1) / n, imin(4, cap));
        n = (ncj + v - 1) / v;
        const i64 cost = (v + 2) * ((nck + c - 1) / c + 2) * ((n * c + nt - 1) / nt);
        if (cost < best) {
            best = cost;
            *w = v;
            *np = n;
            *nch = c;
        }
    }
}

/* The arrays that all entries take, in this order. */
#define FIELDS \
    i64 ni, i64 nj, i64 nk, const float *cons, const float *T, const float *r, const float *mu, \
        const float *cp, const float *kappa, const float *dist, const float *lam, const float *vol, \
        const float *dAi, const float *dAj, const float *dAk, float om, float Pr, \
        const float *wi0, const float *wi1, const float *wj0, const float *wj1, const float *wk0, const float *wk1, \
        const float *si0, const float *si1, const float *sj0, const float *sj1, const float *sk0, const float *sk1
#define BLOCK \
    .ni = ni, .nj = nj, .nk = nk, .cons = cons, .T = T, .r = r, .mean = {cons, cp, mu, kappa, dist, lam}, .vol = vol, \
    .dA = {dAi, dAj, dAk}, .om = om, .prt = 1.0f / Pr, .wall = {wi0, wi1, wj0, wj1, wk0, wk1}, \
    .solid = {si0, si1, sj0, sj1, sk0, sk1}

/* tau and q in the cells at the ends of the block, to hi0 to hk1 where they are not null: the
 * cells themselves, and as beyond the block if it has no neighbour. The turbulent viscosity
 * mut(cells) is null for that of the mixing length. */
void shell(FIELDS, float *hi0, float *hi1, float *hj0, float *hj1, float *hk0, float *hk1, float *mut)
{
    const Block b = {BLOCK, .halo = {hi0, hi1, hj0, hj1, hk0, hk1}, .mut = mut, .given = mut != 0}, *g = &b;
    const i64 nc[3] = {ni - 1, nj - 1, nk - 1};
    const int nt = nc[0] * nc[1] * nc[2] < OMP_MIN ? 1 : omp_get_max_threads();
#pragma omp parallel num_threads(nt) if (nt > 1)
    for (int end = 0; end < 6; end++) {
        const int x = end / 2, far = end & 1;
        float *h = g->halo[end];
        if (!h)
            continue;
        const i64 na = x == 0 ? nc[1] : nc[0], nb = x == 2 ? nc[1] : nc[2], at = far ? nc[x] - 1 : 0;
#pragma omp for schedule(static)
        for (i64 q = 0; q < nb; q++)
            for (i64 a = 0; a < na; a += x ? WI : 1) {
                float t[9 * WP];
                const i64 n = x ? imin(WI, na - a) : 1;
                shell_run(g, x ? a : at, x == 0 ? a : x == 1 ? at : q, x == 2 ? at : q, n, t);
                const float *w = g->solid[end] + a + na * q;
                for (int m = 0; m < 9; m++) {
                    float *o = h + a + na * (m + 9 * q);
                    for (i64 i = 0; i < n; i++) {
                        o[i] = t[m * WP + i];
                        o[i + na * 9 * nb] = (2.0f * w[i] - 1.0f) * t[m * WP + i];
                    }
                }
            }
    }
}

i64 force_len(i64 ni, i64 nj, i64 nk)
{
    (void)nk;
    return walk_len(ni, panel(ni, nj, 0));
}

/* The force f(cells, 4) on the cells, and their turbulent viscosity mut(cells) if not given. The tau and q
 * of the neighbours are in hi0 to hk1, null where there are none. The rows of a panel are at most `rows`, or as force_len has it for 0. */
void force(FIELDS, const float *oi0, const float *oi1, const float *oj0, const float *oj1, const float *ok0,
           const float *ok1, float *hi0, float *hi1, float *hj0, float *hj1, float *hk0, float *hk1, i64 ic0, i64 ic1,
           i64 jc0, i64 jc1, i64 law, i64 rows, i64 given, float *mut, float *f, float *scr, float *pool, i64 lpool, i64 npool)
{
    const Block g = {BLOCK, .spin = {oi0, oi1, oj0, oj1, ok0, ok1}, .law = law,
                     .halo = {hi0, hi1, hj0, hj1, hk0, hk1}, .mut = mut, .f = f, .given = given};
    const i64 ncj = nj - 1, nck = nk - 1, len = force_len(ni, nj, nk);
    i64 nt = imin(omp_get_max_threads(), lpool < len ? 1 : npool + 1), w = imin(panel(ni, nj, rows), panel(ni, nj, 0)), np, nch;
    if ((ni - 1) * ncj * nck < OMP_MIN)
        nt = 1;
    split(ncj, nck, nt, &w, &np, &nch);
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        const int id = omp_get_thread_num();
        float *mine = id ? pool + lpool * (id - 1) : scr;
#pragma omp for schedule(static)
        for (i64 t = 0; t < np * nch; t++) {
            const i64 h = t / np, j0 = t % np * w;
            walk(&g, j0, imin(j0 + w, ncj), h * nck / nch, (h + 1) * nck / nch, mine);
        }
    }
    cusp(&g, (const i64[4]){ic0, ic1, jc0, jc1});
}

/* y+ of the first nodes off the walls, zero where the weight of the face is not. */
void yplus(FIELDS, const float *oi0, const float *oi1, const float *oj0, const float *oj1, const float *ok0,
           const float *ok1, i64 law, float *yi0, float *yi1, float *yj0, float *yj1, float *yk0, float *yk1)
{
    const Block b = {BLOCK, .spin = {oi0, oi1, oj0, oj1, ok0, ok1}, .law = law}, *g = &b;
    float *const out[6] = {yi0, yi1, yj0, yj1, yk0, yk1};
    for (int end = 0; end < 6; end++) {
        const i64 na = (end < 2 ? nj : ni) - 1, nb = (end < 4 ? nk : nj) - 1;
        for (i64 q = 0; q < nb; q++)
            for (i64 a = 0; a < na; a += WI) {
                const Wall w = wall_at(g, end, a, q);
                const i64 n = imin(WI, na - a), nn = ni * nj * nk;
                Slip s;
                for (i64 t = 0; t < n; t++) {
                    const i64 at = w.node + w.off + t * w.step, e[4] = {at, at + w.a, at + w.b, at + w.a + w.b};
                    for (int m = 0; m < 3; m++) {
                        s.V[m][t] = 0.0f;
                        for (int l = 0; l < 4; l++) {
                            const float v = cons[e[l] + (m + 1) * nn] / cons[e[l]];
                            s.V[m][t] += 0.25f * (m < 2 ? v : v / r[e[l]] - om * r[e[l]]);
                        }
                    }
                }
                slip(g, &w, n, &s);
                for (i64 t = 0; t < n; t++)
                    out[end][a + na * q + t] = g->wall[end][a + na * q + t] == 0.0f ? s.Re[t] * sqrtf(0.5f * s.cf[t]) : 0.0f;
            }
    }
}
