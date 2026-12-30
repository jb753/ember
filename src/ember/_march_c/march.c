/* The residual of a block, its implicit smoothing, the multigrid, and the change of the
 * nodes: all that the explicit march does between two updates of the pressure. At the end
 * of the file is the smoothing of the flow after each step. Called by _march.py through
 * ctypes.
 *
 * What one part leaves in cache the next picks up there. The walk over the cells that sums
 * the flows also starts the smoothing, the last pass of the smoothing sums the residual over
 * blocks of eight cells, which is all the multigrid needs of it, and the change that the
 * coarse levels make rides with that of the cells to the nodes.
 *
 * Every face is the same sum over its four corner nodes:
 *
 *   mf = 1/4 sum(rho Vx, rho Vr, rho Vt - rho Omega r),   mdot = w mf . dA
 *   flows = (mdot, <Vx> mdot + <p> dAx, <Vr> mdot + <p> dAr,
 *            <r Vt> mdot + <r p> dAt, <ho> mdot + Omega <r p> dAt)
 *
 * with <> the mean of the corners, p the pressure less its offset, and w the wall
 * weight of the face. A node is a corner of 12 faces, so the nine numbers that it adds
 * to each sum are formed once, a row of nodes at a time, and kept for one step in k.
 *
 * The walk goes up in k over a panel of j rows, whose depth bounds what is carried from
 * one layer of cells to the next to what the L2 cache holds: the nine numbers on the
 * node plane, the flows through the k faces, and the layer before of the smoothing.
 *
 * The smoothing solves (1 - e d2) along i, j and k in turn, by elimination up a line and
 * substitution back down it. What is done along one direction can go before or after
 * what is done along another, as each is linear and the same on all lines. So the i
 * lines and the way up in k are done in the walk, on layers still in cache, and the
 * j lines and the way down in k in one pass after it.
 *
 * Results do not depend on the number of threads: panels and chunks of k repeat what
 * they share, and a row is cut into the same vectors wherever it is done.
 *
 * All indices are from 0 and arrays are in Fortran order, components last.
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

#ifndef WI
#define WI 64 /* cells along i in a run, whose flows are in L1 together */
#endif
#define WP (WI + 8) /* nodes of a run, to whole vectors */
#ifndef AREA
#define AREA 6600 /* cells in a layer of a panel */
#endif
#ifndef SPREAD_AREA
#define SPREAD_AREA 8800 /* the same, of the change of the nodes */
#endif
#ifndef SMOOTH_AREA
#define SMOOTH_AREA 6600 /* the same, of nodes, of the smoothing of the flow */
#endif
#ifndef JMIN
#define JMIN 8
#endif
#ifndef STRIP
#define STRIP 64 /* cells along i in a strip of the last pass of the smoothing */
#endif
#ifndef FN
#define FN 1 /* fetch the next run of numbers on the nodes */
#endif
#ifndef DD
#define DD 32
#endif
#ifndef PN
#define PN 32
#endif
#ifndef PC
#define PC 48
#endif
#ifndef PB
#define PB 32
#endif
#ifndef PK
#define PK 32
#endif
#define GET(p) __builtin_prefetch(p, 0, 3)
#define KMIN 4 /* least layers in a chunk */
#define OMP_MIN 4096
#ifndef LANES
#define LANES 32 /* i lines solved at once: four vectors hide the latency */
#endif

#define LD(p) (*(const v8 *)(p))
#define ST(p, x) (*(v8 *)(p) = (x))

INLINE v8 larger(v8 a, v8 b)
{
    const v8i m = a > b;
    return (v8)((m & (v8i)a) | (~m & (v8i)b));
}

INLINE i64 imin(i64 a, i64 b) { return a < b ? a : b; }
INLINE i64 imax(i64 a, i64 b) { return a > b ? a : b; }


typedef struct {
    i64 ni, nj, nk;
    const float *cons, *P, *r, *dA[3], *body, *wall[6]; /* walls: i, i, j, j, k, k */
    float poff, om;
    float *dU;
    i64 cusp[4]; /* first and last node along i, then j, from 1. 0 for none */
    float sf;
    const float *cp[3], *mi[3];
} Case;

/* p, or where 8*nv floats from it would pass the end, a copy of the n that are there. */
INLINE const float *within(const float *p, const float *end, i64 n, i64 nread, float *tmp)
{
    if (p + nread <= end)
        return p;
    for (i64 i = 0; i < nread; i++)
        tmp[i] = p[i < n ? i : n - 1];
    return tmp;
}

/* The nine numbers of the nodes n0 to n0 + n, put in N[9][WP]. If there is a V, those that
 * they replace, on the plane below, are added to them for it, and if there is an S, those
 * of the row before, for it. */
INLINE void nodes(const Case *c, i64 n0, i64 n, float *restrict N, float *restrict V,
                  const float *restrict before, float *restrict S)
{
    const i64 nn = c->ni * c->nj * c->nk, nr = (n + 7) / 8 * 8;
    const float *b[7];
    float tmp[7][WP];
    for (int m = 0; m < 5; m++)
        b[m] = c->cons + nn * m + n0;
    b[5] = c->P + n0;
    b[6] = c->r + n0;
    if (n0 + nr > nn)
        for (int m = 0; m < 7; m++)
            b[m] = within(b[m], b[m] + n, n, nr, tmp[m]);
    const float *b0 = b[0], *b1 = b[1], *b2 = b[2], *b3 = b[3], *b4 = b[4], *b5 = b[5], *b6 = b[6];
    const float poff = c->poff, om = c->om;
#define PUT(m, v) \
    do { \
        const v8 v_ = (v); \
        if (V) \
            ST(V + (m)*WP + i, LD(N + (m)*WP + i) + v_); \
        ST(N + (m)*WP + i, v_); \
        if (S) \
            ST(S + (m)*WP + i, LD(before + (m)*WP + i) + v_); \
    } while (0)
    for (i64 i = 0; i < nr; i += 8) {
        if (V && FN && i % 16 == 0)
            for (int m = 0; m < 9; m++)
                __builtin_prefetch(N + (9 + m) * WP + i, 1, 3);
        if (PN && i % 16 == 0) {
            GET(b0 + i + PN); GET(b1 + i + PN); GET(b2 + i + PN); GET(b3 + i + PN);
            GET(b4 + i + PN); GET(b5 + i + PN); GET(b6 + i + PN);
        }
        const v8 rho = LD(b0 + i), mx = LD(b1 + i), mr = LD(b2 + i), mt = LD(b3 + i);
        const v8 P = LD(b5 + i), r = LD(b6 + i), g = 1.0f / rho, dp = P - poff;
        PUT(0, mx * g);
        PUT(1, mr * g);
        PUT(2, mt * g);
        PUT(3, (LD(b4 + i) + P) * g);
        PUT(4, dp);
        PUT(5, r * dp);
        PUT(6, mx);
        PUT(7, mr);
        PUT(8, mt / r - om * rho * r);
    }
}

NOINLINE void nodes_first(const Case *c, i64 n0, i64 n, float *N) { nodes(c, n0, n, N, 0, 0, 0); }
NOINLINE void nodes_row(const Case *c, i64 n0, i64 n, float *N, float *V) { nodes(c, n0, n, N, V, 0, 0); }
NOINLINE void nodes_next(const Case *c, i64 n0, i64 n, float *restrict N, float *restrict V,
                         const float *restrict before, float *restrict S)
{
    nodes(c, n0, n, N, V, before, S);
}

#define SHUF(a, b, ...) __builtin_shufflevector(a, b, __VA_ARGS__)
typedef float v4 __attribute__((vector_size(16), aligned(4), may_alias));

/* The components of eight areas from (3, 8) at p, by four in each half. */
#define AREAS(p, a1, a2, a3) \
    v8 a1, a2, a3; \
    do { \
        const v4 *q_ = (const v4 *)(p); \
        v8 u_ = SHUF(q_[0], q_[3], 0, 1, 2, 3, 4, 5, 6, 7); \
        v8 v_ = SHUF(q_[1], q_[4], 0, 1, 2, 3, 4, 5, 6, 7); \
        v8 w_ = SHUF(q_[2], q_[5], 0, 1, 2, 3, 4, 5, 6, 7); \
        v8 xy = SHUF(v_, w_, 2, 3, 9, 10, 6, 7, 13, 14); \
        v8 yz = SHUF(u_, v_, 1, 2, 8, 9, 5, 6, 12, 13); \
        a1 = SHUF(u_, xy, 0, 3, 8, 10, 4, 7, 12, 14); \
        a2 = SHUF(yz, xy, 0, 2, 9, 11, 4, 6, 13, 15); \
        a3 = SHUF(yz, w_, 1, 3, 8, 11, 5, 7, 12, 15); \
    } while (0)

/* Flows f1 to f5 of eight faces, of area at p and weight at w, from the sums over the
 * corners SUM(m). */
#define FLOWS(SUM, p, w) \
    AREAS(p, a1, a2, a3); \
    v8 f1 = 0.25f * LD(w) * (SUM(6) * a1 + SUM(7) * a2 + SUM(8) * a3); \
    v8 q = 0.25f * f1, pm = 0.25f * SUM(4); \
    v8 f2 = SUM(0) * q + pm * a1, f3 = SUM(1) * q + pm * a2; \
    v8 t = 0.25f * SUM(5) * a3; \
    v8 f4 = SUM(2) * q + t, f5 = SUM(3) * q + om * t

/* Sums over corners from those over the two nodes across, at i and i + 1 of one row, and
 * at i + 1 of two rows. */
#define AT(r, m, o) LD(r + (m)*WP + i + (o))
#define PAIR(r, m) (AT(r, m, 0) + AT(r, m, 1))
#define QUAD(m) (AT(V, m, 1) + AT(W, m, 1))

/* Flows of n faces whose sums over the two nodes across are S, to out[5][WP]. */
NOINLINE void faces(const float *restrict S, i64 n, const float *restrict da, const float *restrict w, float om,
                    float *restrict out)
{
#define SUM(m) PAIR(S, m)
    for (i64 i = 0; i < n; i += 8) {
        FLOWS(SUM, da + 3 * i, w + i);
        ST(out + i, f1);
        ST(out + WP + i, f2);
        ST(out + 2 * WP + i, f3);
        ST(out + 3 * WP + i, f4);
        ST(out + 4 * WP + i, f5);
    }
#undef SUM
}

/* The least the compiler may move: without it, it loads all of a face before it sums. */
#if defined(__x86_64__) || defined(_M_X64)
#define HOLD(...) __asm__ volatile("" : __VA_ARGS__ : : "memory")
#else
#define HOLD(...) ((void)0)
#endif

/* What the flows leave in n cells: in less out, and the body force. V and W are the
 * numbers on the nodes summed over k, on the near row and the far, and S over j on the far
 * plane. fk and fj are the flows through the near k and j
 * faces, and get those through the far ones. fi are those through the first i
 * face, and get those through the last. */
NOINLINE void cells(const float *restrict V, const float *restrict W, const float *restrict S, i64 n, const float *restrict dAi,
                    const float *restrict dAj, const float *restrict dAk, const float *restrict wi,
                    const float *restrict wj, const float *restrict wk, float om,
                    const float *restrict body, float *restrict x, i64 nc, float *restrict fi,
                    float *restrict fj, float *restrict fk, int ahead)
{
    v8 e1 = {0}, e2 = {0}, e3 = {0}, e4 = {0}, e5 = {0}; /* i flows, the last at the end */
    e1[7] = fi[0], e2[7] = fi[1], e3[7] = fi[2], e4[7] = fi[3], e5[7] = fi[4];
    for (i64 i = 0; i < n; i += 8) {
        v8 r1, r2, r3, r4, r5;
        if (PC) {
            GET(dAi + 3 * i + PC); GET(dAj + 3 * i + PC); GET(dAk + 3 * i + PC);
            if (i % 16 == 0) {
                GET(dAi + 3 * i + PC + 32); GET(dAj + 3 * i + PC + 32); GET(dAk + 3 * i + PC + 32);
            }
        }
        if (i % 16 == 0)
            for (int m = 0; m < 5; m++) {
                if (ahead && DD) __builtin_prefetch(x + nc * m + i + DD, 1, 3);
                if (PB) GET(body + nc * m + i + PB);
                if (PK) __builtin_prefetch(fk + WP * m + i + PK, 1, 3);
            }
#define TAKE(f, m, r, SIGN) r = SIGN LD(f + (m)*WP + i) - f_##m
#define SWAP(f, r, n_, m) do { v8 was = LD(f + (m)*WP + i); ST(f + (m)*WP + i, n_); r = was - n_; } while (0)
#define SWAPA(f, r, n_, m) do { v8 was = LD(f + (m)*WP + i); ST(f + (m)*WP + i, n_); r += was - n_; } while (0)
        {
#define SUM(m) PAIR(S, m)
            FLOWS(SUM, dAk + 3 * i, wk + i);
            SWAP(fk, r1, f1, 0); SWAP(fk, r2, f2, 1); SWAP(fk, r3, f3, 2); SWAP(fk, r4, f4, 3); SWAP(fk, r5, f5, 4);
#undef SUM
        }
        HOLD("+x"(r1), "+x"(r2), "+x"(r3), "+x"(r4), "+x"(r5));
        {
#define SUM(m) PAIR(W, m)
            FLOWS(SUM, dAj + 3 * i, wj + i);
            SWAPA(fj, r1, f1, 0); SWAPA(fj, r2, f2, 1); SWAPA(fj, r3, f3, 2); SWAPA(fj, r4, f4, 3); SWAPA(fj, r5, f5, 4);
#undef SUM
        }
        HOLD("+x"(r1), "+x"(r2), "+x"(r3), "+x"(r4), "+x"(r5));
        {
            FLOWS(QUAD, dAi + 3 * i + 3, wi + i + 1);
#define LAST(e, f) SHUF(e, f, 7, 8, 9, 10, 11, 12, 13, 14)
            r1 += LAST(e1, f1) - f1; r2 += LAST(e2, f2) - f2; r3 += LAST(e3, f3) - f3;
            r4 += LAST(e4, f4) - f4; r5 += LAST(e5, f5) - f5;
            e1 = f1; e2 = f2; e3 = f3; e4 = f4; e5 = f5;
        }
        ST(x + i, r1 + LD(body + i));
        ST(x + nc + i, r2 + LD(body + nc + i));
        ST(x + 2 * nc + i, r3 + LD(body + 2 * nc + i));
        ST(x + 3 * nc + i, r4 + LD(body + 3 * nc + i));
        ST(x + 4 * nc + i, r5 + LD(body + 4 * nc + i));
    }
    fi[0] = e1[7], fi[1] = e2[7], fi[2] = e3[7], fi[3] = e4[7], fi[4] = e5[7];
}

/* Flows through the first i face of a row. */
NOINLINE void first_face(const float *restrict V, const float *restrict W, const float *restrict dAi, const float *restrict w,
                         float om, float *restrict fi)
{
    const i64 i = -1;
    FLOWS(QUAD, dAi, w);
    fi[0] = f1[0], fi[1] = f2[0], fi[2] = f3[0], fi[3] = f4[0], fi[4] = f5[0];
}

/* Flows of a row of faces of the cusp, on both sides, put in place of those there.
 *
 * Mass: the mean of the two sides. Axial and radial momentum: from the means over both
 * sides of mdot, velocity and pressure, with the area of each side. Angular momentum
 * and energy: the mean mdot times the mean r Vt and ho, and the mean moment of
 * pressure, the same on both sides. The mean of the two flows would add
 * (mdot_lo - mdot_hi) (ho_lo - ho_hi) / 4, which moves energy with no net mass. Where the
 * flow leaves the cusp on both sides that is from the cold side to the hot, so a
 * difference grows until the pressure is negative. */
static void cusp_row(const Case *c, i64 j, int side, i64 i0, i64 n, float *restrict out)
{
    const i64 ni = c->ni, nij = ni * c->nj, nn = nij * c->nk, nci = ni - 1;
    const i64 f = i0 + nci * j;
    const i64 lo = imax(c->cusp[0] - 1, i0), hi = imin(c->cusp[1] - 1, i0 + n);
    if (c->cusp[0] < 1 || c->nk < 3 || j < c->cusp[2] - 1 || j > c->cusp[3] - 2)
        return;
    const float *da[2] = {c->dA[2] + 3 * f, c->dA[2] + 3 * (f + nci * (c->nj - 1) * (c->nk - 1))};
    for (i64 i = lo - i0; i < hi - i0; i++) {
        float s[2][6], mdot[2], raw[2];
        for (int z = 0; z < 2; z++) {
            float a[9] = {0};
            const i64 at = i + i0 + ni * j + (z ? nij * (c->nk - 1) : 0);
            const i64 corner[4] = {at, at + 1, at + ni, at + ni + 1};
            for (int q = 0; q < 4; q++) {
                const float *u = c->cons + corner[q];
                const float g = 1.0f / u[0], P = c->P[corner[q]], r = c->r[corner[q]], dp = P - c->poff;
                a[0] += u[nn] * g;
                a[1] += u[2 * nn] * g;
                a[2] += u[3 * nn] * g;
                a[3] += (u[4 * nn] + P) * g;
                a[4] += dp;
                a[5] += r * dp;
                a[6] += u[nn];
                a[7] += u[2 * nn];
                a[8] += u[3 * nn] / r - c->om * u[0] * r;
            }
            const float *d = da[z] + 3 * i;
            for (int m = 0; m < 6; m++)
                s[z][m] = 0.25f * a[m];
            mdot[z] = 0.25f * (a[6] * d[0] + a[7] * d[1] + a[8] * d[2]);
            raw[z] = c->wall[4 + z][f + i] * mdot[z];
        }
        const float *d = da[side] + 3 * i, m = 0.5f * (mdot[0] + mdot[1]);
        const float p = 0.5f * (s[0][4] + s[1][4]);
        const float t = 0.5f * (s[0][5] * da[0][3 * i + 2] + s[1][5] * da[1][3 * i + 2]);
        out[i] = 0.5f * (raw[0] + raw[1]);
        out[WP + i] = m * 0.5f * (s[0][0] + s[1][0]) + p * d[0];
        out[2 * WP + i] = m * 0.5f * (s[0][1] + s[1][1]) + p * d[1];
        out[3 * WP + i] = m * 0.5f * (s[0][2] + s[1][2]) + t;
        out[4 * WP + i] = m * 0.5f * (s[0][3] + s[1][3]) + c->om * t;
    }
}

/* ---- Smoothing. An unknown is x = (x + e x_before) mi on the way up a line, and
 * x = x - cp x_after on the way down. */

static void coefs(float e, i64 n, float *cp, float *mi)
{
    if (n == 1) {
        mi[0] = 1.0f;
        cp[0] = 0.0f;
        return;
    }
    mi[0] = 1.0f / (1.0f + e);
    cp[0] = -e * mi[0];
    for (i64 i = 1; i < n; i++) {
        mi[i] = 1.0f / ((i < n - 1 ? 1.0f + 2.0f * e : 1.0f + e) + e * cp[i - 1]);
        cp[i] = i < n - 1 ? -e * mi[i] : 0.0f;
    }
}

INLINE void scale(float *restrict x, float m, i64 n)
{
    for (i64 i = 0; i < n; i++)
        x[i] *= m;
}

INLINE void up(float *restrict x, const float *restrict before, float e, float m, i64 n)
{
    for (i64 i = 0; i < n; i++)
        x[i] = (x[i] + e * before[i]) * m;
}

INLINE void down(float *restrict x, const float *restrict after, float cp, i64 n)
{
    for (i64 i = 0; i < n; i++)
        x[i] -= cp * after[i];
}

INLINE void transpose(v8 r[8])
{
    v8 t[8], u[8];
    for (int q = 0; q < 4; q++) {
        t[2 * q] = SHUF(r[2 * q], r[2 * q + 1], 0, 8, 1, 9, 4, 12, 5, 13);
        t[2 * q + 1] = SHUF(r[2 * q], r[2 * q + 1], 2, 10, 3, 11, 6, 14, 7, 15);
    }
    for (int q = 0; q < 8; q += 4)
        for (int z = 0; z < 2; z++) {
            u[q + 2 * z] = SHUF(t[q + z], t[q + z + 2], 0, 1, 8, 9, 4, 5, 12, 13);
            u[q + 2 * z + 1] = SHUF(t[q + z], t[q + z + 2], 2, 3, 10, 11, 6, 7, 14, 15);
        }
    for (int q = 0; q < 4; q++) {
        r[q] = SHUF(u[q], u[q + 4], 0, 1, 2, 3, 8, 9, 10, 11);
        r[q + 4] = SHUF(u[q], u[q + 4], 4, 5, 6, 7, 12, 13, 14, 15);
    }
}

/* ng groups of 8 lines of n along i, through `tile`. */
NOINLINE void solve_groups(float *const *x, i64 n, int ng, float e, const float *restrict cp,
                           const float *restrict mi, float *restrict tile)
{
    v8 last[LANES / 8] = {{0}};
    const i64 nfull = n / 8 * 8;
    for (i64 b = 0; b < n; b += 8)
        for (int g = 0; g < ng; g++) {
            const i64 m = imin(8, n - b);
            v8 r[8];
            if (b < nfull) {
                for (int q = 0; q < 8; q++)
                    r[q] = LD(x[8 * g + q] + b);
                transpose(r);
            } else
                for (i64 i = 0; i < m; i++)
                    for (int q = 0; q < 8; q++)
                        r[i][q] = x[8 * g + q][b + i];
            v8 was = last[g];
            for (i64 i = 0; i < m; i++) {
                was = (r[i] + e * was) * mi[b + i];
                ST(tile + (b + i) * LANES + 8 * g, was);
            }
            last[g] = was;
        }
    memset(last, 0, sizeof last);
    for (i64 b = (n - 1) / 8 * 8; b >= 0; b -= 8)
        for (int g = 0; g < ng; g++) {
            const i64 m = imin(8, n - b);
            v8 r[8], was = last[g];
            for (i64 i = m - 1; i >= 0; i--)
                r[i] = was = LD(tile + (b + i) * LANES + 8 * g) - cp[b + i] * was;
            last[g] = was;
            if (b < nfull) {
                transpose(r);
                for (int q = 0; q < 8; q++)
                    ST(x[8 * g + q] + b, r[q]);
            } else
                for (i64 i = 0; i < m; i++)
                    for (int q = 0; q < 8; q++)
                        x[8 * g + q][b + i] = r[i][q];
        }
}

/* The i lines of nrow rows of every component, nc apart. A group takes any eight, as one
 * line at a time is several times slower. The last is filled up with the last line, which
 * is then solved more than once, from the same numbers to the same place. */
static void smooth_rows(const Case *c, float *x, i64 nc, i64 nrow, float *tile)
{
    const i64 n = c->ni - 1, nline = 5 * nrow;
    float *lines[LANES];
    if (n < 2)
        return;
    for (i64 b = 0; b < nline; b += LANES) {
        const i64 ng = (imin(LANES, nline - b) + 7) / 8;
        for (i64 q = 0; q < 8 * ng; q++) {
            const i64 at = imin(b + q, nline - 1);
            lines[q] = x + nc * (at / nrow) + n * (at % nrow);
        }
        solve_groups(lines, n, ng, c->sf, c->cp[0], c->mi[0], tile);
    }
}

/* The way up in k of nrow rows in a layer of a component. */
INLINE void smooth_up(const Case *c, float *x, i64 k, i64 n, i64 nrow)
{
    const i64 nci = c->ni - 1, nij = nci * (c->nj - 1);
    for (i64 j = 0; j < nrow; j++)
        if (k == 0)
            scale(x + nci * j, c->mi[2][0], n);
        else
            up(x + nci * j, x + nci * j - nij, c->sf, c->mi[2][k], n);
}

/* ---- The walk */

static i64 panel(i64 ni, i64 nj) { return imin(nj - 1, imax(JMIN, AREA / ni)); }

/* Numbers of scratch that a thread needs for the walk, of rows of w cells. */
static i64 walk_len(i64 ni, i64 w)
{
    const i64 nb = (ni - 1 + WI - 1) / WI;
    return nb * WP * (9 * (w + 2) + 5 * w + 5) + 9 * WP + LANES * ni + 16;
}

i64 residual_len(i64 ni, i64 nj, i64 nk)
{
    return imax(walk_len(ni, panel(ni, nj)), 2 * (ni + nj + nk)) + 2 * (ni + nj + nk);
}

/* Cells of rows j0 to j1 in layers k0 to k1. */
static void walk(const Case *c, i64 j0, i64 j1, i64 k0, i64 k1, int up_too, float *scr)
{
    const i64 ni = c->ni, nj = c->nj, nk = c->nk, nci = ni - 1, ncj = nj - 1, nck = nk - 1;
    const i64 nij = ni * nj, nc = nci * ncj * nck, nb = (nci + WI - 1) / WI, w = j1 - j0;
    const i64 row = nb * WP;
    scr += (64 - (uintptr_t)scr % 64) % 64 / 4;
    float *N = scr, *V = N + 9 * row * (w + 1); /* on nodes: [j][run][9][WP], [run][9][WP] */
    float *fk = V + 9 * (row + WP), *fj = fk + 5 * row * w, *tile = fj + 5 * row, S[9 * WP];
    float one[WP], iw[WP], fi[5], wt[2][WP], t[3][3 * WP + 8], xt[5 * WP], bt[5 * WP];
    for (int i = 0; i < WP; i++)
        one[i] = 1.0f;
    const float *endi = c->dA[0] + 3 * ni * ncj * nck, *endj = c->dA[1] + 3 * nci * nj * nck;
    const float *endk = c->dA[2] + 3 * nci * ncj * nk;

#define EACH_RUN for (i64 b = 0, i0 = 0; b < nb; b++, i0 += WI)
#define NODE(j) (N + 9 * (row * ((j)-j0) + WP * b))
/* A run of the sums V on row j goes where the run before was on row j - 1 */
#define SUMS(j) (V + 9 * WP * ((b + (nb + 1) * (j) - ((j)-j0)) % (nb + 1)))
#define WALL(which, off, tmp) (wl = c->wall[which] + (off), within(wl, wl + n, n, nr, tmp))
#define AREA_J(j) within(c->dA[1] + 3 * (i0 + nci * ((j) + nj * k)), endj, 3 * n, 3 * nr, t[1])
#define AREA_K(k) within(c->dA[2] + 3 * (i0 + nci * (j + ncj * (k))), endk, 3 * n, 3 * nr, t[2])

    for (i64 j = j0; j <= j1; j++)
        EACH_RUN nodes_first(c, i0 + ni * j + nij * k0, imin(WI, nci - i0) + 1, NODE(j));
    for (i64 k = k0; k < k1; k++) {
        const float *wl;
        if (k == k0)
            for (i64 j = j0; j < j1; j++)
                EACH_RUN {
                    const i64 n = imin(WI, nci - i0), nr = (n + 7) / 8 * 8;
                    float *fkb = fk + 5 * (row * (j - j0) + WP * b);
                    for (i64 i = 0; i < 9 * WP; i++)
                        S[i] = NODE(j)[i] + NODE(j + 1)[i];
                    faces(S, n, AREA_K(k), k == 0 ? WALL(4, i0 + nci * j, wt[0]) : one, c->om, fkb);
                    if (k == 0)
                        cusp_row(c, j, 0, i0, n, fkb);
                }
        EACH_RUN nodes_row(c, i0 + ni * j0 + nij * (k + 1), imin(WI, nci - i0) + 1, NODE(j0), SUMS(j0));
        for (i64 j = j0; j < j1; j++) {
            EACH_RUN {
                const i64 n = imin(WI, nci - i0), nr = (n + 7) / 8 * 8, at = i0 + nci * (j + ncj * k);
                float *v = SUMS(j), *v1 = SUMS(j + 1);
                float *fkb = fk + 5 * (row * (j - j0) + WP * b), *fjb = fj + 5 * WP * b;
                nodes_next(c, i0 + ni * (j + 1) + nij * (k + 1), n + 1, NODE(j + 1), v1, NODE(j), S);
                if (j == j0)
                    faces(v, n, AREA_J(j), j == 0 ? WALL(2, i0 + nci * k, wt[0]) : one, c->om, fjb);
                const float *wi = one, *body = c->body + at;
                const float *wj = j == ncj - 1 ? WALL(3, i0 + nci * k, wt[0]) : one;
                const float *wk = k == nck - 1 ? WALL(5, i0 + nci * j, wt[1]) : one;
                if (i0 == 0 || i0 + n == nci) {
                    memcpy(iw, one, sizeof iw);
                    if (i0 == 0)
                        iw[0] = c->wall[0][j + ncj * k];
                    if (i0 + n == nci)
                        iw[n] = c->wall[1][j + ncj * k];
                    wi = iw;
                }
                const float *dAi = within(c->dA[0] + 3 * (i0 + ni * (j + ncj * k)), endi, 3 * (n + 1), 3 * (nr + 1), t[0]);
                if (i0 == 0)
                    first_face(v, v1, dAi, wi, c->om, fi);
                float *x = c->dU + at;
                i64 step = nc;
                if (nr > n) { /* the end of a row that is not whole vectors */
                    memset(bt, 0, sizeof bt);
                    for (int m = 0; m < 5; m++)
                        memcpy(bt + WP * m, body + nc * m, 4 * n);
                    body = bt;
                    x = xt;
                    step = WP;
                }
                cells(v, v1, S, n, dAi, AREA_J(j + 1), AREA_K(k + 1), wi, wj, wk, c->om, body, x,
                      step, fi, fjb, fkb, nr == n);
                if (k == nck - 1 && c->cusp[0] > 0) {
                    float raw[5 * WP];
                    memcpy(raw, fkb, sizeof raw);
                    cusp_row(c, j, 1, i0, n, fkb);
                    for (int m = 0; m < 5; m++)
                        for (i64 i = 0; i < n; i++)
                            x[step * m + i] += raw[WP * m + i] - fkb[WP * m + i];
                }
                if (nr > n)
                    for (int m = 0; m < 5; m++)
                        memcpy(c->dU + at + nc * m, xt + WP * m, 4 * n);
            }
        }
        if (c->sf > 0.0f) {
            float *x = c->dU + nci * (j0 + ncj * k);
            smooth_rows(c, x, nc, w, tile);
            if (up_too && nck > 1)
                for (int m = 0; m < 5; m++)
                    smooth_up(c, x + nc * m, k, nci, w);
        }
    }
}

/* How to share the walk of ncj rows by nck layers among nt threads: panels of *w rows, at
 * most what the cache allows, by *nch chunks of k. A chunk repeats a plane and a panel a
 * row, so of the splits by chunks take that whose busiest thread has least to do. */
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
        const i64 cost = (v + 1) * ((nck + c - 1) / c + 1) * ((n * c + nt - 1) / nt);
        if (cost < best) {
            best = cost;
            *w = v;
            *np = n;
            *nch = c;
        }
    }
}

/* ---- Multigrid. Level l has blocks of 2^l cells a side, of which every count is a
 * multiple. The arrays of the levels are packed in one, the coarsest first.
 *
 * What is restricted is the sum over a block of the fine quantity q: the residual r in a
 * Runge-Kutta stage, 2 r - h in a scree step, h the residual of the step before. A level sums
 * eight blocks of the level below. Each has its sums smoothed as the residual is and
 * multiplied by its time step, and its cells take the total over all levels unaltered. */

typedef struct {
    i64 nl, n[4][3], at[4]; /* by level from 1: counts, and where its array starts */
    i64 len;                /* of a packed array, of one component */
} Levels;

static Levels levels(i64 ni, i64 nj, i64 nk, i64 nl)
{
    Levels L = {nl, {{0}}, {0}, 0};
    for (i64 l = nl; l > 0; l--) {
        L.n[l][0] = (ni - 1) >> l, L.n[l][1] = (nj - 1) >> l, L.n[l][2] = (nk - 1) >> l;
        L.at[l] = L.len;
        L.len += L.n[l][0] * L.n[l][1] * L.n[l][2];
    }
    return L;
}

/* Sums over pairs along i of four rows, n of them. */
INLINE void sum_rows(const float *restrict a, const float *restrict b, const float *restrict c,
                     const float *restrict d, i64 n, float *restrict out)
{
    i64 i = 0;
    for (; i + 8 <= n; i += 8) {
        const v8 u = (LD(a + 2 * i) + LD(b + 2 * i)) + (LD(c + 2 * i) + LD(d + 2 * i));
        const v8 v = (LD(a + 2 * i + 8) + LD(b + 2 * i + 8)) + (LD(c + 2 * i + 8) + LD(d + 2 * i + 8));
        ST(out + i, SHUF(u, v, 0, 2, 4, 6, 8, 10, 12, 14) + SHUF(u, v, 1, 3, 5, 7, 9, 11, 13, 15));
    }
    for (; i < n; i++)
        out[i] = ((a[2 * i] + b[2 * i]) + (c[2 * i] + d[2 * i])) +
                 ((a[2 * i + 1] + b[2 * i + 1]) + (c[2 * i + 1] + d[2 * i + 1]));
}

/* Sums over blocks of eight, on n blocks along i of layer k of a field of (mi, mj) cells a
 * layer. x is its first cell. */
INLINE void sum_layer(const float *x, i64 mi, i64 mj, i64 k, i64 n, float *out)
{
    const float *y = x + 2 * k * mi * mj;
    for (i64 j = 0; j < mj / 2; j++) {
        const float *a = y + 2 * j * mi, *b = a + mi;
        sum_rows(a, b, a + mi * mj, b + mi * mj, n, out + mi / 2 * (j + mj / 2 * k));
    }
}

/* What the walk leaves of the smoothing, on n cells along i of a component, and the sums
 * over blocks of eight of the result if there is a place for them. Planes are done with
 * from the last to the first, so the sums are of planes still in cache. */
NOINLINE void finish_strip(const Case *c, float *x, i64 n, int up_too, float *sums)
{
    const i64 nci = c->ni - 1, ncj = c->nj - 1, nck = c->nk - 1, nij = nci * ncj;
    const int smooth = c->sf > 0.0f;
    if (smooth && up_too && nck > 1)
        for (i64 k = 0; k < nck; k++)
            smooth_up(c, x + nij * k, k, n, ncj);
    for (i64 k = nck - 1; k >= 0; k--) {
        float *y = x + nij * k;
        if (smooth) {
            if (ncj > 1)
                scale(y, c->mi[1][0], n);
            for (i64 j = 1; j < ncj; j++)
                up(y + nci * j, y + nci * (j - 1), c->sf, c->mi[1][j], n);
            /* A row takes its step in k once the row below it has read it */
            for (i64 j = ncj - 1; j >= 0; j--) {
                if (j > 0)
                    down(y + nci * (j - 1), y + nci * j, c->cp[1][j - 1], n);
                if (k < nck - 1)
                    down(y + nci * j, y + nci * j + nij, c->cp[2][k], n);
            }
        }
        if (sums && k % 2 == 0)
            sum_layer(x, nci, ncj, k / 2, n / 2, sums);
        /* A strip is too narrow for the processor to see which lines come next */
        if (sums && k % 2 == 1)
            for (i64 j = 0; j < ncj / 2; j++)
                __builtin_prefetch(sums + nci / 2 * (j + ncj / 2 * (k / 2)), 1, 3);
    }
}

/* The strips of all components, by the threads of a parallel region. */
static void finish(const Case *c, float *x, int up_too, float *sums, i64 nt)
{
    const i64 nci = c->ni - 1, ncj = c->nj - 1, nck = c->nk - 1, nc = nci * ncj * nck;
    const i64 strip = nt > 1 ? imax(16, imin(STRIP, 5 * nci / (3 * nt * 16) * 16)) : STRIP;
    const i64 ns = (nci + strip - 1) / strip;
#pragma omp for schedule(static)
    for (i64 t = 0; t < 5 * ns; t++) {
        const i64 i0 = t % ns * strip, m = t / ns;
        finish_strip(c, x + nc * m + i0, imin(strip, nci - i0), up_too,
                     sums ? sums + nc / 8 * m + i0 / 2 : 0);
    }
}

/* Coefficients of the smoothing, to scr. Returns what is after them. */
static float *set_smooth(Case *c, float *scr)
{
    const i64 n[3] = {c->ni - 1, c->nj - 1, c->nk - 1};
    if (c->sf > 0.0f)
        for (int d = 0; d < 3; d++) {
            coefs(c->sf, n[d], scr, scr + n[d]);
            c->cp[d] = scr;
            c->mi[d] = scr + n[d];
            scr += 2 * n[d];
        }
    return scr;
}

/* The residual dU of a block, smoothed if sf > 0. `sums`, if not null, gets its sums over
 * blocks of eight cells. `scr` is residual_len numbers for the
 * calling thread, and `pool` as many for each of npool others. */
void residual(i64 ni, i64 nj, i64 nk, const float *cons, const float *P, float poff, const float *r,
              float om, const float *dAi, const float *dAj, const float *dAk, const float *body,
              const float *wi0, const float *wi1, const float *wj0, const float *wj1,
              const float *wk0, const float *wk1, i64 ic0, i64 ic1, i64 jc0, i64 jc1, float sf,
              float *dU, float *sums, float *scr, float *pool, i64 lpool, i64 npool)
{
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nc = nci * ncj * nck;
    Case c = {ni, nj, nk, cons, P, r, {dAi, dAj, dAk}, body, {wi0, wi1, wj0, wj1, wk0, wk1},
              poff, om, dU, {ic0, ic1, jc0, jc1}, sf, {0}, {0}};
    const i64 len = residual_len(ni, nj, nk);
    scr = set_smooth(&c, scr);
    i64 nt = imin(omp_get_max_threads(), lpool < len ? 1 : npool + 1), w = panel(ni, nj), np, nch;
    if (nc < OMP_MIN)
        nt = 1;
    split(ncj, nck, nt, &w, &np, &nch);
    const int up_too = nch == 1;

#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        const int id = omp_get_thread_num();
        float *mine = id ? pool + lpool * (id - 1) : scr;
#pragma omp for schedule(static)
        for (i64 t = 0; t < np * nch; t++) {
            const i64 h = t / np, j0 = t % np * w;
            walk(&c, j0, imin(j0 + w, ncj), h * nck / nch, (h + 1) * nck / nch, up_too, mine);
        }
        if (sf > 0.0f || sums)
            finish(&c, dU, !up_too, sums, nt);
    }
}

/* What the coarse levels need of the time step, once for each: dt = sum(vol) /
 * sum(vol / dt_vol) of each block, the mean of the reciprocal, which is what a block's
 * stability asks for, by volume. The mean of dt itself would be more wherever it varies. */
void coarse_dt(i64 ni, i64 nj, i64 nk, i64 nl, const float *dt, const float *vol, float *out, float *scr)
{
    const Levels L = levels(ni, nj, nk, nl);
    const i64 nci = ni - 1, ncj = nj - 1, n1 = L.n[1][0], n1ij = n1 * L.n[1][1], n1k = L.n[1][2];
    float *sd = scr, *sv = scr + n1ij * n1k;
#pragma omp parallel for schedule(static) if (n1ij * n1k >= OMP_MIN)
    for (i64 k = 0; k < n1k; k++)
        for (i64 j = 0; j < L.n[1][1]; j++) {
            const i64 at = 2 * nci * (j + ncj * k), o[4] = {at, at + nci, at + nci * ncj, at + nci * ncj + nci};
            float *restrict d = sd + n1 * j + n1ij * k, *restrict v = sv + n1 * j + n1ij * k;
            for (i64 i = 0; i < n1; i++) {
                float a = 0, b = 0;
                for (int z = 0; z < 4; z++) {
                    const float *V = vol + o[z] + 2 * i, *D = dt + o[z] + 2 * i;
                    a += V[0] / D[0] + V[1] / D[1];
                    b += V[0] + V[1];
                }
                d[i] = a, v[i] = b;
            }
        }
    for (i64 l = 1; l <= nl; l++) {
        const i64 *n = L.n[l], *p = L.n[l - 1];
        /* In place, as a block goes no later than the first of its eight */
        for (i64 k = 0; l > 1 && k < n[2]; k++)
            for (i64 j = 0; j < n[1]; j++)
                for (i64 i = 0; i < n[0]; i++) {
                    float a = 0, b = 0;
                    for (int z = 0; z < 8; z++) {
                        const i64 q = 2 * i + (z & 1) + p[0] * (2 * j + (z >> 1 & 1) + p[1] * (2 * k + (z >> 2)));
                        a += sd[q], b += sv[q];
                    }
                    sd[i + n[0] * (j + n[1] * k)] = a, sv[i + n[0] * (j + n[1] * k)] = b;
                }
        for (i64 q = 0; q < n[0] * n[1] * n[2]; q++)
            out[L.at[l] + q] = sv[q] / sd[q];
    }
}

/* The sums s of level 1, the last of the packed `corr`, become the change that every cell of
 * a block of level 1 gets, the total over the levels. With use_rd the sums get the lagged
 * correction, see capture:
 *   L = rf (A - s_before) + (1 - rf) L_before,   s <- s + L.
 * The two old terms are only wanted together, so qs keeps their sum, (1 - rf) L - rf s. With
 * use_rd = 1 s stays as it is and qs starts at -s, which is L at a fixed point, where A is
 * zero, so that a march from a converged state gets no push. */
static void coarse(const Levels *L, float *corr, const float *dtc, float gain, float expon, float sf,
                   const float *A, float *qs, i64 use_rd, float rf, float *scr)
{
    const i64 n1 = L->n[1][0] * L->n[1][1] * L->n[1][2];
    float *s = corr + 5 * L->at[1];
    if (use_rd)
#pragma omp parallel for schedule(static) if (n1 >= OMP_MIN)
        for (i64 b = 0; b < 5 * n1; b += 1024)
            for (i64 q = b; q < imin(b + 1024, 5 * n1); q++) {
                if (use_rd == 1) {
                    qs[q] = -s[q];
                    continue;
                }
                const float was = s[q], l = rf * A[q] + qs[q];
                s[q] = was + l;
                qs[q] = l - rf * (l + was);
            }
    for (i64 l = 2; l <= L->nl; l++) {
        const i64 *n = L->n[l], *p = L->n[l - 1], nc = n[0] * n[1] * n[2];
#pragma omp parallel for schedule(static) if (nc >= OMP_MIN)
        for (i64 t = 0; t < 5 * n[2]; t++)
            sum_layer(corr + 5 * L->at[l - 1] + 8 * nc * (t / n[2]), p[0], p[1], t % n[2], n[0],
                      corr + 5 * L->at[l] + nc * (t / n[2]));
    }
    float by = gain;
    for (i64 l = 1; l <= L->nl; l++) {
        const i64 *n = L->n[l], nc = n[0] * n[1] * n[2], nij = n[0] * n[1];
        float *x = corr + 5 * L->at[l];
        const float *d = dtc + L->at[l];
        const i64 nt = nc >= OMP_MIN ? omp_get_max_threads() : 1;
        Case c = {.ni = n[0] + 1, .nj = n[1] + 1, .nk = n[2] + 1, .sf = sf};
        set_smooth(&c, scr);
        by *= 0.25f; /* 1/b^2 of block size b */
        const float f = by;
#pragma omp parallel num_threads(nt) if (nt > 1)
        {
            if (sf > 0.0f) {
                float tile[LANES * (n[0] + 1)];
#pragma omp for schedule(static)
                for (i64 k = 0; k < n[2]; k++)
                    smooth_rows(&c, x + nij * k, nc, n[1], tile);
                finish(&c, x, 1, 0, nt);
            }
#pragma omp for schedule(static)
            for (i64 t = 0; t < 5 * n[2]; t++) {
                float *restrict y = x + nij * t;
                const float *restrict e = d + nij * (t % n[2]);
                for (i64 q = 0; q < nij; q++)
                    y[q] = y[q] * f * e[q];
            }
        }
        by /= expon;
    }
    for (i64 l = L->nl - 1; l > 0; l--) {
        const i64 *n = L->n[l], *p = L->n[l + 1], nij = n[0] * n[1], pc = p[0] * p[1] * p[2];
#pragma omp parallel for schedule(static) if (nij * n[2] >= OMP_MIN)
        for (i64 t = 0; t < 5 * n[2]; t++)
            for (i64 j = 0; j < n[1]; j++) {
                float *restrict y = corr + 5 * L->at[l] + nij * t + n[0] * j;
                const float *restrict u = corr + 5 * L->at[l + 1] + pc * (t / n[2]) + p[0] * (j / 2 + p[1] * (t % n[2] / 2));
                for (i64 i = 0; i < p[0]; i++)
                    y[2 * i] += u[i], y[2 * i + 1] += u[i];
            }
    }
}

/* ---- The change of the nodes: the mean of those of the cells round them,
 *   dU = scale dt q + (that of its block of level 1),
 * after the limiter. A node on the side of the block counts its cells twice, so that all
 * are of eight. */

typedef struct {
    i64 ni, nj, nk, nc1; /* nc1: blocks of level 1, 0 without multigrid */
    const float *base, *res, *dt, *c1;
    float *cons, *hist, *W;
    float scale, r[5]; /* r: one over the size at which the limiter acts */
    int damp;
    float *size; /* (5, ncj, nck): sums of the sizes of dU along a row */
} March;

/* Change of eight cells to R[5][L], and that of their block to C if asked for. */
INLINE void change8(const March *g, const float *res, float *hist, i64 nc, const float *dt, const float *c1,
                    i64 nc1, int denton, int roll, int damp, float *restrict R, float *restrict C, i64 L, v8 *s)
{
    const v8 sd = LD(dt) * g->scale;
    v8 v[5], f = {0};
    for (int m = 0; m < 5; m++) {
        const v8 r = LD(res + nc * m);
        const v4 u = *(const v4 *)(c1 + nc1 * m);
        const v8 c = SHUF(u, u, 0, 0, 1, 1, 2, 2, 3, 3);
        v8 q = r;
        if (denton)
            q = (r + r) - LD(hist + nc * m);
        if (denton && roll)
            ST(hist + nc * m, r);
        v[m] = sd * q + c;
        if (C)
            ST(C + L * m, c);
        if (damp) {
            const v8 a = (v8)((v8i)v[m] & 0x7fffffff);
            s[m] += a;
            f = larger(f, a * g->r[m]);
        }
    }
    if (damp)
        f = 1.0f / (1.0f + f);
    for (int m = 0; m < 5; m++)
        if (damp)
            ST(R + L * m, v[m] * f);
        else
            ST(R + L * m, v[m]);
}

/* Change of cell row (j, k), from place 1 on so that the cells either side of node i are i
 * and i + 1, with the end cells repeated beyond the ends. */
INLINE void change_row(const March *g, i64 j, i64 k, int denton, int roll, int damp, int count,
                       float *restrict R, float *restrict C, i64 L)
{
    const i64 nci = g->ni - 1, ncj = g->nj - 1, nc = nci * ncj * (g->nk - 1), at = nci * (j + ncj * k);
    static const float zero[8];
    const i64 at1 = g->nc1 ? nci / 2 * (j / 2 + ncj / 2 * (k / 2)) : 0;
    const float *c1 = g->nc1 ? g->c1 + at1 : zero, *res = g->res + at, *dt = g->dt + at;
    float *hist = denton ? g->hist + at : 0;
    v8 s[5] = {{0}};
    const i64 by = g->nc1 ? 1 : 0, nf = nci / 8 * 8;
    for (i64 i = 0; i < nf; i += 8) {
        if (i % 16 == 0)
            for (int m = 0; m < 5; m++) {
                GET(res + nc * m + i + 32);
                if (denton)
                    __builtin_prefetch(hist + nc * m + i + 32, 1, 3);
            }
        change8(g, res + i, denton ? hist + i : 0, nc, dt + i, c1 + by * i / 2, g->nc1, denton, roll, damp,
                R + 1 + i, C ? C + 1 + i : 0, L, s);
    }
    if (nf < nci) {
        float q[40] = {0}, h[40] = {0}, d[8] = {0}, c[20] = {0};
        for (i64 i = nf; i < nci; i++) {
            d[i - nf] = dt[i];
            for (int m = 0; m < 5; m++) {
                q[8 * m + i - nf] = res[nc * m + i];
                if (denton)
                    h[8 * m + i - nf] = hist[nc * m + i];
                c[4 * m + (i - nf) / 2] = c1[g->nc1 * m + by * i / 2];
            }
        }
        change8(g, q, h, 8, d, c, 4, denton, 0, damp, R + 1 + nf, C ? C + 1 + nf : 0, L, s);
        if (denton && roll)
            for (int m = 0; m < 5; m++)
                memcpy(hist + nc * m + nf, res + nc * m + nf, 4 * (nci - nf));
    }
    for (int m = 0; m < 5; m++) {
        R[L * m] = R[L * m + 1];
        R[L * m + nci + 1] = R[L * m + nci];
        if (C) {
            C[L * m] = C[L * m + 1];
            C[L * m + nci + 1] = C[L * m + nci];
        }
        if (damp && count) {
            float a = 0;
            for (int z = 0; z < 8; z++)
                a += s[m][z];
            g->size[m + 5 * (j + ncj * k)] = a;
        }
    }
}

/* Nodes of a row: y = x + (E + e) / 8 with e from the rows of cells a and b, then E = e.
 * first: E is not there yet, and is as e. */
INLINE void node_row(i64 n, const float *restrict a, const float *restrict b, float *restrict E, int first,
                     const float *x, float *y)
{
    for (i64 i = 0; i < n; i++) {
        const float e = (a[i] + a[i + 1]) + (b[i] + b[i + 1]);
        const float was = first ? e : E[i];
        E[i] = e;
        y[i] = x[i] + (was + e) * 0.125f;
    }
}

INLINE void hold_row(i64 n, const float *restrict a, const float *restrict b, float *restrict E)
{
    for (i64 i = 0; i < n; i++)
        E[i] = (a[i] + a[i + 1]) + (b[i] + b[i + 1]);
}

INLINE void last_row(i64 n, const float *restrict E, const float *x, float *y)
{
    for (i64 i = 0; i < n; i++)
        y[i] = x[i] + E[i] * 0.25f;
}

static i64 spread_len(i64 ni, i64 w) { return 2 * 5 * ((ni + 8 + 7) / 8 * 8 + 8) * (w + 2) + 16; }

/* Node rows j0 to j1 on node planes k0 to k1. */
INLINE void spread_as(const March *g, i64 j0, i64 j1, i64 k0, i64 k1, float *scr, int denton, int damp, int keep)
{
    const i64 ni = g->ni, nj = g->nj, nk = g->nk, nij = ni * nj, nn = nij * nk, w = j1 - j0;
    const i64 L = (ni + 8 + 7) / 8 * 8 + 8, ncj = nj - 1, nck = nk - 1;
    scr += (64 - (uintptr_t)scr % 64) % 64 / 4;
    float *R[2] = {scr, scr + 5 * L}, *E = scr + 10 * L, *C[2] = {0, 0}, *F = 0;
    if (keep) {
        C[0] = E + 5 * L * w;
        C[1] = C[0] + 5 * L;
        F = C[1] + 5 * L;
    }
    for (i64 k = k0 ? k0 - 1 : 0; k < k1; k++) {
        if (k == nck) {
            for (i64 j = j0; j < j1; j++)
                for (int m = 0; m < 5; m++) {
                    const i64 at = ni * j + nij * k + nn * m;
                    if (keep) { /* first, as W may be the base */
                        float x[ni];
                        memcpy(x, g->base + at, 4 * ni);
                        last_row(ni, F + L * (m + 5 * (j - j0)), x, g->W + at);
                        last_row(ni, E + L * (m + 5 * (j - j0)), x, g->cons + at);
                    } else
                        last_row(ni, E + L * (m + 5 * (j - j0)), g->base + at, g->cons + at);
                }
            break;
        }
        /* Planes and rows of cells that another tile reads after are left to `spread` */
        const int mine = k >= k0 && k < k1 - (k1 < nk);
        const int count = k >= k0;
        change_row(g, j0 ? j0 - 1 : 0, k, denton, mine && j0 == 0, damp, count && j0 == 0, R[0], C[0], L);
        for (i64 j = j0; j < j1; j++) {
            float *a = R[0], *b = R[1], *ca = C[0], *cb = C[1];
            if (j == 0)
                b = a, cb = ca;
            else if (j < ncj)
                change_row(g, j, k, denton, mine && (j < j1 - 1), damp, count, b, cb, L);
            else
                b = a, cb = ca;
            for (int m = 0; m < 5; m++) {
                const i64 at = ni * j + nij * k + nn * m;
                float *e = E + L * (m + 5 * (j - j0));
                if (k < k0) {
                    hold_row(ni, a + L * m, b + L * m, e);
                    if (keep)
                        hold_row(ni, ca + L * m, cb + L * m, F + L * (m + 5 * (j - j0)));
                } else if (keep) {
                    float x[ni];
                    memcpy(x, g->base + at, 4 * ni);
                    float *f = F + L * (m + 5 * (j - j0));
                    if (k == 0) {
                        node_row(ni, ca + L * m, cb + L * m, f, 1, x, g->W + at);
                        node_row(ni, a + L * m, b + L * m, e, 1, x, g->cons + at);
                    } else {
                        node_row(ni, ca + L * m, cb + L * m, f, 0, x, g->W + at);
                        node_row(ni, a + L * m, b + L * m, e, 0, x, g->cons + at);
                    }
                } else if (k == 0)
                    node_row(ni, a + L * m, b + L * m, e, 1, g->base + at, g->cons + at);
                else
                    node_row(ni, a + L * m, b + L * m, e, 0, g->base + at, g->cons + at);
            }
            if (j > 0 && j < ncj) {
                float *t = R[0];
                R[0] = R[1], R[1] = t;
                t = C[0], C[0] = C[1], C[1] = t;
            }
        }
    }
}

/* One body for each way, so that no inner loop tests it. */
#define WAY(d, l, w) \
    NOINLINE void spread_##d##l##w(const March *g, i64 j0, i64 j1, i64 k0, i64 k1, float *scr) { spread_as(g, j0, j1, k0, k1, scr, d, l, w); }
WAY(0, 0, 0) WAY(0, 0, 1) WAY(0, 1, 0) WAY(0, 1, 1) WAY(1, 0, 0) WAY(1, 0, 1) WAY(1, 1, 0) WAY(1, 1, 1)
typedef void Spread(const March *, i64, i64, i64, i64, float *);
static Spread *const SPREAD[8] = {spread_000, spread_001, spread_010, spread_011, spread_100, spread_101, spread_110, spread_111};

i64 march_len(i64 ni, i64 nj, i64 nk)
{
    /* The coefficients of the smoothing are of coarse levels, and wanted before the rest */
    return imax(spread_len(ni, imin(nj, imax(JMIN, SPREAD_AREA / ni))), ni + nj + nk) + 5 * (nj - 1) * (nk - 1);
}

/* A Runge-Kutta stage of a block, or a scree step if there is a `hist`:
 *   cons = base + the change of the nodes,  hist = res.
 * nl > 0: with multigrid. corr is 5 numbers for each block of all levels, the last those of
 * level 1, which are the sums of the residual if `summed`. dtc is as from coarse_dt. hsum
 * is for the sums of hist, there if `hsummed`.
 * W: if not null, gets base + the part of the change from the coarse levels. */
void march(i64 ni, i64 nj, i64 nk, float *cons, const float *base, const float *res, float *hist, const float *dt,
           float scale, i64 nl, float gain, float expon, float sf, float *corr, i64 summed, const float *dtc,
           float *hsum, i64 hsummed, const float *A, float *qs, i64 use_rd, float rf, float *W, float *rfac,
           float dampin, float *scr, float *pool, i64 lpool, i64 npool)
{
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nc = nci * ncj * nck;
    March g = {ni, nj, nk, 0, base, res, dt, 0, cons, hist, W, scale, {0}, dampin > 0.0f, 0};
    if (nl > 0) {
        const Levels L = levels(ni, nj, nk, nl);
        const i64 n1 = nc / 8;
        float *s = corr + 5 * L.at[1];
        for (int h = 0; h < 2; h++) {
            const float *x = h ? hist : res;
            float *to = h ? hsum : s;
            if (h ? !hist || hsummed : summed)
                continue;
#pragma omp parallel for schedule(static) if (nc >= OMP_MIN)
            for (i64 t = 0; t < 5 * (nck / 2); t++)
                sum_layer(x + nc * (t / (nck / 2)), nci, ncj, t % (nck / 2), nci / 2, to + n1 * (t / (nck / 2)));
        }
        if (hist)
            for (i64 q = 0; q < 5 * n1; q++) {
                const float r = s[q];
                s[q] = (r + r) - hsum[q];
                hsum[q] = r;
            }
        coarse(&L, corr, dtc, scale * gain, expon, sf, A, qs, use_rd, rf, scr);
        g.c1 = s;
        g.nc1 = n1;
    }
    g.size = scr;
    scr += 5 * ncj * nck;
    for (int m = 0; m < 5; m++)
        g.r[m] = rfac[m] / scale;
    i64 w = imin(nj, imax(JMIN, SPREAD_AREA / ni)), np, nch;
    const i64 len = spread_len(ni, w), nt = nc < OMP_MIN || lpool < len ? 1 : imin(omp_get_max_threads(), npool + 1);
    split(nj, nk, nt, &w, &np, &nch);
    Spread *spread = SPREAD[(hist ? 4 : 0) + (g.damp ? 2 : 0) + (W ? 1 : 0)];
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (i64 t = 0; t < np * nch; t++) {
        const int id = omp_get_thread_num();
        const i64 h = t / np, j0 = t % np * w;
        spread(&g, j0, imin(j0 + w, nj), h * nk / nch, (h + 1) * nk / nch, id ? pool + lpool * (id - 1) : scr);
    }
    if (hist) /* the rows and planes that two tiles read */
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (i64 k = 0; k < nck; k++) {
            int last = 0;
            for (i64 h = 1; h < nch; h++)
                last |= k == h * nk / nch - 1;
            for (i64 j = 0; j < ncj; j++)
                if (last || (j + 1) % w == 0 || j == ncj - 1)
                    for (int m = 0; m < 5; m++)
                        memcpy(hist + nci * (j + ncj * k) + nc * m, res + nci * (j + ncj * k) + nc * m, 4 * nci);
        }
    if (g.damp)
        for (int m = 0; m < 5; m++) {
            float s = 0;
            for (i64 k = 0; k < nck; k++) {
                float p = 0;
                for (i64 j = 0; j < ncj; j++)
                    p += g.size[m + 5 * (j + ncj * k)];
                s += p;
            }
            rfac[m] = s > 0.0f ? (float)nc * scale / (dampin * s) : 0.0f;
        }
    else
        memset(rfac, 0, 20);
}

/* ---- The lagged correction of the multigrid.
 *
 * Smoothing and boundary conditions follow the march, so at a fixed point its change does not
 * vanish but balances theirs, and the sums of the residual that the coarse levels work on do
 * not either. They would push the flow every step, and the fine level undo it. What is
 * restricted is therefore S(q) + L, with L following A - S(q_before), and
 *   A = S(M (cons - W)) / (scale dt),   W = cons_before + P(c),
 * from the change of the nodes over the step before less its coarse part P(c). P is the
 * spread to the nodes that `march` does and M its transpose, scaled to keep constants. Then
 * A - S(q) and c are zero together. The change is divided by the time step at its node, not
 * in the cell: where the step varies over a cell that gives a uniform q back as it was.
 *
 * The part of a cell in M is that of each of its nodes, 1 on a side of the block and 1/2
 * within it for each direction, over their sum. Summed over the two cells of a cube along
 * one direction, that gives the weights here of its three nodes. */
INLINE void lag_weights(i64 b, i64 n, float w[3])
{
    const float a = b == 0 ? 1.0f : 0.5f, c = b == n - 1 ? 1.0f : 0.5f;
    w[0] = a / (a + 0.5f);
    w[1] = 0.5f / (a + 0.5f) + 0.5f / (0.5f + c);
    w[2] = c / (0.5f + c);
}

/* A from cubes K0 to K1 along k, and with `copy` w = cons on the nodes that no other
 * range reads. */
NOINLINE void capture_cubes(i64 ni, i64 nj, i64 nk, const float *cons, float *restrict w, const float *dt,
                            float c8, float *restrict A, int copy, i64 K0, i64 K1)
{
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nij = ni * nj, nn = nij * nk;
    const i64 n1 = nci / 2, n2 = ncj / 2, n3 = nck / 2, nc = n1 * n2 * n3;
    float D[ni + 1], g[ni], d[ni], e[n1], wi0[3], wi1[3], wj[3], wk[3];
    lag_weights(0, n1, wi0);
    lag_weights(n1 - 1, n1, wi1);
    for (int m = 0; m < 5; m++)
        memset(A + n1 * n2 * K0 + nc * m, 0, 4 * n1 * n2 * (K1 - K0));
    for (i64 k = 2 * K0; k <= 2 * K1; k++) {
        const int mine = copy && (k > 2 * K0 || k == 0) && (k < 2 * K1 || k == nck);
        const i64 q0 = nci * ncj * imax(k - 1, 0), q1 = nci * ncj * imin(k, nck - 1);
        for (i64 j = 0; j < nj; j++) {
            const i64 p0 = nci * imax(j - 1, 0), p1 = nci * imin(j, ncj - 1);
            const float *a = dt + p0 + q0, *b = dt + p1 + q0, *c = dt + p0 + q1, *f = dt + p1 + q1;
            for (i64 i = 0; i < nci; i++)
                D[i + 1] = (a[i] + b[i]) + (c[i] + f[i]);
            D[0] = D[1];
            g[nci] = c8 / (D[nci] + D[nci]);
            for (i64 i = 0; i < nci; i++)
                g[i] = c8 / (D[i] + D[i + 1]);
            for (int m = 0; m < 5; m++) {
                const float *restrict u = cons + ni * j + nij * k + nn * m;
                float *restrict v = w + ni * j + nij * k + nn * m;
                if (mine)
                    for (i64 i = 0; i < ni; i++) {
                        d[i] = g[i] * (u[i] - v[i]);
                        v[i] = u[i];
                    }
                else
                    for (i64 i = 0; i < ni; i++)
                        d[i] = g[i] * (u[i] - v[i]);
                for (i64 i = 0; i < n1; i++)
                    e[i] = 0.5f * d[2 * i] + d[2 * i + 1] + 0.5f * d[2 * i + 2];
                e[0] = wi0[0] * d[0] + wi0[1] * d[1] + wi0[2] * d[2];
                e[n1 - 1] = wi1[0] * d[nci - 2] + wi1[1] * d[nci - 1] + wi1[2] * d[nci];
                for (i64 z = k / 2 - (k % 2 == 0); z <= k / 2; z++)
                    for (i64 y = j / 2 - (j % 2 == 0); y <= j / 2; y++) {
                        if (z < K0 || z >= K1 || y < 0 || y >= n2)
                            continue;
                        lag_weights(y, n2, wj);
                        lag_weights(z, n3, wk);
                        const float by = wj[j - 2 * y] * wk[k - 2 * z];
                        float *restrict o = A + n1 * (y + n2 * z) + nc * m;
                        for (i64 i = 0; i < n1; i++)
                            o[i] += by * e[i];
                    }
            }
        }
    }
}

/* A of the lagged correction, of level 1, from the change since w, and with `copy` then w = cons. */
void capture(i64 ni, i64 nj, i64 nk, const float *cons, float *w, const float *dt, float scale, float *A,
             i64 copy)
{
    const i64 n3 = (nk - 1) / 2, nij = ni * nj, nn = nij * nk;
    const i64 nt = nn < OMP_MIN ? 1 : imin(omp_get_max_threads(), n3);
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
#pragma omp for schedule(static)
        for (i64 t = 0; t < nt; t++)
            capture_cubes(ni, nj, nk, cons, w, dt, 8.0f / scale, A, copy != 0, t * n3 / nt, (t + 1) * n3 / nt);
#pragma omp for schedule(static)
        for (i64 t = 1; t < (copy ? nt : 1); t++)
            for (int m = 0; m < 5; m++)
                memcpy(w + 2 * nij * (t * n3 / nt) + nn * m, cons + 2 * nij * (t * n3 / nt) + nn * m, 4 * nij);
    }
}

int threads(void) { return omp_get_max_threads(); }

/* ---- The smoothing of the flow, blended second and fourth differences. To each node, along
 * each direction with factors s2 and s4 of its own, it adds
 *
 *   s2 (row of SECOND) - s4 / 6 (row of FOURTH)
 *
 * of the five nodes from two before to two after. The rows at the ends of a line are those
 * of S^T S, S the second difference where it fits, so that with constant factors no wiggle
 * grows. The factors are constant, or from a sensor (Jameson, Schmidt and Turkel, AIAA
 * 81-1259; the temperature is there to see a contact), Q the pressure or temperature:
 *
 *   s2 = min(cap, max over Q of w |Q- - 2 Q + Q+| / (Q- + 2 Q + Q+)),   s4 = max(sf4 - s2, 0)
 *
 * at the node next to it for one at an end. All is of the flow as it was, in one pass that
 * puts the result in its place. The rows and planes before a node are then gone, so a panel
 * keeps those of its last three planes, and the last two rows of each plane for the panel
 * after it. Threads split k, and first copy the two planes either side of their own. */

static const float SECOND[5][5] = {{0, 0, -1, 2, -1}, {0, .5f, -1, .5f, 0}, {0, .5f, -1, .5f, 0},
                                   {0, .5f, -1, .5f, 0}, {-1, 2, -1, 0, 0}};
static const float FOURTH[5][5] = {{0, 0, 1, -2, 1}, {0, -2, 5, -4, 1}, {1, -4, 6, -4, 1},
                                   {1, -4, 5, -2, 0}, {1, -2, 1, 0, 0}};

INLINE int which_row(i64 i, i64 n) { return i < 2 ? (int)i : i > n - 3 ? (int)(i - n + 5) : 2; }

typedef struct {
    i64 ni, nj, nk, nq;
    float *x;
    const float *P, *T; /* no P: constant factors */
    float sf4, wP, wT, cap;
} Smooth;

INLINE float sensor(float a, float b, float c)
{
    const float d = a - 2.0f * b + c;
    return (d < 0.0f ? -d : d) / (a + 2.0f * b + c);
}

/* Second-order factors of row (j, k) along i, j and k to f[0], f[1], f[2] of L each, and a
 * sixth of the fourth-order ones to the next three. */
NOINLINE void factors(const Smooth *g, i64 j, i64 k, float *restrict f, i64 L)
{
    const i64 ni = g->ni, nij = ni * g->nj;
    const i64 at = ni * j + nij * k, atj = ni * imin(imax(j, 1), g->nj - 2) + nij * k;
    const i64 atk = ni * j + nij * imin(imax(k, 1), g->nk - 2);
    const float *P = g->P + at, *Pj = g->P + atj, *Pk = g->P + atk;
    const float *T = g->T + at, *Tj = g->T + atj, *Tk = g->T + atk;
    const float wP = g->wP, wT = g->wT, cap = g->cap, sf4 = g->sf4;
    for (i64 i = 1; i < ni - 1; i++) {
        const float p = wP * sensor(P[i - 1], P[i], P[i + 1]), t = wT * sensor(T[i - 1], T[i], T[i + 1]);
        const float s = p > t ? p : t;
        f[i] = s < cap ? s : cap;
    }
    f[0] = f[1];
    f[ni - 1] = f[ni - 2];
    for (i64 i = 0; i < ni; i++) {
        const float p = wP * sensor(Pj[i - ni], Pj[i], Pj[i + ni]), t = wT * sensor(Tj[i - ni], Tj[i], Tj[i + ni]);
        const float q = wP * sensor(Pk[i - nij], Pk[i], Pk[i + nij]);
        const float u = wT * sensor(Tk[i - nij], Tk[i], Tk[i + nij]);
        const float s = p > t ? p : t, r = q > u ? q : u;
        f[L + i] = s < cap ? s : cap;
        f[2 * L + i] = r < cap ? r : cap;
    }
    for (int d = 0; d < 3; d++)
        for (i64 i = 0; i < ni; i++) {
            const float s = sf4 - f[L * d + i];
            f[L * (3 + d) + i] = s > 0.0f ? s * (1.0f / 6.0f) : 0.0f;
        }
}

/* New row of one component to y. x: the row as it was, with two more either end to read. a and
 * b: the rows two before to two after along j and k, those of the row itself unused. */
INLINE void smooth_row_as(i64 n, const float *restrict x, const float *const *a, const float *const *b,
                          const float *restrict f, i64 L, int ja, int kb, float *restrict y)
{
    const float *restrict a0 = a[0], *restrict a1 = a[1], *restrict a3 = a[3], *restrict a4 = a[4];
    const float *restrict b0 = b[0], *restrict b1 = b[1], *restrict b3 = b[3], *restrict b4 = b[4];
    const float *restrict i2 = f, *restrict j2 = f + L, *restrict k2 = f + 2 * L;
    const float *restrict i4 = f + 3 * L, *restrict j4 = f + 4 * L, *restrict k4 = f + 5 * L;
#define ROW(W, r, z) (W[r][0] * z##0 [i] + W[r][1] * z##1 [i] + W[r][2] * x[i] + W[r][3] * z##3 [i] + W[r][4] * z##4 [i])
    for (i64 i = 0; i < n; i++)
        y[i] = x[i] + i2[i] * (0.5f * (x[i - 1] + x[i + 1]) - x[i]) -
               i4[i] * (x[i - 2] + x[i + 2] - 4.0f * (x[i - 1] + x[i + 1]) + 6.0f * x[i]) +
               j2[i] * ROW(SECOND, ja, a) - j4[i] * ROW(FOURTH, ja, a) +
               k2[i] * ROW(SECOND, kb, b) - k4[i] * ROW(FOURTH, kb, b);
#undef ROW
}

NOINLINE void smooth_row_inside(i64 n, const float *x, const float *const *a, const float *const *b,
                                const float *f, i64 L, float *y)
{
    smooth_row_as(n, x, a, b, f, L, 2, 2, y);
}

NOINLINE void smooth_row_end(i64 n, const float *x, const float *const *a, const float *const *b, const float *f,
                             i64 L, int ja, int kb, float *y)
{
    smooth_row_as(n, x, a, b, f, L, ja, kb, y);
}

#define SMOOTH_ROW(ni) (((ni) + 15) / 16 * 16 + 16)

static i64 smooth_panel(i64 ni, i64 nj) { return imin(nj, imax(JMIN, SMOOTH_AREA / ni)); }

i64 smooth_len(i64 ni, i64 nj, i64 nk, i64 nq)
{
    return 16 + SMOOTH_ROW(ni) * (6 + 3 * nq * (smooth_panel(ni, nj) + 2)) + nq * ni * (2 * nk + 4 * nj);
}

/* Planes k0 to k1. `beside`: the planes k0 - 2, k0 - 1, k1 and k1 + 1 as they were, where
 * there are such. */
static void smooth_planes(const Smooth *g, i64 k0, i64 k1, const float *beside, float *scr)
{
    const i64 ni = g->ni, nj = g->nj, nk = g->nk, nq = g->nq, nij = ni * nj, nn = nij * nk;
    const i64 w = smooth_panel(ni, nj), L = SMOOTH_ROW(ni);
    float *f = scr, *ring = scr + 6 * L + 8, *edge = scr + L * (6 + 3 * nq * (w + 2));
#define KEPT(k, m, j) (ring + L * ((j) - j0 + 2 + (w + 2) * ((m) + nq * (((k) + 3) % 3))))
#define EDGE(k, m, z) (edge + ni * ((z) + 2 * ((m) + nq * ((k)-k0))))
    if (!g->P)
        for (i64 i = 0; i < 6 * L; i++)
            f[i] = i < 3 * L ? g->wP : g->sf4 / 6.0f;
    for (i64 j0 = 0; j0 < nj; j0 += w) {
        const i64 j1 = imin(j0 + w, nj);
        for (i64 z = 0; k0 > 0 && z < 2; z++)
            for (i64 m = 0; m < nq; m++)
                for (i64 j = j0; j < j1; j++)
                    memcpy(KEPT(k0 - 2 + z, m, j), beside + ni * j + nij * (m + nq * z), 4 * ni);
        for (i64 k = k0; k < k1; k++) {
            const int kb = which_row(k, nk);
            for (i64 m = 0; m < nq; m++)
                for (i64 z = 0; z < 2; z++) {
                    if (j0 > 0)
                        memcpy(KEPT(k, m, j0 - 2 + z), EDGE(k, m, z), 4 * ni);
                    if (j1 < nj)
                        memcpy(EDGE(k, m, z), g->x + ni * (j1 - 2 + z) + nij * k + nn * m, 4 * ni);
                }
            for (i64 j = j0; j < j1; j++) {
                const int ja = which_row(j, nj);
                float four[4], two[4];
                if (g->P)
                    factors(g, j, k, f, L);
                /* The ends along i have rows of their own, below */
                static const int END[4] = {0, 1, 3, 4};
                for (int e = 0; e < 4; e++) {
                    const i64 i = e < 2 ? e : ni - 4 + e;
                    two[e] = f[i], four[e] = f[3 * L + i];
                    f[i] = f[3 * L + i] = 0.0f;
                }
                for (i64 m = 0; m < nq; m++) {
                    float *y = g->x + ni * j + nij * k + nn * m, *x = KEPT(k, m, j);
                    memcpy(x, y, 4 * ni);
                    x[-2] = x[-1] = x[0];
                    x[ni] = x[ni + 1] = x[ni - 1];
                    const float *a[5], *b[5];
                    for (i64 z = -2; z <= 2; z++) {
                        const i64 jz = j + z, kz = k + z;
                        a[z + 2] = jz < 0 || jz >= nj ? x : z < 0 ? KEPT(k, m, jz) : y + ni * z;
                        b[z + 2] = kz < 0 || kz >= nk ? x
                                   : z < 0            ? KEPT(kz, m, j)
                                   : kz < k1          ? y + nij * z
                                                      : beside + ni * j + nij * (m + nq * (2 + kz - k1));
                    }
                    float ends[4];
                    for (int e = 0; e < 4; e++) {
                        const float *p = x + (e < 2 ? 0 : ni - 5), *r2 = SECOND[END[e]], *r4 = FOURTH[END[e]];
                        const int o = e < 2 ? e - 2 : e - 1; /* of the first of the row in p */
                        float s2 = 0, s4 = 0;
                        for (int z = 0; z < 5; z++)
                            if (o + z >= 0 && o + z < 5)
                                s2 += r2[z] * p[o + z], s4 += r4[z] * p[o + z];
                        ends[e] = two[e] * s2 - four[e] * s4;
                    }
                    if (ja == 2 && kb == 2)
                        smooth_row_inside(ni, x, a, b, f, L, y);
                    else
                        smooth_row_end(ni, x, a, b, f, L, ja, kb, y);
                    for (int e = 0; e < 4; e++)
                        y[e < 2 ? e : ni - 4 + e] += ends[e];
                }
                if (!g->P)
                    for (int e = 0; e < 4; e++) {
                        const i64 i = e < 2 ? e : ni - 4 + e;
                        f[i] = two[e], f[3 * L + i] = four[e];
                    }
            }
        }
    }
#undef KEPT
#undef EDGE
}

/* Smooth nq components x in place. Without P the second-order factor is wP everywhere. */
void smooth(i64 ni, i64 nj, i64 nk, i64 nq, float *x, const float *P, const float *T, float sf4, float wP,
            float wT, float cap, float *scr, float *pool, i64 lpool, i64 npool)
{
    const Smooth g = {ni, nj, nk, nq, x, P, T, sf4, wP, wT, cap};
    const i64 nij = ni * nj, nn = nij * nk, len = smooth_len(ni, nj, nk, nq);
    const i64 most = nn < OMP_MIN || lpool < len ? 1 : imin(omp_get_max_threads(), npool + 1);
    const i64 nt = imax(1, imin(most, nk / 2));
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
#pragma omp for schedule(static)
        for (i64 t = 0; t < nt; t++) {
            const i64 k0 = t * nk / nt, k1 = (t + 1) * nk / nt;
            float *beside = t ? pool + lpool * (t - 1) : scr;
            for (i64 z = 0; z < 4; z++) {
                const i64 k = z < 2 ? k0 - 2 + z : k1 + z - 2;
                for (i64 m = 0; m < nq && k >= 0 && k < nk && nt > 1; m++)
                    memcpy(beside + nij * (m + nq * z), x + nij * k + nn * m, 4 * nij);
            }
        }
#pragma omp for schedule(static)
        for (i64 t = 0; t < nt; t++) {
            float *beside = t ? pool + lpool * (t - 1) : scr, *rest = beside + 4 * nq * nij;
            rest += (64 - (uintptr_t)rest % 64) % 64 / 4;
            smooth_planes(&g, t * nk / nt, (t + 1) * nk / nt, beside, rest);
        }
    }
}
