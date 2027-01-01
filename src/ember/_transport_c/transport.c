/* The linear equations of one transported field, on the nodes of a multi-block grid, and a
 * multigrid cycle on them. Called by _implicit.py through ctypes.
 *
 * The unknowns, the order of the sweeps and the groups of nodes are those of the flow in
 * _implicit_c/implicit.c, where the terms are explained: a place is a node of a block, counted
 * through one block after another, and a node is all the places that a join makes one. Arrays
 * are by place, and every place of a node holds the same. The row of a node on a join is the sum
 * of a part from each of its places, which has only neighbours in the same block. Between blocks,
 * and at both ends, the arrays have a gap as wide as the longest link, of zeros.
 *
 * The balance is of the cells round a node, whose sum of volumes is V. With q a neighbour,
 *
 *   sum_q W_q (f_q - f) + sum_cells v (S + D (f_cell - f)) = 0,   W_q = |m_q| + m_q + K_q
 *
 * m_q is the mass flow from q: for each cell that the two share, half the sum of its two areas
 * across the link, by the mean mass flux of the cell. It is the same with the sign changed seen
 * from q, so what leaves one enters the other. K_q is for diffusion. As no W_q and no D is
 * negative, f can have no extreme that its source does not make.
 *
 * Only the six neighbours along the lines of the mesh have links, where the flow has all 26. Upwind
 * over the diagonals a field is averaged across the flow at each cell that it passes: that is a
 * diffusion of V dy^2 / (4 dx), which grows as the mesh is refined along the flow. And the matrix has
 * to have the links of the balance. One of all 26 is too small for the shortest waves of this, and
 * with flow across the lines of the mesh and little diffusion the steps grow without end.
 *
 * m and K are kept once for each link, from the lower node to the upper, along i, j and k in turn. A
 * link that would leave the block is zero, so loops need not look for the ends, and read from
 * the gap there.
 *
 * Built without -ffast-math: a uniform field has no residual at all as the terms are written.
 */
#include <limits.h>
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_num_threads(void) { return 1; }
static int omp_get_thread_num(void) { return 0; }
static int omp_get_max_threads(void) { return 1; }
#endif

typedef int64_t i64;
#define NOINLINE static __attribute__((noinline))
#define INLINE static inline __attribute__((always_inline))
#define R restrict
#define NH 3 /* links from a node to the next along i, j and k */
enum { REGULAR = 1, FIRST = 2 }; /* kinds of place: off the joins; the first of its node */

/* A coarse level, (D - M) x = b. up: first link of each row to one after it; g: group of each row
 * in the next, or -1; em: link of the next that each link adds to, -1 - group inside one, INT_MIN if
 * dropped; cc: first row of each of the ncc colours, none for a level that one thread does */
typedef struct {
    i64 n, ncc;
    const int *st, *up, *nb, *g, *em, *cc;
    float *M, *D, *Di, *x, *b, *r;
} Level;

/* The finest. shp, p0: nodes each way and first place of each of the nb blocks; N: places;
 * plane: block and index of each of the np planes; kind, g: of each place; held: 1 if the value is
 * set; gst, gp: the first place of each node of a group; em: link of the first coarse level of each
 * link from its lower node; rev: the link the other way. Of the nl lanes of nodes on joins: jst,
 * jp: places; tw, tm, te: place across a cusp or -1, mass flow from it, coarse link; jc: first lane
 * of each of the njc colours */
typedef struct {
    i64 nb, N, np, nl, njc;
    const i64 *shp, *p0;
    const int *plane;
    const unsigned char *kind, *held;
    const int *g, *gst, *gp, *em, *rev, *jst, *jp, *tw, *te, *jc;
    const float *tm;
    float *m, *K, *D, *Di, *b, *x, *r;
    i64 *prog;
} Fine;

INLINE void offsets(const i64 *s, i64 *o)
{
    o[0] = 1;
    o[1] = s[0];
    o[2] = s[0] * s[1];
}

int threads(void) { return omp_get_max_threads(); }

/* ---- what a block gives to the equations ---- */

enum { F0, F1, F2, K0, K1, K2, SINK, SOURCE, NQ }; /* of each cell */
#define C8(a) (((a)[i] + (a)[i + 1] + ((a)[i + ni] + (a)[i + ni + 1])) + ((a)[i + nij] + (a)[i + nij + 1] + ((a)[i + nij + ni] + (a)[i + nij + ni + 1])))

NOINLINE void mass_row(i64 n, i64 ni, i64 nij, const float *R c0, const float *R c1, const float *R c2,
                       const float *R c3, const float *R r, const float *R a, const float *R b, const float *R b2,
                       const float *R c, const float *R d, float Om, float *R f0, float *R f1, float *R f2)
{
    for (i64 i = 0; i < n; i++) {
        const float rc = 0.125f * C8(r), mx = 0.0625f * C8(c1), mr = 0.0625f * C8(c2),
                    mt = 0.0625f * C8(c3) / rc - Om * rc * (0.0625f * C8(c0)); /* half the mean flux */
        const i64 l = 3 * i;
        f0[i] = mx * (a[l] + a[l + 3]) + mr * (a[l + 1] + a[l + 4]) + mt * (a[l + 2] + a[l + 5]);
        f1[i] = mx * (b[l] + b2[l]) + mr * (b[l + 1] + b2[l + 1]) + mt * (b[l + 2] + b2[l + 2]);
        f2[i] = mx * (c[l] + d[l]) + mr * (c[l + 1] + d[l + 1]) + mt * (c[l + 2] + d[l + 2]);
    }
}

/* One plane of cells, with a border of zeros. Ones past the ends are all zero */
NOINLINE void cell_plane(const i64 *s, i64 k, const float *cons, const float *r, const float *Ai, const float *Aj,
                         const float *Ak, float Om, const float *g, const float *vol, const float *gam, const float *S,
                         const float *D, const float *f, int mass, float *q)
{
    const i64 ni = s[0], nj = s[1], nij = ni * nj, nn = nij * s[2], mi = ni - 1, mj = nj - 1, w = ni + 1, size = w * (nj + 1);
    memset(q, 0, sizeof(float) * NQ * size);
    if (k < 0 || k >= s[2] - 1)
        return;
    for (i64 j = 0; j < mj; j++) {
        const i64 p = ni * j + nij * k, c = mi * (j + mj * k), at = 1 + w * (j + 1);
        float *o[NQ];
        for (int v = 0; v < NQ; v++)
            o[v] = q + v * size + at;
        if (mass) {
            const float *R u = cons + p, *R aj = Aj + 3 * mi * (j + nj * k), *R ak = Ak + 3 * c;
            mass_row(mi, ni, nij, u, u + nn, u + 2 * nn, u + 3 * nn, r + p, Ai + 3 * ni * (j + mj * k), aj, aj + 3 * mi,
                     ak, ak + 3 * mi * mj, Om, o[F0], o[F1], o[F2]);
        }
        if (gam)
            for (int d = 0; d < 3; d++)
                for (i64 i = 0; i < mi; i++)
                    o[K0 + d][i] = gam[c + i] * g[3 * (c + i) + d];
        if (S) {
            const float *R a = f + p, *R v = vol + c, *R s0 = S + c, *R d0 = D + c;
            float *R sink = o[SINK], *R src = o[SOURCE];
            for (i64 i = 0; i < mi; i++) {
                sink[i] = v[i] * d0[i];
                src[i] = v[i] * (s0[i] + d0[i] * (0.125f * C8(a)));
            }
        }
    }
}

/* Of the eight cells round node i: A and B are the planes before and after it, and then j and i */
#define A00(v) a[v][i]
#define A10(v) a[v][i + 1]
#define A01(v) a[v][i + w]
#define A11(v) a[v][i + w + 1]
#define B00(v) b[v][i]
#define B10(v) b[v][i + 1]
#define B01(v) b[v][i + w]
#define B11(v) b[v][i + w + 1]

/* Sums over the cells that a node shares with the next along each axis */
NOINLINE void links(i64 n, i64 w, const float *const *a, const float *const *b, i64 N, float *R m)
{
    for (i64 i = 0; i < n; i++)
        m[i] = A10(0) + A11(0) + (B10(0) + B11(0));
    for (i64 i = 0; i < n; i++)
        m[N + i] = A01(1) + A11(1) + (B01(1) + B11(1));
    for (i64 i = 0; i < n; i++)
        m[2 * N + i] = B00(2) + B10(2) + (B01(2) + B11(2));
}

NOINLINE void terms(i64 n, i64 w, const float *const *a, const float *const *b, const float *R f, const float *R rho,
                    const float *R rate, float *R D, float *R rhs)
{
#define ALL(v) ((A00(v) + A10(v) + (A01(v) + A11(v))) + (B00(v) + B10(v) + (B01(v) + B11(v))))
    for (i64 i = 0; i < n; i++) {
        const float sink = ALL(SINK);
        D[i] = sink + rho[i] * rate[i];
        rhs[i] = ALL(SOURCE) - sink * f[i];
    }
#undef ALL
}

/* Numbers of scratch for each thread of `block` */
i64 block_len(i64 ni, i64 nj) { return 2 * NQ * (ni + 1) * (nj + 1) + 32; }

/* Links of a block, and the time term, sink and source of its nodes, to arrays by place from its
 * first on. g: as `cells` of implicit.c has it; gam, S, D: a number a cell, or null for none of
 * them; f: the field; rate: one over the time step of each place, over the places of the node;
 * mass: 0 to leave m alone */
void block(i64 ni, i64 nj, i64 nk, const float *cons, const float *r, const float *Ai, const float *Aj, const float *Ak,
           float Om, const float *g, const float *vol, const float *gam, const float *S, const float *D0, const float *f,
           const float *rate, i64 mass, i64 N, float *m, float *K, float *D, float *b, float *scratch, i64 n_scratch)
{
    const i64 s[3] = {ni, nj, nk}, w = ni + 1, size = w * (nj + 1);
#pragma omp parallel
    {
        float *q = scratch + n_scratch * omp_get_thread_num();
        i64 have[2] = {-9, -9};
#pragma omp for schedule(static)
        for (i64 k = 0; k < nk; k++) {
            const float *at[2][NQ];
            for (i64 c = k - 1; c <= k; c++) {
                const i64 slot = c & 1;
                float *p = q + slot * NQ * size;
                if (have[slot] != c)
                    cell_plane(s, c, cons, r, Ai, Aj, Ak, Om, g, vol, gam, S, D0, f, (int)mass, p);
                have[slot] = c;
                for (int v = 0; v < NQ; v++)
                    at[c - k + 1][v] = p + v * size;
            }
            for (i64 j = 0; j < nj; j++) {
                const i64 p = ni * (j + nj * k);
                const float *a[NQ], *c[NQ];
                for (int v = 0; v < NQ; v++) {
                    a[v] = at[0][v] + w * j;
                    c[v] = at[1][v] + w * j;
                }
                if (mass)
                    links(ni, w, a + F0, c + F0, N, m + p);
                links(ni, w, a + K0, c + K0, N, K + p);
                terms(ni, w, a, c, f + p, cons + p, rate + p, D + p, b + p);
            }
        }
    }
}

/* Links that lie in a join are in two blocks or more, a part in each. The direction of the flow
 * is that of the sum, so each takes an equal share of it. at: link, or -1 - link if the other way */
void share(i64 n, const int *R st, const int *R at, float *R m)
{
#pragma omp parallel for schedule(static)
    for (i64 e = 0; e < n; e++) {
        float sum = 0;
        for (int l = st[e]; l < st[e + 1]; l++)
            sum += at[l] < 0 ? -m[-1 - at[l]] : m[at[l]];
        sum /= st[e + 1] - st[e];
        for (int l = st[e]; l < st[e + 1]; l++)
            m[at[l] < 0 ? -1 - at[l] : at[l]] = at[l] < 0 ? -sum : sum;
    }
}

/* ---- rows of the finest level ---- */

/* Sum of W_q x_q of n places in a row, but for those along i */
NOINLINE void sum_row(const Fine *L, const i64 *s, i64 p, i64 n, const float *x, float *R t)
{
    i64 o[NH];
    offsets(s, o);
    x += p;
    const float *mj = L->m + L->N + p, *mk = mj + L->N, *kj = L->K + L->N + p, *kk = kj + L->N;
    const float *mjl = mj - o[1], *mkl = mk - o[2], *kjl = kj - o[1], *kkl = kk - o[2];
    const float *xjl = x - o[1], *xkl = x - o[2], *xju = x + o[1], *xku = x + o[2];
    for (i64 i = 0; i < n; i++)
        t[i] = (fabsf(mkl[i]) + mkl[i] + kkl[i]) * xkl[i] + (fabsf(mjl[i]) + mjl[i] + kjl[i]) * xjl[i] +
               ((fabsf(mj[i]) - mj[i] + kj[i]) * xju[i] + (fabsf(mk[i]) - mk[i] + kk[i]) * xku[i]);
}

/* Add the sum of W_q to D, and that of W_q (f_q - f) to b */
NOINLINE void start_row(const Fine *L, const i64 *s, i64 p, i64 n, const float *f, float *R D, float *R b)
{
    i64 o[NH];
    offsets(s, o);
    for (int h = 0; h < NH; h++) {
        const float *mu = L->m + h * L->N + p, *ku = L->K + h * L->N + p, *ml = mu - o[h], *kl = ku - o[h];
        const float *f0 = f + p, *fl = f0 - o[h], *fu = f0 + o[h];
        for (i64 i = 0; i < n; i++) {
            const float wl = fabsf(ml[i]) + ml[i] + kl[i], wu = fabsf(mu[i]) - mu[i] + ku[i];
            D[i] += wl + wu;
            b[i] += wl * (fl[i] - f0[i]) + wu * (fu[i] - f0[i]);
        }
    }
}

/* And of those along i */
INLINE float along(const Fine *L, i64 p)
{
    const float *m = L->m + p, *K = L->K + p, *x = L->x + p;
    return (fabsf(m[-1]) + m[-1] + K[-1]) * x[-1] + (fabsf(m[0]) - m[0] + K[0]) * x[1];
}

INLINE i64 block_of(const Fine *L, i64 p)
{
    i64 b = 0;
    while (b + 1 < L->nb && L->p0[b + 1] <= p)
        b++;
    return b;
}

/* The same of a node on a join, from all its places */
INLINE float sum_join(const Fine *L, i64 l)
{
    float t = 0, one;
    for (int e = L->jst[l]; e < L->jst[l + 1]; e++) {
        const i64 p = L->jp[e];
        sum_row(L, L->shp + 3 * block_of(L, p), p, 1, L->x, &one);
        t += one + along(L, p);
    }
    if (L->tw[l] >= 0)
        t += (fabsf(L->tm[l]) + L->tm[l]) * L->x[L->tw[l]];
    return t;
}

#define PLANES(u) _Pragma("omp for schedule(static)") for (i64 u = 0; u < L->np; u++)
#define LANES(l, a, b) _Pragma("omp for schedule(static)") for (i64 l = a; l < b; l++)
#define PLANE(u)                                                                                                       \
    const i64 *s = L->shp + 3 * L->plane[2 * (u)], ni = s[0], nj = s[1],                                               \
              p0 = L->p0[L->plane[2 * (u)]] + ni * nj * L->plane[2 * (u) + 1]
#define MAX_RUN 256 /* places in a row at once */

/* As sum_row, over the neighbours before each place alone */
NOINLINE void sum_before(const Fine *L, const i64 *s, i64 p, i64 n, const float *x, float *R t)
{
    const i64 oj = s[0], ok = s[0] * s[1];
    const float *mj = L->m + L->N + p - oj, *kj = L->K + L->N + p - oj, *xj = x + p - oj;
    const float *mk = L->m + 2 * L->N + p - ok, *kk = L->K + 2 * L->N + p - ok, *xk = x + p - ok;
    for (i64 i = 0; i < n; i++)
        t[i] = (fabsf(mk[i]) + mk[i] + kk[i]) * xk[i] + (fabsf(mj[i]) + mj[i] + kj[i]) * xj[i];
}

/* Solve for the places of a line in turn. Each is c + a times the one before it in the sweep, so
 * that all but this is done for many at once. Places on joins keep what they have. The sweep
 * forwards starts from zero, and what is ahead of it adds nothing */
NOINLINE void line(const Fine *L, const i64 *s, i64 p, i64 ni, int up)
{
    float c[MAX_RUN], a[MAX_RUN];
    for (i64 from = 0; from < ni; from += MAX_RUN) {
        /* Counted from the start of the line, so that the runs are the same either way */
        const i64 i0 = up ? (ni - 1 - from) / MAX_RUN * MAX_RUN : from, n = ni - i0 < MAX_RUN ? ni - i0 : MAX_RUN,
                  q = p + i0;
        const float *m = L->m + q, *K = L->K + q, *b = L->b + q, *Di = L->Di + q;
        const unsigned char *kind = L->kind + q;
        float *x = L->x + q;
        if (up) {
            sum_row(L, s, q, n, L->x, c);
            for (i64 i = 0; i < n; i++) {
                const float wl = fabsf(m[i - 1]) + m[i - 1] + K[i - 1], wu = fabsf(m[i]) - m[i] + K[i];
                const int free = kind[i] & REGULAR;
                a[i] = free ? Di[i] * wu : 0;
                c[i] = free ? Di[i] * (b[i] + c[i] + wl * x[i - 1]) : x[i];
            }
            float y = x[n];
            for (i64 i = n - 1; i >= 0; i--)
                x[i] = y = c[i] + a[i] * y;
        } else {
            sum_before(L, s, q, n, L->x, c);
            for (i64 i = 0; i < n; i++) {
                const float wl = fabsf(m[i - 1]) + m[i - 1] + K[i - 1];
                const int free = kind[i] & REGULAR;
                a[i] = free ? Di[i] * wl : 0;
                c[i] = free ? Di[i] * (b[i] + c[i]) : 0;
            }
            float y = x[-1];
            for (i64 i = 0; i < n; i++)
                x[i] = y = c[i] + a[i] * y;
        }
    }
}

/* All the lines, in order on any number of threads: a line waits for the next one of the plane before */
NOINLINE void sweep_lines(Fine *L, int up)
{
    const i64 np = L->np;
#pragma omp single
    memset(L->prog, 0, 8 * 16 * (np + 1));
    for (i64 v; (v = __atomic_fetch_add(L->prog + 16 * np, 1, __ATOMIC_RELAXED)) < np;) {
        const i64 u = up ? np - 1 - v : v, before = up ? u + 1 : u - 1;
        PLANE(u);
        const int wait = before >= 0 && before < np && L->plane[2 * before] == L->plane[2 * u];
        i64 had = 0;
        for (i64 l = 0; l < nj; l++) {
            const i64 want = l + 2 < nj ? l + 2 : nj;
            for (int n = 0; wait && had < want; n++) {
                had = __atomic_load_n(L->prog + 16 * before, __ATOMIC_ACQUIRE);
                if (n > 20000) {
                    sched_yield();
                    n = 0;
                }
            }
            line(L, s, p0 + ni * (up ? nj - 1 - l : l), ni, up);
            __atomic_store_n(L->prog + 16 * u, l + 1, __ATOMIC_RELEASE);
        }
    }
#pragma omp barrier
}

NOINLINE void sweep_joins(Fine *L, int up)
{
    for (i64 k = 0; k < L->njc; k++) {
        const i64 c = up ? L->njc - 1 - k : k;
        LANES(l, L->jc[c], L->jc[c + 1])
        {
            if (L->jst[l + 1] == L->jst[l])
                continue;
            const i64 p = L->jp[L->jst[l]];
            const float x = L->Di[p] * (L->b[p] + sum_join(L, l));
            for (int e = L->jst[l]; e < L->jst[l + 1]; e++)
                L->x[L->jp[e]] = x;
        }
    }
}

NOINLINE void left_row(i64 n, const float *m, const float *K, const float *b, const float *D, const float *x, float *R r)
{
    for (i64 i = 0; i < n; i++)
        r[i] += (fabsf(m[i - 1]) + m[i - 1] + K[i - 1]) * x[i - 1] + (fabsf(m[i]) - m[i] + K[i]) * x[i + 1] + b[i] - D[i] * x[i];
}

/* What the change so far leaves of b */
NOINLINE void left(Fine *L)
{
    PLANES(u)
    {
        PLANE(u);
        for (i64 j = 0; j < nj; j++) {
            const i64 p = p0 + ni * j;
            sum_row(L, s, p, ni, L->x, L->r + p);
            left_row(ni, L->m + p, L->K + p, L->b + p, L->D + p, L->x + p, L->r + p);
        }
    }
    LANES(l, 0, L->nl) if (L->jst[l + 1] > L->jst[l])
    {
        const i64 p = L->jp[L->jst[l]];
        L->r[p] = L->b[p] + sum_join(L, l) - L->D[p] * L->x[p];
    }
}

/* ---- coarse levels ---- */

INLINE float around(const Level *L, i64 i)
{
    float t = 0;
    for (int k = L->st[i]; k < L->st[i + 1]; k++)
        t += L->M[k] * L->x[L->nb[k]];
    return t;
}
INLINE void relax(Level *L, i64 i) { L->x[i] = L->Di[i] * (L->b[i] + around(L, i)); }
/* The same in a sweep forwards from zero, where the rows ahead add nothing */
INLINE void start(Level *L, i64 i)
{
    float t = L->b[i];
    for (int k = L->st[i]; k < L->up[i]; k++)
        t += L->M[k] * L->x[L->nb[k]];
    L->x[i] = L->Di[i] * t;
}
INLINE void residue(Level *L, i64 i) { L->r[i] = L->b[i] + around(L, i) - L->D[i] * L->x[i]; }
INLINE void back(Level *L, i64 i)
{
    if (L->g[i] >= 0)
        L->x[i] += L[1].x[L->g[i]];
}
#define VISITS 2 /* of each level from the one above, but one of the first */

/* One thread. From zero if so told */
static void cycle(Level *L, i64 nl, int zero)
{
    const i64 n = L->n;
    for (int k = 0; k < (nl == 1 ? 10 : 1); k++) {
        for (i64 i = 0; i < n; i++)
            if (zero && !k)
                start(L, i);
            else
                relax(L, i);
        if (nl == 1)
            for (i64 i = n - 1; i >= 0; i--)
                relax(L, i);
    }
    if (nl == 1)
        return;
    memset(L[1].b, 0, sizeof(float) * L[1].n);
    for (i64 i = 0; i < n; i++) {
        residue(L, i);
        if (L->g[i] >= 0)
            L[1].b[L->g[i]] += L->r[i];
    }
    for (int k = 0; k < VISITS; k++)
        cycle(L + 1, nl - 1, k == 0);
    for (i64 i = 0; i < n; i++)
        back(L, i);
    for (i64 i = n - 1; i >= 0; i--)
        relax(L, i);
}

#define MINE(n) const i64 nt = omp_get_num_threads(), me = omp_get_thread_num(), lo = (n) * me / nt, hi = (n) * (me + 1) / nt

/* All threads, a colour at a time */
static void cycles(Level *L, i64 nl, int zero)
{
    if (nl == 1 || !L->ncc) {
#pragma omp single
        cycle(L, nl, zero);
        return;
    }
    for (i64 c = 0; c < L->ncc; c++)
        LANES(i, L->cc[c], L->cc[c + 1])
        {
            if (zero)
                start(L, i);
            else
                relax(L, i);
        }
    LANES(i, 0, L->n) residue(L, i);
    {
        MINE(L[1].n); /* each thread adds to groups of its own, in the order of the rows */
        memset(L[1].b + lo, 0, sizeof(float) * (hi - lo));
        for (i64 i = 0; i < L->n; i++)
            if (L->g[i] >= lo && L->g[i] < hi)
                L[1].b[L->g[i]] += L->r[i];
    }
#pragma omp barrier
    for (int k = 0; k < VISITS; k++)
        cycles(L + 1, nl - 1, k == 0);
    LANES(i, 0, L->n) back(L, i);
    for (i64 c = L->ncc - 1; c >= 0; c--)
        LANES(i, L->cc[c], L->cc[c + 1]) relax(L, i);
}

static void invert(Level *L, i64 a, i64 b)
{
    for (i64 i = a; i < b; i++)
        L->Di[i] = L->D[i] > 0 ? 1 / L->D[i] : 0;
}

/* The first coarse level, from the finest. What a place adds is all to the row of its group */
static void first(const Fine *L, Level *C)
{
    MINE(C->n);
    memset(C->D + lo, 0, sizeof(float) * (hi - lo));
    memset(C->M + C->st[lo], 0, sizeof(float) * (C->st[hi] - C->st[lo]));
    for (i64 b = 0; b < L->nb; b++) {
        const i64 *s = L->shp + 3 * b, p1 = L->p0[b] + s[0] * s[1] * s[2];
        i64 o[NH];
        offsets(s, o);
        for (i64 p = L->p0[b]; p < p1; p++) {
            const int I = L->g[p];
            if (I < lo || I >= hi || L->held[p])
                continue;
            if (L->kind[p] & FIRST)
                C->D[I] += L->D[p];
            for (int h = 0; h < NH; h++) {
                const i64 up = h * L->N + p, low = up - o[h];
                /* A node that is held does not change, and so has no part in the coarse levels */
                const int eu = L->held[p + o[h]] ? INT_MIN : L->em[up], el = L->held[p - o[h]] ? INT_MIN : L->em[low];
                const float wu = fabsf(L->m[up]) - L->m[up] + L->K[up], wl = fabsf(L->m[low]) + L->m[low] + L->K[low];
                if (eu >= 0)
                    C->M[eu] += wu;
                else if (eu != INT_MIN)
                    C->D[I] -= wu;
                if (el >= 0)
                    C->M[L->rev[el]] += wl;
                else if (el != INT_MIN)
                    C->D[I] -= wl;
            }
        }
    }
    for (i64 l = 0; l < L->nl; l++) {
        if (L->tw[l] < 0 || L->held[L->tw[l]] || L->held[L->jp[L->jst[l]]])
            continue;
        const int I = L->g[L->jp[L->jst[l]]], e = L->te[l];
        const float w = fabsf(L->tm[l]) + L->tm[l];
        if (I < lo || I >= hi || e == INT_MIN)
            continue;
        if (e >= 0)
            C->M[e] += w;
        else
            C->D[I] -= w;
    }
    invert(C, lo, hi);
#pragma omp barrier
}

static void coarser(const Level *A, Level *B)
{
    MINE(B->n);
    memset(B->D + lo, 0, sizeof(float) * (hi - lo));
    memset(B->M + B->st[lo], 0, sizeof(float) * (B->st[hi] - B->st[lo]));
    for (i64 i = 0; i < A->n; i++) {
        const int I = A->g[i];
        if (I < lo || I >= hi)
            continue;
        B->D[I] += A->D[i];
        for (int k = A->st[i]; k < A->st[i + 1]; k++) {
            const int e = A->em[k];
            if (e >= 0)
                B->M[e] += A->M[k];
            else if (e != INT_MIN)
                B->D[I] -= A->M[k];
        }
    }
    invert(B, lo, hi);
#pragma omp barrier
}

/* Link of the coarse level that each link of the finest adds to, as `Fine` has em, and te for
 * those across a cusp. Returns how many were not found */
i64 entries(const Fine *L, const Level *C, int *em, int *te)
{
    i64 lost = 0;
#define FIND(e, I, J)                                                                                                  \
    if ((I) >= 0 && (J) >= 0) {                                                                                        \
        if ((I) == (J))                                                                                                \
            e = -1 - (I);                                                                                              \
        else {                                                                                                         \
            int k = C->st[I];                                                                                          \
            while (k < C->st[(I) + 1] && C->nb[k] != (J))                                                              \
                k++;                                                                                                   \
            if (k < C->st[(I) + 1])                                                                                    \
                e = k;                                                                                                 \
            else                                                                                                       \
                lost++;                                                                                                \
        }                                                                                                              \
    }
#pragma omp parallel for schedule(static)
    for (i64 e = 0; e < NH * L->N; e++)
        em[e] = INT_MIN;
#pragma omp parallel for schedule(static) reduction(+ : lost)
    for (i64 u = 0; u < L->np; u++) {
        PLANE(u);
        const i64 k = L->plane[2 * u + 1];
        i64 o[NH];
        offsets(s, o);
        for (int h = 0; h < NH; h++) {
            const i64 ahead[NH] = {h == 0, h == 1, h == 2};
            if (k + ahead[2] >= s[2])
                continue;
            for (i64 j = 0; j < nj - ahead[1]; j++)
                for (i64 i = 0; i < ni - ahead[0]; i++) {
                    const i64 p = p0 + i + ni * j;
                    const int I = L->g[p], J = L->g[p + o[h]];
                    FIND(em[h * L->N + p], I, J)
                }
        }
    }
    for (i64 l = 0; l < L->nl; l++) {
        te[l] = INT_MIN;
        if (L->tw[l] >= 0) {
            const int I = L->g[L->jp[L->jst[l]]], J = L->g[L->tw[l]];
            FIND(te[l], I, J)
        }
    }
    return lost;
}

/* The first link of each row to one after it, where they are in order */
void ahead(i64 n, const int *R st, const int *R nb, int *R up)
{
    for (i64 i = 0; i < n; i++) {
        int k = st[i];
        while (k < st[i + 1] && nb[k] < i)
            k++;
        up[i] = k;
    }
}

/* The way back along each link of a level. Returns how many have none */
i64 reverse(i64 n, const int *R st, const int *R nb, int *R rev)
{
    i64 lost = 0;
#pragma omp parallel for schedule(static) reduction(+ : lost)
    for (i64 i = 0; i < n; i++)
        for (int k = st[i]; k < st[i + 1]; k++) {
            int q = st[nb[k]];
            while (q < st[nb[k] + 1] && nb[q] != i)
                q++;
            lost += q == st[nb[k] + 1];
            rev[k] = q;
        }
    return lost;
}

/* ---- the matrix and its solution ---- */

/* Finish the rows that `block` began, for a field f by place, and make nl coarse levels. These only
 * help to solve for the change, so they may be of a flow from some steps before */
void build(Fine *L, Level *C, i64 nl, const float *f)
{
#pragma omp parallel
    {
        PLANES(u)
        {
            PLANE(u);
            for (i64 j = 0; j < nj; j++)
                start_row(L, s, p0 + ni * j, ni, f, L->D + p0 + ni * j, L->b + p0 + ni * j);
        }
        LANES(l, 0, L->nl)
        {
            float D = 0, b = 0;
            for (int e = L->jst[l]; e < L->jst[l + 1]; e++) {
                D += L->D[L->jp[e]];
                b += L->b[L->jp[e]];
            }
            if (L->tw[l] >= 0) {
                const float w = fabsf(L->tm[l]) + L->tm[l];
                D += w;
                b += w * (f[L->tw[l]] - f[L->jp[L->jst[l]]]);
            }
            for (int e = L->jst[l]; e < L->jst[l + 1]; e++) {
                L->D[L->jp[e]] = D;
                L->b[L->jp[e]] = b;
            }
        }
        LANES(p, 0, L->N) L->Di[p] = L->held[p] || !(L->D[p] > 0) ? 0 : 1 / L->D[p];
        if (nl)
            first(L, C);
        for (i64 v = 0; v + 1 < nl; v++)
            coarser(C + v, C + v + 1);
    }
}

/* Add to f the change x of every node, by n cycles on the same equations: a sweep forwards, the
 * coarse levels and a sweep back. With no coarse levels, the two sweeps. Each cycle starts from zero
 * with what the one before it left in b. Returns the sum of the squares of the changes */
double step(Fine *L, Level *C, i64 nl, i64 n, float *f)
{
    double size = 0;
#pragma omp parallel
    for (i64 v = 0; v < n; v++) {
        if (v) {
            left(L);
            LANES(p, 0, L->N) L->b[p] = L->r[p];
        }
        LANES(p, 0, L->N) L->x[p] = 0;
        sweep_lines(L, 0);
        sweep_joins(L, 0);
        if (nl) {
            left(L);
            LANES(I, 0, C->n)
            {
                float sum = 0;
                for (int e = L->gst[I]; e < L->gst[I + 1]; e++)
                    sum += L->held[L->gp[e]] ? 0 : L->r[L->gp[e]];
                C->b[I] = sum;
            }
            cycles(C, nl, 1);
            LANES(p, 0, L->N) if (L->g[p] >= 0 && !L->held[p]) L->x[p] += C->x[L->g[p]];
        }
        sweep_joins(L, 1);
        sweep_lines(L, 1);
#pragma omp for reduction(+ : size) schedule(static)
        for (i64 p = 0; p < L->N; p++) {
            f[p] += L->x[p];
            size += (double)L->x[p] * L->x[p];
        }
    }
    return size;
}
