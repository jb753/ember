/* Values and gradients at the cells of a block, from those at its nodes. Called by _cells.py
 * through ctypes. No solver uses it.
 *
 * All indices are from 0 and arrays are in Fortran order, components last, but for the areas,
 * which have them first and point up the grid lines.
 *
 * The gradient in a cell is the sum over its faces of the mean of their corners times the area,
 * by Gauss, less the mean f of the cell over the same faces:
 *
 *   grad f = 1/vol sum (f_face - f) dA = 1/(2 vol) sum_ijk (f_high - f_low) (dA_high + dA_low)
 *
 * as f is the mean of any two faces that are opposite. The second has only differences of f, so
 * is exactly zero for a uniform field and loses little to rounding on a large mean. Without f the
 * part along r would need a correction, since the areas of a cell sum to vol / r along it.
 *
 * Built without -ffast-math, which would be free to sum the corners in another order.
 */
#include <math.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef int64_t i64;
#define NOINLINE static __attribute__((noinline))
#define INLINE static inline __attribute__((always_inline))
#define OMP_MIN 4096 /* fewest cells to share among threads */
#define RUN 64       /* cells along i at a time */
#define R restrict

/* Sum over the corners of cell i, from the four rows of nodes along it */
#define SUM8(a, b, c, d) (((a)[i] + (a)[i + 1] + ((b)[i] + (b)[i + 1])) + ((c)[i] + (c)[i + 1] + ((d)[i] + (d)[i + 1])))

INLINE i64 imin(i64 a, i64 b) { return a < b ? a : b; }

NOINLINE void average_row(i64 n, const float *R a, const float *R b, const float *R c, const float *R d, float *R out)
{
    for (i64 i = 0; i < n; i++)
        out[i] = 0.125f * SUM8(a, b, c, d);
}

/* Mean of the corners of each cell */
void average(i64 ni, i64 nj, i64 nk, const float *x, float *out)
{
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nij = ni * nj;
#pragma omp parallel for schedule(static) if (nci * ncj * nck >= OMP_MIN)
    for (i64 k = 0; k < nck; k++)
        for (i64 j = 0; j < ncj; j++) {
            const float *p = x + ni * j + nij * k;
            average_row(nci, p, p + ni, p + nij, p + nij + ni, out + nci * (j + ncj * k));
        }
}

NOINLINE void energy_row(i64 n, i64 ni, i64 nij, const float *R rho, const float *R u, const float *R r,
                         const float *R m0, const float *R m1, const float *R m2, const float *R m3, float *R out)
{
#define EIGHT(f) f(i) + f(i + 1) + (f(i + ni) + f(i + ni + 1)) + (f(i + nij) + f(i + nij + 1) + (f(i + nij + ni) + f(i + nij + ni + 1)))
#define RHOU(l) rho[l] * u[l]
#define RAD(l) r[l]
    for (i64 i = 0; i < n; i++) {
        const float w = m3[i] / (0.125f * (EIGHT(RAD)));
        out[i] = 0.125f * (EIGHT(RHOU)) + 0.5f * (m1[i] * m1[i] + m2[i] * m2[i] + w * w) / m0[i];
    }
}

NOINLINE void internal_row(i64 n, i64 nn, const float *R c, const float *R r, float *R u)
{
    const float *c1 = c + nn, *c2 = c1 + nn, *c3 = c2 + nn, *c4 = c3 + nn;
    for (i64 i = 0; i < n; i++) {
        const float v = 1 / c[i], x = c1[i] * v, y = c2[i] * v, z = c3[i] * v / r[i];
        u[i] = c4[i] * v - 0.5f * (x * x + y * y + z * z);
    }
}

/* Internal energy per mass from the conserved variables, at n points */
void internal(i64 n, const float *cons, const float *r, float *u)
{
#pragma omp parallel for schedule(static) if (n >= OMP_MIN)
    for (i64 at = 0; at < n; at += 1024)
        internal_row(n - at < 1024 ? n - at : 1024, n, cons + at, r + at, u + at);
}

/* Conserved variables of the cells. Density and momenta are the mean of the corners. So is the
 * internal energy per volume, to which the kinetic energy of those means is added. */
void flow(i64 ni, i64 nj, i64 nk, const float *cons, const float *u, const float *r, float *out)
{
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nij = ni * nj, nn = nij * nk, nc = nci * ncj * nck;
#pragma omp parallel for schedule(static) if (nc >= OMP_MIN)
    for (i64 k = 0; k < nck; k++)
        for (i64 j = 0; j < ncj; j++) {
            const i64 at = ni * j + nij * k;
            float *o = out + nci * (j + ncj * k);
            for (int m = 0; m < 4; m++) {
                const float *p = cons + m * nn + at;
                average_row(nci, p, p + ni, p + nij, p + nij + ni, o + m * nc);
            }
            energy_row(nci, ni, nij, cons + at, u + at, r + at, o, o + nc, o + 2 * nc, o + 3 * nc, o + 4 * nc);
        }
}

/* Mean change of a field across cell i along i, j and k, from the four rows of nodes along it */
#define ALONG_I(a, b, c, d) (0.25f * (((a)[i + 1] - (a)[i]) + ((b)[i + 1] - (b)[i]) + (((c)[i + 1] - (c)[i]) + ((d)[i + 1] - (d)[i]))))
#define ALONG_J(a, b, c, d) (0.25f * (((b)[i] - (a)[i]) + ((b)[i + 1] - (a)[i + 1]) + (((d)[i] - (c)[i]) + ((d)[i + 1] - (c)[i + 1]))))
#define ALONG_K(a, b, c, d) ALONG_J(a, c, b, d)

/* The areas round a row of cells: along i, and at each side along j and k */
typedef struct {
    const float *vol, *i, *j0, *j1, *k0, *k1;
} Faces;

INLINE Faces faces(i64 ni, i64 nj, i64 j, i64 k, const float *vol, const float *dAi, const float *dAj, const float *dAk)
{
    const i64 nci = ni - 1, ncj = nj - 1;
    const float *aj = dAj + 3 * nci * (j + nj * k), *ak = dAk + 3 * nci * (j + ncj * k);
    return (Faces){vol + nci * (j + ncj * k), dAi + 3 * ni * (j + ncj * k), aj, aj + 3 * nci, ak, ak + 3 * nci * ncj};
}

NOINLINE void gradient_row(i64 n, const Faces *A, float scale, const float *R a, const float *R b, const float *R c,
                           const float *R d, float *R gx, float *R gr, float *R gt)
{
    const float *R vol = A->vol, *R Ai = A->i, *R J0 = A->j0, *R J1 = A->j1, *R K0 = A->k0, *R K1 = A->k1;
    for (i64 i = 0; i < n; i++) {
        const float h = 0.5f * scale / vol[i];
        const float fi = h * ALONG_I(a, b, c, d), fj = h * ALONG_J(a, b, c, d), fk = h * ALONG_K(a, b, c, d);
#define PART(x) (fi * (Ai[3 * i + x] + Ai[3 * i + 3 + x]) + fj * (J0[3 * i + x] + J1[3 * i + x]) + fk * (K0[3 * i + x] + K1[3 * i + x]))
        gx[i] = PART(0);
        gr[i] = PART(1);
        gt[i] = PART(2);
#undef PART
    }
}

/* Gradient (d/dx, d/dr, d/(r dt)) of the nodal field f in each cell, times scale */
void gradient(i64 ni, i64 nj, i64 nk, const float *f, const float *vol, const float *dAi, const float *dAj,
              const float *dAk, float scale, float *out)
{
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nij = ni * nj, nc = nci * ncj * nck;
#pragma omp parallel for schedule(static) if (nc >= OMP_MIN)
    for (i64 k = 0; k < nck; k++)
        for (i64 j = 0; j < ncj; j++) {
            const float *p = f + ni * j + nij * k;
            float *o = out + nci * (j + ncj * k);
            const Faces A = faces(ni, nj, j, k, vol, dAi, dAj, dAk);
            gradient_row(nci, &A, scale, p, p + ni, p + nij, p + nij + ni, o, o + nc, o + 2 * nc);
        }
}

enum { VX, VR, VT, RADIUS, NV };
typedef float Row[NV][RUN + 1];

/* Velocity and radius of a run of n nodes */
NOINLINE void velocity_row(i64 n, i64 nn, const float *R cons, const float *R r, Row out)
{
    for (i64 i = 0; i < n; i++) {
        const float v = 1.0f / cons[i];
        out[VX][i] = v * cons[i + nn];
        out[VR][i] = v * cons[i + 2 * nn];
        out[VT][i] = v * cons[i + 3 * nn] / r[i];
        out[RADIUS][i] = r[i];
    }
}

/* From the rows of nodes along a run of n cells. cx, cr and ct are for the vorticity and rate
 * for the magnitude of the strain rate. */
NOINLINE void rates_row(i64 n, const Faces *A, float scale, const Row a, const Row b, const Row c, const Row d,
                        float *R cx, float *R cr, float *R ct, float *R rate)
{
    const float *R vol = A->vol, *R Ai = A->i, *R J0 = A->j0, *R J1 = A->j1, *R K0 = A->k0, *R K1 = A->k1;
    for (i64 i = 0; i < n; i++) {
        const float h = 0.5f * scale / vol[i];
        float D[3][3], S[3][3], G[3][3];
#pragma GCC unroll 3
        for (int m = 0; m < 3; m++) {
            D[m][0] = h * ALONG_I(a[m], b[m], c[m], d[m]);
            D[m][1] = h * ALONG_J(a[m], b[m], c[m], d[m]);
            D[m][2] = h * ALONG_K(a[m], b[m], c[m], d[m]);
        }
#pragma GCC unroll 3
        for (int x = 0; x < 3; x++) {
            S[0][x] = Ai[3 * i + x] + Ai[3 * i + 3 + x];
            S[1][x] = J0[3 * i + x] + J1[3 * i + x];
            S[2][x] = K0[3 * i + x] + K1[3 * i + x];
        }
#pragma GCC unroll 3
        for (int m = 0; m < 3; m++)
#pragma GCC unroll 3
            for (int x = 0; x < 3; x++)
                G[m][x] = D[m][0] * S[0][x] + D[m][1] * S[1][x] + D[m][2] * S[2][x];
        const float q = scale / SUM8(a[RADIUS], b[RADIUS], c[RADIUS], d[RADIUS]);
        const float turn = q * SUM8(a[VT], b[VT], c[VT], d[VT]), spread = q * SUM8(a[VR], b[VR], c[VR], d[VR]);
        cx[i] = G[VT][1] + turn - G[VR][2];
        cr[i] = G[VX][2] - G[VT][0];
        ct[i] = G[VR][0] - G[VX][1];
        const float xx = G[VX][0], rr = G[VR][1], tt = G[VT][2] + spread;
        const float xr = G[VX][1] + G[VR][0], xt = G[VX][2] + G[VT][0], rt = G[VR][2] + G[VT][1] - turn;
        rate[i] = sqrtf(2.0f * (xx * xx + rr * rr + tt * tt) + xr * xr + xt * xt + rt * rt);
    }
}

/* Vorticity and the magnitude of the strain rate, sqrt(2 S:S), in each cell, times scale. Either
 * may be null. */
void rates(i64 ni, i64 nj, i64 nk, const float *cons, const float *r, const float *vol, const float *dAi,
           const float *dAj, const float *dAk, float scale, float *curl, float *rate)
{
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nij = ni * nj, nn = nij * nk, nc = nci * ncj * nck;
#pragma omp parallel for schedule(static) if (nc >= OMP_MIN)
    for (i64 k = 0; k < nck; k++) {
        Row rows[2][2];
        float none[4][RUN];
        for (i64 i0 = 0; i0 < nci; i0 += RUN) {
            const i64 n = imin(RUN, nci - i0);
#define LOAD(j, l) velocity_row(n + 1, nn, cons + i0 + ni * (j) + nij * (k + (l)), r + i0 + ni * (j) + nij * (k + (l)), rows[(j) & 1][l])
            LOAD(0, 0);
            LOAD(0, 1);
            for (i64 j = 0; j < ncj; j++) {
                LOAD(j + 1, 0);
                LOAD(j + 1, 1);
                Row *low = rows[j & 1], *high = rows[!(j & 1)];
                Faces A = faces(ni, nj, j, k, vol, dAi, dAj, dAk);
                A.vol += i0, A.i += 3 * i0, A.j0 += 3 * i0, A.j1 += 3 * i0, A.k0 += 3 * i0, A.k1 += 3 * i0;
                const i64 at = i0 + nci * (j + ncj * k);
                float *w = curl ? curl + at : none[0];
                const i64 step = curl ? nc : RUN;
                rates_row(n, &A, scale, low[0], high[0], low[1], high[1], w, w + step, w + 2 * step, rate ? rate + at : none[3]);
            }
        }
    }
}
