/* Values and gradients at the cells of a block, from those at its nodes. Called by _cells.py
 * through ctypes. Of the solvers only the implicit one uses it, for the model of Spalart and
 * Allmaras at the end.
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
#include <string.h>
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

/* ---- The model of Spalart and Allmaras, in the units of the block. Its field N comes in others,
 * in which one is `unit` of those here. */

#define KAPPA 0.41f
#define SIGMA (2.0f / 3.0f)
#define CB1 0.1355f
#define CB2 0.622f
#define CW1 (CB1 / (KAPPA * KAPPA) + (1 + CB2) / SIGMA)
#define CW2 0.3f
#define CV1 7.1f
#define CV1_3 (CV1 * CV1 * CV1)
#define CW3_6 64.0f

INLINE float fmaxi(float a, float b) { return a > b ? a : b; }

/* Turbulent viscosity over that of the field, from N / nu */
INLINE float fv1(float x) { return x * x * x / (x * x * x + CV1_3); }

/* x^(-1/6) for x > 0, from a guess by its exponent and steps of Newton to rounding */
INLINE float root6(float x)
{
    int32_t e;
    memcpy(&e, &x, 4);
    e = 1242471424 - e / 6;
    float y;
    memcpy(&y, &e, 4);
#pragma GCC unroll 4
    for (int m = 0; m < 4; m++) {
        const float y3 = y * y * y;
        y *= (7.0f - x * y3 * y3) * (1.0f / 6.0f);
    }
    return y;
}

/* Viscosity mu + rho N over sigma and turbulent viscosity, each times a scale, or left out if null */
void spalart_visc(i64 ni, i64 nj, i64 nk, const float *rho, const float *mu, const float *lam, const float *field,
                  float unit, float scale_G, float *G, float scale_mut, float *mut)
{
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nij = ni * nj;
#pragma omp parallel for schedule(static) if (nci * ncj * nck >= OMP_MIN)
    for (i64 k = 0; k < nck; k++)
        for (i64 j = 0; j < ncj; j++)
            for (i64 i0 = 0; i0 < nci; i0 += RUN) {
                const i64 n = imin(RUN, nci - i0), at = i0 + ni * j + nij * k, cell = i0 + nci * (j + ncj * k);
                const float *const x[4] = {rho + at, mu + at, lam + at, field + at};
                float q[4][RUN];
                for (int m = 0; m < 4; m++)
                    average_row(n, x[m], x[m] + ni, x[m] + nij, x[m] + nij + ni, q[m]);
                for (i64 i = 0; i < n; i++)
                    q[3][i] = q[0][i] * unit * fmaxi(q[3][i], 0);
                if (G)
                    for (i64 i = 0; i < n; i++)
                        G[cell + i] = scale_G / SIGMA * (q[1][i] + q[3][i]);
                if (mut)
                    for (i64 i = 0; i < n; i++)
                        mut[cell + i] = scale_mut * (1 - q[2][i]) * q[3][i] * fv1(q[3][i] / q[1][i]);
            }
}

/* What the source of a run of cells is from: means, the vorticity, the gradients of N and the
 * density, and the friction velocity of any wall they are on */
typedef struct {
    float rho[RUN], mu[RUN], lam[RUN], dist[RUN], N[RUN], curl[3][RUN], rate[RUN], dN[3][RUN], drho[3][RUN], u_tau[RUN];
} Terms;

NOINLINE void spalart_row(i64 n, const Terms *R t, float scale_S, float scale_D, float *R S, float *R D)
{
    for (i64 i = 0; i < n; i++) {
        const float rho = t->rho[i], nu = t->mu[i] / rho, N = fmaxi(t->N[i], 0), d = t->dist[i];
        const float cx = t->curl[0][i], cr = t->curl[1][i], ct = t->curl[2][i];
        const float curl = sqrtf(cx * cx + cr * cr + ct * ct), id2 = 1 / fmaxi(d * d, 1e-30f);
        const float ikd2 = id2 / (KAPPA * KAPPA);

        /* The vorticity of the model, and its rate with N. Both sides of every choice are found
         * first, without which the loop is not vectorised */
        const float x = N / nu, f = fv1(x), below = 1 / (1 + x * f), fv2 = 1 - x * below;
        const float bend = 3 * x * f * (1 - f);
        const float inner = curl + N * ikd2 * fv2, wall = t->u_tau[i] * sqrtf(ikd2), least = 0.3f * curl;
        const float s = wall > 0 ? wall : inner;
        const float w = s > least ? s : least;
        const float rise = ikd2 * (fv2 - x * (1 - bend) * below * below);
        const float off = wall > 0 ? 0 : rise, dw = s < least ? 0 : off;

        /* The bound on r comes first where there is no vorticity */
        const float r = N * ikd2 / fmaxi(w, 0.1f * N * ikd2 + 1e-30f), r3 = r * r * r, r6 = r3 * r3;
        const float g = r + CW2 * (r6 - r), g3 = g * g * g, g6 = g3 * g3;
        const float fw = g * root6((g6 + CW3_6) * (1 / (1 + CW3_6)));
        /* Relative change of fw with that of N */
        const float with = 1 - dw * N / fmaxi(w, 1e-30f), free = r < 9.99f ? with : 0;
        const float steep = (r + CW2 * (6 * r6 - r)) / ((g6 * (1 / CW3_6) + 1) * fmaxi(g, 1e-30f)) * free;

        const float gain = rho * (1 - t->lam[i]) * CB1, make = gain * w, use = rho * CW1 * fw * N * id2;
        float same = 0, cross = 0;
#pragma GCC unroll 3
        for (int m = 0; m < 3; m++) {
            same += t->dN[m][i] * t->dN[m][i];
            cross += t->dN[m][i] * t->drho[m][i];
        }
        /* The last is as the diffusivity has the density in it */
        S[i] = scale_S * ((make - use) * N + (CB2 * rho * same - (nu + N) * cross) * (1 / SIGMA));
        D[i] = scale_D * fmaxi((2 + steep) * use - make - gain * dw * N, 0);
    }
}

/* Friction velocity over nu at a cell with a wall on a face of area dA, no less than what it has */
INLINE void friction(float yplus, const float *R dA, float vol, float *R out)
{
    const float area = sqrtf(dA[0] * dA[0] + dA[1] * dA[1] + dA[2] * dA[2]);
    *out = fmaxi(*out, yplus * area / vol);
}

/* The same for a run of n cells from i0, zero for those on no wall. Returns whether any is. y is y+
 * at the first nodes off the walls at each end along i, j and k, and zero if there is none. */
INLINE int friction_row(i64 n, i64 i0, i64 j, i64 k, i64 nci, i64 ncj, i64 nck, const float *const *y, const Faces *A, float *R out)
{
    for (i64 i = 0; i < n; i++)
        out[i] = 0;
    if (i0 == 0)
        friction(y[0][j + ncj * k], A->i, A->vol[0], out);
    if (i0 + n == nci)
        friction(y[1][j + ncj * k], A->i + 3 * n, A->vol[n - 1], out + n - 1);
    const float *const at[4] = {j == 0 ? y[2] + i0 + nci * k : 0, j == ncj - 1 ? y[3] + i0 + nci * k : 0,
                                k == 0 ? y[4] + i0 + nci * j : 0, k == nck - 1 ? y[5] + i0 + nci * j : 0};
    const float *const dA[4] = {A->j0, A->j1, A->k0, A->k1};
    for (int m = 0; m < 4; m++)
        if (at[m])
            for (i64 i = 0; i < n; i++)
                friction(at[m][i], dA[m] + 3 * i, A->vol[i], out + i);
    int any = 0;
    for (i64 i = 0; i < n; i++)
        any |= out[i] > 0;
    return any;
}

/* Turbulent viscosity of cells on walls, by which their stress is that on the wall. The flow slips
 * on wall nodes, so their strain rate is too low for the viscosity of the model. The stress on the
 * next faces, a mean of two cells, was then right only if that of the next cells was too high. It
 * is limited, for where the flow separates, to a part of what it has at the far side of the cell. */
#define WALL_MOST 10.0f
void spalart_wall(i64 ni, i64 nj, i64 nk, const float *cons, const float *r, const float *mu, const float *lam,
                  const float *dist, const float *vol, const float *dAi, const float *dAj, const float *dAk,
                  const float *yi0, const float *yi1, const float *yj0, const float *yj1, const float *yk0,
                  const float *yk1, float scale_mut, float *mut)
{
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nij = ni * nj, nn = nij * nk;
    const float *const y[6] = {yi0, yi1, yj0, yj1, yk0, yk1};
#pragma omp parallel for schedule(static) if (nci * ncj * nck >= OMP_MIN)
    for (i64 k = 0; k < nck; k++)
        for (i64 j = 0; j < ncj; j++)
            for (i64 i0 = 0; i0 < nci; i0 += RUN) {
                const i64 n = imin(RUN, nci - i0), at = i0 + ni * j + nij * k, cell = i0 + nci * (j + ncj * k);
                Faces A = faces(ni, nj, j, k, vol, dAi, dAj, dAk);
                A.vol += i0, A.i += 3 * i0, A.j0 += 3 * i0, A.j1 += 3 * i0, A.k0 += 3 * i0, A.k1 += 3 * i0;
                float slope[RUN], q[4][RUN], none[3][RUN], rate[RUN];
                if (!friction_row(n, i0, j, k, nci, ncj, nck, y, &A, slope))
                    continue;
                const float *const x[4] = {cons + at, mu + at, lam + at, dist + at};
                for (int m = 0; m < 4; m++)
                    average_row(n, x[m], x[m] + ni, x[m] + nij, x[m] + nij + ni, q[m]);
                Row rows[2][2];
                for (int b = 0; b < 2; b++)
                    for (int c = 0; c < 2; c++)
                        velocity_row(n + 1, nn, cons + at + ni * b + nij * c, r + at + ni * b + nij * c, rows[b][c]);
                rates_row(n, &A, 1, rows[0][0], rows[1][0], rows[0][1], rows[1][1], none[0], none[1], none[2], rate);
                for (i64 i = 0; i < n; i++) {
                    if (slope[i] <= 0)
                        continue;
                    const float u_tau = slope[i] * q[1][i] / q[0][i];
                    const float most = WALL_MOST * (q[1][i] + KAPPA * q[0][i] * u_tau * 2 * q[3][i]);
                    const float want = q[0][i] * u_tau * u_tau / fmaxi(rate[i], 1e-30f) - q[1][i];
                    mut[cell + i] = scale_mut * (1 - q[2][i]) * fmaxi(want < most ? want : most, 0);
                }
            }
}

/* Source of the field and the rate at which it falls as the field rises, each times a scale. y+ is
 * that of the first nodes off the walls at each end along i, j and k, and zero if there is none. */
void spalart(i64 ni, i64 nj, i64 nk, const float *cons, const float *r, const float *mu, const float *lam,
             const float *dist, const float *field, const float *vol, const float *dAi, const float *dAj,
             const float *dAk, const float *yi0, const float *yi1, const float *yj0, const float *yj1, const float *yk0,
             const float *yk1, float unit, float scale_S, float scale_D, float *S, float *D)
{
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nij = ni * nj, nn = nij * nk, nc = nci * ncj * nck;
    const float *const y[6] = {yi0, yi1, yj0, yj1, yk0, yk1};
#pragma omp parallel for schedule(static) if (nc >= OMP_MIN)
    for (i64 k = 0; k < nck; k++) {
        Row rows[2][2];
        Terms t;
        for (i64 i0 = 0; i0 < nci; i0 += RUN) {
            const i64 n = imin(RUN, nci - i0);
            LOAD(0, 0);
            LOAD(0, 1);
            for (i64 j = 0; j < ncj; j++) {
                LOAD(j + 1, 0);
                LOAD(j + 1, 1);
                Row *low = rows[j & 1], *high = rows[!(j & 1)];
                Faces A = faces(ni, nj, j, k, vol, dAi, dAj, dAk);
                A.vol += i0, A.i += 3 * i0, A.j0 += 3 * i0, A.j1 += 3 * i0, A.k0 += 3 * i0, A.k1 += 3 * i0;
                const i64 at = i0 + ni * j + nij * k, cell = i0 + nci * (j + ncj * k);
#define CORNERS(x) (x) + at, (x) + at + ni, (x) + at + nij, (x) + at + nij + ni
                rates_row(n, &A, 1, low[0], high[0], low[1], high[1], t.curl[0], t.curl[1], t.curl[2], t.rate);
                average_row(n, CORNERS(cons), t.rho);
                average_row(n, CORNERS(mu), t.mu);
                average_row(n, CORNERS(lam), t.lam);
                average_row(n, CORNERS(dist), t.dist);
                average_row(n, CORNERS(field), t.N);
                gradient_row(n, &A, unit, CORNERS(field), t.dN[0], t.dN[1], t.dN[2]);
                gradient_row(n, &A, 1, CORNERS(cons), t.drho[0], t.drho[1], t.drho[2]);
#undef CORNERS
                friction_row(n, i0, j, k, nci, ncj, nck, y, &A, t.u_tau);
                for (i64 i = 0; i < n; i++) {
                    t.N[i] *= unit;
                    t.u_tau[i] *= t.mu[i] / t.rho[i];
                }
                spalart_row(n, &t, scale_S, scale_D, S + cell, D + cell);
            }
        }
    }
}
