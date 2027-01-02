/* Values and gradients at the cells of a block, from those at its nodes. Called by _cells.py
 * through ctypes. Of the solvers only the implicit one uses it, for the turbulence models at the
 * end.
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
void wall_visc(i64 ni, i64 nj, i64 nk, const float *cons, const float *r, const float *mu, const float *lam,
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

/* ---- The model of Menter, SST-2003m, in the units of the block. It is for k and T = 1 / omega,
 * whose equation is that of omega times -T^2. T is zero at a wall and linear in the log layer, where
 * omega is so steep that the sinks of nodes, each from the mean of its cells, would spread it. */

#define BETA_STAR 0.09f
#define A1 0.31f
#define TINY 1e-20f
/* How much faster than its own decay T is held in cells on walls */
#define STIFF 1e3f

/* A layer of constant stress in wall units, from the solution in tests/test_menter_sst.py: the
 * logarithms of k and of omega y^2, by ln y in equal steps from y of 0.1 to 1e6 */
#define LAYER_N 128
#define LAYER_LOW -2.30258509f
#define LAYER_STEP 0.12691414f
static const float LAYER_K[LAYER_N] = {
    -13.164912f, -12.755048f, -12.345184f, -11.935318f, -11.525453f, -11.115586f, -10.705720f, -10.295853f, -9.885986f, -9.476119f,
    -9.066252f, -8.656386f, -8.246521f, -7.836658f, -7.426799f, -7.016947f, -6.607107f, -6.197286f, -5.787498f, -5.377767f,
    -4.968131f, -4.558658f, -4.149466f, -3.740754f, -3.332866f, -2.926401f, -2.522365f, -2.122456f, -1.729450f, -1.347581f,
    -0.982918f, -0.642993f, -0.335479f, -0.066376f, 0.162056f, 0.351349f, 0.505634f, 0.631051f, 0.732563f, 0.814219f,
    0.879787f, 0.932496f, 0.975223f, 1.010413f, 1.039550f, 1.063800f, 1.084083f, 1.101116f, 1.115490f, 1.127669f,
    1.138023f, 1.146860f, 1.154424f, 1.160916f, 1.166505f, 1.171326f, 1.175494f, 1.179105f, 1.182237f, 1.184959f,
    1.187329f, 1.189393f, 1.191194f, 1.192766f, 1.194141f, 1.195343f, 1.196395f, 1.197317f, 1.198125f, 1.198833f,
    1.199455f, 1.200001f, 1.200479f, 1.200900f, 1.201270f, 1.201595f, 1.201880f, 1.202131f, 1.202352f, 1.202546f,
    1.202717f, 1.202867f, 1.203000f, 1.203116f, 1.203218f, 1.203309f, 1.203388f, 1.203458f, 1.203519f, 1.203573f,
    1.203621f, 1.203663f, 1.203700f, 1.203733f, 1.203761f, 1.203786f, 1.203809f, 1.203828f, 1.203846f, 1.203861f,
    1.203874f, 1.203886f, 1.203896f, 1.203905f, 1.203913f, 1.203920f, 1.203927f, 1.203932f, 1.203937f, 1.203941f,
    1.203945f, 1.203948f, 1.203951f, 1.203954f, 1.203956f, 1.203958f, 1.203960f, 1.203961f, 1.203963f, 1.203964f,
    1.203965f, 1.203966f, 1.203967f, 1.203967f, 1.203968f, 1.203969f, 1.203969f, 1.203970f};
static const float LAYER_W[LAYER_N] = {
    4.382059f, 4.382063f, 4.382067f, 4.382070f, 4.382073f, 4.382075f, 4.382078f, 4.382081f, 4.382084f, 4.382088f,
    4.382094f, 4.382102f, 4.382115f, 4.382136f, 4.382169f, 4.382224f, 4.382314f, 4.382463f, 4.382706f, 4.383104f,
    4.383755f, 4.384814f, 4.386529f, 4.389282f, 4.393659f, 4.400542f, 4.411163f, 4.427189f, 4.450665f, 4.483709f,
    4.528049f, 4.584268f, 4.651356f, 4.726994f, 4.808348f, 4.893106f, 4.979970f, 5.067642f, 5.155030f, 5.242118f,
    5.329457f, 5.418045f, 5.509118f, 5.602529f, 5.698233f, 5.796227f, 5.896465f, 5.998874f, 6.103342f, 6.209752f,
    6.317981f, 6.427894f, 6.539365f, 6.652272f, 6.766491f, 6.881915f, 6.998436f, 7.115955f, 7.234386f, 7.353641f,
    7.473645f, 7.594329f, 7.715628f, 7.837482f, 7.959840f, 8.082653f, 8.205876f, 8.329471f, 8.453399f, 8.577630f,
    8.702132f, 8.826880f, 8.951849f, 9.077016f, 9.202362f, 9.327869f, 9.453522f, 9.579304f, 9.705204f, 9.831208f,
    9.957307f, 10.083492f, 10.209752f, 10.336080f, 10.462470f, 10.588915f, 10.715410f, 10.841949f, 10.968527f, 11.095141f,
    11.221786f, 11.348460f, 11.475160f, 11.601883f, 11.728625f, 11.855387f, 11.982164f, 12.108957f, 12.235762f, 12.362579f,
    12.489406f, 12.616243f, 12.743088f, 12.869941f, 12.996800f, 13.123665f, 13.250536f, 13.377411f, 13.504290f, 13.631174f,
    13.758060f, 13.884950f, 14.011842f, 14.138737f, 14.265634f, 14.392532f, 14.519433f, 14.646335f, 14.773238f, 14.900142f,
    15.027048f, 15.153954f, 15.280862f, 15.407770f, 15.534679f, 15.661588f, 15.788498f, 15.915408f};

INLINE float fmini(float a, float b) { return a < b ? a : b; }

/* tanh for x >= 0, to rounding of one. From exp(-2x), by a power of two and a polynomial */
INLINE float tanh_pos(float x)
{
    const float y = -2.88539008f * fmini(x, 20.0f);
    const int32_t n = (int32_t)(y - 0.5f);
    const float f = (y - (float)n) * 0.693147181f;
    const float p = 1 + f * (1 + f * (0.5f + f * (1.6666667e-1f + f * (4.1666667e-2f + f * (8.3333333e-3f + f * 1.3888889e-3f)))));
    const int32_t bits = (n + 127) << 23;
    float e;
    memcpy(&e, &bits, 4);
    e *= p;
    return (1 - e) / (1 + e);
}

/* Of a run of cells: means, rates, the gradients of k, T and sqrt(T), and omega and k by any wall */
typedef struct {
    float rho[RUN], mu[RUN], lam[RUN], dist[RUN], k[RUN], T[RUN], curl[3][RUN], rate[RUN], dk[3][RUN], dT[3][RUN], dq[3][RUN];
    float wall_w[RUN], wall_k[RUN];
} SstTerms;

/* k, omega at the first nodes off a wall, in the layer of constant stress that the model has itself */
INLINE void wall_state(float yplus, const float *R dA, float vol, float nu, float *R w, float *R k)
{
    if (yplus <= 0)
        return;
    const float per = sqrtf(dA[0] * dA[0] + dA[1] * dA[1] + dA[2] * dA[2]) / vol, u = yplus * per * nu;
    const float x = fmaxi((logf(yplus) - LAYER_LOW) * (1 / LAYER_STEP), 0), top = fmini(x, LAYER_N - 1.001f);
    const int i = (int)top;
    const float f = top - i, now = nu * per * per * expf(LAYER_W[i] + f * (LAYER_W[i + 1] - LAYER_W[i]));
    if (now > *w) {
        *w = now;
        *k = u * u * expf(LAYER_K[i] + f * (LAYER_K[i + 1] - LAYER_K[i]));
    }
}

/* As friction_row */
INLINE int wall_row(i64 n, i64 i0, i64 j, i64 k, i64 nci, i64 ncj, i64 nck, const float *const *y, const Faces *A, SstTerms *R t)
{
    for (i64 i = 0; i < n; i++)
        t->wall_w[i] = t->wall_k[i] = 0;
#define STATE(y, dA, i) wall_state(y, dA, A->vol[i], t->mu[i] / t->rho[i], t->wall_w + (i), t->wall_k + (i))
    if (i0 == 0)
        STATE(y[0][j + ncj * k], A->i, 0);
    if (i0 + n == nci)
        STATE(y[1][j + ncj * k], A->i + 3 * n, n - 1);
    const float *const at[4] = {j == 0 ? y[2] + i0 + nci * k : 0, j == ncj - 1 ? y[3] + i0 + nci * k : 0,
                                k == 0 ? y[4] + i0 + nci * j : 0, k == nck - 1 ? y[5] + i0 + nci * j : 0};
    const float *const dA[4] = {A->j0, A->j1, A->k0, A->k1};
    for (int m = 0; m < 4; m++)
        if (at[m])
            for (i64 i = 0; i < n; i++)
                STATE(at[m][i], dA[m] + 3 * i, i);
#undef STATE
    int any = 0;
    for (i64 i = 0; i < n; i++)
        any |= t->wall_w[i] > 0;
    return any;
}

NOINLINE void sst_row(i64 n, const SstTerms *R t, float out[7][RUN])
{
    float *R Gk = out[0], *R GT = out[1], *R mut = out[2], *R Sk = out[3], *R Dk = out[4], *R ST = out[5], *R DT = out[6];
    for (i64 i = 0; i < n; i++) {
        const float rho = t->rho[i], mu = t->mu[i], k = fmaxi(t->k[i], TINY), T = fmaxi(t->T[i], TINY), S = t->rate[i];
        const float id2 = 1 / fmaxi(t->dist[i] * t->dist[i], 1e-30f), on = 1 - t->lam[i];
        const float visc = 500 * mu / rho * T * id2, turb = sqrtf(k * id2) * T * (1 / BETA_STAR);
        const float a2 = fmini(fmaxi(2 * turb, visc), 10), F2 = tanh_pos(a2 * a2);
        const float held = fmaxi(A1, S * T * F2), nut = A1 * k * T / held * on, m = rho * nut;
        float dots = 0, steep = 0;
#pragma GCC unroll 3
        for (int x = 0; x < 3; x++) {
            dots += t->dk[x][i] * t->dT[x][i];
            steep += t->dq[x][i] * t->dq[x][i];
        }
        const float cross = -2 * 0.856f * rho * dots / T;
        const float a1 = fmini(fmini(fmaxi(turb, visc), 4 * 0.856f * rho * k * id2 / fmaxi(cross, TINY)), 10), b1 = a1 * a1;
        const float F1 = tanh_pos(b1 * b1), F = 1 - F1;
        const float beta = F1 * 0.075f + F * 0.0828f, gam = F1 * (5.0f / 9.0f) + F * 0.44f;
        const float gk = mu + (F1 * 0.85f + F) * m, gT = mu + (F1 * 0.5f + F * 0.856f) * m;
        const float use = BETA_STAR * rho / T, most = 10 * use * k;
        /* P / nu_t is rho S^2 with the limit on P over nu_t, in which k cancels. Here nu_t is
         * that of turbulent flow, so none is made in a laminar region. */
        const float gain = gam * rho * fmini(on * S * S, 10 * BETA_STAR / A1 * held / (T * T)) * T;
        const float fall = 8 * gT * steep / T, mix = 2 * F * 0.856f * rho * dots;
        Gk[i] = gk, GT[i] = gT, mut[i] = m;
        Sk[i] = fmini(m * S * S, most) - use * k, Dk[i] = use;
        ST[i] = beta * rho - (gain + fall - mix) * T;
        DT[i] = 2 * gain + fall + fmaxi(-mix, 0);
    }
}

/* Diffusivities of k and T, turbulent viscosity, and source and sink rate of k and of T. Any may be
 * null, and each is times the scale of its kind. Cells on walls are held to the layer there: omega
 * firmly, and k at the rate that it decays, which is the usual wall function at a large y+. */
void sst(i64 ni, i64 nj, i64 nk, const float *cons, const float *r, const float *mu, const float *lam, const float *dist,
         const float *fk, const float *fT, const float *vol, const float *dAi, const float *dAj, const float *dAk,
         const float *yi0, const float *yi1, const float *yj0, const float *yj1, const float *yk0, const float *yk1,
         float unit_k, float unit_T, float scale_mu, float scale_Sk, float scale_ST, float scale_D, float *Gk, float *GT,
         float *mut, float *Sk, float *Dk, float *ST, float *DT)
{
    const i64 nci = ni - 1, ncj = nj - 1, nck = nk - 1, nij = ni * nj, nn = nij * nk, nc = nci * ncj * nck;
    const float *const y[6] = {yi0, yi1, yj0, yj1, yk0, yk1};
    float *const to[7] = {Gk, GT, mut, Sk, Dk, ST, DT};
    const float scale[7] = {scale_mu, scale_mu, scale_mu, scale_Sk, scale_D, scale_ST, scale_D};
    const float root = sqrtf(unit_T);
#pragma omp parallel for schedule(static) if (nc >= OMP_MIN)
    for (i64 k = 0; k < nck; k++) {
        Row rows[2][2];
        SstTerms t;
        float out[7][RUN], q[2][2][RUN + 1];
        for (i64 i0 = 0; i0 < nci; i0 += RUN) {
            const i64 n = imin(RUN, nci - i0);
#define ROOT(j, l)                                                                                                     \
    for (i64 i = 0; i <= n; i++)                                                                                       \
        q[(j) & 1][l][i] = sqrtf(fmaxi(fT[i0 + ni * (j) + nij * (k + (l)) + i], 0))
            LOAD(0, 0);
            LOAD(0, 1);
            ROOT(0, 0);
            ROOT(0, 1);
            for (i64 j = 0; j < ncj; j++) {
                LOAD(j + 1, 0);
                LOAD(j + 1, 1);
                ROOT(j + 1, 0);
                ROOT(j + 1, 1);
                const int lo = j & 1, hi = !lo;
                Faces A = faces(ni, nj, j, k, vol, dAi, dAj, dAk);
                A.vol += i0, A.i += 3 * i0, A.j0 += 3 * i0, A.j1 += 3 * i0, A.k0 += 3 * i0, A.k1 += 3 * i0;
                const i64 at = i0 + ni * j + nij * k, cell = i0 + nci * (j + ncj * k);
#define CORNERS(x) (x) + at, (x) + at + ni, (x) + at + nij, (x) + at + nij + ni
                rates_row(n, &A, 1, rows[lo][0], rows[hi][0], rows[lo][1], rows[hi][1], t.curl[0], t.curl[1], t.curl[2], t.rate);
                average_row(n, CORNERS(cons), t.rho);
                average_row(n, CORNERS(mu), t.mu);
                average_row(n, CORNERS(lam), t.lam);
                average_row(n, CORNERS(dist), t.dist);
                average_row(n, CORNERS(fk), t.k);
                average_row(n, CORNERS(fT), t.T);
                gradient_row(n, &A, unit_k, CORNERS(fk), t.dk[0], t.dk[1], t.dk[2]);
                gradient_row(n, &A, unit_T, CORNERS(fT), t.dT[0], t.dT[1], t.dT[2]);
                gradient_row(n, &A, root, q[lo][0], q[hi][0], q[lo][1], q[hi][1], t.dq[0], t.dq[1], t.dq[2]);
#undef CORNERS
                for (i64 i = 0; i < n; i++) {
                    t.k[i] *= unit_k;
                    t.T[i] *= unit_T;
                }
                sst_row(n, &t, out);
                if (Sk && wall_row(n, i0, j, k, nci, ncj, nck, y, &A, &t))
                    for (i64 i = 0; i < n; i++) {
                        const float w = t.wall_w[i], D = BETA_STAR * t.rho[i] * w, E = STIFF * 0.075f * t.rho[i] * w;
                        if (w <= 0)
                            continue;
                        out[3][i] = D * (t.wall_k[i] - t.k[i]), out[4][i] = D;
                        out[5][i] = E * (1 / w - t.T[i]), out[6][i] = E;
                    }
                for (int m = 0; m < 7; m++)
                    if (to[m])
                        for (i64 i = 0; i < n; i++)
                            to[m][cell + i] = scale[m] * out[m][i];
            }
        }
    }
}
