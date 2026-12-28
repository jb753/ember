module residual_helpers
    implicit none
    private
    public :: iface_flow_row, jface_flow_row, kface_flow_plane
    public :: correct_cusp_kface_du, residual_tile, ember_correct_cusp, ember_irs_iplane
    public :: irs_tri_coeffs, irs_gather_tile
    public :: irs_scatter_tile, irs_tile_solve, irs_jk_strips
    public :: IRS_BJ, IRS_TB, IRS_W, IRS_OMP_MIN
    public :: RES_JAREA, RES_JMIN

    ! j-panel AREA of set_residual's k walk, in cells: the panel is
    ! RES_JAREA/ni rows deep, so the carry it bounds -- the rolling k-face
    ! plane pair -- is a fixed number of BYTES whatever the block's aspect
    ! ratio, which a fixed row count would not be. See the panel loop in
    ! set_residual for what it bounds and why area is the right unit.
    integer, parameter :: RES_JAREA = 4400
    ! Floor on the panel depth in rows. A panel recomputes its own lowest
    ! j-face row, so 1/jbw of the j-face flux work -- about a third of the
    ! kernel's flux arithmetic -- is redundant, and on a long-i block the
    ! area rule alone drives jbw down to single digits, where that overhead
    ! is worth several percent. Serial that overhead is the whole story and
    ! the panel loses; contended the cache win pays for it many times over.
    ! Swept: see bench/README.md.
    integer, parameter :: RES_JMIN = 16

    ! Tile width for the i-solve transpose pad: sized to fill L1d without
    ! spilling it, NOT to match the SIMD lane count. The tile is
    ! IRS_BJ*nci*4 bytes; at nci=272 that is 34 KB for 32, the largest
    ! that fits Sapphire Rapids' 48 KB L1d. Swept on the production build
    ! (ifort, Xeon 8480+, 1M duct): 32 is -26% serial / -8% at 100-rank
    ! saturation against the previous 8, while 64 (68 KB, L1-spilling)
    ! gives most of it back. Bitwise identical for every value -- it only
    ! groups independent j-lines. Machine-dependent: re-sweep on new
    ! hardware, in the real build (a gfortran sweep picked 64, the wrong
    ! constant).
    !
    ! RE-SWEPT after the transpose was blocked, and the picture changed:
    ! the optimum is now FLAT above 32, not sharply peaked. At 1M on 2
    ! P-cores, against a fixed control arm that fingerprinted identically
    ! in all four builds: 16 is +19.5%, 32 is the reference, 64 is +0.3%
    ! and 128 is -2.0% (about 1.5 sigma, not worth acting on). So 16 is
    ! genuinely too narrow -- two AVX2 chains cannot cover the recurrence's
    ! FMA->MUL dependency and it goes latency-bound -- but 32 is already
    ! past the knee and widening buys nothing, L1 spill or not. When the
    ! transpose was scalar, L1 residency of the tile dominated and the
    ! optimum was sharp; with it blocked, the tile passes are issue-bound
    ! instead and BJ stops mattering. Useful for porting: this constant now
    ! needs far less care than the note above implies, PROVIDED the
    ! transpose is blocked. Do not raise it chasing the -2% -- that is a
    ! marginal result on a machine that is not the production target.
    integer, parameter :: IRS_BJ = 32

    ! Transpose block edge. 8 = the AVX2 float32 lane count, so one staged
    ! row is exactly one vector load and the in-block transpose becomes a
    ! register shuffle network. Steeply optimal for that reason: swept at
    ! 1M on 2 P-cores, 4 is +43.8% and 16 is +9.0% against 8. Re-sweep on
    ! an AVX-512 target, where the natural width is 16.
    integer, parameter :: IRS_TB = 8

    ! i-strip width for the fused j+k pass. A strip spans the full j and k
    ! extent for one component: IRS_W*ncj*nck*4 bytes, 917 KB at 64 on a
    ! 273x65x57 block, inside a 2 MB L2. Sets both the block size and the
    ! vector loop length, so likewise steeply optimal: 32 (458 KB, 4 AVX2
    ! iterations) -5.6%, 64 -11.0%, 128 (1.83 MB, past L2) -1.2%.
    !
    ! RE-SWEPT at 8-rank socket contention (gfortran, Haswell workstation),
    ! where the earlier 2-rank sweep above was run at only 2 P-cores and so
    ! never priced the shared-L2 pressure of real contention: 32 is -13.9%
    ! against 64, 128 is +21.1%. 64 was tuned to fit a 2 MB L2 uncontended;
    ! under contention each rank's effective L2 share shrinks and 64 spills.
    ! Bitwise identical for every value -- it only sizes the strip. Re-sweep
    ! on the ifort/Sapphire production target before trusting this further.
    integer, parameter :: IRS_W = 32

    ! OpenMP: cell count below which the IRS smoother stays serial.
    integer, parameter :: IRS_OMP_MIN = 8192

    ! The whole residual tile in C, see residual_tile.c.
    interface
        subroutine ember_residual_tile(P, P_offset, r, cons, Omega, dAi, dAj, dAk, &
                f_body, walli1, wallni, wallj1, wallnj, wallk1, wallnk, dU, &
                planes, rows, jp0, jp1, k0, k1, njp, ni, nj, nk, &
                irs_fuse, e, cp, minv, itile) &
                bind(C, name="ember_residual_tile")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(in) :: P(*), r(*), cons(*), dAi(*), dAj(*), dAk(*)
            real(c_float), intent(in) :: f_body(*)
            real(c_float), intent(in) :: walli1(*), wallni(*), wallj1(*), wallnj(*)
            real(c_float), intent(in) :: wallk1(*), wallnk(*)
            real(c_float), value, intent(in) :: P_offset, Omega
            real(c_float), intent(inout) :: dU(*), planes(*), rows(*)
            integer(c_int32_t), value, intent(in) :: jp0, jp1, k0, k1, njp, ni, nj, nk
            integer(c_int32_t), value, intent(in) :: irs_fuse
            real(c_float), value, intent(in) :: e
            real(c_float), intent(in) :: cp(*), minv(*)
            real(c_float), intent(inout) :: itile(*)
        end subroutine ember_residual_tile
        subroutine ember_correct_cusp(P, P_offset, r, cons, Omega, dAk, &
                wallk1, wallnk, dU, ics, ice, jcs, jce, ni, nj, nk, scratch) &
                bind(C, name="ember_correct_cusp")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(in) :: P(*), r(*), cons(*), dAk(*)
            real(c_float), intent(in) :: wallk1(*), wallnk(*)
            real(c_float), value, intent(in) :: P_offset, Omega
            real(c_float), intent(inout) :: dU(*), scratch(*)
            integer(c_int32_t), value, intent(in) :: ics, ice, jcs, jce, ni, nj, nk
        end subroutine ember_correct_cusp
        ! The IRS i-solve of one (k, m) plane, see irs.c.
        subroutine ember_irs_iplane(x, nci, ncj, e, cp, minv, tile) &
                bind(C, name="ember_irs_iplane")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(inout) :: x(*), tile(*)
            integer(c_int32_t), value, intent(in) :: nci, ncj
            real(c_float), value, intent(in) :: e
            real(c_float), intent(in) :: cp(*), minv(*)
        end subroutine ember_irs_iplane
    end interface

contains

    ! The three face-flow helpers below assemble, per face, the 5 inviscid
    ! flows from face-averaged per-mass factors pm(6) and mass-flux factors
    ! mf(3) via their internal accum/put pairs (bodies identical across the
    ! three; the wall mask weights mf only):
    !   pm = (Vx, Vr, r*Vt_abs, ho, P-P_offset, r*(P-P_offset))
    !   mf = (rho*Vx, rho*Vr, rho*Vt_rel)
    ! Granularity is one row (i/j directions) or one plane (k direction) so
    ! the caller can roll small buffers instead of staging full volumes.

    pure subroutine iface_flow_row(P, P_offset, r, &
                                   cons, Omega, dA, &
                                   wall_lo, wall_hi, row, j, k, ni, nj, nk)
        ! Compute inviscid face flows on the ni i-faces of cell row (j,k);
        ! the i=1 / i=ni boundary faces are wall-masked by the scalars
        ! wall_lo / wall_hi. i-face corners: (i, j:j+1, k:k+1)

        implicit none
        integer, intent(in) :: j, k, ni, nj, nk
        real, intent(in) :: P(ni, nj, nk), r(ni, nj, nk)
        real, intent(in) :: P_offset
        real, intent(in) :: cons(ni, nj, nk, 5)
        real, intent(in) :: Omega
        real, intent(in) :: dA(3, ni, nj-1, nk-1)
        real, intent(in) :: wall_lo, wall_hi
        real, intent(inout) :: row(ni, 5)

        integer :: i
        real :: pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3, mdot

        ! pm/mf are scalarized (no longer length-6/length-3 arrays) and the
        ! four face corners are unrolled by hand: ifort's vectorizer treats
        ! the pm(:)/mf(:) arrays as a cross-iteration aliasing hazard it
        ! can't disprove, blocking vectorization of the interior loop
        ! (opt-report: "vector dependence: assumed FLOW dependence between
        ! PM(:) and PM(1)"). gfortran vectorizes the original array/call
        ! form fine, so this rewrite is ifort-motivated.
        !
        ! Re-confirmed July 2026 on ifort 2022.1.0 / Xeon Platinum 8480+
        ! (Sapphire Rapids) under the production INTEL_FLAGS, by building an
        ! idiomatic rewrite alongside this kernel and A/B-ing them in one
        ! .so: the array form gets no SIMD at all and costs +174% serial /
        ! +99% under 100-rank saturated bandwidth. Do not "tidy" this away.
        ! One half of the original justification is now obsolete, though:
        ! ifort DOES inline accum()/put() under -inline-forceinline
        ! -inline-factor=10000 (the report marks the standalone symbol DEAD
        ! STATIC FUNCTION), so the calls were never the problem -- the
        ! arrays are. The rewrite that showed this, bench arm
        ! residual_cand.f90, is in git history.
        !   pm = (Vx, Vr, r*Vt_abs, ho, P-P_offset, r*(P-P_offset))
        !   mf = (rho*Vx, rho*Vr, rho*Vt_rel)
        !
        ! BOTH spellings of IVDEP appear on every one of these row loops, and
        ! both are load-bearing on their own compiler: `!DIR$` is ifort's and
        ! gfortran ignores it, `!GCC$` is gfortran's and ifort ignores it. The
        ! `!DIR$` lines stood alone here for a long time, so the production
        ! gfortran build got no assertion at all and GCC versioned all seven
        ! loops -- emitting a runtime overlap test and a full scalar clone of
        ! each body, since it cannot see that `row` (rolling face-flow scratch)
        ! and dA/P/cons (persistent fields) come from different storage.
        ! Adding `!GCC$` deletes the clones: set_residual's call closure falls
        ! 20331 -> 16911 instructions (-16.8%) with its vector op count
        ! unchanged (2727 -> 2733), and the result is BITWISE identical, which
        ! is the point -- the vector body was always what ran.
        !
        ! Worth -1.3% serial and -0.4 to -1.2% at 8-rank contention, decaying
        ! with block size as the kernel goes memory-bound (bench/README.md).
        ! It is a gfortran-only win: ifort already honoured `!DIR$`.

        ! Low boundary i=1
        call accum_corners(1, j, k, wall_lo, pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
        mdot = mf1*dA(1,1,j,k) + mf2*dA(2,1,j,k) + mf3*dA(3,1,j,k)
        row(1,1) = mdot
        row(1,2) = pm1*mdot + pm5*dA(1,1,j,k)
        row(1,3) = pm2*mdot + pm5*dA(2,1,j,k)
        row(1,4) = pm3*mdot + pm6*dA(3,1,j,k)
        row(1,5) = pm4*mdot + Omega*pm6*dA(3,1,j,k)

        ! Interior i=2..ni-1
        !DIR$ IVDEP
        !GCC$ IVDEP
        do i = 2, ni-1
            call accum_corners(i, j, k, 1.0e0, pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
            mdot = mf1*dA(1,i,j,k) + mf2*dA(2,i,j,k) + mf3*dA(3,i,j,k)
            row(i,1) = mdot
            row(i,2) = pm1*mdot + pm5*dA(1,i,j,k)
            row(i,3) = pm2*mdot + pm5*dA(2,i,j,k)
            row(i,4) = pm3*mdot + pm6*dA(3,i,j,k)
            row(i,5) = pm4*mdot + Omega*pm6*dA(3,i,j,k)
        end do

        ! High boundary i=ni
        call accum_corners(ni, j, k, wall_hi, pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
        mdot = mf1*dA(1,ni,j,k) + mf2*dA(2,ni,j,k) + mf3*dA(3,ni,j,k)
        row(ni,1) = mdot
        row(ni,2) = pm1*mdot + pm5*dA(1,ni,j,k)
        row(ni,3) = pm2*mdot + pm5*dA(2,ni,j,k)
        row(ni,4) = pm3*mdot + pm6*dA(3,ni,j,k)
        row(ni,5) = pm4*mdot + Omega*pm6*dA(3,ni,j,k)

    contains
        pure subroutine accum_corners(i, j, k, wfac, pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
            ! Accumulates the 4 face corners (i,j:j+1,k:k+1), same
            ! summation order as the original sequential accum() calls.
            integer, intent(in) :: i, j, k
            real, intent(in) :: wfac
            real, intent(out) :: pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3
            real :: dp1, dp2, dp3, dp4, w
            real :: g1, g2, g3, g4
            dp1 = P(i,j,k)     - P_offset
            dp2 = P(i,j+1,k)   - P_offset
            dp3 = P(i,j,k+1)   - P_offset
            dp4 = P(i,j+1,k+1) - P_offset
            ! Vx, Vr and r*Vt come from the conserved state rather than
            ! their own nodal arrays: cons = (rho, rho*Vx, rho*Vr,
            ! rho*r*Vt, rho*e), so Vx = c2/c1, Vr = c3/c1, r*Vt = c4/c1
            ! exactly. That drops three streamed fields (9 nodal -> 7,
            ! ~12.5 B/cell) for one reciprocal per corner, which is the
            ! right trade on a kernel that runs at DRAM bandwidth.
            ! Recomputed here, never precomputed into a buffer: a buffer
            ! would write more than it saves. See section 20.
            g1 = 1.0e0/cons(i,j,k,1)
            g2 = 1.0e0/cons(i,j+1,k,1)
            g3 = 1.0e0/cons(i,j,k+1,1)
            g4 = 1.0e0/cons(i,j+1,k+1,1)
            pm1 = 0.25e0*cons(i,j,k,2)*g1 + 0.25e0*cons(i,j+1,k,2)*g2 &
                + 0.25e0*cons(i,j,k+1,2)*g3 + 0.25e0*cons(i,j+1,k+1,2)*g4
            pm2 = 0.25e0*cons(i,j,k,3)*g1 + 0.25e0*cons(i,j+1,k,3)*g2 &
                + 0.25e0*cons(i,j,k+1,3)*g3 + 0.25e0*cons(i,j+1,k+1,3)*g4
            pm3 = 0.25e0*cons(i,j,k,4)*g1 + 0.25e0*cons(i,j+1,k,4)*g2 &
                + 0.25e0*cons(i,j,k+1,4)*g3 + 0.25e0*cons(i,j+1,k+1,4)*g4
            ! Stagnation enthalpy from the conserved state and the pressure,
            ! not its own nodal array: h = u + P/rho is the definition of
            ! enthalpy, so ho = u + P/rho + V^2/2 = e + P/rho = (c5 + P)/c1
            ! exactly, for any fluid (RealFluid.get_h IS u + P/rho;
            ! PerfectFluid's gamma*u + R*T_dtm is the same expression once
            ! P/rho is expanded). The reciprocal is the one already formed
            ! for the velocity components and P is already loaded for dp, so
            ! this trades a streamed nodal field for an add and a multiply.
            ! RAW P, not dp: stagnation enthalpy carries no pressure offset.
            ! All four accumulations in this file must spell it identically --
            ! correct_cusp_kface_du recomputes what the sweep accumulated and
            ! subtracts the two, so a different association leaves a last-bit
            ! residue on the seam planes.
            pm4 = 0.25e0*(cons(i,j,k,5)+P(i,j,k))*g1 + 0.25e0*(cons(i,j+1,k,5)+P(i,j+1,k))*g2 &
                + 0.25e0*(cons(i,j,k+1,5)+P(i,j,k+1))*g3 + 0.25e0*(cons(i,j+1,k+1,5)+P(i,j+1,k+1))*g4
            pm5 = 0.25e0*dp1 + 0.25e0*dp2 + 0.25e0*dp3 + 0.25e0*dp4
            pm6 = 0.25e0*r(i,j,k)*dp1 + 0.25e0*r(i,j+1,k)*dp2 &
                + 0.25e0*r(i,j,k+1)*dp3 + 0.25e0*r(i,j+1,k+1)*dp4
            w = 0.25e0*wfac
            mf1 = w*cons(i,j,k,2) + w*cons(i,j+1,k,2) + w*cons(i,j,k+1,2) + w*cons(i,j+1,k+1,2)
            mf2 = w*cons(i,j,k,3) + w*cons(i,j+1,k,3) + w*cons(i,j,k+1,3) + w*cons(i,j+1,k+1,3)
            ! rho*Vt_rel = rho*Vt - Omega*rho*r = c4/r - Omega*c1*r
            mf3 = w*(cons(i,j,k,4)/r(i,j,k) - Omega*cons(i,j,k,1)*r(i,j,k)) &
                + w*(cons(i,j+1,k,4)/r(i,j+1,k) - Omega*cons(i,j+1,k,1)*r(i,j+1,k)) &
                + w*(cons(i,j,k+1,4)/r(i,j,k+1) - Omega*cons(i,j,k+1,1)*r(i,j,k+1)) &
                + w*(cons(i,j+1,k+1,4)/r(i,j+1,k+1) - Omega*cons(i,j+1,k+1,1)*r(i,j+1,k+1))
        end subroutine accum_corners
    end subroutine iface_flow_row


    pure subroutine jface_flow_row(P, P_offset, r, &
                                   cons, Omega, dA, &
                                   wall_lo, wall_hi, row, jf, k, ni, nj, nk)
        ! Compute inviscid face flows on the (ni-1) j-faces of face row jf at
        ! cell plane k; jf=1 / jf=nj are the wall-masked boundary rows.
        ! j-face corners: (i:i+1, jf, k:k+1)

        implicit none
        integer, intent(in) :: jf, k, ni, nj, nk
        real, intent(in) :: P(ni, nj, nk), r(ni, nj, nk)
        real, intent(in) :: P_offset
        real, intent(in) :: cons(ni, nj, nk, 5)
        real, intent(in) :: Omega
        real, intent(in) :: dA(3, ni-1, nj, nk-1)
        real, intent(in) :: wall_lo(ni-1, nk-1)
        real, intent(in) :: wall_hi(ni-1, nk-1)
        real, intent(inout) :: row(ni, 5)

        integer :: i
        real :: pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3, mdot

        ! pm/mf scalarized and the four corners hand-unrolled for the same
        ! ifort vectorizer reason as iface_flow_row above -- see the comment
        ! there for the full justification and its July 2026 re-measurement.
        if (jf == 1) then
            ! Low boundary j=1
            !DIR$ IVDEP
            !GCC$ IVDEP
            do i = 1, ni-1
                call accum_corners(i, 1, k, wall_lo(i,k), pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
                mdot = mf1*dA(1,i,jf,k) + mf2*dA(2,i,jf,k) + mf3*dA(3,i,jf,k)
                row(i,1) = mdot
                row(i,2) = pm1*mdot + pm5*dA(1,i,jf,k)
                row(i,3) = pm2*mdot + pm5*dA(2,i,jf,k)
                row(i,4) = pm3*mdot + pm6*dA(3,i,jf,k)
                row(i,5) = pm4*mdot + Omega*pm6*dA(3,i,jf,k)
            end do
        else if (jf == nj) then
            ! High boundary j=nj
            !DIR$ IVDEP
            !GCC$ IVDEP
            do i = 1, ni-1
                call accum_corners(i, nj, k, wall_hi(i,k), pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
                mdot = mf1*dA(1,i,jf,k) + mf2*dA(2,i,jf,k) + mf3*dA(3,i,jf,k)
                row(i,1) = mdot
                row(i,2) = pm1*mdot + pm5*dA(1,i,jf,k)
                row(i,3) = pm2*mdot + pm5*dA(2,i,jf,k)
                row(i,4) = pm3*mdot + pm6*dA(3,i,jf,k)
                row(i,5) = pm4*mdot + Omega*pm6*dA(3,i,jf,k)
            end do
        else
            ! Interior 2 <= jf <= nj-1
            !DIR$ IVDEP
            !GCC$ IVDEP
            do i = 1, ni-1
                call accum_corners(i, jf, k, 1.0e0, pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
                mdot = mf1*dA(1,i,jf,k) + mf2*dA(2,i,jf,k) + mf3*dA(3,i,jf,k)
                row(i,1) = mdot
                row(i,2) = pm1*mdot + pm5*dA(1,i,jf,k)
                row(i,3) = pm2*mdot + pm5*dA(2,i,jf,k)
                row(i,4) = pm3*mdot + pm6*dA(3,i,jf,k)
                row(i,5) = pm4*mdot + Omega*pm6*dA(3,i,jf,k)
            end do
        end if

    contains
        pure subroutine accum_corners(i, j, k, wfac, pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
            ! Accumulates the 4 face corners (i:i+1,j,k:k+1), same
            ! summation order as the original sequential accum() calls.
            integer, intent(in) :: i, j, k
            real, intent(in) :: wfac
            real, intent(out) :: pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3
            real :: dp1, dp2, dp3, dp4, w
            real :: g1, g2, g3, g4
            dp1 = P(i,j,k)     - P_offset
            dp2 = P(i+1,j,k)   - P_offset
            dp3 = P(i,j,k+1)   - P_offset
            dp4 = P(i+1,j,k+1) - P_offset
            ! Vx, Vr and r*Vt come from the conserved state rather than
            ! their own nodal arrays: cons = (rho, rho*Vx, rho*Vr,
            ! rho*r*Vt, rho*e), so Vx = c2/c1, Vr = c3/c1, r*Vt = c4/c1
            ! exactly. That drops three streamed fields (9 nodal -> 7,
            ! ~12.5 B/cell) for one reciprocal per corner, which is the
            ! right trade on a kernel that runs at DRAM bandwidth.
            ! Recomputed here, never precomputed into a buffer: a buffer
            ! would write more than it saves. See section 20.
            g1 = 1.0e0/cons(i,j,k,1)
            g2 = 1.0e0/cons(i+1,j,k,1)
            g3 = 1.0e0/cons(i,j,k+1,1)
            g4 = 1.0e0/cons(i+1,j,k+1,1)
            pm1 = 0.25e0*cons(i,j,k,2)*g1 + 0.25e0*cons(i+1,j,k,2)*g2 &
                + 0.25e0*cons(i,j,k+1,2)*g3 + 0.25e0*cons(i+1,j,k+1,2)*g4
            pm2 = 0.25e0*cons(i,j,k,3)*g1 + 0.25e0*cons(i+1,j,k,3)*g2 &
                + 0.25e0*cons(i,j,k+1,3)*g3 + 0.25e0*cons(i+1,j,k+1,3)*g4
            pm3 = 0.25e0*cons(i,j,k,4)*g1 + 0.25e0*cons(i+1,j,k,4)*g2 &
                + 0.25e0*cons(i,j,k+1,4)*g3 + 0.25e0*cons(i+1,j,k+1,4)*g4
            ! Stagnation enthalpy from the conserved state and the pressure,
            ! not its own nodal array: h = u + P/rho is the definition of
            ! enthalpy, so ho = u + P/rho + V^2/2 = e + P/rho = (c5 + P)/c1
            ! exactly, for any fluid (RealFluid.get_h IS u + P/rho;
            ! PerfectFluid's gamma*u + R*T_dtm is the same expression once
            ! P/rho is expanded). The reciprocal is the one already formed
            ! for the velocity components and P is already loaded for dp, so
            ! this trades a streamed nodal field for an add and a multiply.
            ! RAW P, not dp: stagnation enthalpy carries no pressure offset.
            ! All four accumulations in this file must spell it identically --
            ! correct_cusp_kface_du recomputes what the sweep accumulated and
            ! subtracts the two, so a different association leaves a last-bit
            ! residue on the seam planes.
            pm4 = 0.25e0*(cons(i,j,k,5)+P(i,j,k))*g1 + 0.25e0*(cons(i+1,j,k,5)+P(i+1,j,k))*g2 &
                + 0.25e0*(cons(i,j,k+1,5)+P(i,j,k+1))*g3 + 0.25e0*(cons(i+1,j,k+1,5)+P(i+1,j,k+1))*g4
            pm5 = 0.25e0*dp1 + 0.25e0*dp2 + 0.25e0*dp3 + 0.25e0*dp4
            pm6 = 0.25e0*r(i,j,k)*dp1 + 0.25e0*r(i+1,j,k)*dp2 &
                + 0.25e0*r(i,j,k+1)*dp3 + 0.25e0*r(i+1,j,k+1)*dp4
            w = 0.25e0*wfac
            mf1 = w*cons(i,j,k,2) + w*cons(i+1,j,k,2) + w*cons(i,j,k+1,2) + w*cons(i+1,j,k+1,2)
            mf2 = w*cons(i,j,k,3) + w*cons(i+1,j,k,3) + w*cons(i,j,k+1,3) + w*cons(i+1,j,k+1,3)
            ! rho*Vt_rel = rho*Vt - Omega*rho*r = c4/r - Omega*c1*r
            mf3 = w*(cons(i,j,k,4)/r(i,j,k) - Omega*cons(i,j,k,1)*r(i,j,k)) &
                + w*(cons(i+1,j,k,4)/r(i+1,j,k) - Omega*cons(i+1,j,k,1)*r(i+1,j,k)) &
                + w*(cons(i,j,k+1,4)/r(i,j,k+1) - Omega*cons(i,j,k+1,1)*r(i,j,k+1)) &
                + w*(cons(i+1,j,k+1,4)/r(i+1,j,k+1) - Omega*cons(i+1,j,k+1,1)*r(i+1,j,k+1))
        end subroutine accum_corners
    end subroutine jface_flow_row


    pure subroutine kface_flow_plane(P, P_offset, r, &
                                     cons, Omega, dA, &
                                     wall_lo, wall_hi, plane, kf, j0, j1, njp, &
                                     ni, nj, nk)
        ! Compute inviscid face flows on face rows j0..j1 of the k-face plane
        ! kf; kf=1 / kf=nk are the wall-masked boundary planes. njp (nj or
        ! nj+1) is the plane buffer's padded j-extent -- see set_residual.
        ! The j range is the panel the caller is walking (j0=1, j1=nj-1 is
        ! the whole plane); rows outside it are left untouched, which is safe
        ! because a panel only ever reads back the rows it wrote.
        ! k-face corners: (i:i+1, j:j+1, kf)

        implicit none
        integer, intent(in) :: kf, j0, j1, njp, ni, nj, nk
        real, intent(in) :: P(ni, nj, nk), r(ni, nj, nk)
        real, intent(in) :: P_offset
        real, intent(in) :: cons(ni, nj, nk, 5)
        real, intent(in) :: Omega
        real, intent(in) :: dA(3, ni-1, nj-1, nk)
        real, intent(in) :: wall_lo(ni-1, nj-1)
        real, intent(in) :: wall_hi(ni-1, nj-1)
        real, intent(inout) :: plane(ni, njp, 5)

        integer :: i, j
        real :: pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3, mdot

        ! pm/mf scalarized and the four corners hand-unrolled for the same
        ! ifort vectorizer reason as iface_flow_row above -- see the comment
        ! there for the full justification and its July 2026 re-measurement.
        if (kf == 1) then
            ! Low boundary k=1
            do j = j0, j1
            !DIR$ IVDEP
            !GCC$ IVDEP
            do i = 1, ni-1
                call accum_corners(i, j, 1, wall_lo(i,j), pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
                mdot = mf1*dA(1,i,j,kf) + mf2*dA(2,i,j,kf) + mf3*dA(3,i,j,kf)
                plane(i,j,1) = mdot
                plane(i,j,2) = pm1*mdot + pm5*dA(1,i,j,kf)
                plane(i,j,3) = pm2*mdot + pm5*dA(2,i,j,kf)
                plane(i,j,4) = pm3*mdot + pm6*dA(3,i,j,kf)
                plane(i,j,5) = pm4*mdot + Omega*pm6*dA(3,i,j,kf)
            end do
            end do
        else if (kf == nk) then
            ! High boundary k=nk
            do j = j0, j1
            !DIR$ IVDEP
            !GCC$ IVDEP
            do i = 1, ni-1
                call accum_corners(i, j, nk, wall_hi(i,j), pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
                mdot = mf1*dA(1,i,j,kf) + mf2*dA(2,i,j,kf) + mf3*dA(3,i,j,kf)
                plane(i,j,1) = mdot
                plane(i,j,2) = pm1*mdot + pm5*dA(1,i,j,kf)
                plane(i,j,3) = pm2*mdot + pm5*dA(2,i,j,kf)
                plane(i,j,4) = pm3*mdot + pm6*dA(3,i,j,kf)
                plane(i,j,5) = pm4*mdot + Omega*pm6*dA(3,i,j,kf)
            end do
            end do
        else
            ! Interior 2 <= kf <= nk-1
            do j = j0, j1
            !DIR$ IVDEP
            !GCC$ IVDEP
            do i = 1, ni-1
                call accum_corners(i, j, kf, 1.0e0, pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
                mdot = mf1*dA(1,i,j,kf) + mf2*dA(2,i,j,kf) + mf3*dA(3,i,j,kf)
                plane(i,j,1) = mdot
                plane(i,j,2) = pm1*mdot + pm5*dA(1,i,j,kf)
                plane(i,j,3) = pm2*mdot + pm5*dA(2,i,j,kf)
                plane(i,j,4) = pm3*mdot + pm6*dA(3,i,j,kf)
                plane(i,j,5) = pm4*mdot + Omega*pm6*dA(3,i,j,kf)
            end do
            end do
        end if

    contains
        pure subroutine accum_corners(i, j, k, wfac, pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3)
            ! Accumulates the 4 face corners (i:i+1,j:j+1,k), same
            ! summation order as the original sequential accum() calls.
            integer, intent(in) :: i, j, k
            real, intent(in) :: wfac
            real, intent(out) :: pm1, pm2, pm3, pm4, pm5, pm6, mf1, mf2, mf3
            real :: dp1, dp2, dp3, dp4, w
            real :: g1, g2, g3, g4
            dp1 = P(i,j,k)     - P_offset
            dp2 = P(i+1,j,k)   - P_offset
            dp3 = P(i,j+1,k)   - P_offset
            dp4 = P(i+1,j+1,k) - P_offset
            ! Vx, Vr and r*Vt come from the conserved state rather than
            ! their own nodal arrays: cons = (rho, rho*Vx, rho*Vr,
            ! rho*r*Vt, rho*e), so Vx = c2/c1, Vr = c3/c1, r*Vt = c4/c1
            ! exactly. That drops three streamed fields (9 nodal -> 7,
            ! ~12.5 B/cell) for one reciprocal per corner, which is the
            ! right trade on a kernel that runs at DRAM bandwidth.
            ! Recomputed here, never precomputed into a buffer: a buffer
            ! would write more than it saves. See section 20.
            g1 = 1.0e0/cons(i,j,k,1)
            g2 = 1.0e0/cons(i+1,j,k,1)
            g3 = 1.0e0/cons(i,j+1,k,1)
            g4 = 1.0e0/cons(i+1,j+1,k,1)
            pm1 = 0.25e0*cons(i,j,k,2)*g1 + 0.25e0*cons(i+1,j,k,2)*g2 &
                + 0.25e0*cons(i,j+1,k,2)*g3 + 0.25e0*cons(i+1,j+1,k,2)*g4
            pm2 = 0.25e0*cons(i,j,k,3)*g1 + 0.25e0*cons(i+1,j,k,3)*g2 &
                + 0.25e0*cons(i,j+1,k,3)*g3 + 0.25e0*cons(i+1,j+1,k,3)*g4
            pm3 = 0.25e0*cons(i,j,k,4)*g1 + 0.25e0*cons(i+1,j,k,4)*g2 &
                + 0.25e0*cons(i,j+1,k,4)*g3 + 0.25e0*cons(i+1,j+1,k,4)*g4
            ! Stagnation enthalpy from the conserved state and the pressure,
            ! not its own nodal array: h = u + P/rho is the definition of
            ! enthalpy, so ho = u + P/rho + V^2/2 = e + P/rho = (c5 + P)/c1
            ! exactly, for any fluid (RealFluid.get_h IS u + P/rho;
            ! PerfectFluid's gamma*u + R*T_dtm is the same expression once
            ! P/rho is expanded). The reciprocal is the one already formed
            ! for the velocity components and P is already loaded for dp, so
            ! this trades a streamed nodal field for an add and a multiply.
            ! RAW P, not dp: stagnation enthalpy carries no pressure offset.
            ! All four accumulations in this file must spell it identically --
            ! correct_cusp_kface_du recomputes what the sweep accumulated and
            ! subtracts the two, so a different association leaves a last-bit
            ! residue on the seam planes.
            pm4 = 0.25e0*(cons(i,j,k,5)+P(i,j,k))*g1 + 0.25e0*(cons(i+1,j,k,5)+P(i+1,j,k))*g2 &
                + 0.25e0*(cons(i,j+1,k,5)+P(i,j+1,k))*g3 + 0.25e0*(cons(i+1,j+1,k,5)+P(i+1,j+1,k))*g4
            pm5 = 0.25e0*dp1 + 0.25e0*dp2 + 0.25e0*dp3 + 0.25e0*dp4
            pm6 = 0.25e0*r(i,j,k)*dp1 + 0.25e0*r(i+1,j,k)*dp2 &
                + 0.25e0*r(i,j+1,k)*dp3 + 0.25e0*r(i+1,j+1,k)*dp4
            w = 0.25e0*wfac
            mf1 = w*cons(i,j,k,2) + w*cons(i+1,j,k,2) + w*cons(i,j+1,k,2) + w*cons(i+1,j+1,k,2)
            mf2 = w*cons(i,j,k,3) + w*cons(i+1,j,k,3) + w*cons(i,j+1,k,3) + w*cons(i+1,j+1,k,3)
            ! rho*Vt_rel = rho*Vt - Omega*rho*r = c4/r - Omega*c1*r
            mf3 = w*(cons(i,j,k,4)/r(i,j,k) - Omega*cons(i,j,k,1)*r(i,j,k)) &
                + w*(cons(i+1,j,k,4)/r(i+1,j,k) - Omega*cons(i+1,j,k,1)*r(i+1,j,k)) &
                + w*(cons(i,j+1,k,4)/r(i,j+1,k) - Omega*cons(i,j+1,k,1)*r(i,j+1,k)) &
                + w*(cons(i+1,j+1,k,4)/r(i+1,j+1,k) - Omega*cons(i+1,j+1,k,1)*r(i+1,j+1,k))
        end subroutine accum_corners
    end subroutine kface_flow_plane


    subroutine correct_cusp_kface_du(P, P_offset, r, &
                                     cons, Omega, dAk, &
                                     wall_lo, wall_hi, dU, &
                                     i_cusp_start, i_cusp_end, &
                                     j_cusp_start, j_cusp_end, ni, nj, nk)
        ! Correct the residual for the cusp k-face coupling (matching Multall).
        ! Runs over the (i, j) rectangle the cusp patch covers: j is bounded
        ! rather than the full extent because a blade that stops short of the
        ! casing or hub leaves a gap with no trailing edge to cut, whose k
        ! faces are a periodic seam needing no correction.
        ! Mass: full TFLUX average across the seam.
        ! Axial and radial momentum: rebuild both faces from seam-averaged
        ! mdot, velocity and pressure, with per-face dAk only.
        ! Angular momentum and energy: seam-averaged mdot times seam-averaged
        ! rVt and ho, and the mean moment of pressure, the same on both faces.
        ! The mean of the two raw fluxes would add
        ! 0.25*(mdot_lo - mdot_hi)*(ho_lo - ho_hi), which moves energy with no
        ! net mass. Where the flow leaves the cusp on both sides that is from
        ! the cold side to the hot, so a difference grows until the pressure
        ! is negative.
        !
        ! Deferred form for the rolling-buffer sweep: the seam couples the
        ! k=1 and k=nk faces, whose flows are long retired from the rolling
        ! buffers, so during the sweep the two seam cells accumulate the raw
        ! (wall-masked) one-sided fluxes and this pass afterwards adds the
        ! difference between the corrected and raw seam fluxes to dU. The raw
        ! fluxes are recomputed here from the nodal fields exactly as
        ! kface_flow_plane built them (the wall mask weights mf only, so pm
        ! is shared with the unmasked seam factors); nothing mutates the
        ! nodal inputs between the sweep and this pass, so the recompute
        ! matches the sweep's values. Same arithmetic as correcting the flux
        ! before accumulation, up to float reassociation. (nk=2, where the
        ! two seam cells coincide, is not supported and must be excluded by
        ! the caller.)

        implicit none
        integer, intent(in) :: ni, nj, nk
        real, intent(in) :: P(ni, nj, nk), r(ni, nj, nk)
        real, intent(in) :: P_offset
        real, intent(in) :: cons(ni, nj, nk, 5)
        real, intent(in) :: Omega
        real, intent(in) :: dAk(3, ni-1, nj-1, nk)
        real, intent(in) :: wall_lo(ni-1, nj-1)
        real, intent(in) :: wall_hi(ni-1, nj-1)
        real, intent(inout) :: dU(ni-1, nj-1, nk-1, 5)
        integer, intent(in) :: i_cusp_start, i_cusp_end
        integer, intent(in) :: j_cusp_start, j_cusp_end

        integer :: i, j
        real :: pm_lo(6), mf_lo(3), mdot_lo
        real :: pm_hi(6), mf_hi(3), mdot_hi
        real :: pmd(6), mfm(3), mdm_lo, mdm_hi
        real :: raw_lo(5), raw_hi(5), corr_lo(5), corr_hi(5)
        real :: Vx_avg, Vr_avg, rVt_avg, ho_avg, P_avg, mdot_avg, torque

        do j = j_cusp_start, j_cusp_end-1
        do i = i_cusp_start, i_cusp_end-1
            ! Seam-averaged (unmasked) per-mass and mass-flux factors at k=1.
            pm_lo = 0.0e0; mf_lo = 0.0e0
            call accum(pm_lo, mf_lo, i,   j,   1, 1.0e0)
            call accum(pm_lo, mf_lo, i+1, j,   1, 1.0e0)
            call accum(pm_lo, mf_lo, i,   j+1, 1, 1.0e0)
            call accum(pm_lo, mf_lo, i+1, j+1, 1, 1.0e0)
            mdot_lo = mf_lo(1)*dAk(1,i,j,1) + mf_lo(2)*dAk(2,i,j,1) &
                    + mf_lo(3)*dAk(3,i,j,1)

            ! Seam-averaged (unmasked) factors at k=nk.
            pm_hi = 0.0e0; mf_hi = 0.0e0
            call accum(pm_hi, mf_hi, i,   j,   nk, 1.0e0)
            call accum(pm_hi, mf_hi, i+1, j,   nk, 1.0e0)
            call accum(pm_hi, mf_hi, i,   j+1, nk, 1.0e0)
            call accum(pm_hi, mf_hi, i+1, j+1, nk, 1.0e0)
            mdot_hi = mf_hi(1)*dAk(1,i,j,nk) + mf_hi(2)*dAk(2,i,j,nk) &
                    + mf_hi(3)*dAk(3,i,j,nk)

            ! Raw (wall-masked) seam fluxes exactly as the sweep accumulated
            ! them: masked mf, unmasked pm (pm_lo/pm_hi carry the identical
            ! values, the mask never touches pm), assembled as put_flow does.
            pmd = 0.0e0; mfm = 0.0e0
            call accum(pmd, mfm, i,   j,   1, wall_lo(i,j))
            call accum(pmd, mfm, i+1, j,   1, wall_lo(i,j))
            call accum(pmd, mfm, i,   j+1, 1, wall_lo(i,j))
            call accum(pmd, mfm, i+1, j+1, 1, wall_lo(i,j))
            mdm_lo = mfm(1)*dAk(1,i,j,1) + mfm(2)*dAk(2,i,j,1) &
                   + mfm(3)*dAk(3,i,j,1)
            raw_lo(1) = mdm_lo
            raw_lo(2) = pm_lo(1)*mdm_lo + pm_lo(5)*dAk(1,i,j,1)
            raw_lo(3) = pm_lo(2)*mdm_lo + pm_lo(5)*dAk(2,i,j,1)
            raw_lo(4) = pm_lo(3)*mdm_lo + pm_lo(6)*dAk(3,i,j,1)
            raw_lo(5) = pm_lo(4)*mdm_lo + Omega*pm_lo(6)*dAk(3,i,j,1)

            pmd = 0.0e0; mfm = 0.0e0
            call accum(pmd, mfm, i,   j,   nk, wall_hi(i,j))
            call accum(pmd, mfm, i+1, j,   nk, wall_hi(i,j))
            call accum(pmd, mfm, i,   j+1, nk, wall_hi(i,j))
            call accum(pmd, mfm, i+1, j+1, nk, wall_hi(i,j))
            mdm_hi = mfm(1)*dAk(1,i,j,nk) + mfm(2)*dAk(2,i,j,nk) &
                   + mfm(3)*dAk(3,i,j,nk)
            raw_hi(1) = mdm_hi
            raw_hi(2) = pm_hi(1)*mdm_hi + pm_hi(5)*dAk(1,i,j,nk)
            raw_hi(3) = pm_hi(2)*mdm_hi + pm_hi(5)*dAk(2,i,j,nk)
            raw_hi(4) = pm_hi(3)*mdm_hi + pm_hi(6)*dAk(3,i,j,nk)
            raw_hi(5) = pm_hi(4)*mdm_hi + Omega*pm_hi(6)*dAk(3,i,j,nk)

            ! Seam-averaged Vx, Vr, rVt, ho and P, (unmasked) mdot, and the
            ! moment of pressure.
            Vx_avg   = 0.5e0*(pm_lo(1) + pm_hi(1))
            Vr_avg   = 0.5e0*(pm_lo(2) + pm_hi(2))
            rVt_avg  = 0.5e0*(pm_lo(3) + pm_hi(3))
            ho_avg   = 0.5e0*(pm_lo(4) + pm_hi(4))
            P_avg    = 0.5e0*(pm_lo(5) + pm_hi(5))
            mdot_avg = 0.5e0*(mdot_lo + mdot_hi)
            torque   = 0.5e0*(pm_lo(6)*dAk(3,i,j,1) + pm_hi(6)*dAk(3,i,j,nk))

            ! Corrected seam fluxes. Mass (m=1): full TFLUX average of the
            ! raw fluxes, shared by both faces.
            corr_lo(1) = 0.5e0*(raw_lo(1) + raw_hi(1))
            corr_hi(1) = corr_lo(1)

            ! Axial momentum (m=2): rebuild both faces from averaged
            ! mdot*Vx + P*Ax, using each face's own dAk(1,...).
            corr_lo(2) = mdot_avg*Vx_avg + P_avg*dAk(1,i,j,1)
            corr_hi(2) = mdot_avg*Vx_avg + P_avg*dAk(1,i,j,nk)

            ! Radial momentum (m=3): same with dAk(2,...).
            corr_lo(3) = mdot_avg*Vr_avg + P_avg*dAk(2,i,j,1)
            corr_hi(3) = mdot_avg*Vr_avg + P_avg*dAk(2,i,j,nk)

            ! Angular momentum (m=4) and energy (m=5): rebuilt from the same
            ! averages, one flux for both faces.
            corr_lo(4) = mdot_avg*rVt_avg + torque
            corr_hi(4) = corr_lo(4)
            corr_lo(5) = mdot_avg*ho_avg + Omega*torque
            corr_hi(5) = corr_lo(5)

            ! Apply to the residual: the k=1 cell reads face 1 with + sign,
            ! the k=nk-1 cell reads face nk with - sign.
            dU(i,j,1,1) = dU(i,j,1,1) + (corr_lo(1) - raw_lo(1))
            dU(i,j,1,2) = dU(i,j,1,2) + (corr_lo(2) - raw_lo(2))
            dU(i,j,1,3) = dU(i,j,1,3) + (corr_lo(3) - raw_lo(3))
            dU(i,j,1,4) = dU(i,j,1,4) + (corr_lo(4) - raw_lo(4))
            dU(i,j,1,5) = dU(i,j,1,5) + (corr_lo(5) - raw_lo(5))
            dU(i,j,nk-1,1) = dU(i,j,nk-1,1) - (corr_hi(1) - raw_hi(1))
            dU(i,j,nk-1,2) = dU(i,j,nk-1,2) - (corr_hi(2) - raw_hi(2))
            dU(i,j,nk-1,3) = dU(i,j,nk-1,3) - (corr_hi(3) - raw_hi(3))
            dU(i,j,nk-1,4) = dU(i,j,nk-1,4) - (corr_hi(4) - raw_hi(4))
            dU(i,j,nk-1,5) = dU(i,j,nk-1,5) - (corr_hi(5) - raw_hi(5))
        end do
        end do

    contains
        pure subroutine accum(pm, mf, i, j, k, wfac)
            real, intent(inout) :: pm(6), mf(3)
            integer, intent(in) :: i, j, k
            real, intent(in) :: wfac
            real :: dp, w, g
            dp = P(i,j,k) - P_offset
            ! Vx, Vr and r*Vt from the conserved state, spelled as
            ! kface_flow_plane's accum_corners spells them -- one reciprocal,
            ! then c2/c1, c3/c1, c4/c1 -- because that is what makes this
            ! pass's raw recompute match the flux the sweep actually
            ! accumulated. It used to read the nodal velocity arrays, which
            ! were the same numbers by a different route: Vx = c2/c1 either
            ! way, but r*Vt arrived as r*(c4/(c1*r)) rather than c4/c1, so
            ! the two spellings could part company in the last bit.
            g = 1.0e0/cons(i,j,k,1)
            pm(1) = pm(1) + 0.25e0*cons(i,j,k,2)*g
            pm(2) = pm(2) + 0.25e0*cons(i,j,k,3)*g
            pm(3) = pm(3) + 0.25e0*cons(i,j,k,4)*g
            ! Same spelling as the sweep's accum_corners (see there).
            pm(4) = pm(4) + 0.25e0*(cons(i,j,k,5)+P(i,j,k))*g
            pm(5) = pm(5) + 0.25e0*dp
            pm(6) = pm(6) + 0.25e0*r(i,j,k)*dp
            w = 0.25e0*wfac
            mf(1) = mf(1) + w*cons(i,j,k,2)
            mf(2) = mf(2) + w*cons(i,j,k,3)
            ! rho*Vt_rel = rho*Vt - Omega*rho*r = c4/r - Omega*c1*r
            mf(3) = mf(3) + w*(cons(i,j,k,4)/r(i,j,k) &
                               - Omega*cons(i,j,k,1)*r(i,j,k))
        end subroutine accum
    end subroutine correct_cusp_kface_du


    ! =================================================================
    ! Implicit residual smoothing primitives, shared by every consumer:
    ! smooth_residual_tri_tiled serves both the fine grid and the
    ! coarse-MG path, which hands it to its `smoother` dummy argument.
    ! They live here rather than being contained in it so the
    ! two cannot drift apart -- an earlier version of this file had the
    ! j/k sweeps duplicated into a bench arm, and identical-code folding
    ! then merged the two symbols and silently corrupted every timing
    ! that involved either.
    ! =================================================================



    ! Thomas forward-sweep factors for the constant-coefficient Neumann
    ! tridiagonal along a line of length n: a = c = -sf, b = 1+2sf interior,
    ! b = 1+sf at the two ends. Returns cp (eliminated super-diagonal) and
    ! minv = 1/pivot, so a line solve is:
    !   x(1)   = d(1)*minv(1)
    !   x(i)   = (d(i) + sf*x(i-1))*minv(i)          i = 2..n   (forward)
    !   x(i)   = x(i) - cp(i)*x(i+1)                 i = n-1..1 (back-sub)
    ! An n=1 line has no neighbours -> operator is the identity (minv=1).
    subroutine irs_tri_coeffs(e, n, cp, minv)
        implicit none
        real, intent(in)     :: e
        integer, intent(in)  :: n
        real, intent(out)    :: cp(n), minv(n)
        integer :: ii

        if (n == 1) then
            minv(1) = 1.0e0
            cp(1)   = 0.0e0
            return
        end if

        minv(1) = 1.0e0 / (1.0e0 + e)
        cp(1)   = -e * minv(1)
        do ii = 2, n-1
            minv(ii) = 1.0e0 / ((1.0e0 + 2.0e0*e) + e*cp(ii-1))
            cp(ii)   = -e * minv(ii)
        end do
        minv(n) = 1.0e0 / ((1.0e0 + e) + e*cp(n-1))
        cp(n)   = 0.0e0
    end subroutine irs_tri_coeffs


    ! ---- line kernels -----------------------------------------------
    ! Each takes its two operands as SEPARATE dummies, one defined and one
    ! not. Written inline as dU(i,j,k,m) against dU(i,j-1,k,m), GCC cannot
    ! prove the rows disjoint and emits a runtime overlap test plus two
    ! copies of every body ("loop versioned for vectorization because of
    ! possible aliasing"). As dummies the standard forbids the caller from
    ! aliasing them, so the test disappears: -1.95%, bitwise.

    subroutine irs_line_scale(x, mm, n)
        implicit none
        integer, intent(in) :: n
        real, intent(in)    :: mm
        real, intent(inout) :: x(n)
        integer :: ii
        do ii = 1, n
            x(ii) = x(ii) * mm
        end do
    end subroutine irs_line_scale

    subroutine irs_line_fwd(x, xprev, e, mm, n)
        implicit none
        integer, intent(in) :: n
        real, intent(in)    :: e, mm
        real, intent(in)    :: xprev(n)
        real, intent(inout) :: x(n)
        integer :: ii
        do ii = 1, n
            x(ii) = (x(ii) + e*xprev(ii)) * mm
        end do
    end subroutine irs_line_fwd

    subroutine irs_line_back(x, xnext, cc, n)
        implicit none
        integer, intent(in) :: n
        real, intent(in)    :: cc
        real, intent(in)    :: xnext(n)
        real, intent(inout) :: x(n)
        integer :: ii
        do ii = 1, n
            x(ii) = x(ii) - cc*xnext(ii)
        end do
    end subroutine irs_line_back


    ! ---- blocked transpose ------------------------------------------
    ! src(i,jj) -> tl(jj,i) through IRS_TB x IRS_TB blocks. The staging
    ! read is IRS_TB contiguous floats per lane (one vector load); the
    ! write-out is IRS_TB contiguous lanes per i (one vector store). Only
    ! the in-block transpose is strided, over 256 bytes that never leave
    ! the register file.
    !
    ! Written the obvious way -- do i; do jj; tl(jj,i) = src(i,jj) -- the
    ! inner loop strides src by nci elements (1088 bytes at nci=272) and
    ! the compiler emits one scalar load per element. That is invisible in
    ! the vectorization report, which calls the surrounding loop
    ! "vectorized": the i-solve took 53.6% of the smoother's time while
    ! moving 20% of its traffic, and the disassembly showed 266 scalar
    ! vmovss against 190 vector vmovups with no gather instructions at all.

    ! ldt is the tile's leading dimension, always IRS_BJ. Passed rather
    ! than taken from the module parameter because f2py wraps every public
    ! module procedure and cannot resolve a parameter used in a dummy's
    ! dimension.
    subroutine irs_gather_tile(src, tl, ldt, n, nb_in)
        implicit none
        integer, intent(in) :: ldt, n, nb_in
        real, intent(in)    :: src(n, nb_in)
        real, intent(inout) :: tl(ldt, n)
        real    :: blk(IRS_TB, IRS_TB)
        integer :: ib, jb, ii, jj, nfull_i, nfull_j

        nfull_i = (n / IRS_TB) * IRS_TB
        nfull_j = (nb_in / IRS_TB) * IRS_TB
        do jb = 1, nfull_j, IRS_TB
            do ib = 1, nfull_i, IRS_TB
                do jj = 1, IRS_TB
                    do ii = 1, IRS_TB
                        blk(ii,jj) = src(ib+ii-1, jb+jj-1)
                    end do
                end do
                do ii = 1, IRS_TB
                    do jj = 1, IRS_TB
                        tl(jb+jj-1, ib+ii-1) = blk(ii,jj)
                    end do
                end do
            end do
        end do
        do jj = 1, nfull_j
            do ii = nfull_i+1, n
                tl(jj,ii) = src(ii,jj)
            end do
        end do
        do jj = nfull_j+1, nb_in
            do ii = 1, n
                tl(jj,ii) = src(ii,jj)
            end do
        end do
    end subroutine irs_gather_tile

    subroutine irs_scatter_tile(dst, tl, ldt, n, nb_in)
        implicit none
        integer, intent(in) :: ldt, n, nb_in
        real, intent(inout) :: dst(n, nb_in)
        real, intent(in)    :: tl(ldt, n)
        real    :: blk(IRS_TB, IRS_TB)
        integer :: ib, jb, ii, jj, nfull_i, nfull_j

        nfull_i = (n / IRS_TB) * IRS_TB
        nfull_j = (nb_in / IRS_TB) * IRS_TB
        do jb = 1, nfull_j, IRS_TB
            do ib = 1, nfull_i, IRS_TB
                do ii = 1, IRS_TB
                    do jj = 1, IRS_TB
                        blk(ii,jj) = tl(jb+jj-1, ib+ii-1)
                    end do
                end do
                do jj = 1, IRS_TB
                    do ii = 1, IRS_TB
                        dst(ib+ii-1, jb+jj-1) = blk(ii,jj)
                    end do
                end do
            end do
        end do
        do jj = 1, nfull_j
            do ii = nfull_i+1, n
                dst(ii,jj) = tl(jj,ii)
            end do
        end do
        do jj = nfull_j+1, nb_in
            do ii = 1, n
                dst(ii,jj) = tl(jj,ii)
            end do
        end do
    end subroutine irs_scatter_tile


    ! ---- the tile recurrence, one i-column against the previous -------
    subroutine irs_tile_solve(tl, ldt, e, cpi, minvi, nci, nb_in)
        implicit none
        integer, intent(in) :: ldt, nci, nb_in
        real, intent(in)    :: e
        real, intent(in)    :: cpi(nci), minvi(nci)
        real, intent(inout) :: tl(ldt, nci)
        integer :: i

        call irs_line_scale(tl(1,1), minvi(1), nb_in)
        do i = 2, nci
            call irs_line_fwd(tl(1,i), tl(1,i-1), e, minvi(i), nb_in)
        end do
        do i = nci-1, 1, -1
            call irs_line_back(tl(1,i), tl(1,i+1), cpi(i), nb_in)
        end do
    end subroutine irs_tile_solve


    ! ---- j+k solves, fused over i-strips ------------------------------
    ! Each strip is carried through BOTH direction solves before the next
    ! strip is touched, so it is read from and written to memory once for
    ! the pair instead of once each.
    !
    ! The saving is smaller than the touch count suggests, and it is worth
    ! knowing why. Run separately, the j-solve's back-substitution
    ! re-reads what its forward pass just wrote out of one (nci,ncj)
    ! plane -- 70 KB, L2-resident -- not out of DRAM, and the k-solve gets
    ! the same plane-to-plane reuse. So each already cost ~1R+1W of DRAM
    ! and fusing them saves one of two, not three of four. Measured
    ! -12.2% on the whole smoother, bitwise. A second effect probably
    ! contributes: the k back-substitution DESCENDS over a 3.9 MB
    ! per-component volume against prefetchers that favour ascending
    ! streams, and inside a strip that descent stays in L2.
    !
    ! Bitwise: for fixed (i,k,m) the j-recurrence touches only that j-line
    ! and lines at different i are independent, so restricting to a strip
    ! changes only the order in which independent lines are solved; same
    ! for k. Inside a strip the k-solve consumes columns the j-solve has
    ! already finished, so the dependency is respected exactly.
    subroutine irs_jk_strips(dU, e, cpj, minvj, cpk, minvk, nci, ncj, nck, w)
        implicit none
        ! Strip width: IRS_W serially; narrower under OpenMP when that is what
        ! it takes to give every thread work (columns are independent, so the
        ! width never changes a result).
        integer, intent(in) :: nci, ncj, nck, w
        real, intent(in)    :: e
        real, intent(in)    :: cpj(ncj), minvj(ncj), cpk(nck), minvk(nck)
        real, intent(inout) :: dU(nci, ncj, nck, 5)
        integer :: i0, nw, m

        ! Orphaned worksharing loop: inside smooth_residual_tri_tiled's
        ! parallel region it splits (m, strip) over the team; called serially
        ! it is a plain loop.
        !$omp do collapse(2) schedule(static) private(nw)
        do m = 1, 5
        do i0 = 1, nci, w
            nw = min(w, nci - i0 + 1)
            call irs_jk_strip(dU, e, cpj, minvj, cpk, minvk, nci, ncj, nck, &
                              i0, nw, m)
        end do
        end do
        !$omp end do
    end subroutine irs_jk_strips


    ! One (component, i-strip) of irs_jk_strips: the j-solve then the k-solve
    ! on columns i0..i0+nw-1 of component m.
    !
    ! NOINLINE, for the OpenMP build. Inlined into the region GCC outlines
    ! for the parallel loop, the line kernels lose the no-alias guarantee
    ! their separate dummies give them, and every one is versioned for
    ! vectorization behind a runtime overlap test again (see "line kernels"
    ! above). Kept out of line, they inline here instead, into an ordinary
    ! procedure, exactly as in the serial build.
    subroutine irs_jk_strip(dU, e, cpj, minvj, cpk, minvk, nci, ncj, nck, &
                            i0, nw, m)
        implicit none
        !GCC$ ATTRIBUTES noinline :: irs_jk_strip
        integer, intent(in) :: nci, ncj, nck, i0, nw, m
        real, intent(in)    :: e
        real, intent(in)    :: cpj(ncj), minvj(ncj), cpk(nck), minvk(nck)
        real, intent(inout) :: dU(nci, ncj, nck, 5)
        integer :: j, k
        real    :: mm, cc

        ! Plane k's k-forward step runs right after its j-solve,
        ! while the plane is still in L1; only the k back substitution is a
        ! separate pass. Same operations per element in the same order:
        ! plane k is j-solved before its k step, and plane k-1 k-forwarded.
        do k = 1, nck
            if (ncj >= 2) then
                call irs_line_scale(dU(i0,1,k,m), minvj(1), nw)
                do j = 2, ncj
                    call irs_line_fwd(dU(i0,j,k,m), dU(i0,j-1,k,m), e, &
                                      minvj(j), nw)
                end do
                do j = ncj-1, 1, -1
                    call irs_line_back(dU(i0,j,k,m), dU(i0,j+1,k,m), &
                                       cpj(j), nw)
                end do
            end if
            if (nck >= 2) then
                mm = minvk(k)
                if (k == 1) then
                    do j = 1, ncj
                        call irs_line_scale(dU(i0,j,1,m), mm, nw)
                    end do
                else
                    do j = 1, ncj
                        call irs_line_fwd(dU(i0,j,k,m), dU(i0,j,k-1,m), e, &
                                          mm, nw)
                    end do
                end if
            end if
        end do

        if (nck >= 2) then
            do k = nck-1, 1, -1
                cc = cpk(k)
                do j = 1, ncj
                    call irs_line_back(dU(i0,j,k,m), dU(i0,j,k+1,m), &
                                       cc, nw)
                end do
            end do
        end if

    end subroutine irs_jk_strip


    ! One (j-panel, k-chunk) tile of set_residual's fused walk: cells
    ! jp0..jp1 x k0..k1. Exactly the serial walk's body; the only addition is
    ! that the rolling k-face plane is primed with face k0 rather than face 1.
    subroutine residual_tile(P, P_offset, r, cons, Omega, dAi, dAj, dAk, &
            f_body, walli1, wallni, wallj1, wallnj, wallk1, wallnk, dU, &
            planes, rows, jp0, jp1, k0, k1, njp, ni, nj, nk, &
            irs_fuse, e, cp, minv, itile)
        use iso_c_binding, only: c_int32_t
        integer, intent(in) :: jp0, jp1, k0, k1, njp, ni, nj, nk
        ! IRS i-solve fused into the tile when irs_fuse /= 0: coefficient e,
        ! i-direction Thomas factors cp/minv (nci each) and an
        ! IRS_BJ*(ni-1) transpose pad. All ignored when irs_fuse == 0.
        integer, intent(in) :: irs_fuse
        real, intent(in) :: e
        real, intent(in) :: cp(*), minv(*)
        real, intent(inout) :: itile(*)
        real, intent(in) :: cons(ni, nj, nk, 5)
        real, intent(in) :: P(ni, nj, nk)
        real, intent(in) :: P_offset
        real, intent(in) :: r(ni, nj, nk)
        real, intent(in) :: Omega
        real, intent(in) :: dAi(3, ni, nj-1, nk-1)
        real, intent(in) :: dAj(3, ni-1, nj, nk-1)
        real, intent(in) :: dAk(3, ni-1, nj-1, nk)
        real, intent(in) :: f_body(ni-1, nj-1, nk-1, 5)
        real, intent(in) :: walli1(nj-1, nk-1)
        real, intent(in) :: wallni(nj-1, nk-1)
        real, intent(in) :: wallj1(ni-1, nk-1)
        real, intent(in) :: wallnj(ni-1, nk-1)
        real, intent(in) :: wallk1(ni-1, nj-1)
        real, intent(in) :: wallnk(ni-1, nj-1)
        real, intent(inout) :: dU(ni-1, nj-1, nk-1, 5)
        real, intent(inout) :: planes(ni, njp, 5, 2)
        real, intent(inout) :: rows(ni, 5, 3)

        call ember_residual_tile(P, P_offset, r, cons, Omega, dAi, dAj, dAk, &
            f_body, walli1, wallni, wallj1, wallnj, wallk1, wallnk, dU, &
            planes, rows, int(jp0, c_int32_t), int(jp1, c_int32_t), &
            int(k0, c_int32_t), int(k1, c_int32_t), int(njp, c_int32_t), &
            int(ni, c_int32_t), int(nj, c_int32_t), int(nk, c_int32_t), &
            int(irs_fuse, c_int32_t), e, cp, minv, itile)
    end subroutine residual_tile

end module residual_helpers


! =====================================================================
! v3 unscaled residual: single pass over precomputed nodal primitives.
! Per-mass (perm) and mass-flux (mflux) factors are read directly from
! cached nodal arrays (vx, vr, vt, ho) and assembled per face; the
! relative tangential velocity (Vt - Omega*r) is derived inline rather
! than read from its own stored array (see accum() in each face helper).
!
! k-slab cache blocking and rolling-buffer fusion
! -----------------------------------------------
! The three face-direction sweeps are tiled over slabs of kb cell planes
! (1 <= kb <= nk-1) so a slab's nodal input planes stay cache-resident
! across all three directions. Within a slab each direction fuses its
! face-flow computation with its dU accumulate through a rolling buffer,
! so no slab-sized flow scratch exists:
!   - i+j-directions: fused per (j,k) row into a single dU write -- the
!     i-face row (rows slot 1) and the rolling j-face pair (rows slots
!     2/3) are both consumed in one expression (i-diff + f_body + j-diff),
!     cutting dU from three touches per slab (write, RMW, RMW) to two;
!   - k-direction: an alternating face-plane pair (planes slots 1/2),
!     persisting across the slab boundary (the intervening i/j phases
!     touch only rows), so the shared face plane carries automatically.
!
! Unlike the staged version, dU accumulates in two stages (the fused i+j
! write dU = i-diff + f_body + j-diff, then += k-diff) instead of one
! fused seven-term expression: the per-face flow values are identical, but
! the final sum is reassociated, so results differ from the staged kernel
! by a few ulp on near-cancelling cells. This is a deliberate, bounded
! float32 tolerance in exchange for keeping the slab tiling together
! with the rolling buffers (the bitwise-preserving alternative needed a
! single all-direction sweep, which measured slower at large planes).
!
! The cusp seam (k=1 face coupled to k=nk) is non-local in k and is
! applied as a deferred O(surface) correction to dU after the sweep
! (see correct_cusp_kface_du).
! =====================================================================

subroutine set_residual( &
    cons, P, P_offset, &
    r, Omega, dAi, dAj, dAk, &
    f_body, &
    dU, &
    planes, rows, &
    walli1, wallj1, wallk1, &
    wallni, wallnj, wallnk, &
    i_cusp_start, i_cusp_end, &
    j_cusp_start, j_cusp_end, &
    kb, njp, ni, nj, nk, &
    sf_i, irs, nirs, &
    tpool, npool, ntp &
    )

    use residual_helpers
    use omp_pool
    use iso_c_binding, only: c_int32_t

    implicit none

    real, intent(in) :: cons(ni, nj, nk, 5)
    real, intent(in) :: P(ni, nj, nk)
    real, intent(in) :: P_offset
    real, intent(in) :: r(ni, nj, nk)
    real, intent(in) :: Omega
    real, intent(in) :: dAi(3, ni, nj-1, nk-1)
    real, intent(in) :: dAj(3, ni-1, nj, nk-1)
    real, intent(in) :: dAk(3, ni-1, nj-1, nk)
    real, intent(in) :: f_body(ni-1, nj-1, nk-1, 5)
    real, intent(in) :: walli1(nj-1, nk-1)
    real, intent(in) :: wallni(nj-1, nk-1)
    real, intent(in) :: wallj1(ni-1, nk-1)
    real, intent(in) :: wallnj(ni-1, nk-1)
    real, intent(in) :: wallk1(ni-1, nj-1)
    real, intent(in) :: wallnk(ni-1, nj-1)
    integer, intent(in) :: i_cusp_start, i_cusp_end
    integer, intent(in) :: j_cusp_start, j_cusp_end
    real, intent(inout) :: dU(ni-1, nj-1, nk-1, 5)
    ! Two transient rolling flow-scratch buffers: planes holds the k-face
    ! plane pair (slots pa/pb), rows holds the i-face row (slot 1) and the
    ! j-face row pair (slots ja/jb alternating 2/3). Caller backs these with
    ! block.scratch, the one arena, which is pure transient scratch -- the
    ! layout here is private to this call. njp is planes' padded j-extent, chosen by the
    ! caller: nj+1 whenever ni*nj*4 bytes is a whole page multiple (e.g.
    ! ni=128, nj=96: 48 KB exactly), so the ten concurrent component streams
    ! of the k-accumulate (5 components x pa/pb) never 4K-alias into the
    ! same L1 sets; nj otherwise (measured: an unconditional pad costs ~5%
    ! at small blocks it does not help).
    real, intent(inout) :: planes(ni, njp, 5, 2)
    real, intent(inout) :: rows(ni, 5, 3)
    integer, intent(in) :: kb, njp, ni, nj, nk
    ! IRS i-solve fused into the walk (see "Fused IRS i-solve" below):
    ! sf_i > 0 turns it on, and the caller then runs only the j+k half of the
    ! smoother (smooth_residual_tri_jk). irs is [cpi | minvi | thread 0's
    ! transpose pad], residual_irs_len(ni) floats; nirs is its length.
    real, intent(in) :: sf_i
    integer, intent(in) :: nirs
    real, intent(inout) :: irs(nirs)
    ! Per-thread copies of planes/rows (and the IRS pad when fused) for
    ! threads 1.. (see omp_pool.f90).
    integer, intent(in) :: npool, ntp
    real, intent(inout) :: tpool(npool, ntp)

    integer :: jbw, npanel, nch, ntile, t, ip, ic, jp0, jp1, k0, k1, nt, tid, nplane
    integer :: nci, fuse, nrow

    ! ===== j-panel over the k walk =====
    ! What the walk CARRIES from one k to the next is the rolling k-face
    ! plane pair, ni*njp*5*2*4 bytes -- 720 KB on a 273x65x57 block, which
    ! is nowhere near a 256 KB L2. So plane k, written on step k, is
    ! evicted before step k+1 reads it, and every one of the five
    ! components round-trips through L3; with eight ranks on a socket that
    ! carry alone asks for more than the 20 MB they share.
    !
    ! Walking the whole k sweep over a panel of j rows bounds that carry
    ! instead. It does not change how much nodal data is read -- each panel
    ! streams its own j-strip, and the strips are disjoint bar one shared
    ! row -- it bounds how much is LIVE at once, which is the thing the L2
    ! actually has to hold.
    !
    ! The panel is sized by AREA, not by a row count, because the carry is
    ! ni*jbw planes wide: a fixed jbw would bound it on a thin block and
    ! blow it on a fat one. Floored at RES_JMIN rows, because the panel is
    ! not free -- see the comment there.
    if (kb < 1) return  ! kb now only a sanity guard; see below
    jbw = min(nj-1, max(RES_JMIN, RES_JAREA / max(ni, 1)))

    ! OpenMP: the walk is split into (j-panel, k-chunk) tiles, one or more per
    ! thread. Panels write disjoint j-ranges of planes and dU, and a k-chunk
    ! re-primes its own rolling k-face plane, so the tiles are independent and
    ! the result is bitwise the serial one. Thread 0 walks in the caller's
    ! planes/rows; the others take a column of omp_pool (see omp_pool.f90).
    ! The kb slab loop of the serial walk was a pure re-nesting of k and is
    ! gone (kb is still accepted and ignored).
    ! ===== Fused IRS i-solve =====
    ! Every dU row (j, k, m) is written once, complete over i, by exactly
    ! one tile, and that row is one i-line of the IRS i-solve. So the tile
    ! solves its panel's i-lines layer by layer while they are still in
    ! cache, and the smoother's separate i pass -- a full read and write of
    ! dU -- goes. The cusp correction below changes dU after the walk, so
    ! the caller must not fuse when it applies (it would smooth before the
    ! correction); nci = 1 has no i-solve to fuse.
    nci = ni-1
    fuse = 0
    if (sf_i > 0.0e0 .and. nci >= 2) then
        fuse = 1
        call irs_tri_coeffs(sf_i, nci, irs(1:nci), irs(nci+1:2*nci))
    end if

    nplane = ni*njp*5*2
    nrow = ni*5*3
    call pool_threads(npool, ntp, nplane + nrow + fuse*IRS_BJ*nci, nt)
    call pool_tiles(nj-1, nk-1, nt, 4, 1, jbw, npanel, nch)
    ntile = npanel * nch

    !$omp parallel do schedule(static) default(shared) num_threads(nt) &
    !$omp private(t, ip, ic, jp0, jp1, k0, k1, tid) if(ntile > 1)
    do t = 0, ntile-1
        ! Chunk-major, so a thread's tiles share a k range and the same nodal
        ! planes (and, under first touch, the same NUMA node) every call.
        ic = t / npanel
        ip = mod(t, npanel)
        jp0 = 1 + ip*jbw
        jp1 = min(jp0 + jbw - 1, nj-1)
        call pool_krange(ic, nch, nk-1, k0, k1)
        call pool_tid(tid)
        if (tid == 0) then
            call residual_tile(P, P_offset, r, cons, Omega, dAi, dAj, dAk, &
                f_body, walli1, wallni, wallj1, wallnj, wallk1, wallnk, dU, &
                planes, rows, jp0, jp1, k0, k1, njp, ni, nj, nk, &
                fuse, sf_i, irs(1), irs(nci+1), irs(2*nci+1))
        else
            call residual_tile(P, P_offset, r, cons, Omega, dAi, dAj, dAk, &
                f_body, walli1, wallni, wallj1, wallnj, wallk1, wallnk, dU, &
                tpool(1, tid), tpool(nplane+1, tid), jp0, jp1, k0, k1, njp, ni, nj, nk, &
                fuse, sf_i, irs(1), irs(nci+1), tpool(nplane+nrow+1, tid))
        end if
    end do
    !$omp end parallel do

    ! Cusp seam: non-local in k (couples the k=1 and k=nk faces), applied as
    ! a deferred O(surface) correction to dU after the sweep. nk=2 (the two
    ! seam cells coincide) is not supported.
    if (i_cusp_start > 0 .and. nk > 2) then
        ! The C correction, recomputing the raw seam fluxes
        ! with the tile's own face routine. Thread 0's planes are idle now
        ! and hold its four seam rows (20*(ni-1) floats).
        call ember_correct_cusp(P, P_offset, r, cons, Omega, dAk, &
                                wallk1, wallnk, dU, &
                                int(i_cusp_start, c_int32_t), int(i_cusp_end, c_int32_t), &
                                int(j_cusp_start, c_int32_t), int(j_cusp_end, c_int32_t), &
                                int(ni, c_int32_t), int(nj, c_int32_t), int(nk, c_int32_t), &
                                planes)
    end if

end subroutine set_residual



! =====================================================================
! Implicit residual smoothing (Jameson IRS) -- EXACT factored tridiagonal
! (ADI), with the i-direction solve transpose-tiled so it vectorises.
!
! The unfactored operator (1 - sf*grad^2) is applied as the ADI-style
! factored product
!   (1 - sf*d2_i) (1 - sf*d2_j) (1 - sf*d2_k) R* = R
! where d2_d is the 1D second difference along direction d with zero-
! gradient (Neumann) ends. The three orthogonal 1D operators commute, so
! the inverse is three successive EXACT tridiagonal (Thomas) solves, one
! per direction, in place on dU -- no sweep count, each direction solved to
! the last bit in O(n) per line. The matrix is identical for every line in
! a given direction (a=c=-sf, b=1+2sf interior, b=1+sf at the ends), so its
! Thomas factors cp(.) and reciprocal pivots minv(.) are built ONCE per
! direction by tri_coeffs and reused for all lines. Constant fields are
! preserved exactly and IRS(0)=0, so the converged solution is unchanged.
!
! The j- and k-solves run their recurrences over operands contiguous in the
! stride-1 i index, so they vectorise as-is, and they are FUSED over
! i-strips so a strip is read and written once for the pair rather than
! once each (irs_jk_strips). The i-solve recurrence runs along the
! unit-stride axis and cannot vectorise directly, so an IRS_BJ-wide block
! of j-lines is transposed into a small (IRS_BJ,nci) pad; the recurrence's
! innermost loop then runs over the IRS_BJ contiguous, independent lanes --
! vectorises and hides the FMA-latency chain -- and the tile is scattered
! back. Both transposes are themselves blocked (irs_gather_tile).
!
! Commit 3bf9b22 tried replacing this i-solve with two Jacobi sweeps
! (irs_jac_line) for a 10.7% win under socket contention, on the reasoning
! that a truncated iteration only under-relaxes the smoother and so cannot
! change the converged solution (IRS(0)=0 held in isolation). In practice
! the coarse-MG correction this smoother sits inside compounded that
! under-relaxation across levels and steps enough to stall convergence --
! an initial residual dip followed by a slow rise rather than a pure speed
! loss -- so it is reverted back to the exact solve here. See git history
! (3bf9b22 and this revert) for the Jacobi arm if the contention win is
! ever worth re-pricing against a fuller convergence check.
!
! This routine is now a driver: every primitive lives in residual_helpers.
! It serves the fine grid directly, and is what scree.f90's coarse-MG path
! hands to its `smoother` dummy argument.
!
! Scratch: the Thomas solve is in place on dU; work is a 1D buffer holding
! the six coefficient vectors back-to-back, >= 2*((ni-1)+(nj-1)+(nk-1))
! elements (e.g. a leading slice of block.scratch via _buffers.carve_view).
! =====================================================================
subroutine smooth_residual_tri_tiled(dU, sf, work, ni, nj, nk)
    implicit none
    integer, intent(in) :: ni, nj, nk
    real, intent(in)    :: sf
    real, intent(inout) :: dU(ni-1, nj-1, nk-1, 5)
    ! 2*((ni-1)+(nj-1)+(nk-1)), flattened so f2py can parse the dimension.
    real, intent(inout) :: work(2*ni + 2*nj + 2*nk - 6)
    call smooth_residual_tri_core(dU, sf, work, ni, nj, nk, 1)
end subroutine smooth_residual_tri_tiled


! The j+k half of smooth_residual_tri_tiled, for a dU whose i-lines
! set_residual has already solved (its sf_i > 0).
subroutine smooth_residual_tri_jk(dU, sf, work, ni, nj, nk)
    implicit none
    integer, intent(in) :: ni, nj, nk
    real, intent(in)    :: sf
    real, intent(inout) :: dU(ni-1, nj-1, nk-1, 5)
    real, intent(inout) :: work(2*ni + 2*nj + 2*nk - 6)
    call smooth_residual_tri_core(dU, sf, work, ni, nj, nk, 0)
end subroutine smooth_residual_tri_jk


! Length of set_residual's irs argument: the i-direction Thomas factors
! (2*(ni-1)) and thread 0's IRS_BJ*(ni-1) transpose pad. Also the extra
! per-thread omp_pool column a fused walk needs, less the 2*(ni-1).
subroutine residual_irs_len(ni, nirs)
    use residual_helpers, only: IRS_BJ
    implicit none
    integer, intent(in) :: ni
    integer, intent(out) :: nirs
    nirs = (2 + IRS_BJ) * max(ni-1, 1)
end subroutine residual_irs_len


subroutine smooth_residual_tri_core(dU, sf, work, ni, nj, nk, do_i)

    use residual_helpers
    use omp_pool
    use iso_c_binding, only: c_int32_t

    implicit none

    integer, intent(in) :: ni, nj, nk, do_i
    real, intent(in)    :: sf
    real, intent(inout) :: dU(ni-1, nj-1, nk-1, 5)
    real, intent(inout) :: work(2*ni + 2*nj + 2*nk - 6)

    integer :: k, m, nci, ncj, nck, nt, w
    integer :: bcpi, bmii, bcpj, bmij, bcpk, bmik
    real    :: tile(IRS_BJ, ni-1)           ! (lane, i) transposed i-solve pad

    if (sf <= 0.0e0) return

    nci = ni-1
    ncj = nj-1
    nck = nk-1
    if (nci < 1 .or. ncj < 1 .or. nck < 1) return

    ! Base offsets of the six coefficient vectors packed into work:
    ! [cpi | minvi | cpj | minvj | cpk | minvk], lengths nci,nci,ncj,ncj,nck,nck.
    bcpi = 0
    bmii = nci
    bcpj = 2*nci
    bmij = 2*nci + ncj
    bcpk = 2*nci + 2*ncj
    bmik = 2*nci + 2*ncj + nck
    call irs_tri_coeffs(sf, nci, work(bcpi+1:bcpi+nci), work(bmii+1:bmii+nci))
    call irs_tri_coeffs(sf, ncj, work(bcpj+1:bcpj+ncj), work(bmij+1:bmij+ncj))
    call irs_tri_coeffs(sf, nck, work(bcpk+1:bcpk+nck), work(bmik+1:bmik+nck))

    ! ---- i-direction: blocked-transpose gather, solve in the tile,
    ! blocked-transpose scatter back. ----
    ! OpenMP: one region, two worksharing loops. The i-solves are independent
    ! over (m, k) and the fused j/k solves over (m, i-strip), so both split
    ! without changing a single operation: bitwise the serial result. Small
    ! (coarse multigrid) blocks stay serial -- the fork costs more than they do.
    ! Fused j/k strip width: enough (component, strip) items for about three
    ! per thread, in multiples of the 8-lane vector, capped at IRS_W.
    call pool_nthreads(nt)
    if (nci*ncj*nck < IRS_OMP_MIN) nt = 1
    w = IRS_W
    if (nt > 1) w = max(16, min(IRS_W, 8 * ((5*nci) / (3*nt*8))))

    !$omp parallel default(shared) private(m, k, tile) &
    !$omp if(nci*ncj*nck >= IRS_OMP_MIN)
    if (nci >= 2 .and. do_i /= 0) then
        ! k outer: each thread owns a k range, as in the other threaded
        ! kernels, so pages stay on the node that touches them.
        !$omp do collapse(2) schedule(static)
        do k = 1, nck
        do m = 1, 5
            ! The whole plane's i-solve in C (irs.c).
            call ember_irs_iplane(dU(1,1,k,m), int(nci, c_int32_t), int(ncj, c_int32_t), &
                                  sf, work(bcpi+1), work(bmii+1), tile)
        end do
        end do
        !$omp end do
    end if

    ! ---- j- and k-directions, fused over i-strips ----
    call irs_jk_strips(dU, sf, work(bcpj+1:bcpj+ncj), work(bmij+1:bmij+ncj), &
                       work(bcpk+1:bcpk+nck), work(bmik+1:bmik+nck), &
                       nci, ncj, nck, w)
    !$omp end parallel

end subroutine smooth_residual_tri_core


! Mean size of each component of the residual over the cells of a block, for the
! convergence monitors.
subroutine residual_mean_abs(du, mean, nci, ncj, nck)
    implicit none

    integer, intent(in) :: nci, ncj, nck
    real, intent(in)    :: du(nci, ncj, nck, 5)
    real, intent(out)   :: mean(5)

    integer :: i, j, k, m
    real    :: row, total

    do m = 1, 5
        total = 0.0
        !$omp parallel do schedule(static) default(shared) private(i, j, row) &
        !$omp reduction(+:total) if(nci*ncj*nck >= 4096)
        do k = 1, nck
            do j = 1, ncj
                row = 0.0
                do i = 1, nci
                    row = row + abs(du(i, j, k, m))
                end do
                total = total + row
            end do
        end do
        !$omp end parallel do
        mean(m) = total / (real(nci)*real(ncj)*real(nck))
    end do

end subroutine residual_mean_abs
