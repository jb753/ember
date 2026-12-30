module residual_helpers
    implicit none
    private
    public :: residual_tile, ember_correct_cusp, ember_irs_iplane
    public :: irs_tri_coeffs, irs_jk_strips
    public :: IRS_BJ, IRS_W, IRS_OMP_MIN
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
! than read from its own stored array (see CORNER in residual_tile.c).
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
! (see ember_correct_cusp in residual_tile.c).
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
! back. Both transposes are themselves blocked (irs.c).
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
! This routine is a driver: the i-solve is in irs.c, and every other
! primitive in residual_helpers.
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
