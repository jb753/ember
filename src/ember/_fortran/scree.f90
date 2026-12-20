! Per-plane bodies of the multigrid helpers' threaded loops.
!
! NOINLINE, for the OpenMP build. Each threaded loop below walks whole (i,j)
! planes; written inline, its body is outlined by GCC into the parallel
! region's function, where the arrays arrive through a struct of pointers.
! GCC can then no longer prove them disjoint, so the inner i loops go back
! behind runtime overlap tests, and mg_inject_acc's stops vectorizing at all
! (link-stage opt report, serial vs -fopenmp). Called out of line, each plane
! is an ordinary procedure with explicit-shape dummies -- disjoint by the
! standard -- and compiles exactly as the serial build's inlined loop did.
! Private, so f2py does not wrap them.
module mg_plane_helpers
    implicit none
    private
    public :: mg_copy_plane, mg_scale_plane, mg_inject_plane
    public :: ember_restrict_q_plane, ember_restrict_dt_plane, ember_fine_assemble

    ! EXPERIMENT: the fine-grid plane kernels in C, see mg.c. Each takes one
    ! contiguous plane (or plane pair) and is called from the threaded loops
    ! below exactly as the Fortran plane helpers were.
    interface
        ! Level-1 restriction of q (denton = 0) or 2*r - h (denton /= 0).
        subroutine ember_restrict_q_plane(r, h, raw, nfi, nfj, ldc, nib, njb, &
                denton) bind(C, name="ember_restrict_q_plane")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(in) :: r(*), h(*)
            real(c_float), intent(inout) :: raw(*)
            integer(c_int32_t), value, intent(in) :: nfi, nfj, ldc, nib, njb, denton
        end subroutine ember_restrict_q_plane
        ! Level-1 dt restriction: sdt, sv and the harmonic-mean dtblk.
        subroutine ember_restrict_dt_plane(vol, dtv, sdt, sv, dtblk, nfi, nfj, &
                ldc, nib, njb) bind(C, name="ember_restrict_dt_plane")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(in) :: vol(*), dtv(*)
            real(c_float), intent(inout) :: sdt(*), sv(*), dtblk(*)
            integer(c_int32_t), value, intent(in) :: nfi, nfj, ldc, nib, njb
        end subroutine ember_restrict_dt_plane
        ! The scatter's increment plane: rb = scale*dt*q + injected src. mode 0:
        ! q = r; 1: q = 2*r - h; 2: as 1, and roll h = r.
        subroutine ember_fine_assemble(rb, dt, r, h, src, scale, nfi, nfj, nci, &
                mode) bind(C, name="ember_fine_assemble")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(inout) :: rb(*), h(*)
            real(c_float), intent(in) :: dt(*), r(*), src(*)
            real(c_float), value, intent(in) :: scale
            integer(c_int32_t), value, intent(in) :: nfi, nfj, nci, mode
        end subroutine ember_fine_assemble
    end interface

contains

    ! dst(1:nib,1:njb) = src(1:nib,1:njb), src with leading dimension ldi.
    subroutine mg_copy_plane(dst, src, ldi, nib, njb)
        implicit none
        !GCC$ ATTRIBUTES noinline :: mg_copy_plane
        integer, intent(in) :: ldi, nib, njb
        real, intent(in)    :: src(ldi, njb)
        real, intent(out)   :: dst(nib, njb)
        integer :: ib, jb
        do jb = 1, njb
            do ib = 1, nib
                dst(ib,jb) = src(ib,jb)
            end do
        end do
    end subroutine mg_copy_plane

    ! corr = corr * coef * dtblk over one plane; dtblk with leading dim ldi.
    subroutine mg_scale_plane(corr, dtblk, coef, ldi, nib, njb)
        implicit none
        !GCC$ ATTRIBUTES noinline :: mg_scale_plane
        integer, intent(in) :: ldi, nib, njb
        real, intent(in)    :: dtblk(ldi, njb)
        real, intent(in)    :: coef
        real, intent(inout) :: corr(nib, njb)
        integer :: ib, jb
        do jb = 1, njb
            do ib = 1, nib
                corr(ib,jb) = corr(ib,jb) * coef * dtblk(ib,jb)
            end do
        end do
    end subroutine mg_scale_plane

    ! One fine plane of mg_inject_acc: out(i,j) += src((i+1)/2, (j+1)/2).
    subroutine mg_inject_plane(out, src, nfi, nfj, nci, ncj)
        implicit none
        !GCC$ ATTRIBUTES noinline :: mg_inject_plane
        integer, intent(in) :: nfi, nfj, nci, ncj
        real, intent(in)    :: src(nci, ncj)
        real, intent(inout) :: out(nfi, nfj)
        integer :: i, j, jc
        do j = 1, nfj
            jc = (j+1)/2
            do i = 1, nfi
                out(i,j) = out(i,j) + src((i+1)/2, jc)
            end do
        end do
    end subroutine mg_inject_plane

end module mg_plane_helpers




! No-op coarse-residual smoother: the plain (non-IRS) kernels pass this to
! mg_restrict_levels so the smoothing step is structurally absent (no sf_irs<=0
! test, no tri_coeffs call), rather than relying on smooth_residual_tri's internal
! guard. Signature matches smooth_residual_tri so either can be handed to the
! shared engine's `smoother` dummy argument.
subroutine mg_smooth_noop(dU, sf, work, ni, nj, nk)
    implicit none
    integer, intent(in) :: ni, nj, nk
    real, intent(in)    :: sf
    real, intent(inout) :: dU(*)
    real, intent(inout) :: work(*)
    ! Reference every dummy so -Werror=unused-dummy-argument stays quiet; the
    ! guard is never true, so this is a genuine no-op at runtime.
    if (ni < 0) dU(1) = sf + work(1) + real(nj + nk)
end subroutine mg_smooth_noop


! Gather the leading (nib,njb,nkb) corner of a level-1-strided accumulator into
! a tightly packed contiguous slice (so it can be handed to smooth_residual_tri).
subroutine mg_gather_corner(dst, src, ldi, ldj, ldk, nib, njb, nkb, np)
    use mg_plane_helpers
    implicit none
    integer, intent(in) :: ldi, ldj, ldk, nib, njb, nkb, np
    real, intent(in)    :: src(ldi, ldj, ldk, np)
    real, intent(out)   :: dst(nib, njb, nkb, np)
    integer :: kb, ip
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp if(nib*njb*nkb >= 32768)
    do ip = 1, np
        do kb = 1, nkb
            call mg_copy_plane(dst(1,1,kb,ip), src(1,1,kb,ip), ldi, nib, njb)
        end do
    end do
end subroutine mg_gather_corner


! Scale a (possibly smoothed) contiguous coarse residual into a correction
! IN PLACE: corr = corr * coef * dtblk. dtblk is level-1-strided (leading corner
! read).
!
! In place because the residual is gathered straight into corr_all's own slot
! for that level, which is compact and exactly the size the smoother wants, so
! the separate coarse-residual buffer this used to read from was a full copy of
! the level-1 residual earning nothing. Every element is read and written at its
! own index within one statement.
subroutine mg_scale_corr(corr, dtblk, coef, ldi, ldj, ldk, nib, njb, nkb, np)
    use mg_plane_helpers
    implicit none
    integer, intent(in) :: ldi, ldj, ldk, nib, njb, nkb, np
    real, intent(in)    :: dtblk(ldi, ldj, ldk)
    real, intent(in)    :: coef
    real, intent(inout) :: corr(nib, njb, nkb, np)
    integer :: kb, ip
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp if(nib*njb*nkb >= 32768)
    do ip = 1, np
        do kb = 1, nkb
            call mg_scale_plane(corr(1,1,kb,ip), dtblk(1,1,kb), coef, &
                                ldi, nib, njb)
        end do
    end do
end subroutine mg_scale_corr


! Sensor-weighted multigrid (Solver.sensor_mgrid): scale the collapsed
! level-1 correction by the sensor weight per level-1 cell before the fine
! scatter injects it uniformly over each cell's 2x2x2 fine cells.
subroutine mg_weight_corr(corr, w1, nci, ncj, nck, np)
    implicit none
    integer, intent(in) :: nci, ncj, nck, np
    real, intent(inout) :: corr(nci, ncj, nck, np)
    real, intent(in)    :: w1(nci, ncj, nck)
    integer :: i, j, k, ip
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(i, j, k, ip) if(nci*ncj*nck >= 4096)
    do ip = 1, np
        do k = 1, nck
            do j = 1, ncj
                do i = 1, nci
                    corr(i, j, k, ip) = corr(i, j, k, ip) * w1(i, j, k)
                end do
            end do
        end do
    end do
    !$omp end parallel do
end subroutine mg_weight_corr


! Scheme-agnostic fine term (the multigrid-off increment):  tmp = scale*dt_vol*q.
! Grouping (scale*dt_vol)*q matches the fused fine term in
! mg_prolong2x_fine_scatter, so an mg-off march is byte-identical to an mg-on
! march whose coarse correction is exactly zero (fmgrid == 0), up to that
! path's contraction of the added zero.
subroutine fine_term(q, dt_vol, scale, tmp, ni, nj, nk, np)
    implicit none
    integer, intent(in) :: ni, nj, nk, np
    real,    intent(in) :: q(ni-1, nj-1, nk-1, np)
    real,    intent(in) :: dt_vol(ni-1, nj-1, nk-1)
    real,    intent(in) :: scale
    real, intent(out)   :: tmp(ni-1, nj-1, nk-1, np)
    integer :: i, j, k, ip
    do ip = 1, np
        do k = 1, nk-1
            do j = 1, nj-1
                do i = 1, ni-1
                    tmp(i,j,k,ip) = scale * dt_vol(i,j,k) * q(i,j,k,ip)
                end do
            end do
        end do
    end do
end subroutine fine_term


! ============================================================================
! Negative-feedback change limiter (multall's DAMP), applied to the ASSEMBLED
! increment.
!
! POSITION IS THE WHOLE POINT. multall applies this to STORE *after* the
! block-sum corrections have been summed in.
! ember's previous limiter (removed in 7b4fd71) sat in set_residual, on the
! fine residual UPSTREAM of the restriction, and that is what broke it: the box
! sum is exact only because the residual is extensive and interior fluxes
! telescope, and a per-cell nonlinear rescaling applied before the sum destroys
! that, so the coarse levels were agglomerating a non-conservative field. Here
! the restriction has already happened and there is nothing left to break; the
! limiter only clips the increment that is about to reach the nodes.
!
! The formula is multall's, unchanged:
!
!   dU <- dU / (1 + |dU| / (dampin * mean|dU|))
!
! carried per conserved variable, as multall carries it (SUMFLUX is called once
! per VAR, so each variable is normalised by its own block mean) and as the
! removed ember limiter did (its ravg was likewise dimension 5).
!
! THE NORMALISER IS LAGGED ONE CALL. multall materialises STORE full-volume and
! makes two passes over it: one to accumulate SUMCHG, one to scale. ember's
! multigrid scatter is a rolling two-plane kernel that never materialises the
! increment (see mg_fine_scatter), so a same-call mean would cost either a
! full-volume temporary or a second traversal. Instead each call accumulates
! sum|dU| for the NEXT call and scales with what the previous call left in
! rfac. The mean moves slowly against the field it normalises, so this is a
! small approximation, but it IS an approximation multall does not make, and
! the first call of a march runs unlimited (rfac starts at zero).
!
! THE STORED VALUE IS SCALE-INVARIANT, which is what makes the lag survive RK.
! multall has one update per step; ember's RK has n_stage of them, and the
! increment scales with the stage coefficient alpha (1/4, 1/3, 1/2, 1 for four
! stages), so a mean lagged straight from the previous stage would be wrong by
! the ratio of consecutive alphas -- up to 4x, alternately over- and
! under-damping around the cycle. rfac therefore holds
!
!   ncell * scale / (dampin * sum|dU|)
!
! with scale the march coefficient the increment was built with (cfl for scree,
! alpha*cfl for an RK stage). sum|dU| is proportional to scale, so the stored
! quantity is not; the consumer divides by ITS OWN scale to recover the
! reciprocal mean. For an unchanged field the lag is then exact rather than
! merely close, and the scree path (one update per step, constant scale) is
! unaffected either way.
!
! rfac holds the reciprocal 1/(dampin*mean) rather than the mean itself, so the
! per-cell work is a multiply and one divide.
!
! OFF IS A SKIPPED PASS, NOT A NEUTRAL ONE. dampin <= 0 makes the whole limiter
! traversal disappear -- an early return here, an `if` around the plane pass in
! mg_fine_scatter -- rather than running it with rfac == 0 and relying on
! dU/(1 + |dU|*0) being dU. That identity is exact in IEEE, and it still is not
! enough: the -flto -fwhole-program build inlines these routines into each
! other, so merely READING the increment back between fine_term and the
! scatter changes how the compiler contracts the multiply-add that built it,
! moving rk_plain's increment by ~1 ULP. That is invisible on its own and not
! invisible at all in test_golden_coarse_increment, which pins the difference
! between a multigrid increment and a non-multigrid one, where the two nearly
! cancel and 1 ULP of each becomes 0.2% of the difference.
!
! So the guard is what makes an undamped march byte-identical to the
! pre-limiter code, and it has to be a guard. It is per call and per k-plane,
! never per cell, so the inner loops stay branch-free; this is the one place
! where configuration is resolved by a runtime test rather than by which block
! the caller invokes, and the reason is that the alternative was measurably
! wrong rather than merely inelegant.
!
! (The removed limiter kept fdamp/dampin as a division to stay bit-exact
! against a second fused code path that computed it that way. There is only one
! path here, so dampin is folded into rfac once per call instead.)
! ============================================================================


! Fold the accumulated sum|dU| into the scale-invariant normaliser the NEXT
! call will divide by its own scale to use. dampin <= 0 (limiter off) or a flat
! component (zero sum) both leave rfac at zero, the identity soft-clip.
subroutine damp_state_update(rfac, sum_abs, dampin, scale, ncell, np)
    implicit none
    integer, intent(in) :: np, ncell
    real,    intent(in) :: sum_abs(np), dampin, scale
    real, intent(out)   :: rfac(np)
    integer :: m
    do m = 1, np
        if (dampin > 0e0 .and. sum_abs(m) > 0e0) then
            rfac(m) = real(ncell) * scale / (dampin * sum_abs(m))
        else
            rfac(m) = 0e0
        end if
    end do
end subroutine damp_state_update


! Limit a materialised full-volume increment in place: scale by the lagged
! rfac, accumulate this call's sum|dU|, and roll rfac for the next call. This
! is the multigrid-OFF tail (scree_plain, rk_plain), which already holds the
! increment in tmp; the multigrid-ON path does the same arithmetic inside
! mg_fine_scatter's rolling buffer instead, where the increment is never
! materialised full-volume.
!
! The sum is over the UNSCALED increment, as multall's is -- SUMCHG is
! accumulated in the combine loop at 7714, before the limiter runs at 7736.
!
! damp_shared picks the limiter's form. 0 clips each conserved variable by its
! own factor (multall's form); nonzero clips all five increments of a cell by
! one shared factor, 1/(1 + max_m |dU_m|/(dampin mean|dU_m|)), so the limiter
! scales the update without turning it in conserved-variable space. Per
! variable, a cell whose energy increment is a far larger outlier than its
! momentum increment keeps its kinetic energy change and loses its total
! energy change, which cools it.
!
! The shared mode needs each cell's largest outlier before it can scale any of
! the cell's variables. Taking it variable by variable along a row of i, into
! the caller's drow, keeps every inner loop running along i so it vectorizes;
! a loop over the np variables inside the i loop does not.
subroutine damp_increment(dU, rfac, dampin, damp_shared, scale, drow, &
        ni, nj, nk, np)
    implicit none
    integer, intent(in) :: ni, nj, nk, np, damp_shared
    real, intent(inout) :: dU(ni-1, nj-1, nk-1, np)
    real, intent(inout) :: rfac(np)
    real,    intent(in) :: dampin, scale
    real, intent(inout) :: drow(ni-1)
    real    :: sum_abs(np), s, r, v, a
    integer :: i, j, k, ip
    ! Limiter off: no traversal at all, so fine_term's write is the last thing
    ! to touch dU and the scatter sees exactly what it saw before this routine
    ! existed. rfac is left at zero. See the guard note above -- reading dU back
    ! here is enough to perturb the increment by 1 ULP even when the arithmetic
    ! is the identity.
    if (dampin <= 0e0) return
    if (damp_shared /= 0) then
        do ip = 1, np
            sum_abs(ip) = 0e0
        end do
        do k = 1, nk-1
            do j = 1, nj-1
                do i = 1, ni-1
                    drow(i) = 0e0
                end do
                do ip = 1, np
                    r = rfac(ip) / scale
                    s = 0e0
                    do i = 1, ni-1
                        a = abs(dU(i,j,k,ip))
                        s = s + a
                        drow(i) = max(drow(i), a*r)
                    end do
                    sum_abs(ip) = sum_abs(ip) + s
                end do
                do i = 1, ni-1
                    drow(i) = 1e0 / (1e0 + drow(i))
                end do
                do ip = 1, np
                    do i = 1, ni-1
                        dU(i,j,k,ip) = dU(i,j,k,ip) * drow(i)
                    end do
                end do
            end do
        end do
    else
    do ip = 1, np
        ! rfac is stored scale-invariant; recover this call's reciprocal mean.
        r = rfac(ip) / scale
        s = 0e0
        do k = 1, nk-1
            do j = 1, nj-1
                do i = 1, ni-1
                    v = dU(i,j,k,ip)
                    a = abs(v)
                    s = s + a
                    dU(i,j,k,ip) = v / (1e0 + a*r)
                end do
            end do
        end do
        sum_abs(ip) = s
    end do
    end if
    call damp_state_update(rfac, sum_abs, dampin, scale, &
                           (ni-1)*(nj-1)*(nk-1), np)
end subroutine damp_increment


! Form the Denton fine quantity in place in the history buffer:
!   store <- 2*residual - store
! The pre-roll store (dF/dt)_{n-1} is read once here and overwritten with the
! extrapolated q = 2*residual - store, which the engine/fine-term then consume as
! the scree fine quantity. The post-march scree_roll_and_scatter overwrites store
! again with residual, so no separate q buffer is needed. RK skips this and passes
! residual directly as q.
subroutine scree_form_q(store, residual, ni, nj, nk, np)
    implicit none
    integer, intent(in) :: ni, nj, nk, np
    real,    intent(in) :: residual(ni-1, nj-1, nk-1, np)
    real, intent(inout) :: store(ni-1, nj-1, nk-1, np)
    integer :: i, j, k, ip
    do ip = 1, np
        do k = 1, nk-1
            do j = 1, nj-1
                do i = 1, ni-1
                    store(i,j,k,ip) = 2e0*residual(i,j,k,ip) - store(i,j,k,ip)
                end do
            end do
        end do
    end do
end subroutine scree_form_q


! Roll the Denton history: store = residual, discarding the q it held. Called
! only after the engine/fine-term has consumed q from store. Split out of
! scree_roll_and_scatter so the fused scree tail, whose scatter happens inside
! mg_prolong2x_fine_scatter, can roll without a second increment buffer.
subroutine scree_roll(residual, store, ni, nj, nk, np)
    implicit none
    integer, intent(in) :: ni, nj, nk, np
    real,    intent(in) :: residual(ni-1, nj-1, nk-1, np)
    real, intent(inout) :: store(ni-1, nj-1, nk-1, np)
    integer :: i, j, k, ip
    do ip = 1, np
        do k = 1, nk-1
            do j = 1, nj-1
                do i = 1, ni-1
                    store(i,j,k,ip) = residual(i,j,k,ip)
                end do
            end do
        end do
    end do
end subroutine scree_roll


! Roll the Denton history and frozen-pressure accumulate the full-volume
! increment onto cons. Tail of the multigrid-OFF scree wrapper, which still
! materialises the increment (as rk_plain does); the multigrid-on wrappers use
! the fused mg_prolong2x_fine_scatter and scree_roll instead.
subroutine scree_roll_and_scatter(cons, residual, store, tmp, ni, nj, nk, np)
    implicit none
    integer, intent(in) :: ni, nj, nk, np
    real,    intent(in) :: residual(ni-1, nj-1, nk-1, np)
    real, intent(inout) :: cons(ni, nj, nk, np)
    real, intent(inout) :: store(ni-1, nj-1, nk-1, np)
    real, intent(inout) :: tmp(ni-1, nj-1, nk-1, np)
    call scree_roll(residual, store, ni, nj, nk, np)
    call cell_to_node(tmp, cons, ni, nj, nk, np)
end subroutine scree_roll_and_scatter


! ============================================================================
! Hierarchical-restriction + injection block-sum multigrid engine.
!
! Scheme-agnostic past level 1: the fine quantity is the residual for RK and
! 2*residual - store for scree, formed on the fly where the fine grid is read
! (the level-1 restriction here and mg_fine_scatter), selected per call by
! `denton`, so scree never materialises it. Called only by the mg-*on*
! wrappers, so n_levels >= 1 always (no n_levels==0 path).
! IRS is the `smoother` dummy-procedure argument: smooth_residual_tri_tiled
! (Jameson IRS) or mg_smooth_noop (none) -- no `if (sf_irs)` anywhere in here.
!
! The six production kernels, all branch-free straight-line compositions:
!   scree_plain     rk_plain      fine_term + scatter          (multigrid off)
!   scree_mg_noirs  rk_mg_noirs   restrict(mg_smooth_noop) + collapse + scatter
!   scree_mg_irs    rk_mg_irs     restrict(smooth_residual_tri_tiled) + ditto
! scree wrappers pass residual and store with denton = 1, and the scatter rolls
! the history as it goes; rk wrappers pass residual twice with denton = 0. Both
! multigrid-on wrappers
! scatter through the fused mg_fine_scatter, scree frozen-in-place
! (base = cons) and rk off the sub-stage snapshot (base = snapshot); the
! multigrid-off pair still materialises a full-volume increment.
!
! Restriction is HIERARCHICAL: a level-l block-sum equals eight level-(l-1)
! block-sums (the block-sum is associative), so only level 1 reads the fine grid;
! coarser levels reduce the small running accumulators -- rawbuf for the residual
! sum, sdt/sv for the volume-weighted dt. Level 1 is loop-peeled (it alone reads
! the fine grid), so the level loop has no `if (lvl==1)`. In-place reduction is
! safe because, with blocks visited in ascending order, an output cell maps to
! source cells whose every index is >= its own and no later block reads it.
!
! Prolongation is INJECTION: every fine cell under a coarse block takes that
! block's correction unaltered, which is what a real coarse solve gives and is
! exactly the transpose of the block-sum restriction -- on any mesh, with no
! normalisation, no weights and no geometry. mg_collapse_levels sums the levels
! in place inside corr_all and mg_fine_scatter reads the result, so the whole
! prolongation is two integer divides and an add.
!
! This replaced a cascade of factor-2 trilinear interpolations whose final hop
! targeted the fine NODES through geometry-derived weights. That scheme, its
! weight cache (Block.weight_mgrid) and the geometry ladder behind it are gone.
! ============================================================================
subroutine mg_restrict_levels(q, hist, denton, dt_vol, vol, scale, fmgrid, &
        expon_mgrid, sf_irs, n_levels, dtblk, rawbuf, sdt, sv, &
        corr_all, triw, smoother, w1, use_w1, rde, qs1, use_rd, rf_lag, &
        ni, nj, nk, np, nc1i, nc1j, nc1k, n_corr, n_tri)

    use mg_plane_helpers
    implicit none
    integer, intent(in) :: ni, nj, nk, np, n_levels, nc1i, nc1j, nc1k
    integer, intent(in) :: n_corr, n_tri
    ! Coarse-residual smoother, chosen by the caller (no IRS branch in here):
    ! smooth_residual_tri_tiled for the IRS kernels, mg_smooth_noop for the plain ones.
    external :: smoother
    real, intent(in)    :: q(ni-1, nj-1, nk-1, np)
    ! Denton history, read only when denton /= 0 (the fine quantity is then
    ! 2*q - hist); RK passes q again.
    real, intent(in)    :: hist(ni-1, nj-1, nk-1, np)
    integer, intent(in) :: denton
    real, intent(in)    :: dt_vol(ni-1, nj-1, nk-1)
    real, intent(in)    :: vol(ni-1, nj-1, nk-1)
    real, intent(in)    :: scale, fmgrid, expon_mgrid, sf_irs
    real, intent(inout) :: dtblk(nc1i, nc1j, nc1k)
    real, intent(inout) :: rawbuf(nc1i, nc1j, nc1k, np)
    ! sdt accumulates sum(vol/dt_vol) and sv accumulates sum(vol), so that
    ! dtblk = sv/sdt is the volume-weighted harmonic mean of dt_vol.
    real, intent(inout) :: sdt(nc1i, nc1j, nc1k)
    real, intent(inout) :: sv (nc1i, nc1j, nc1k)
    real, intent(inout) :: corr_all(n_corr)
    real, intent(inout) :: triw(n_tri)
    ! Sensor-weighted multigrid (mg_sensor.f90): with use_w1 /= 0
    ! the level-1 sums are scaled by the sensor weight w1, held per level-1
    ! cell. The weight is uniform over each level-1 cell, so this is the sum
    ! of the weighted fine residual, and every coarser level inherits it.
    real, intent(in)    :: w1(nc1i, nc1j, nc1k)
    integer, intent(in) :: use_w1
    ! Lagged total-change correction (mg_lag.f90, Solver.lag_mgrid): with
    ! use_rd = 2 the level-1 sums s of the fine quantity are replaced, before
    ! the sensor weighting, by s + L, where L follows rde - s_prev with weight
    ! rf_lag on its new value:
    !
    !     L = rf_lag (rde - s_prev) + (1 - rf_lag) L_prev
    !
    ! The two old terms only ever enter together, so qs1 holds their sum,
    ! (1 - rf_lag) L - rf_lag s, and the relaxation costs no array of its own.
    ! use_rd = 1 leaves s alone and starts qs1 at -s, which is L = -s: what L
    ! is at a fixed point, where rde = 0, so a march from a converged state
    ! gets no push. 0 touches neither array, so a caller without the
    ! correction may pass any array of the right shape for both.
    real, intent(in)    :: rde(nc1i, nc1j, nc1k, np)
    real, intent(inout) :: qs1(nc1i, nc1j, nc1k, np)
    integer, intent(in) :: use_rd
    real,    intent(in) :: rf_lag

    integer :: ip, lvl, b, nib, njb, nkb, ib, jb, kb
    integer :: ii, jj, kk, slot, cnt, o
    real    :: coef, s, s_dt, s_v, rl
    ! Level table. Sized by a PARAMETER, not by n_levels: a runtime-sized
    ! local is an alloca on every call, and GCC's opt report shows such tables
    ! costing a stack_save/alloca/stack_restore trio that also clobbers memory
    ! across the whole body. There is a compile-time bound available --
    ! ember.block._MAX_MG_LEVELS, which ember.solver._validate_mg already
    ! enforces because Block.scratch is one arena sized for it -- so the table
    ! can simply be that long. Keep the two in step.
    integer, parameter :: MG_LEVELS_MAX = 3
    integer :: offc(MG_LEVELS_MAX)
    ! OpenMP: coarse-cell count below which a restriction loop stays serial.
    integer, parameter :: MG_OMP_MIN = 32768
    ! ... and for the (6-way, per-array) coarser-level reductions.
    integer, parameter :: MG_OMP_MIN2 = 4096

    ! The caller validates this (ember.solver._validate_mg), so reaching it
    ! means the two bounds have drifted apart; say so rather than writing
    ! past the table.
    if (n_levels > MG_LEVELS_MAX) stop 'mg_restrict_levels: n_levels > MG_LEVELS_MAX'

    ! Coarsest-first packed geometry for corr_all, the direction
    ! mg_collapse_levels then accumulates in.
    o = 0
    do lvl = 1, n_levels
        b = 2**(n_levels - lvl + 1)
        offc(lvl) = o
        o = o + ((ni-1)/b)*((nj-1)/b)*((nk-1)/b)*np
    end do

    ! ---- Phase 1, level 1 (peeled): the only level that reads the fine grid ----
    lvl = 1
    b   = 2
    nib = (ni-1)/b
    njb = (nj-1)/b
    nkb = (nk-1)/b
    coef = scale * fmgrid / real(b*b) * expon_mgrid**(-(lvl-1))
    slot = n_levels - lvl + 1
    cnt  = nib*njb*nkb*np

    ! dt restriction (volume-weighted HARMONIC mean) from the fine grid. The
    ! block needs the reciprocal of the block's spectral radius, 1/<Lambda>,
    ! and dt_vol is 1/Lambda per cell, so the mean that belongs here is
    ! sum(vol) / sum(vol/dt_vol), NOT sum(dt_vol*vol)/sum(vol). By Jensen the
    ! arithmetic mean is the larger of the two whenever Lambda varies over the
    ! block, so it overstates the coarse timestep on a stretched mesh and
    ! over-drives the smallest cells in the block -- measured at up to 2.0x
    ! their own dt_vol on the clustered duct, against 1.01x on a uniform mesh.
    ! sdt therefore accumulates vol/dt_vol; sv still accumulates vol, and the
    ! coarser levels reduce both accumulators exactly as before.
    ! (Per-plane body in mg.c: gfortran built the stride-2 pair sums from a
    ! permute/blend network.)
    !$omp parallel do schedule(static) default(shared) &
    !$omp if(nib*njb*nkb >= MG_OMP_MIN)
    do kb = 1, nkb
        call ember_restrict_dt_plane(vol(1,1,2*kb-1), dt_vol(1,1,2*kb-1), &
            sdt(1,1,kb), sv(1,1,kb), dtblk(1,1,kb), ni-1, nj-1, nc1i, nib, njb)
    end do
    !$omp end parallel do

    ! Fine quantity restriction from the fine grid into rawbuf: q, or the
    ! Denton 2*q - hist formed as it is read.
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(ib, jb, s, rl) if(nib*njb*nkb >= MG_OMP_MIN)
    do ip = 1, np
        do kb = 1, nkb
            call ember_restrict_q_plane(q(1,1,2*kb-1,ip), hist(1,1,2*kb-1,ip), &
                rawbuf(1,1,kb,ip), ni-1, nj-1, nc1i, nib, njb, denton)
            if (use_rd == 2) then
                do jb = 1, njb
                    do ib = 1, nib
                        s = rawbuf(ib,jb,kb,ip)
                        rl = rf_lag * rde(ib,jb,kb,ip) + qs1(ib,jb,kb,ip)
                        rawbuf(ib,jb,kb,ip) = s + rl
                        qs1(ib,jb,kb,ip) = rl - rf_lag * (rl + s)
                    end do
                end do
            else if (use_rd == 1) then
                do jb = 1, njb
                    do ib = 1, nib
                        qs1(ib,jb,kb,ip) = -rawbuf(ib,jb,kb,ip)
                    end do
                end do
            end if
            if (use_w1 /= 0) then
                do jb = 1, njb
                    do ib = 1, nib
                        rawbuf(ib,jb,kb,ip) = rawbuf(ib,jb,kb,ip) * w1(ib,jb,kb)
                    end do
                end do
            end if
        end do
    end do
    !$omp end parallel do

    ! gather -> smooth -> scale into this level's corr slot.
    call mg_gather_corner(corr_all(offc(slot)+1), rawbuf, nc1i, nc1j, nc1k, &
                          nib, njb, nkb, np)
    call smoother(corr_all(offc(slot)+1:offc(slot)+cnt), sf_irs, &
                  triw(1:2*(nib+njb+nkb)), nib+1, njb+1, nkb+1)
    call mg_scale_corr(corr_all(offc(slot)+1), dtblk, coef, &
                       nc1i, nc1j, nc1k, nib, njb, nkb, np)

    ! ---- Phase 1, levels 2..n_levels: reduce the coarse accumulators ----
    do lvl = 2, n_levels
        b = 2**lvl
        nib = (ni-1)/b
        njb = (nj-1)/b
        nkb = (nk-1)/b
        coef = scale * fmgrid / real(b*b) * expon_mgrid**(-(lvl-1))
        slot = n_levels - lvl + 1
        cnt  = nib*njb*nkb*np

        ! OpenMP: the reductions below are IN PLACE, safe only because each
        ! array is walked in ascending order (an output block's sources all lie
        ! at or above it), so no split of one array's walk is safe. The arrays
        ! are independent of one another, though: item ip <= np walks rawbuf's
        ! component ip, item np+1 the dt accumulators. Each item keeps its own
        ! serial order, so the result is the serial one.
        !$omp parallel do schedule(static) default(shared) &
        !$omp private(ib, jb, kb, s, s_dt, s_v, kk, jj, ii) if(nib*njb*nkb >= MG_OMP_MIN2)
        do ip = 1, np+1
        if (ip == np+1) then
        ! dt reduction (accumulator, hierarchical in place).
        do kb = 1, nkb
            do jb = 1, njb
                do ib = 1, nib
                    s_dt = 0e0
                    s_v  = 0e0
                    do kk = 2*kb-1, 2*kb
                        do jj = 2*jb-1, 2*jb
                            do ii = 2*ib-1, 2*ib
                                s_dt = s_dt + sdt(ii,jj,kk)
                                s_v  = s_v  + sv (ii,jj,kk)
                            end do
                        end do
                    end do
                    sdt(ib,jb,kb)   = s_dt
                    sv (ib,jb,kb)   = s_v
                    dtblk(ib,jb,kb) = s_v / s_dt
                end do
            end do
        end do
        else
        ! residual reduction (accumulator, hierarchical in place).
            do kb = 1, nkb
                do jb = 1, njb
                    do ib = 1, nib
                        s = 0e0
                        do kk = 2*kb-1, 2*kb
                            do jj = 2*jb-1, 2*jb
                                do ii = 2*ib-1, 2*ib
                                    s = s + rawbuf(ii,jj,kk,ip)
                                end do
                            end do
                        end do
                        rawbuf(ib,jb,kb,ip) = s
                    end do
                end do
            end do
        end if
        end do
        !$omp end parallel do

        call mg_gather_corner(corr_all(offc(slot)+1), rawbuf, nc1i, nc1j, nc1k, &
                              nib, njb, nkb, np)
        call smoother(corr_all(offc(slot)+1:offc(slot)+cnt), sf_irs, &
                      triw(1:2*(nib+njb+nkb)), nib+1, njb+1, nkb+1)
        call mg_scale_corr(corr_all(offc(slot)+1), dtblk, coef, &
                           nc1i, nc1j, nc1k, nib, njb, nkb, np)
    end do

end subroutine mg_restrict_levels


! Accumulate a coarse field onto the next finer coarse level by INJECTION:
! every one of the eight fine cells under a coarse cell takes that cell's value,
! unaltered. The whole of the piecewise-constant prolongation is this and the
! identical read in mg_fine_scatter.
!
! No bracket and no clamp, unlike mg_prolong2x_acc: (i+1)/2 is exact only
! because ember.solver._validate_mg forces every cell dimension to be a multiple
! of 2**n_levels, so nfi == 2*nci in every direction. Relax that check and this
! reads past the end of src.
subroutine mg_inject_acc(src, nci, ncj, nck, out, nfi, nfj, nfk, np)
    use mg_plane_helpers
    implicit none
    integer, intent(in) :: nci, ncj, nck, nfi, nfj, nfk, np
    real, intent(in)    :: src(nci, ncj, nck, np)
    real, intent(inout) :: out(nfi, nfj, nfk, np)
    integer :: k, ip
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp if(nfi*nfj*nfk >= 32768)
    do ip = 1, np
        do k = 1, nfk
            call mg_inject_plane(out(1,1,k,ip), src(1,1,(k+1)/2,ip), &
                                 nfi, nfj, nci, ncj)
        end do
    end do
    !$omp end parallel do
end subroutine mg_inject_acc


! Phase 2, piecewise-constant: collapse every coarse level onto the FINEST
! coarse level (level 1), in place inside corr_all.
!
! corr_all already holds each level's scaled correction in its own compact,
! disjoint slot, packed coarsest first, so no accumulator is needed at all.
! Working coarsest first, each slot gains the injected total of the one above
! it, so the last slot ends holding sum_l inject_l(corr_l) and the fine grid
! reads that.
!
! Cost is 1 + 1/8 + 1/64 = 1.14 traversals of the level-1 grid, about 0.14
! fine-cell-equivalents: nothing here touches the fine grid at all.
!
! The two slots handed to each mg_inject_acc call are non-overlapping sections
! of one array (offc is strictly increasing and slots are exactly their own
! size), and every target element is written once, so the aliasing is only
! apparent.
subroutine mg_collapse_levels(corr_all, n_levels, ni, nj, nk, np, n_corr)
    implicit none
    integer, intent(in) :: n_levels, ni, nj, nk, np, n_corr
    real, intent(inout) :: corr_all(n_corr)
    integer, parameter :: MG_LEVELS_MAX = 3
    integer :: dib(MG_LEVELS_MAX), djb(MG_LEVELS_MAX), dkb(MG_LEVELS_MAX)
    integer :: offc(MG_LEVELS_MAX)
    integer :: lvl, b, o

    if (n_levels > MG_LEVELS_MAX) stop 'mg_collapse_levels: n_levels > MG_LEVELS_MAX'

    o = 0
    do lvl = 1, n_levels
        b = 2**(n_levels - lvl + 1)
        dib(lvl) = (ni-1)/b
        djb(lvl) = (nj-1)/b
        dkb(lvl) = (nk-1)/b
        offc(lvl) = o
        o = o + dib(lvl)*djb(lvl)*dkb(lvl)*np
    end do

    do lvl = 2, n_levels
        call mg_inject_acc(corr_all(offc(lvl-1)+1), &
                           dib(lvl-1), djb(lvl-1), dkb(lvl-1), &
                           corr_all(offc(lvl)+1), &
                           dib(lvl), djb(lvl), dkb(lvl), np)
    end do
end subroutine mg_collapse_levels


! Fused fine term + injected coarse correction + cell->node scatter: the
! piecewise-constant counterpart of mg_prolong2x_fine_scatter, and the only
! place the fine grid is touched by the correction.
!
! Under injection the correction is a CELL quantity, like the fine term, so
! both are added into the increment and ride the one scatter. The scheme this
! replaced needed two routes to the nodes and a weight cache to take the second
! of them; neither has a counterpart here.
!
! Cell-averaging the correction costs nothing, which is the whole argument for
! doing it: within a coarse block the correction is constant, so the scatter --
! a partition of unity everywhere, interior 1/8 of 8 cells through to corners
! 1 of 1 -- reproduces it exactly. The two differ only at block faces, where
! the node takes the mean of the two adjoining blocks' corrections. That is a
! one-cell smoothing of the staircase applied exactly where the staircase is,
! not the first-order clustering error that made the old scheme target nodes.
!
! The rolling two-plane rbuf and the emit stencils are carried over unchanged
! (term for term and in the same summation order as cell_to_node_generic), so
! the increment is still never materialised full-volume.
!
! src((i+1)/2, ...) repeats each coarse value across two fine cells. gfortran
! read it with gathers, about a fifth of the serial scatter; the assembly is in
! mg.c, which duplicates each coarse value across two lanes instead.
subroutine mg_fine_scatter_tile(src, nci, ncj, nck, base, cons, &
        scale, dt_vol, q, hist, denton, ni, nj, nk, np, rbuf, rfac, dampin, &
        damp_shared, c0, c1, splane)
    use mg_plane_helpers, only: ember_fine_assemble
    implicit none
    ! NOINLINE, for the OpenMP build: see mg_plane_helpers. Inlined into
    ! mg_fine_scatter's parallel region, emit_kint/emit_kbnd's i loops go
    ! back behind runtime overlap tests.
    !GCC$ ATTRIBUTES noinline :: mg_fine_scatter_tile
    integer, intent(in) :: nci, ncj, nck, ni, nj, nk, np, damp_shared
    ! OpenMP tile: cell planes c0..c1 (and the node planes they own). splane
    ! takes each owned plane's limiter sums, reduced by the caller in k order.
    integer, intent(in) :: c0, c1
    real, intent(inout) :: splane(np, nk-1)
    real, intent(in)    :: src(nci, ncj, nck, np)
    real, intent(in)    :: scale
    real, intent(in)    :: dt_vol(ni-1, nj-1, nk-1)
    real, intent(in)    :: q(ni-1, nj-1, nk-1, np)
    ! Denton history (denton /= 0): the fine quantity is 2*q - hist, and each
    ! owned cell plane but the last (c1) is rolled to hist = q as it is built.
    ! Plane c1 is left for mg_fine_scatter to roll after the region, because
    ! the next tile rebuilds it from the unrolled history. RK passes q again,
    ! untouched with denton = 0. No INTENT: RK's q is its wrappers' INTENT(IN)
    ! residual, which may be passed only because it is never written here.
    real :: hist(ni-1, nj-1, nk-1, np)
    integer, intent(in) :: denton
    real, intent(in)    :: base(ni, nj, nk, np)
    ! As in mg_prolong2x_fine_scatter: RK passes a snapshot distinct from cons,
    ! scree passes cons itself and the aliasing is benign (every node is read
    ! and written at its own index within one statement).
    real, intent(inout) :: cons(ni, nj, nk, np)
    ! Slots 1..np of each plane hold the increment; slot np+1 is scratch for
    ! the shared limiter's per-cell factor, which only the plane being built
    ! uses, so the emits never read it.
    real, intent(inout) :: rbuf(ni-1, nj-1, np+1, 2)
    ! Change-limiter state: lagged reciprocal normaliser in, rolled on exit.
    ! dampin <= 0 skips the limiter pass entirely and leaves rfac at zero. See
    ! the damp_increment block above for why it is skipped rather than run
    ! neutrally.
    real, intent(inout) :: rfac(np)
    real,    intent(in) :: dampin
    real    :: s, r, v, a
    integer :: i, j, ip, kc, kb, cur, prev, sw, gp, mode

    ! Plane c0-1 is rebuilt (not emitted, not summed) so this tile's first
    ! interior node plane sees the same pair of cell planes the serial walk
    ! carried in.
    ! Cell plane kc in slot 1 for odd kc, as in a walk from kc = 1 (the slots
    ! differ in alignment, which under -Ofast can change the last bit).
    cur  = 1 + mod(max(1, c0-1) - 1, 2)
    prev = 3 - cur
    do kc = max(1, c0-1), c1
        kb = (kc+1)/2
        ! EXPERIMENT: the assembly plane in C (mg.c), which duplicates the
        ! injected coarse values in registers instead of gathering them.
        mode = 0
        if (denton /= 0) then
            mode = 1
            if (kc >= c0 .and. kc < c1) mode = 2
        end if
        do ip = 1, np
            call ember_fine_assemble(rbuf(1,1,ip,cur), dt_vol(1,1,kc), &
                q(1,1,kc,ip), hist(1,1,kc,ip), src(1,1,kb,ip), scale, &
                ni-1, nj-1, nci, mode)
        end do
        ! The limiter is applied to rbuf HERE -- fine term plus injected coarse
        ! correction, which is exactly multall's STORE at 7710-7713. It must
        ! land before the emits below, because emit_kint reads both the plane
        ! just built (cur) and the one before it (prev), and both must already
        ! be limited when they reach the nodes.
        !
        ! Deliberately a SECOND pass over the plane rather than fused into the
        ! assembly above, which is what it looks like it should be. Carrying the
        ! assembled value through a temporary lets the compiler contract the
        ! multiply-add differently, which moves the increment by ~1 ULP even
        ! when the arithmetic is the identity. Leaving the assembly statement
        ! untouched, and skipping this pass entirely when the limiter is off,
        ! are together what keep an undamped march byte-identical to the
        ! pre-limiter code. The cost when it IS on is a read and a write over
        ! two k-planes of rbuf, resident in cache, against the dt_vol and q
        ! streams the assembly already pulls from memory.
        if (dampin > 0e0 .and. damp_shared /= 0) then
            ! The per-cell factor for the whole plane, in slot np+1, so each
            ! pass runs over the plane variable by variable and vectorizes.
            gp = np + 1
            do j = 1, nj-1
                do i = 1, ni-1
                    rbuf(i,j,gp,cur) = 0e0
                end do
            end do
            do ip = 1, np
                r = rfac(ip) / scale
                s = 0e0
                do j = 1, nj-1
                    do i = 1, ni-1
                        a = abs(rbuf(i,j,ip,cur))
                        s = s + a
                        rbuf(i,j,gp,cur) = max(rbuf(i,j,gp,cur), a*r)
                    end do
                end do
                if (kc >= c0) splane(ip, kc) = s
            end do
            do j = 1, nj-1
                do i = 1, ni-1
                    rbuf(i,j,gp,cur) = 1e0 / (1e0 + rbuf(i,j,gp,cur))
                end do
            end do
            do ip = 1, np
                do j = 1, nj-1
                    do i = 1, ni-1
                        rbuf(i,j,ip,cur) = rbuf(i,j,ip,cur) * rbuf(i,j,gp,cur)
                    end do
                end do
            end do
        else if (dampin > 0e0) then
            do ip = 1, np
                ! rfac is stored scale-invariant; recover this call's reciprocal
                ! mean. See the damp_increment block above.
                r = rfac(ip) / scale
                s = 0e0
                do j = 1, nj-1
                    do i = 1, ni-1
                        v = rbuf(i,j,ip,cur)
                        a = abs(v)
                        s = s + a
                        rbuf(i,j,ip,cur) = v / (1e0 + a*r)
                    end do
                end do
                if (kc >= c0) splane(ip, kc) = s
            end do
        end if
        ! Both ends emit two node planes in one pass.
        if (kc >= c0) then
            if (kc == 1)    call emit_kbnd(cur, 1)
            if (kc >= 2)    call emit_kint(prev, cur, kc)
            if (kc == nk-1) call emit_kbnd(cur, nk)
        end if
        sw = cur; cur = prev; prev = sw
    end do

contains

    ! Interior-k node plane kk (2..nk-1): 8 surrounding cells, planes kk-1
    ! (buffer bp) and kk (buffer bc).
    subroutine emit_kint(bp, bc, kk)
        integer, intent(in) :: bp, bc, kk
        integer :: i, j, ip
        do ip = 1, np
            do j = 2, nj-1
                do i = 2, ni-1
                    cons(i,j,kk,ip) = base(i,j,kk,ip) + ( &
                        rbuf(i-1,j-1,ip,bp) + rbuf(i,j-1,ip,bp) &
                      + rbuf(i,j,ip,bp)     + rbuf(i-1,j,ip,bp) &
                      + rbuf(i-1,j-1,ip,bc) + rbuf(i,j-1,ip,bc) &
                      + rbuf(i,j,ip,bc)     + rbuf(i-1,j,ip,bc))*0.125e0
                end do
            end do
            do j = 2, nj-1
                cons(1,j,kk,ip) = base(1,j,kk,ip) + ( &
                    rbuf(1,j-1,ip,bp) + rbuf(1,j,ip,bp) &
                  + rbuf(1,j-1,ip,bc) + rbuf(1,j,ip,bc))*0.25e0
                cons(ni,j,kk,ip) = base(ni,j,kk,ip) + ( &
                    rbuf(ni-1,j-1,ip,bp) + rbuf(ni-1,j,ip,bp) &
                  + rbuf(ni-1,j-1,ip,bc) + rbuf(ni-1,j,ip,bc))*0.25e0
            end do
            do i = 2, ni-1
                cons(i,1,kk,ip) = base(i,1,kk,ip) + ( &
                    rbuf(i-1,1,ip,bp) + rbuf(i,1,ip,bp) &
                  + rbuf(i-1,1,ip,bc) + rbuf(i,1,ip,bc))*0.25e0
                cons(i,nj,kk,ip) = base(i,nj,kk,ip) + ( &
                    rbuf(i-1,nj-1,ip,bp) + rbuf(i,nj-1,ip,bp) &
                  + rbuf(i-1,nj-1,ip,bc) + rbuf(i,nj-1,ip,bc))*0.25e0
            end do
            cons(1,1,kk,ip) = base(1,1,kk,ip) &
                + (rbuf(1,1,ip,bp) + rbuf(1,1,ip,bc))*0.5e0
            cons(1,nj,kk,ip) = base(1,nj,kk,ip) &
                + (rbuf(1,nj-1,ip,bp) + rbuf(1,nj-1,ip,bc))*0.5e0
            cons(ni,nj,kk,ip) = base(ni,nj,kk,ip) &
                + (rbuf(ni-1,nj-1,ip,bp) + rbuf(ni-1,nj-1,ip,bc))*0.5e0
            cons(ni,1,kk,ip) = base(ni,1,kk,ip) &
                + (rbuf(ni-1,1,ip,bp) + rbuf(ni-1,1,ip,bc))*0.5e0
        end do
    end subroutine emit_kint

    ! k-boundary node plane kk (1 or nk): single adjacent cell plane (buffer
    ! bc). Interior 1/4 of 4 cells, i/j faces 1/2 of 2, corners the one cell.
    subroutine emit_kbnd(bc, kk)
        integer, intent(in) :: bc, kk
        integer :: i, j, ip
        do ip = 1, np
            do j = 2, nj-1
                do i = 2, ni-1
                    cons(i,j,kk,ip) = base(i,j,kk,ip) + ( &
                        rbuf(i-1,j-1,ip,bc) + rbuf(i,j-1,ip,bc) &
                      + rbuf(i-1,j,ip,bc)   + rbuf(i,j,ip,bc))*0.25e0
                end do
            end do
            do j = 2, nj-1
                cons(1,j,kk,ip) = base(1,j,kk,ip) &
                    + (rbuf(1,j-1,ip,bc) + rbuf(1,j,ip,bc))*0.5e0
                cons(ni,j,kk,ip) = base(ni,j,kk,ip) &
                    + (rbuf(ni-1,j-1,ip,bc) + rbuf(ni-1,j,ip,bc))*0.5e0
            end do
            do i = 2, ni-1
                cons(i,1,kk,ip) = base(i,1,kk,ip) &
                    + (rbuf(i-1,1,ip,bc) + rbuf(i,1,ip,bc))*0.5e0
                cons(i,nj,kk,ip) = base(i,nj,kk,ip) &
                    + (rbuf(i-1,nj-1,ip,bc) + rbuf(i,nj-1,ip,bc))*0.5e0
            end do
            cons(1,1,kk,ip)   = base(1,1,kk,ip)   + rbuf(1,1,ip,bc)
            cons(1,nj,kk,ip)  = base(1,nj,kk,ip)  + rbuf(1,nj-1,ip,bc)
            cons(ni,nj,kk,ip) = base(ni,nj,kk,ip) + rbuf(ni-1,nj-1,ip,bc)
            cons(ni,1,kk,ip)  = base(ni,1,kk,ip)  + rbuf(ni-1,1,ip,bc)
        end do
    end subroutine emit_kbnd

end subroutine mg_fine_scatter_tile


! OpenMP driver for mg_fine_scatter_tile: the fine scatter split into k-chunks,
! one or more per thread. Thread 0 uses the caller's rbuf, thread t >= 1 column
! t of tpool (see omp_pool.f90). Each chunk rebuilds the one cell plane below
! it, so every node plane is emitted exactly once from exactly the serial
! operands, and the limiter's per-plane sums are added up here in k order:
! bitwise the serial result at any thread count, limiter on or off.
subroutine mg_fine_scatter(src, nci, ncj, nck, base, cons, &
        scale, dt_vol, q, hist, denton, ni, nj, nk, np, rbuf, rfac, dampin, &
        damp_shared, tpool, npool, ntp)
    use omp_pool
    implicit none
    integer, intent(in) :: nci, ncj, nck, ni, nj, nk, np, damp_shared
    real, intent(in)    :: src(nci, ncj, nck, np)
    real, intent(in)    :: scale
    real, intent(in)    :: dt_vol(ni-1, nj-1, nk-1)
    real, intent(in)    :: q(ni-1, nj-1, nk-1, np)
    ! Denton history: see mg_fine_scatter_tile. Rolled to q on exit when
    ! denton /= 0, untouched otherwise (hence no INTENT, as in the tile).
    real :: hist(ni-1, nj-1, nk-1, np)
    integer, intent(in) :: denton
    real, intent(in)    :: base(ni, nj, nk, np)
    real, intent(inout) :: cons(ni, nj, nk, np)
    real, intent(inout) :: rbuf(ni-1, nj-1, np+1, 2)
    real, intent(inout) :: rfac(np)
    real,    intent(in) :: dampin
    integer, intent(in) :: npool, ntp
    real, intent(inout) :: tpool(npool, ntp)
    real    :: splane(np, nk-1), sum_abs(np)
    integer :: nt, nch, c, c0, c1, tid, ip, kc, i, j

    call pool_threads(npool, ntp, (ni-1)*(nj-1)*(np+1)*2, nt)
    call pool_nkchunk(1, nk-1, nt, 2, nch)

    !$omp parallel do schedule(static) default(shared) num_threads(nt) &
    !$omp private(c, c0, c1, tid) if(nch > 1)
    do c = 0, nch-1
        call pool_krange(c, nch, nk-1, c0, c1)
        call pool_tid(tid)
        if (tid == 0) then
            call mg_fine_scatter_tile(src, nci, ncj, nck, base, cons, &
                scale, dt_vol, q, hist, denton, ni, nj, nk, np, rbuf, rfac, &
                dampin, damp_shared, c0, c1, splane)
        else
            call mg_fine_scatter_tile(src, nci, ncj, nck, base, cons, &
                scale, dt_vol, q, hist, denton, ni, nj, nk, np, tpool(1, tid), &
                rfac, dampin, damp_shared, c0, c1, splane)
        end if
    end do
    !$omp end parallel do

    ! Roll each chunk's last cell plane, which the tiles leave for the next
    ! chunk to rebuild from. One plane per chunk, so serial here.
    if (denton /= 0) then
        do c = 0, nch-1
            call pool_krange(c, nch, nk-1, c0, c1)
            do ip = 1, np
                do j = 1, nj-1
                    do i = 1, ni-1
                        hist(i,j,c1,ip) = q(i,j,c1,ip)
                    end do
                end do
            end do
        end do
    end if

    do ip = 1, np
        sum_abs(ip) = 0e0
    end do
    if (dampin > 0e0) then
        do kc = 1, nk-1
            do ip = 1, np
                sum_abs(ip) = sum_abs(ip) + splane(ip, kc)
            end do
        end do
    end if
    call damp_state_update(rfac, sum_abs, dampin, scale, &
                           (ni-1)*(nj-1)*(nk-1), np)
end subroutine mg_fine_scatter


! ============================================================================
! The six production kernels. Each is a branch-free straight-line composition of
! the blocks above; configuration is resolved by which blocks are called and
! which smoother is passed, never by a runtime `if`.
! ============================================================================


! scree, multigrid off: form q, fine term only, roll history and frozen-scatter.
subroutine scree_plain(cons, residual, store, dt_vol, cfl, tmp, drow, rfac, &
        dampin, damp_shared, ni, nj, nk, np)
    implicit none
    integer, intent(in) :: ni, nj, nk, np
    real,    intent(in) :: residual(ni-1, nj-1, nk-1, np)
    real,    intent(in) :: dt_vol(ni-1, nj-1, nk-1)
    real,    intent(in) :: cfl, dampin
    real, intent(inout) :: store(ni-1, nj-1, nk-1, np)  ! in: (dF/dt)_{n-1}; out: (dF/dt)_n
    real, intent(inout) :: cons(ni, nj, nk, np)
    real, intent(inout) :: tmp(ni-1, nj-1, nk-1, np)
    real, intent(inout) :: drow(ni-1)
    real, intent(inout) :: rfac(np)
    integer, intent(in) :: damp_shared

    call scree_form_q(store, residual, ni, nj, nk, np)
    call fine_term(store, dt_vol, cfl, tmp, ni, nj, nk, np)
    call damp_increment(tmp, rfac, dampin, damp_shared, cfl, drow, &
                        ni, nj, nk, np)
    call scree_roll_and_scatter(cons, residual, store, tmp, ni, nj, nk, np)
end subroutine scree_plain


! RK stage, multigrid off: fine term only (q = residual), scatter off snapshot.
subroutine rk_plain(cons, snapshot, residual, dt_vol, alpha, cfl, tmp, &
        drow, rfac, dampin, damp_shared, ni, nj, nk, np)
    implicit none
    integer, intent(in) :: ni, nj, nk, np
    real,    intent(in) :: residual(ni-1, nj-1, nk-1, np)
    real,    intent(in) :: dt_vol(ni-1, nj-1, nk-1)
    real,    intent(in) :: alpha, cfl, dampin
    real,    intent(in) :: snapshot(ni, nj, nk, np)
    real, intent(inout) :: cons(ni, nj, nk, np)
    real, intent(inout) :: tmp(ni-1, nj-1, nk-1, np)
    real, intent(inout) :: drow(ni-1)
    real, intent(inout) :: rfac(np)
    integer, intent(in) :: damp_shared

    call fine_term(residual, dt_vol, alpha*cfl, tmp, ni, nj, nk, np)
    call damp_increment(tmp, rfac, dampin, damp_shared, alpha*cfl, drow, &
                        ni, nj, nk, np)
    ! cons = snapshot + cell_to_node(tmp). Distinct in/out (snapshot vs cons).
    call cell_to_node_generic(tmp, snapshot, cons, ni, nj, nk, np)
end subroutine rk_plain


! ============================================================================
! The four multigrid-on wrappers: scree/rk x IRS/no-IRS, each a three-call
! straight line
!
!   mg_restrict_levels  ->  mg_collapse_levels  ->  mg_fine_scatter
!
! taking seven arena buffers and no prolongation weights at all.
!
! mg_restrict_levels packs corr_all coarsest-first, so the finest coarse level
! -- the one mg_collapse_levels leaves the total in, and the one the fine grid
! reads -- is the LAST slot, at offset n_corr - nc1i*nc1j*nc1k*np.
! ============================================================================
! scree, multigrid on, coarse-level IRS.
subroutine scree_mg_irs(cons, residual, store, dt_vol, vol, cfl, &
        fmgrid, expon_mgrid, sf_irs, n_levels, rbuf, dtblk, rawbuf, sdt, sv, &
        corr_all, triw, rfac, dampin, damp_shared, rde, qs1, use_rd, rf_lag, &
        ni, nj, nk, np, nc1i, nc1j, nc1k, n_corr, n_tri, tpool, npool, ntp)
    implicit none
    integer, intent(in) :: npool, ntp
    real, intent(inout) :: tpool(npool, ntp)
    integer, intent(in) :: ni, nj, nk, np, n_levels, nc1i, nc1j, nc1k
    integer, intent(in) :: n_corr, n_tri
    real,    intent(in) :: residual(ni-1, nj-1, nk-1, np)
    real,    intent(in) :: dt_vol(ni-1, nj-1, nk-1)
    real,    intent(in) :: vol(ni-1, nj-1, nk-1)
    real,    intent(in) :: cfl, fmgrid, expon_mgrid, sf_irs
    real, intent(inout) :: cons(ni, nj, nk, np)
    real, intent(inout) :: store(ni-1, nj-1, nk-1, np)   ! in: (dF/dt)_{n-1}; out: rolled to residual
    ! Lagged total-change correction, see mg_restrict_levels
    real,    intent(in) :: rde(nc1i, nc1j, nc1k, np)
    real, intent(inout) :: qs1(nc1i, nc1j, nc1k, np)
    integer, intent(in) :: use_rd
    real,    intent(in) :: rf_lag
    real, intent(inout) :: rbuf(ni-1, nj-1, np+1, 2)
    real, intent(inout) :: dtblk(nc1i, nc1j, nc1k)
    real, intent(inout) :: rawbuf(nc1i, nc1j, nc1k, np)
    real, intent(inout) :: sdt(nc1i, nc1j, nc1k)
    real, intent(inout) :: sv (nc1i, nc1j, nc1k)
    real, intent(inout) :: corr_all(n_corr)
    real, intent(inout) :: triw(n_tri)
    real, intent(inout) :: rfac(np)
    real,    intent(in) :: dampin
    integer, intent(in) :: damp_shared
    external :: smooth_residual_tri_tiled

    call mg_restrict_levels(residual, store, 1, dt_vol, vol, cfl, fmgrid, &
                       expon_mgrid, sf_irs, &
                       n_levels, dtblk, rawbuf, sdt, sv, corr_all, triw, &
                       smooth_residual_tri_tiled, dtblk, 0, rde, qs1, use_rd, rf_lag, &
                       ni, nj, nk, np, nc1i, nc1j, nc1k, n_corr, n_tri)
    call mg_collapse_levels(corr_all, n_levels, ni, nj, nk, np, n_corr)
    call mg_fine_scatter(corr_all(n_corr - nc1i*nc1j*nc1k*np + 1), &
                       nc1i, nc1j, nc1k, cons, cons, &
                       cfl, dt_vol, residual, store, 1, ni, nj, nk, np, rbuf, rfac, &
                       dampin, damp_shared, tpool, npool, ntp)
end subroutine scree_mg_irs


! scree, multigrid on, no smoothing.
subroutine scree_mg_noirs(cons, residual, store, dt_vol, vol, cfl, &
        fmgrid, expon_mgrid, sf_irs, n_levels, rbuf, dtblk, rawbuf, sdt, sv, &
        corr_all, triw, rfac, dampin, damp_shared, rde, qs1, use_rd, rf_lag, &
        ni, nj, nk, np, nc1i, nc1j, nc1k, n_corr, n_tri, tpool, npool, ntp)
    implicit none
    integer, intent(in) :: npool, ntp
    real, intent(inout) :: tpool(npool, ntp)
    integer, intent(in) :: ni, nj, nk, np, n_levels, nc1i, nc1j, nc1k
    integer, intent(in) :: n_corr, n_tri
    real,    intent(in) :: residual(ni-1, nj-1, nk-1, np)
    real,    intent(in) :: dt_vol(ni-1, nj-1, nk-1)
    real,    intent(in) :: vol(ni-1, nj-1, nk-1)
    real,    intent(in) :: cfl, fmgrid, expon_mgrid, sf_irs
    real, intent(inout) :: cons(ni, nj, nk, np)
    real, intent(inout) :: store(ni-1, nj-1, nk-1, np)   ! in: (dF/dt)_{n-1}; out: rolled to residual
    ! Lagged total-change correction, see mg_restrict_levels
    real,    intent(in) :: rde(nc1i, nc1j, nc1k, np)
    real, intent(inout) :: qs1(nc1i, nc1j, nc1k, np)
    integer, intent(in) :: use_rd
    real,    intent(in) :: rf_lag
    real, intent(inout) :: rbuf(ni-1, nj-1, np+1, 2)
    real, intent(inout) :: dtblk(nc1i, nc1j, nc1k)
    real, intent(inout) :: rawbuf(nc1i, nc1j, nc1k, np)
    real, intent(inout) :: sdt(nc1i, nc1j, nc1k)
    real, intent(inout) :: sv (nc1i, nc1j, nc1k)
    real, intent(inout) :: corr_all(n_corr)
    real, intent(inout) :: triw(n_tri)
    real, intent(inout) :: rfac(np)
    real,    intent(in) :: dampin
    integer, intent(in) :: damp_shared
    external :: mg_smooth_noop

    call mg_restrict_levels(residual, store, 1, dt_vol, vol, cfl, fmgrid, &
                       expon_mgrid, sf_irs, &
                       n_levels, dtblk, rawbuf, sdt, sv, corr_all, triw, &
                       mg_smooth_noop, dtblk, 0, rde, qs1, use_rd, rf_lag, &
                       ni, nj, nk, np, nc1i, nc1j, nc1k, n_corr, n_tri)
    call mg_collapse_levels(corr_all, n_levels, ni, nj, nk, np, n_corr)
    call mg_fine_scatter(corr_all(n_corr - nc1i*nc1j*nc1k*np + 1), &
                       nc1i, nc1j, nc1k, cons, cons, &
                       cfl, dt_vol, residual, store, 1, ni, nj, nk, np, rbuf, rfac, &
                       dampin, damp_shared, tpool, npool, ntp)
end subroutine scree_mg_noirs


! RK stage, multigrid on, coarse-level IRS. q = residual (passed directly).
subroutine rk_mg_irs(cons, snapshot, residual, dt_vol, vol, &
        alpha, cfl, fmgrid, expon_mgrid, sf_irs, n_levels, rbuf, dtblk, &
        rawbuf, sdt, sv, corr_all, triw, rfac, dampin, damp_shared, w1, use_w1, &
        rde, qs1, use_rd, rf_lag, &
        ni, nj, nk, np, nc1i, nc1j, nc1k, n_corr, n_tri, tpool, npool, ntp)
    implicit none
    integer, intent(in) :: npool, ntp
    real, intent(inout) :: tpool(npool, ntp)
    integer, intent(in) :: ni, nj, nk, np, n_levels, nc1i, nc1j, nc1k
    integer, intent(in) :: n_corr, n_tri
    real,    intent(in) :: residual(ni-1, nj-1, nk-1, np)
    ! Sensor-weighted multigrid (mg_sensor.f90): with use_w1 /= 0, the sensor
    ! weight per level-1 cell scales the level-1 sums and the collapsed
    ! correction injected back (mg_restrict_levels, mg_weight_corr).
    real,    intent(in) :: w1(nc1i, nc1j, nc1k)
    integer, intent(in) :: use_w1
    ! Lagged total-change correction, see mg_restrict_levels: qs1 is this
    ! stage's history from the previous step
    real,    intent(in) :: rde(nc1i, nc1j, nc1k, np)
    real, intent(inout) :: qs1(nc1i, nc1j, nc1k, np)
    integer, intent(in) :: use_rd
    real,    intent(in) :: rf_lag
    real,    intent(in) :: dt_vol(ni-1, nj-1, nk-1)
    real,    intent(in) :: vol(ni-1, nj-1, nk-1)
    real,    intent(in) :: alpha, cfl, fmgrid, expon_mgrid, sf_irs
    real,    intent(in) :: snapshot(ni, nj, nk, np)
    real, intent(inout) :: cons(ni, nj, nk, np)
    real, intent(inout) :: rbuf(ni-1, nj-1, np+1, 2)
    real, intent(inout) :: dtblk(nc1i, nc1j, nc1k)
    real, intent(inout) :: rawbuf(nc1i, nc1j, nc1k, np)
    real, intent(inout) :: sdt(nc1i, nc1j, nc1k)
    real, intent(inout) :: sv (nc1i, nc1j, nc1k)
    real, intent(inout) :: corr_all(n_corr)
    real, intent(inout) :: triw(n_tri)
    real, intent(inout) :: rfac(np)
    real,    intent(in) :: dampin
    integer, intent(in) :: damp_shared
    external :: smooth_residual_tri_tiled

    call mg_restrict_levels(residual, residual, 0, dt_vol, vol, alpha*cfl, fmgrid, &
                       expon_mgrid, &
                       sf_irs, n_levels, dtblk, rawbuf, sdt, sv, corr_all, triw, &
                       smooth_residual_tri_tiled, w1, use_w1, rde, qs1, use_rd, rf_lag, &
                       ni, nj, nk, np, nc1i, nc1j, nc1k, n_corr, n_tri)
    call mg_collapse_levels(corr_all, n_levels, ni, nj, nk, np, n_corr)
    if (use_w1 /= 0) call mg_weight_corr(corr_all(n_corr - nc1i*nc1j*nc1k*np + 1), &
                                         w1, nc1i, nc1j, nc1k, np)
    call mg_fine_scatter(corr_all(n_corr - nc1i*nc1j*nc1k*np + 1), &
                       nc1i, nc1j, nc1k, snapshot, cons, &
                       alpha*cfl, dt_vol, residual, residual, 0, ni, nj, nk, np, rbuf, &
                       rfac, dampin, damp_shared, tpool, npool, ntp)
end subroutine rk_mg_irs


! RK stage, multigrid on, no smoothing. q = residual (passed directly).
subroutine rk_mg_noirs(cons, snapshot, residual, dt_vol, vol, &
        alpha, cfl, fmgrid, expon_mgrid, sf_irs, n_levels, rbuf, dtblk, &
        rawbuf, sdt, sv, corr_all, triw, rfac, dampin, damp_shared, w1, use_w1, &
        rde, qs1, use_rd, rf_lag, &
        ni, nj, nk, np, nc1i, nc1j, nc1k, n_corr, n_tri, tpool, npool, ntp)
    implicit none
    integer, intent(in) :: npool, ntp
    real, intent(inout) :: tpool(npool, ntp)
    integer, intent(in) :: ni, nj, nk, np, n_levels, nc1i, nc1j, nc1k
    integer, intent(in) :: n_corr, n_tri
    real,    intent(in) :: residual(ni-1, nj-1, nk-1, np)
    ! Sensor-weighted multigrid (mg_sensor.f90): with use_w1 /= 0, the sensor
    ! weight per level-1 cell scales the level-1 sums and the collapsed
    ! correction injected back (mg_restrict_levels, mg_weight_corr).
    real,    intent(in) :: w1(nc1i, nc1j, nc1k)
    integer, intent(in) :: use_w1
    ! Lagged total-change correction, see mg_restrict_levels: qs1 is this
    ! stage's history from the previous step
    real,    intent(in) :: rde(nc1i, nc1j, nc1k, np)
    real, intent(inout) :: qs1(nc1i, nc1j, nc1k, np)
    integer, intent(in) :: use_rd
    real,    intent(in) :: rf_lag
    real,    intent(in) :: dt_vol(ni-1, nj-1, nk-1)
    real,    intent(in) :: vol(ni-1, nj-1, nk-1)
    real,    intent(in) :: alpha, cfl, fmgrid, expon_mgrid, sf_irs
    real,    intent(in) :: snapshot(ni, nj, nk, np)
    real, intent(inout) :: cons(ni, nj, nk, np)
    real, intent(inout) :: rbuf(ni-1, nj-1, np+1, 2)
    real, intent(inout) :: dtblk(nc1i, nc1j, nc1k)
    real, intent(inout) :: rawbuf(nc1i, nc1j, nc1k, np)
    real, intent(inout) :: sdt(nc1i, nc1j, nc1k)
    real, intent(inout) :: sv (nc1i, nc1j, nc1k)
    real, intent(inout) :: corr_all(n_corr)
    real, intent(inout) :: triw(n_tri)
    real, intent(inout) :: rfac(np)
    real,    intent(in) :: dampin
    integer, intent(in) :: damp_shared
    external :: mg_smooth_noop

    call mg_restrict_levels(residual, residual, 0, dt_vol, vol, alpha*cfl, fmgrid, &
                       expon_mgrid, &
                       sf_irs, n_levels, dtblk, rawbuf, sdt, sv, corr_all, triw, &
                       mg_smooth_noop, w1, use_w1, rde, qs1, use_rd, rf_lag, &
                       ni, nj, nk, np, nc1i, nc1j, nc1k, n_corr, n_tri)
    call mg_collapse_levels(corr_all, n_levels, ni, nj, nk, np, n_corr)
    if (use_w1 /= 0) call mg_weight_corr(corr_all(n_corr - nc1i*nc1j*nc1k*np + 1), &
                                         w1, nc1i, nc1j, nc1k, np)
    call mg_fine_scatter(corr_all(n_corr - nc1i*nc1j*nc1k*np + 1), &
                       nc1i, nc1j, nc1k, snapshot, cons, &
                       alpha*cfl, dt_vol, residual, residual, 0, ni, nj, nk, np, rbuf, &
                       rfac, dampin, damp_shared, tpool, npool, ntp)
end subroutine rk_mg_noirs
