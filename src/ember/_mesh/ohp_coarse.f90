! K1: the coarse planes of one row of the passage mesher, swept, polished and
! carried between, as OHPassage.mesh_row has them from the algebraic planes
! up to the refinement, for the settings it is tuned with.

module ohp_coarse

    use ohp_base
    use ohp_polish
    implicit none

    ! Real settings, in the order the caller packs them
    integer, parameter :: r_relax = 1, r_correct_refactor = 2, r_correct_contract = 3, &
        r_correct_tol = 4, r_orth = 5, r_orth_taper = 6, r_o_hold = 7, r_slide_mid = 8, &
        r_min_gap = 9, r_freeze_le = 10, r_freeze_le_ramp = 11, r_polish_below = 12, &
        r_polish_power = 13, r_polish_taper = 14, r_polish_gtol = 15, r_o_carry_sound = 16, &
        r_slide_share = 17, r_freeze_a = 18, r_freeze_b = 19, n_rtune = 19
    ! Integer settings
    integer, parameter :: i_n_sweep = 1, i_slide_warm = 2, i_warm_span = 3, &
        i_n_sweep_held = 4, i_correct_every = 5, i_polish_rings = 6, i_hold_coarse = 7, &
        i_polish_max_iter = 8, i_polish_smooth = 9, i_n_wall = 10, i_o_carry_margin = 11, &
        i_symmetric = 12, n_itune = 12

    type lu_sys
        ! One of the two systems (I - M) d = r of the correction, on a
        ! pattern fixed for the row: compressed rows of the permuted matrix,
        ! its fill included, offsets ptr from zero, columns from one.
        integer :: n = 0, nnz = 0
        integer, pointer, contiguous :: ptr(:) => null(), col(:) => null(), dg(:) => null()
        integer, pointer, contiguous :: sid(:) => null()
        integer, pointer, contiguous :: pr(:) => null(), pc(:) => null(), free(:) => null()
        integer, pointer, contiguous :: s_reg(:, :) => null(), s_irr(:) => null()
        integer, pointer, contiguous :: s_sld(:) => null()
    end type

    type correct_map
        logical :: valid = .false.
        real(dp), pointer, contiguous :: Fx(:) => null(), Fy(:) => null()
        real(dp), pointer, contiguous :: Lxi(:) => null(), Leta(:) => null()
    end type

    type warm_state
        logical :: has_slid = .false., has_move = .false.
        real(dp), pointer, contiguous :: slid(:, :) => null(), move(:, :) => null()
        type(correct_map) :: map
    end type

    type k1_row
        ! Everything fixed for the row
        type(ptopo) :: t
        integer :: n_reg = 0, m_irr = 0, n_irr_nb = 0, m_sld = 0, n_sld_nb = 0, m_cp = 0
        integer :: n_irr = 0, n_sld = 0, n_cp = 0
        integer, pointer, contiguous :: sg(:, :) => null(), ss(:, :) => null()
        integer, pointer, contiguous :: irr(:) => null(), irr_ptr(:) => null(), irr_col(:) => null()
        real(sp), pointer, contiguous :: irr_w(:) => null(), irr_c(:) => null()
        integer, pointer, contiguous :: sld(:) => null(), sld_ptr(:) => null(), sld_col(:) => null()
        real(sp), pointer, contiguous :: sld_w(:) => null(), sld_c(:) => null()
        integer, pointer, contiguous :: cp_node(:) => null(), cp_corner(:) => null()
        real(sp), pointer, contiguous :: cp_dy(:) => null(), cp_f(:) => null()
        type(lu_sys) :: sx, sy
        integer :: niO = 0, nkO = 0, nw = 0
        integer :: ends(6) = 0
        real(dp) :: rt(n_rtune) = 0.0d0
        integer :: it(n_itune) = 0
    end type

    type sweep_ctx
        ! One plane's wall line and the sweeps' arguments built from it
        real(dp), pointer, contiguous :: linet(:, :) => null(), lined(:, :) => null()
        real(dp), pointer, contiguous :: s_line(:) => null(), floor_(:) => null()
        integer, pointer, contiguous :: wn0(:) => null(), wn1(:) => null(), on_n(:, :) => null()
        real(sp), pointer, contiguous :: dy0(:) => null(), dy1(:) => null(), on_dy(:, :) => null()
        real(sp), pointer, contiguous :: on_w(:) => null(), w_min(:) => null(), on_min(:, :) => null()
        real(sp), pointer, contiguous :: w_max(:) => null(), on_max(:, :) => null()
        real(sp), pointer, contiguous :: slide_f(:) => null(), Xold(:, :) => null()
        real(dp) :: sigma_LE = 0.0d0
        integer :: n_on = 0, m_min = 0
    end type

contains

    !
    ! THE O BLOCK
    !

    integer function onode(r, i, k)
        ! Node of the O block's instance (i, k), from one.
        type(k1_row), intent(in) :: r
        integer, intent(in) :: i, k
        onode = r%t%gid(r%t%off(1) + (i - 1) * r%t%nk(1) + k)
    end function

    real(dp) function oshift(r, i, k)
        type(k1_row), intent(in) :: r
        integer, intent(in) :: i, k
        oshift = r%t%shf(r%t%off(1) + (i - 1) * r%t%nk(1) + k) * r%t%pitch
    end function

    subroutine blade_points(r, X, P)
        ! The O block's blade nodes of X(2, n_node), P(2, niO), as seen.
        type(k1_row), intent(in) :: r
        real(dp), intent(in) :: X(2, r%t%n_node)
        real(dp), intent(out) :: P(2, r%niO)
        integer :: i, v
        do i = 1, r%niO
            v = onode(r, i, 1)
            P(1, i) = X(1, v)
            P(2, i) = X(2, v) + oshift(r, i, 1)
        end do
    end subroutine

    subroutine set_blade(r, W, s_W, s, X)
        ! The O block's blade nodes of X put at arc lengths s(niO) round W,
        ! each taken round by its length, in ring order.
        type(k1_row), intent(in) :: r
        real(dp), intent(in) :: W(2, r%nw), s_W(r%nw), s(r%niO)
        real(dp), intent(inout) :: X(2, r%t%n_node)
        integer :: i, v
        real(dp) :: q(2), SS
        SS = s_W(r%nw)
        do i = 1, r%niO
            call at_arc(W, s_W, r%nw, modulo(s(i), SS), q)
            v = onode(r, i, 1)
            X(1, v) = q(1)
            X(2, v) = q(2) - oshift(r, i, 1)
        end do
    end subroutine

    subroutine blade_arc(r, W, s_W, X, s, ws)
        ! As `_wall_arc` of the O block's blade nodes of X.
        type(k1_row), intent(in) :: r
        real(dp), intent(in) :: W(2, r%nw), s_W(r%nw), X(2, r%t%n_node)
        real(dp), intent(out) :: s(r%niO)
        type(arena), intent(inout) :: ws
        real(dp), pointer, contiguous :: tmp(:), P(:, :)
        integer(8) :: mr, mi
        call mark(ws, mr, mi)
        tmp => take(ws, 2 * r%niO)
        P(1:2, 1:r%niO) => tmp
        call blade_points(r, X, P)
        call wall_arc(W, s_W, r%nw, P, r%niO, s)
        call release(ws, mr, mi)
    end subroutine

    subroutine o_frame(r, W, s_W, X, Bt, Tt, Nt, ws)
        ! As `_O_frame`: the blade nodes, unit tangents and outward normals
        ! at the blade end of each O block line, (2, niO) each.
        type(k1_row), intent(in) :: r
        real(dp), intent(in) :: W(2, r%nw), s_W(r%nw), X(2, r%t%n_node)
        real(dp), intent(out) :: Bt(2, r%niO), Tt(2, r%niO), Nt(2, r%niO)
        type(arena), intent(inout) :: ws
        real(dp), pointer, contiguous :: s(:)
        integer(8) :: mr, mi
        integer :: i
        call mark(ws, mr, mi)
        s => take(ws, r%niO)
        call blade_points(r, X, Bt)
        call wall_arc(W, s_W, r%nw, Bt, r%niO, s)
        do i = 1, r%niO
            call wall_normal(W, s_W, r%nw, r%it(i_n_wall), s(i), Nt(:, i))
            Tt(1, i) = Nt(2, i)
            Tt(2, i) = -Nt(1, i)
        end do
        call release(ws, mr, mi)
    end subroutine

    subroutine o_offsets(r, W, s_W, X, off, ws)
        ! As `_O_offsets`: off(2, nkO, niO), along and normal to the blade.
        type(k1_row), intent(in) :: r
        real(dp), intent(in) :: W(2, r%nw), s_W(r%nw), X(2, r%t%n_node)
        real(dp), intent(out) :: off(2, r%nkO, r%niO)
        type(arena), intent(inout) :: ws
        real(dp), pointer, contiguous :: tmp(:), Bt(:, :), Tt(:, :), Nt(:, :), O(:, :, :)
        integer(8) :: mr, mi
        integer :: i, k
        real(dp) :: d(2)
        call mark(ws, mr, mi)
        tmp => take(ws, 2 * r%niO)
        Bt(1:2, 1:r%niO) => tmp
        tmp => take(ws, 2 * r%niO)
        Tt(1:2, 1:r%niO) => tmp
        tmp => take(ws, 2 * r%niO)
        Nt(1:2, 1:r%niO) => tmp
        tmp => take(ws, 2 * r%nkO * r%niO)
        O(1:2, 1:r%nkO, 1:r%niO) => tmp
        call scatter_block(r%t, X, 1, O)
        call o_frame(r, W, s_W, X, Bt, Tt, Nt, ws)
        do i = 1, r%niO
            do k = 1, r%nkO
                d = O(:, k, i) - Bt(:, i)
                off(1, k, i) = d(1) * Tt(1, i) + d(2) * Tt(2, i)
                off(2, k, i) = d(1) * Nt(1, i) + d(2) * Nt(2, i)
            end do
        end do
        call release(ws, mr, mi)
    end subroutine

    subroutine o_from_offsets(r, W, s_W, X, off, ws)
        ! As `_O_from_offsets`.
        type(k1_row), intent(in) :: r
        real(dp), intent(in) :: W(2, r%nw), s_W(r%nw), off(2, r%nkO, r%niO)
        real(dp), intent(inout) :: X(2, r%t%n_node)
        type(arena), intent(inout) :: ws
        real(dp), pointer, contiguous :: tmp(:), Bt(:, :), Tt(:, :), Nt(:, :), O(:, :, :), new(:, :, :)
        real(dp), pointer, contiguous :: area(:), s(:), xs(:), mv(:, :)
        integer, pointer, contiguous :: bad(:, :), here(:), itmp(:)
        integer(8) :: mr, mi
        integer :: i, k, ni, nk, c, nc, q, nsound, m, lo, hi, v
        logical :: any_unsound
        real(dp) :: miss(2), e(2), f(2), sgn, med, ang
        call mark(ws, mr, mi)
        ni = r%niO
        nk = r%nkO
        tmp => take(ws, 2 * ni)
        Bt(1:2, 1:ni) => tmp
        tmp => take(ws, 2 * ni)
        Tt(1:2, 1:ni) => tmp
        tmp => take(ws, 2 * ni)
        Nt(1:2, 1:ni) => tmp
        tmp => take(ws, 2 * nk * ni)
        O(1:2, 1:nk, 1:ni) => tmp
        tmp => take(ws, 2 * nk * ni)
        new(1:2, 1:nk, 1:ni) => tmp
        s => take(ws, nk)
        call scatter_block(r%t, X, 1, O)
        call o_frame(r, W, s_W, X, Bt, Tt, Nt, ws)
        do i = 1, ni
            do k = 1, nk
                new(:, k, i) = Bt(:, i) + off(1, k, i) * Tt(:, i) + off(2, k, i) * Nt(:, i)
            end do
            miss = O(:, nk, i) - new(:, nk, i)
            s(1) = 0.0d0
            do k = 2, nk
                s(k) = s(k - 1) + sqrt(sum((new(:, k, i) - new(:, k - 1, i))**2))
            end do
            do k = 1, nk
                new(:, k, i) = new(:, k, i) + s(k) / max(s(nk), 1.0d-300) * miss
            end do
        end do
        ! Where the lines shear, each layer moved as its sound neighbours are
        nc = (ni - 1) * (nk - 1)
        area => take(ws, nc)
        xs => take(ws, nc)
        c = 0
        do i = 1, ni - 1
            do k = 1, nk - 1
                c = c + 1
                e = new(:, k + 1, i + 1) - new(:, k, i)
                f = new(:, k + 1, i) - new(:, k, i + 1)
                area(c) = e(1) * f(2) - e(2) * f(1)
            end do
        end do
        med = median(area, nc, xs)
        sgn = 0.0d0
        if (med > 0.0d0) sgn = 1.0d0
        if (med < 0.0d0) sgn = -1.0d0
        any_unsound = .false.
        itmp => itake(ws, ni * nk)
        bad(1:ni, 1:nk) => itmp
        c = 0
        do i = 1, ni - 1
            do k = 1, nk - 1
                c = c + 1
                ang = cell_angle(new(:, k, i), new(:, k, i + 1), new(:, k + 1, i + 1), new(:, k + 1, i))
                if (ang < r%rt(r_o_carry_sound) .or. area(c) * sgn <= 0.0d0) then
                    any_unsound = .true.
                    bad(i, k) = 1
                    bad(i + 1, k) = 1
                    bad(i, k + 1) = 1
                    bad(i + 1, k + 1) = 1
                end if
            end do
        end do
        if (any_unsound) then
            m = r%it(i_o_carry_margin)
            here => itake(ws, ni)
            tmp => take(ws, 2 * ni)
            mv(1:2, 1:ni) => tmp
            do k = 2, nk - 1
                here = 0
                do i = 1, ni
                    if (bad(i, k) /= 0) here(max(1, i - m):min(ni, i + m)) = 1
                end do
                nsound = ni - sum(here)
                if (sum(here) == 0 .or. nsound < 2) cycle
                do i = 1, ni
                    mv(:, i) = new(:, k, i) - O(:, k, i)
                end do
                do i = 1, ni
                    if (here(i) == 0) cycle
                    ! As np.interp over the sound indices, held at the ends
                    lo = 0
                    hi = 0
                    do q = i - 1, 1, -1
                        if (here(q) == 0) then
                            lo = q
                            exit
                        end if
                    end do
                    do q = i + 1, ni
                        if (here(q) == 0) then
                            hi = q
                            exit
                        end if
                    end do
                    if (lo == 0) then
                        new(:, k, i) = O(:, k, i) + mv(:, hi)
                    else if (hi == 0) then
                        new(:, k, i) = O(:, k, i) + mv(:, lo)
                    else
                        new(:, k, i) = O(:, k, i) + mv(:, lo) + dble(i - lo) / dble(hi - lo) &
                            * (mv(:, hi) - mv(:, lo))
                    end if
                end do
            end do
        end if
        do i = 1, ni
            do k = 2, nk - 1
                v = onode(r, i, k)
                X(1, v) = new(1, k, i)
                X(2, v) = new(2, k, i) - oshift(r, i, k)
            end do
        end do
        call release(ws, mr, mi)
    end subroutine

    !
    ! THE CORRECTION
    !

    subroutine assemble_factor(r, s, X, F, Lxi, Leta, with_slide)
        ! (I - M) at X(n_node, 2), into the permuted pattern of system s,
        ! factorised in place; and the stencils' lengths.
        type(k1_row), intent(in) :: r
        type(lu_sys), intent(in) :: s
        real(sp), intent(in) :: X(r%t%n_node, 2)
        real(dp), intent(out) :: F(s%nnz), Lxi(r%n_reg), Leta(r%n_reg)
        logical, intent(in) :: with_slide
        integer :: n, q, i
        real(dp) :: P(2, 9), xi(2), eta(2), a, b, c, rr, Wt(8)
        F = 0.0d0
        do i = 1, s%n
            if (s%sid(i) /= 0) F(s%sid(i)) = F(s%sid(i)) + 1.0d0
        end do
        do n = 1, r%n_reg
            do q = 1, 9
                P(1, q) = dble(X(r%sg(n, q) + 1, 1))
                P(2, q) = dble(X(r%sg(n, q) + 1, 2)) + r%ss(n, q) * r%t%pitch
            end do
            xi = 0.5d0 * (P(:, 2) - P(:, 6))
            eta = 0.5d0 * (P(:, 4) - P(:, 8))
            a = sum(eta * eta)
            b = sum(xi * eta)
            c = sum(xi * xi)
            rr = 1.0d0 / (2.0d0 * (a + c))
            Lxi(n) = max(sqrt(c), 1.0d-300)
            Leta(n) = max(sqrt(a), 1.0d-300)
            Wt = (/ a * rr, -0.5d0 * b * rr, c * rr, 0.5d0 * b * rr, &
                a * rr, -0.5d0 * b * rr, c * rr, 0.5d0 * b * rr /)
            do q = 1, 8
                if (s%s_reg(q, n) /= 0) F(s%s_reg(q, n)) = F(s%s_reg(q, n)) - Wt(q)
            end do
        end do
        do q = 1, r%n_irr_nb
            if (s%s_irr(q) /= 0) F(s%s_irr(q)) = F(s%s_irr(q)) - dble(r%irr_w(q))
        end do
        if (with_slide) then
            do q = 1, r%n_sld_nb
                if (s%s_sld(q) /= 0) F(s%s_sld(q)) = F(s%s_sld(q)) - dble(r%sld_w(q))
            end do
        end if
        call factor(s, F)
    end subroutine

    subroutine factor(s, F)
        ! LU in place on the pattern, row by row, no pivoting; fill outside
        ! the pattern dropped.
        type(lu_sys), intent(in) :: s
        real(dp), intent(inout) :: F(s%nnz)
        integer :: pos(s%n)
        integer :: i, p, j, q, jj
        real(dp) :: l
        pos = 0
        do i = 1, s%n
            do p = s%ptr(i) + 1, s%ptr(i + 1)
                pos(s%col(p)) = p
            end do
            do p = s%ptr(i) + 1, s%ptr(i + 1)
                j = s%col(p)
                if (j >= i) exit
                l = F(p) / F(s%dg(j))
                F(p) = l
                if (l == 0.0d0) cycle
                do q = s%dg(j) + 1, s%ptr(j + 1)
                    jj = pos(s%col(q))
                    if (jj /= 0) F(jj) = F(jj) - l * F(q)
                end do
            end do
            do p = s%ptr(i) + 1, s%ptr(i + 1)
                pos(s%col(p)) = 0
            end do
        end do
    end subroutine

    subroutine solve(s, F, rhs, d, y)
        ! d = A^-1 rhs, A the system factorised in F; y scratch (n).
        type(lu_sys), intent(in) :: s
        real(dp), intent(in) :: F(s%nnz), rhs(s%n)
        real(dp), intent(out) :: d(s%n), y(s%n)
        integer :: i, p
        real(dp) :: v
        do i = 1, s%n
            y(s%pr(i)) = rhs(i)
        end do
        do i = 1, s%n
            v = y(i)
            do p = s%ptr(i) + 1, s%dg(i) - 1
                v = v - F(p) * y(s%col(p))
            end do
            y(i) = v
        end do
        do i = s%n, 1, -1
            v = y(i)
            do p = s%dg(i) + 1, s%ptr(i + 1)
                v = v - F(p) * y(s%col(p))
            end do
            y(i) = v / F(s%dg(i))
        end do
        do i = 1, s%n
            d(i) = y(s%pc(i))
        end do
    end subroutine

    !
    ! SWEEPS
    !

    subroutine sweep(r, c, X, n, seg0, seg1, relax, status)
        type(k1_row), intent(in) :: r
        type(sweep_ctx), intent(inout) :: c
        real(sp), intent(inout) :: X(r%t%n_node, 2)
        integer, intent(in) :: n
        integer, intent(inout) :: seg0(r%niO), seg1(r%niO)
        real(sp), intent(in) :: relax
        integer, intent(out) :: status
        external :: winslow_sweeps
        real(dp) :: t0
        t0 = wtime()
        call winslow_sweeps(X, c%Xold, r%sg, r%ss, &
            r%irr, r%irr_ptr, r%irr_col, r%irr_w, r%irr_c, &
            r%sld, r%sld_ptr, r%sld_col, r%sld_w, r%sld_c, &
            r%cp_node, r%cp_corner, r%cp_dy, r%cp_f, &
            c%wn0, c%wn1, c%dy0, c%dy1, c%lined, c%s_line, c%floor_, seg0, seg1, &
            real(r%t%pitch, sp), real(r%rt(r_orth), sp), c%slide_f, relax, n, &
            r%m_irr, r%m_sld, r%m_cp, r%niO, &
            c%on_n, c%on_dy, c%on_w, c%n_on, c%w_min, c%on_min, c%w_max, c%on_max, c%m_min, &
            status, r%t%n_node, r%n_reg, r%n_irr, r%n_irr_nb, r%n_sld, r%n_sld_nb, &
            r%n_cp, r%niO, r%nw, max(c%n_on, 1))
        !$omp atomic
        ohp_timers(1) = ohp_timers(1) + wtime() - t0
    end subroutine

    subroutine sweeps_once(r, c, X, n_sweep, frozen, warm, ws, status)
        ! As `_sweeps_once`: X(n_node, 2) after n_sweep sweeps, the blade
        ! nodes sliding unless frozen, corrected once frozen.
        type(k1_row), intent(in) :: r
        type(sweep_ctx), intent(inout) :: c
        real(sp), intent(inout) :: X(r%t%n_node, 2)
        integer, intent(in) :: n_sweep
        logical, intent(in) :: frozen
        type(warm_state), intent(inout) :: warm
        type(arena), intent(inout) :: ws
        integer, intent(out) :: status
        integer(8) :: mr, mi
        integer, pointer, contiguous :: seg0(:), seg1(:), sg0(:), sg1(:), free(:)
        real(dp), pointer, contiguous :: tmp(:), Xin(:, :), Rs(:, :), d(:, :), yv(:)
        real(sp), pointer, contiguous :: tmps(:), Xr(:, :)
        real(dp), pointer, contiguous :: Fx(:), Fy(:), Lxi(:), Leta(:)
        real(dp) :: SS, sig, t, strain, move, last, Dv(2, 9), st, tq
        integer :: i, every, done, n, q, nn, k
        logical :: converged, valid

        status = 0
        call mark(ws, mr, mi)
        nn = r%t%n_node
        SS = c%s_line(r%nw)
        seg0 => itake(ws, r%niO)
        seg1 => itake(ws, r%niO)
        ! The samples of the line nearest each blade node and the node
        ! outside it, the last sample left out as the first again, from zero
        do i = 1, r%niO
            seg0(i) = nearest_sample(c%linet, r%nw - 1, &
                dble(X(c%wn0(i) + 1, 1)), dble(X(c%wn0(i) + 1, 2) + c%dy0(i))) - 1
            seg1(i) = nearest_sample(c%linet, r%nw - 1, &
                dble(X(c%wn1(i) + 1, 1)), dble(X(c%wn1(i) + 1, 2) + c%dy1(i))) - 1
        end do
        if (frozen) then
            c%slide_f = 0.0
        else
            ! As `_slide_factors`
            do i = 1, r%niO
                sig = project(c%linet, c%s_line, r%nw, dble(X(c%wn0(i) + 1, 1)), &
                    dble(X(c%wn0(i) + 1, 2) + c%dy0(i))) / SS
                if (sig <= c%sigma_LE) then
                    t = sig / c%sigma_LE
                else
                    t = (1.0d0 - sig) / (1.0d0 - c%sigma_LE)
                end if
                t = min(max(t, 0.0d0), 1.0d0)
                c%slide_f(i) = real(r%rt(r_slide_mid) * sin(pi * t)**2, sp)
            end do
        end if

        every = 0
        if (frozen) every = r%it(i_correct_every)
        if (every == 0) then
            call sweep(r, c, X, n_sweep, seg0, seg1, real(r%rt(r_relax), sp), status)
            call release(ws, mr, mi)
            return
        end if

        ! Held: the whole O block, with floors, which the corrections leave be
        free => itake(ws, nn)
        free = 1
        do i = 1, r%niO
            do k = 1, r%nkO
                free(onode(r, i, k)) = 0
            end do
        end do
        do i = 1, nn
            if (r%t%fixed(i) /= 0) free(i) = 0
        end do
        tmp => take(ws, 2 * nn)
        Xin(1:nn, 1:2) => tmp
        Xin = dble(X)
        if (warm%has_move) then
            do i = 1, nn
                if (free(i) /= 0) then
                    X(i, 1) = real(Xin(i, 1) + warm%move(i, 1), sp)
                    X(i, 2) = real(Xin(i, 2) + warm%move(i, 2), sp)
                end if
            end do
        end if
        tmp => take(ws, 2 * nn)
        Rs(1:nn, 1:2) => tmp
        tmp => take(ws, 2 * nn)
        d(1:nn, 1:2) => tmp
        yv => take(ws, nn)
        tmps => stake(ws, 2 * nn)
        Xr(1:nn, 1:2) => tmps
        sg0 => itake(ws, r%niO)
        sg1 => itake(ws, r%niO)
        Fx => take(ws, r%sx%nnz)
        Fy => take(ws, r%sy%nnz)
        Lxi => take(ws, r%n_reg)
        Leta => take(ws, r%n_reg)
        ! The map: the warm one, else made when first needed
        valid = .false.
        if (warm%map%valid) then
            Fx = warm%map%Fx
            Fy = warm%map%Fy
            Lxi = warm%map%Lxi
            Leta = warm%map%Leta
            valid = .true.
        end if
        last = huge(1.0d0)
        done = 0
        converged = .false.
        move = huge(1.0d0)
        do while (done < n_sweep)
            n = min(every, n_sweep - done)
            call sweep(r, c, X, n, seg0, seg1, real(r%rt(r_relax), sp), status)
            if (status /= 0) exit
            done = done + n
            if (converged .or. done >= n_sweep) exit
            if (.not. valid) then
                tq = wtime()
                call assemble_factor(r, r%sx, X, Fx, Lxi, Leta, .false.)
                call assemble_factor(r, r%sy, X, Fy, Lxi, Leta, .true.)
                valid = .true.
                !$omp atomic
                ohp_timers(2) = ohp_timers(2) + wtime() - tq
            end if
            Xr = X
            sg0 = seg0
            sg1 = seg1
            call sweep(r, c, Xr, 1, sg0, sg1, 1.0, status)
            if (status /= 0) exit
            Rs = dble(Xr) - dble(X)
            do i = 1, nn
                if (r%sx%free(i) == 0) Rs(i, 1) = 0.0d0
                if (r%sy%free(i) == 0) Rs(i, 2) = 0.0d0
            end do
            tq = wtime()
            call solve(r%sx, Fx, Rs(:, 1), d(:, 1), yv)
            call solve(r%sy, Fy, Rs(:, 2), d(:, 2), yv)
            !$omp atomic
            ohp_timers(3) = ohp_timers(3) + wtime() - tq
            strain = 0.0d0
            move = 0.0d0
            do i = 1, r%n_reg
                do q = 1, 9
                    Dv(:, q) = d(r%sg(i, q) + 1, :)
                end do
                st = max(sqrt(sum((0.5d0 * (Dv(:, 2) - Dv(:, 6)))**2)) / Lxi(i), &
                    sqrt(sum((0.5d0 * (Dv(:, 4) - Dv(:, 8)))**2)) / Leta(i))
                strain = max(strain, st)
                move = max(move, sqrt(sum(Dv(:, 1)**2)) / min(Lxi(i), Leta(i)))
            end do
            X = real(dble(X) + d, sp)
            converged = move < r%rt(r_correct_tol)
            if (strain > r%rt(r_correct_refactor) .and. strain > r%rt(r_correct_contract) * last) then
                valid = .false.
                strain = huge(1.0d0)
            end if
            last = strain
        end do
        if (r%it(i_warm_span) /= 0) then
            warm%map%valid = valid
            if (valid) then
                warm%map%Fx = Fx
                warm%map%Fy = Fy
                warm%map%Lxi = Lxi
                warm%map%Leta = Leta
            end if
            warm%has_move = .true.
            warm%move = dble(X) - Xin
        end if
        call release(ws, mr, mi)
    end subroutine


    subroutine to_xy(n, Xs, Xd)
        ! Coordinates as the sweeps hold them, (n, 2) single, to (2, n) double.
        integer, intent(in) :: n
        real(sp), intent(in) :: Xs(n, 2)
        real(dp), intent(out) :: Xd(2, n)
        Xd(1, :) = dble(Xs(:, 1))
        Xd(2, :) = dble(Xs(:, 2))
    end subroutine

    subroutine plane_ctx(r, c, W, sigma_LE, s_loop, X0, ws)
        ! The sweeps' arguments for one plane: its wall line W(2, nw), where
        ! its leading edge is round it, the fractions round it its coarse
        ! blade nodes were built at, and the floors from its algebraic plane
        ! X0(n_node, 2).
        type(k1_row), intent(in) :: r
        type(sweep_ctx), intent(inout) :: c
        real(dp), intent(in) :: W(2, r%nw), sigma_LE, s_loop(r%niO)
        real(sp), intent(in) :: X0(r%t%n_node, 2)
        type(arena), intent(inout) :: ws
        integer :: i, k, KK, nk, ni, v
        real(dp) :: SS, L(r%nkO), P(2, r%nkO)
        nk = r%nkO
        ni = r%niO
        KK = nk - 1
        c%sigma_LE = sigma_LE
        c%linet => take2(ws, 2, r%nw)
        c%lined => take2(ws, r%nw, 2)
        c%s_line => take(ws, r%nw)
        c%linet = W
        c%lined(:, 1) = W(1, :)
        c%lined(:, 2) = W(2, :)
        call cum_arc(W, r%nw, c%s_line)
        SS = c%s_line(r%nw)
        c%wn0 => itake(ws, ni)
        c%wn1 => itake(ws, ni)
        c%dy0 => stake(ws, ni)
        c%dy1 => stake(ws, ni)
        c%floor_ => take(ws, ni)
        c%slide_f => stake(ws, ni)
        do i = 1, ni
            c%wn0(i) = onode(r, i, 1) - 1
            c%wn1(i) = onode(r, i, 2) - 1
            c%dy0(i) = real(oshift(r, i, 1), sp)
            c%dy1(i) = real(oshift(r, i, 2), sp)
        end do
        c%floor_(1) = 0.0d0
        do i = 2, ni
            c%floor_(i) = c%floor_(i - 1) + r%rt(r_min_gap) * (s_loop(i) - s_loop(i - 1)) * SS
        end do
        ! The lines beyond, out to the outer face, which the floors hold
        c%n_on = 0
        if (r%rt(r_orth_taper) /= 0.0d0) c%n_on = nk - 2
        c%on_n => itake2(ws, ni, max(c%n_on, 1))
        c%on_dy => stake2(ws, ni, max(c%n_on, 1))
        c%on_w => stake(ws, max(c%n_on, 1))
        c%w_min => stake(ws, ni)
        c%w_max => stake(ws, ni)
        c%on_min => stake2(ws, ni, max(c%n_on, 1))
        c%on_max => stake2(ws, ni, max(c%n_on, 1))
        do k = 1, c%n_on
            c%on_w(k) = real((1.0d0 - dble(k) / dble(KK - 1))**r%rt(r_orth_taper), sp)
            do i = 1, ni
                c%on_n(i, k) = onode(r, i, k + 2) - 1
                c%on_dy(i, k) = real(oshift(r, i, k + 2), sp)
            end do
        end do
        c%w_max = huge(1.0_sp)
        c%on_max = huge(1.0_sp)
        c%m_min = 0
        if (r%rt(r_o_hold) > 0.0d0 .and. c%n_on > 0) then
            c%m_min = 1
            do i = 1, ni
                do k = 1, nk
                    v = onode(r, i, k)
                    P(1, k) = dble(X0(v, 1))
                    P(2, k) = dble(X0(v, 2)) + oshift(r, i, k)
                end do
                do k = 1, nk - 1
                    L(k) = sqrt(sum((P(:, k + 1) - P(:, k))**2))
                end do
                c%w_min(i) = real(r%rt(r_o_hold) * L(1), sp)
                do k = 1, c%n_on
                    c%on_min(i, k) = real(r%rt(r_o_hold) * L(k + 1), sp)
                end do
            end do
        end if
        c%Xold => stake2(ws, r%t%n_node, 2)
    end subroutine

    subroutine sweeps_plane(r, c, X, spf, warm, ws, status)
        ! As `_sweeps`: X(n_node, 2), its algebraic plane on entry, swept.
        type(k1_row), intent(in) :: r
        type(sweep_ctx), intent(inout) :: c
        real(sp), intent(inout) :: X(r%t%n_node, 2)
        real(dp), intent(in) :: spf
        type(warm_state), intent(inout) :: warm
        type(arena), intent(inout) :: ws
        integer, intent(out) :: status
        integer(8) :: mr, mi
        real(sp), pointer, contiguous :: X0(:, :)
        real(dp), pointer, contiguous :: Xd(:, :), X0d(:, :), w(:), s0(:), s1(:)
        real(dp) :: fw, a, b, SS
        integer :: nn, i, n_sweep, n_slide, n_held, sw, v
        call mark(ws, mr, mi)
        status = 0
        nn = r%t%n_node
        SS = c%s_line(r%nw)
        X0 => stake2(ws, nn, 2)
        X0 = X
        X0d => take2(ws, 2, nn)
        Xd => take2(ws, 2, nn)
        call to_xy(nn, X0, X0d)
        w => take(ws, r%niO)
        s0 => take(ws, r%niO)
        s1 => take(ws, r%niO)
        fw = 0.0d0
        if (r%it(i_symmetric) /= 0) then
            a = r%rt(r_freeze_a)
            b = r%rt(r_freeze_b)
            if (b <= a) then
                fw = 1.0d0
            else
                fw = smoothstep((spf - a) / (b - a))
            end if
        end if
        w = fw
        call blade_arc(r, c%linet, c%s_line, X0d, s0, ws)
        if (r%rt(r_freeze_le) > 0.0d0) then
            do i = 1, r%niO
                w(i) = max(fw, 1.0d0 - smoothstep((abs(s0(i) / SS - c%sigma_LE) &
                    - r%rt(r_freeze_le)) / max(r%rt(r_freeze_le_ramp), 1.0d-12)))
            end do
        end if
        n_sweep = r%it(i_n_sweep)
        if (all(w <= 0.0d0)) then
            call sweeps_once(r, c, X, n_sweep, .false., warm, ws, status)
            call release(ws, mr, mi)
            return
        end if
        n_held = n_sweep
        if (any(w < 1.0d0)) then
            n_slide = n_sweep
            if (r%rt(r_slide_share) >= 0.0d0) then
                n_slide = max(1, nint(r%rt(r_slide_share) * n_sweep))
                n_held = max(1, n_sweep - n_slide)
            end if
            sw = 0
            if (r%it(i_warm_span) /= 0) sw = r%it(i_slide_warm)
            if (sw > 0 .and. warm%has_slid) then
                X = real(dble(X0) + warm%slid, sp)
                n_slide = sw
            end if
            call sweeps_once(r, c, X, n_slide, .false., warm, ws, status)
            if (status /= 0) then
                call release(ws, mr, mi)
                return
            end if
            if (sw > 0) then
                warm%slid = dble(X) - dble(X0)
                warm%has_slid = .true.
            end if
            ! The blade nodes moved back w of the way to where they started
            call to_xy(nn, X, Xd)
            call blade_arc(r, c%linet, c%s_line, Xd, s1, ws)
            s1 = (1.0d0 - w) * s1 + w * s0
            call set_blade(r, c%linet, c%s_line, s1, Xd)
            do i = 1, r%niO
                v = onode(r, i, 1)
                X(v, 1) = real(Xd(1, v), sp)
                X(v, 2) = real(Xd(2, v), sp)
            end do
        end if
        if (r%it(i_n_sweep_held) >= 0) n_held = r%it(i_n_sweep_held)
        call sweeps_once(r, c, X, n_held, .true., warm, ws, status)
        call release(ws, mr, mi)
    end subroutine

    subroutine polish_coarse(r, X, ws)
        ! As `_polish_shift` on a swept plane, added: X(n_node, 2).
        type(k1_row), intent(in) :: r
        real(sp), intent(inout) :: X(r%t%n_node, 2)
        type(arena), intent(inout) :: ws
        integer(8) :: mr, mi
        real(dp), pointer, contiguous :: Xd(:, :)
        integer, pointer, contiguous :: poor(:), hold(:)
        integer :: nn, n_poor, i, k, n_it
        type(polish_opts) :: o
        call mark(ws, mr, mi)
        nn = r%t%n_node
        Xd => take2(ws, 2, nn)
        call to_xy(nn, X, Xd)
        poor => itake(ws, nn)
        call poor_nodes(r%t, Xd, r%rt(r_polish_below), poor, n_poor)
        if (n_poor > 0) then
            hold => itake(ws, nn)
            do i = 1, r%niO
                do k = 1, min(r%it(i_hold_coarse) + 1, r%nkO)
                    hold(onode(r, i, k)) = 1
                end do
            end do
            o%rings = r%it(i_polish_rings)
            o%max_iter = r%it(i_polish_max_iter)
            o%smooth = r%it(i_polish_smooth)
            o%power = r%rt(r_polish_power)
            o%taper = r%rt(r_polish_taper)
            o%gtol = r%rt(r_polish_gtol)
            o%w_size = 1.0d0
            call polish(r%t, Xd, poor, hold, o, ws, n_it)
            X(:, 1) = real(Xd(1, :), sp)
            X(:, 2) = real(Xd(2, :), sp)
        end if
        call release(ws, mr, mi)
    end subroutine

    subroutine pieces_frac(r, s_c, frac)
        ! Fractions of each piece of the blade, between the corners, the
        ! blade nodes at arc lengths s_c lie at, concatenated.
        type(k1_row), intent(in) :: r
        real(dp), intent(in) :: s_c(r%niO)
        real(dp), intent(out) :: frac(r%niO + 4)
        integer :: p, a, b, q, o
        o = 0
        do p = 1, 5
            a = r%ends(p) + 1
            b = r%ends(p + 1) + 1
            do q = 0, b - a
                frac(o + q + 1) = (s_c(a + q) - s_c(a)) / (s_c(b) - s_c(a))
            end do
            o = o + b - a + 1
        end do
    end subroutine

    subroutine pieces_place(r, frac, s_c)
        ! Arc lengths s_c moved to fractions frac of each piece, in turn.
        type(k1_row), intent(in) :: r
        real(dp), intent(in) :: frac(r%niO + 4)
        real(dp), intent(inout) :: s_c(r%niO)
        integer :: p, a, b, q, o
        real(dp) :: sa, sb
        o = 0
        do p = 1, 5
            a = r%ends(p) + 1
            b = r%ends(p + 1) + 1
            sa = s_c(a)
            sb = s_c(b)
            do q = 0, b - a
                s_c(a + q) = sa + frac(o + q + 1) * (sb - sa)
            end do
            o = o + b - a + 1
        end do
    end subroutine


    subroutine warm_alloc(r, w, ws)
        type(k1_row), intent(in) :: r
        type(warm_state), intent(inout) :: w
        type(arena), intent(inout) :: ws
        w%slid => take2(ws, r%t%n_node, 2)
        w%move => take2(ws, r%t%n_node, 2)
        w%map%Fx => take(ws, r%sx%nnz)
        w%map%Fy => take(ws, r%sy%nnz)
        w%map%Lxi => take(ws, r%n_reg)
        w%map%Leta => take(ws, r%n_reg)
        w%has_slid = .false.
        w%has_move = .false.
        w%map%valid = .false.
    end subroutine

    subroutine warm_copy(a, b)
        ! b as a, as `dict(a)` makes it.
        type(warm_state), intent(in) :: a
        type(warm_state), intent(inout) :: b
        b%has_slid = a%has_slid
        b%has_move = a%has_move
        b%map%valid = a%map%valid
        if (a%has_slid) b%slid = a%slid
        if (a%has_move) b%move = a%move
        if (a%map%valid) then
            b%map%Fx = a%map%Fx
            b%map%Fy = a%map%Fy
            b%map%Lxi = a%map%Lxi
            b%map%Leta = a%map%Leta
        end if
    end subroutine

    subroutine control_plane(r, j, kc, xalg, walls, sloop, sigle, spf, warm, &
            corr, fracs, slips, offs, xout, ns, n_ctrl, ws, status)
        ! Control plane j, the kc-th, swept from its algebraic plane, warm
        ! from `warm`, polished, and its correction, blade fractions or slips
        ! and O offsets kept: as `control` and `keep` of `mesh_row`.
        type(k1_row), intent(in) :: r
        integer, intent(in) :: j, kc, ns, n_ctrl
        real(sp), intent(in) :: xalg(2, r%t%n_node, ns)
        real(dp), intent(in) :: walls(2, r%nw, ns), sloop(r%niO, ns), sigle(ns), spf(ns)
        type(warm_state), intent(inout) :: warm
        real(dp), intent(inout) :: corr(2, r%t%n_node, n_ctrl), fracs(r%niO + 4, n_ctrl)
        real(dp), intent(inout) :: slips(r%niO, n_ctrl), offs(2, r%nkO, r%niO, n_ctrl)
        real(sp), intent(inout) :: xout(2, r%t%n_node, ns)
        type(arena), intent(inout) :: ws
        integer, intent(out) :: status
        type(sweep_ctx) :: c
        real(dp), pointer, contiguous :: Xd(:, :), Xa(:, :), s_c(:), sa(:)
        real(sp), pointer, contiguous :: X(:, :)
        integer(8) :: mr, mi
        integer :: nn
        real(dp) :: SS, tq
        call mark(ws, mr, mi)
        nn = r%t%n_node
        X => stake2(ws, nn, 2)
        Xd => take2(ws, 2, nn)
        Xa => take2(ws, 2, nn)
        s_c => take(ws, r%niO)
        sa => take(ws, r%niO)
        X(:, 1) = xalg(1, :, j)
        X(:, 2) = xalg(2, :, j)
        call plane_ctx(r, c, walls(:, :, j), sigle(j), sloop(:, j), X, ws)
        call sweeps_plane(r, c, X, spf(j), warm, ws, status)
        if (status /= 0) then
            call release(ws, mr, mi)
            return
        end if
        tq = wtime()
        if (r%rt(r_polish_below) > 0.0d0) call polish_coarse(r, X, ws)
        !$omp atomic
        ohp_timers(4) = ohp_timers(4) + wtime() - tq
        call to_xy(nn, X, Xd)
        Xa = dble(xalg(:, :, j))
        call blade_arc(r, c%linet, c%s_line, Xd, s_c, ws)
        if (r%it(i_symmetric) /= 0) then
            SS = c%s_line(r%nw)
            call blade_arc(r, c%linet, c%s_line, Xa, sa, ws)
            slips(:, kc) = (s_c - sa) / SS
        else
            call pieces_frac(r, s_c, fracs(:, kc))
        end if
        corr(:, :, kc) = Xd - Xa
        call o_offsets(r, c%linet, c%s_line, Xd, offs(:, :, :, kc), ws)
        xout(1, :, j) = X(:, 1)
        xout(2, :, j) = X(:, 2)
        call release(ws, mr, mi)
    end subroutine

    subroutine k1_rowrun(r, ns, xalg, walls, sloop, sigle, spf, n_ctrl, jctrl, k_mid, xout, ws, status)
        ! The control planes swept out from mid-span either way, each from
        ! the one before, polished, and the planes between carried from
        ! them: as `mesh_row` up to `carry`. The two ways out from mid-span
        ! run at once, and the planes between in parallel.
        !$ use omp_lib
        type(k1_row), intent(in) :: r
        integer, intent(in) :: ns, n_ctrl, jctrl(n_ctrl), k_mid
        real(sp), intent(in) :: xalg(2, r%t%n_node, ns)
        real(dp), intent(in) :: walls(2, r%nw, ns), sloop(r%niO, ns), sigle(ns), spf(ns)
        real(sp), intent(out) :: xout(2, r%t%n_node, ns)
        type(arena), intent(inout) :: ws
        integer, intent(out) :: status
        type(warm_state) :: wmid, wup, wdn
        real(dp), pointer, contiguous :: corr(:, :, :), fracs(:, :), slips(:, :), offs(:, :, :, :)
        real(dp), pointer, contiguous :: Xd(:, :), Xa(:, :), s_c(:), sa(:), off(:, :, :), fr(:), s_W(:)
        type(arena), allocatable :: subs(:)
        integer(8) :: mr, mi, mr2, mi2
        integer :: nn, kc, j, kk, ka, kb, nth, tid, st(2)
        real(dp) :: wgt, SS, t_all

        status = 0
        t_all = wtime()
        ohp_timers = 0.0d0
        nn = r%t%n_node
        call mark(ws, mr, mi)
        call warm_alloc(r, wmid, ws)
        corr => take3(ws, 2, nn, n_ctrl)
        fracs => take2(ws, r%niO + 4, n_ctrl)
        slips => take2(ws, r%niO, n_ctrl)
        offs => take4(ws, 2, r%nkO, r%niO, n_ctrl)

        call control_plane(r, jctrl(k_mid), k_mid, xalg, walls, sloop, sigle, spf, wmid, &
            corr, fracs, slips, offs, xout, ns, n_ctrl, ws, status)
        if (status /= 0) return

        ! Out from mid-span either way, each warm from mid-span's state
        allocate(subs(2))
        call arena_split(ws, 2, subs)
        st = 0
        !$omp parallel sections num_threads(2) private(kk, kc)
        !$omp section
        call warm_alloc(r, wup, subs(1))
        call warm_copy(wmid, wup)
        do kk = 1, n_ctrl
            kc = k_mid + kk
            if (kc > n_ctrl) exit
            call control_plane(r, jctrl(kc), kc, xalg, walls, sloop, sigle, spf, wup, &
                corr, fracs, slips, offs, xout, ns, n_ctrl, subs(1), st(1))
            if (st(1) /= 0) exit
        end do
        !$omp section
        call warm_alloc(r, wdn, subs(2))
        call warm_copy(wmid, wdn)
        do kk = 1, n_ctrl
            kc = k_mid - kk
            if (kc < 1) exit
            call control_plane(r, jctrl(kc), kc, xalg, walls, sloop, sigle, spf, wdn, &
                corr, fracs, slips, offs, xout, ns, n_ctrl, subs(2), st(2))
            if (st(2) /= 0) exit
        end do
        !$omp end parallel sections
        call arena_join(ws, 2, subs)
        deallocate(subs)
        status = maxval(st)
        if (status /= 0) return

        ! The planes between
        nth = 1
        !$ nth = omp_get_max_threads()
        allocate(subs(nth))
        call arena_split(ws, nth, subs)
        !$omp parallel do schedule(dynamic) default(shared) &
        !$omp private(j, kc, ka, kb, wgt, SS, tid, mr2, mi2, Xd, Xa, s_c, sa, off, fr, s_W)
        do j = 1, ns
            if (any(jctrl == j)) cycle
            tid = 1
            !$ tid = omp_get_thread_num() + 1
            kc = 1
            do while (jctrl(kc) < j)
                kc = kc + 1
            end do
            ka = kc - 1
            kb = kc
            call mark(subs(tid), mr2, mi2)
            Xd => take2(subs(tid), 2, nn)
            Xa => take2(subs(tid), 2, nn)
            s_c => take(subs(tid), r%niO)
            sa => take(subs(tid), r%niO)
            s_W => take(subs(tid), r%nw)
            off => take3(subs(tid), 2, r%nkO, r%niO)
            fr => take(subs(tid), r%niO + 4)
            wgt = (spf(j) - spf(jctrl(ka))) / (spf(jctrl(kb)) - spf(jctrl(ka)))
            Xa = dble(xalg(:, :, j))
            Xd = Xa + (1.0d0 - wgt) * corr(:, :, ka) + wgt * corr(:, :, kb)
            call cum_arc(walls(:, :, j), r%nw, s_W)
            SS = s_W(r%nw)
            if (r%it(i_symmetric) /= 0) then
                call blade_arc(r, walls(:, :, j), s_W, Xa, sa, subs(tid))
                s_c = (sa / SS + (1.0d0 - wgt) * slips(:, ka) + wgt * slips(:, kb)) * SS
                call set_blade(r, walls(:, :, j), s_W, s_c, Xd)
            else
                fr = (1.0d0 - wgt) * fracs(:, ka) + wgt * fracs(:, kb)
                call blade_arc(r, walls(:, :, j), s_W, Xd, s_c, subs(tid))
                call pieces_place(r, fr, s_c)
                call set_blade(r, walls(:, :, j), s_W, s_c, Xd)
            end if
            off = (1.0d0 - wgt) * offs(:, :, :, ka) + wgt * offs(:, :, :, kb)
            call o_from_offsets(r, walls(:, :, j), s_W, Xd, off, subs(tid))
            xout(:, :, j) = real(Xd, sp)
            call release(subs(tid), mr2, mi2)
        end do
        !$omp end parallel do
        call arena_join(ws, nth, subs)
        deallocate(subs)
        call release(ws, mr, mi)
        ohp_timers(8) = wtime() - t_all
    end subroutine

end module ohp_coarse
