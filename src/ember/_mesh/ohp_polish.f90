! Plane topology of a set of blocks, and the polish of turbigen.elliptic.polish
! with its targets smoothed, minimised by limited-memory BFGS.

module ohp_polish

    use ohp_base
    implicit none

    integer, parameter :: max_blocks = 8

    type ptopo
        ! Blocks of a plane sharing nodes: instance (b, i, k) is node
        ! gid(off(b) + (i - 1) * nk(b) + k), seen shifted shf(...) pitches in y.
        integer :: nb = 0, n_node = 0, n_inst = 0
        integer :: ni(max_blocks) = 0, nk(max_blocks) = 0, off(max_blocks) = 0
        integer, pointer, contiguous :: gid(:) => null(), shf(:) => null()
        integer, pointer, contiguous :: fixed(:) => null(), slide(:) => null()
        real(dp) :: pitch = 0.0d0
    end type

    type polish_opts
        integer :: rings = 2, max_iter = 250, smooth = 2
        real(dp) :: power = 4.0d0, w_size = 1.0d0, taper = 30.0d0, gtol = 1.0d-4
    end type

    real(dp), parameter :: polish_eps = 1.0d-3

contains

    integer function inst(t, b, i, k)
        type(ptopo), intent(in) :: t
        integer, intent(in) :: b, i, k
        inst = t%off(b) + (i - 1) * t%nk(b) + k
    end function

    subroutine scatter_block(t, X, b, B_)
        ! Block b of node coordinates X(2, n_node), as B_(2, nk, ni).
        type(ptopo), intent(in) :: t
        real(dp), intent(in) :: X(2, t%n_node)
        integer, intent(in) :: b
        real(dp), intent(out) :: B_(2, t%nk(b), t%ni(b))
        integer :: i, k, q
        do i = 1, t%ni(b)
            do k = 1, t%nk(b)
                q = t%off(b) + (i - 1) * t%nk(b) + k
                B_(1, k, i) = X(1, t%gid(q))
                B_(2, k, i) = X(2, t%gid(q)) + t%shf(q) * t%pitch
            end do
        end do
    end subroutine

    subroutine gather_block(t, B_, b, X)
        ! Node coordinates X(2, n_node) set from block b, B_(2, nk, ni).
        type(ptopo), intent(in) :: t
        integer, intent(in) :: b
        real(dp), intent(in) :: B_(2, t%nk(b), t%ni(b))
        real(dp), intent(inout) :: X(2, t%n_node)
        integer :: i, k, q
        do i = 1, t%ni(b)
            do k = 1, t%nk(b)
                q = t%off(b) + (i - 1) * t%nk(b) + k
                X(1, t%gid(q)) = B_(1, k, i)
                X(2, t%gid(q)) = B_(2, k, i) - t%shf(q) * t%pitch
            end do
        end do
    end subroutine

    subroutine poor_nodes(t, X, below, poor, n_poor)
        ! Every node of a cell whose worst corner is under `below` degrees,
        ! flagged in poor(n_node), and how many cells were poor.
        type(ptopo), intent(in) :: t
        real(dp), intent(in) :: X(2, t%n_node), below
        integer, intent(out) :: poor(t%n_node), n_poor
        integer :: b, i, k, q(4), c
        real(dp) :: P(2, 4)
        poor = 0
        n_poor = 0
        do b = 1, t%nb
            do i = 1, t%ni(b) - 1
                do k = 1, t%nk(b) - 1
                    q(1) = t%off(b) + (i - 1) * t%nk(b) + k
                    q(2) = t%off(b) + i * t%nk(b) + k
                    q(3) = q(2) + 1
                    q(4) = q(1) + 1
                    do c = 1, 4
                        P(1, c) = X(1, t%gid(q(c)))
                        P(2, c) = X(2, t%gid(q(c))) + t%shf(q(c)) * t%pitch
                    end do
                    if (cell_angle(P(:, 1), P(:, 2), P(:, 3), P(:, 4)) < below) then
                        n_poor = n_poor + 1
                        do c = 1, 4
                            poor(t%gid(q(c))) = 1
                        end do
                    end if
                end do
            end do
        end do
    end subroutine

    subroutine smoothed_targets(t, X, n_pass, la, lb, ws)
        ! As `_smoothed_targets`: target edge lengths la, lb of every cell,
        ! in block order, each block's cells (i, k) with k fastest.
        type(ptopo), intent(in) :: t
        real(dp), intent(in) :: X(2, t%n_node)
        integer, intent(in) :: n_pass
        real(dp), intent(out) :: la(*), lb(*)
        type(arena), intent(inout) :: ws
        integer :: b, i, k, ni, nk, c, p, off_c
        integer(8) :: mr, mi
        real(dp), pointer, contiguous :: Bf(:), Li(:), Lk(:), tmp(:)
        logical :: closed
        integer :: g0, g1
        off_c = 0
        do b = 1, t%nb
            ni = t%ni(b)
            nk = t%nk(b)
            call mark(ws, mr, mi)
            Bf => take(ws, 2 * ni * nk)
            Li => take(ws, (ni - 1) * nk)
            Lk => take(ws, ni * (nk - 1))
            tmp => take(ws, max(ni, nk) + 2)
            call scatter_block(t, X, b, Bf)
            ! Along i: Li((k - 1) * (ni - 1) + i), edge from i to i + 1
            do k = 1, nk
                do i = 1, ni - 1
                    Li((k - 1) * (ni - 1) + i) = log(max(edge(Bf, nk, i, k, i + 1, k), 1.0d-300))
                end do
            end do
            closed = .true.
            do k = 1, nk
                if (t%gid(inst(t, b, 1, k)) /= t%gid(inst(t, b, ni, k))) closed = .false.
            end do
            if (ni - 1 > 1) then
                do k = 1, nk
                    g0 = t%fixed(t%gid(inst(t, b, 1, k)))
                    g1 = t%fixed(t%gid(inst(t, b, ni, k)))
                    do p = 1, n_pass
                        call pass_line(Li((k - 1) * (ni - 1) + 1:k * (ni - 1)), ni - 1, closed, &
                            g0 /= 0, g1 /= 0, tmp)
                    end do
                end do
            end if
            ! Along k: Lk((i - 1) * (nk - 1) + k), edge from k to k + 1
            do i = 1, ni
                do k = 1, nk - 1
                    Lk((i - 1) * (nk - 1) + k) = log(max(edge(Bf, nk, i, k, i, k + 1), 1.0d-300))
                end do
            end do
            closed = .true.
            do i = 1, ni
                if (t%gid(inst(t, b, i, 1)) /= t%gid(inst(t, b, i, nk))) closed = .false.
            end do
            if (nk - 1 > 1) then
                do i = 1, ni
                    g0 = t%fixed(t%gid(inst(t, b, i, 1)))
                    g1 = t%fixed(t%gid(inst(t, b, i, nk)))
                    do p = 1, n_pass
                        call pass_line(Lk((i - 1) * (nk - 1) + 1:i * (nk - 1)), nk - 1, closed, &
                            g0 /= 0, g1 /= 0, tmp)
                    end do
                end do
            end if
            do i = 1, ni - 1
                do k = 1, nk - 1
                    c = off_c + (i - 1) * (nk - 1) + k
                    la(c) = 0.5d0 * (exp(Li((k - 1) * (ni - 1) + i)) + exp(Li(k * (ni - 1) + i)))
                    lb(c) = 0.5d0 * (exp(Lk((i - 1) * (nk - 1) + k)) + exp(Lk(i * (nk - 1) + k)))
                end do
            end do
            off_c = off_c + (ni - 1) * (nk - 1)
            call release(ws, mr, mi)
        end do
    contains
        real(dp) function edge(B_, nk_, i0, k0, i1, k1)
            integer, intent(in) :: nk_, i0, k0, i1, k1
            real(dp), intent(in) :: B_(2, nk_, *)
            edge = sqrt((B_(1, k1, i1) - B_(1, k0, i0))**2 + (B_(2, k1, i1) - B_(2, k0, i0))**2)
        end function
        subroutine pass_line(line, n, closed_, hold0, hold1, w)
            integer, intent(in) :: n
            real(dp), intent(inout) :: line(n), w(*)
            logical, intent(in) :: closed_, hold0, hold1
            integer :: q
            if (closed_) then
                do q = 1, n
                    w(q) = 0.5d0 * line(q) + 0.25d0 * (line(modulo(q - 2, n) + 1) + line(modulo(q, n) + 1))
                end do
            else
                do q = 2, n - 1
                    w(q) = 0.5d0 * line(q) + 0.25d0 * (line(q - 1) + line(q + 1))
                end do
                w(1) = line(1)
                if (.not. hold0) w(1) = 0.75d0 * line(1) + 0.25d0 * line(2)
                w(n) = line(n)
                if (.not. hold1) w(n) = 0.75d0 * line(n) + 0.25d0 * line(n - 1)
            end if
            line(1:n) = w(1:n)
        end subroutine
    end subroutine

    subroutine polish(t, X, centre, hold, o, ws, n_it, f_ends)
        ! As turbigen.elliptic.polish with `smooth` passes: X(2, n_node)
        ! with the nodes within `rings` cells of those flagged in centre
        ! moved to square up their cells, the nodes flagged in hold, the
        ! fixed ones and the sliding ones in x held.
        type(ptopo), intent(in) :: t
        real(dp), intent(inout) :: X(2, t%n_node)
        integer, intent(in) :: centre(t%n_node), hold(t%n_node)
        type(polish_opts), intent(in) :: o
        type(arena), intent(inout) :: ws
        integer, intent(out) :: n_it
        real(dp), intent(out), optional :: f_ends(2)
        integer(8) :: mr, mi
        integer, pointer, contiguous :: near(:), ring(:), grown(:), cid(:), loc(:), glob(:), vmap(:)
        integer, pointer, contiguous :: ids(:), slot(:)
        real(dp), pointer, contiguous :: la_all(:), lb_all(:), la(:), lb(:), dy(:), h(:), W(:)
        real(dp), pointer, contiguous :: z(:), z0(:), Xl(:), gl(:)
        integer :: n_cell, b, i, k, q(4), c, r, cnt, nsel, nl, nv, j, v
        logical :: any_near
        real(dp) :: scale, ncorner
        integer :: nfev

        n_it = 0
        call mark(ws, mr, mi)
        n_cell = 0
        do b = 1, t%nb
            n_cell = n_cell + (t%ni(b) - 1) * (t%nk(b) - 1)
        end do
        ! Every cell's four instances, (i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)
        cid => itake(ws, 4 * n_cell)
        c = 0
        do b = 1, t%nb
            do i = 1, t%ni(b) - 1
                do k = 1, t%nk(b) - 1
                    c = c + 1
                    cid(4 * c - 3) = t%off(b) + (i - 1) * t%nk(b) + k
                    cid(4 * c - 2) = t%off(b) + i * t%nk(b) + k
                    cid(4 * c - 1) = t%off(b) + i * t%nk(b) + k + 1
                    cid(4 * c) = t%off(b) + (i - 1) * t%nk(b) + k + 1
                end do
            end do
        end do

        near => itake(ws, t%n_node)
        ring => itake(ws, t%n_node)
        grown => itake(ws, t%n_node)
        near = centre
        do r = 1, o%rings
            grown = 0
            do c = 1, n_cell
                q = t%gid(cid(4 * c - 3:4 * c))
                if (near(q(1)) + near(q(2)) + near(q(3)) + near(q(4)) > 0) then
                    grown(q) = 1
                end if
            end do
            do v = 1, t%n_node
                if (grown(v) /= 0 .and. near(v) == 0) then
                    ring(v) = r
                    near(v) = 1
                end if
            end do
        end do
        ! Free components, numbered as X0[free] numbers them
        vmap => itake(ws, 2 * t%n_node)
        nv = 0
        do v = 1, t%n_node
            if (near(v) == 0 .or. t%fixed(v) /= 0 .or. hold(v) /= 0) cycle
            if (t%slide(v) == 0) then
                nv = nv + 1
                vmap(2 * v - 1) = nv
            end if
            nv = nv + 1
            vmap(2 * v) = nv
        end do
        if (nv == 0) then
            call release(ws, mr, mi)
            return
        end if

        ! The cells round the region, and their nodes numbered locally
        la_all => take(ws, n_cell)
        lb_all => take(ws, n_cell)
        call smoothed_targets(t, X, o%smooth, la_all, lb_all, ws)
        loc => itake(ws, t%n_node)
        glob => itake(ws, t%n_node)
        nsel = 0
        nl = 0
        do c = 1, n_cell
            q = t%gid(cid(4 * c - 3:4 * c))
            any_near = near(q(1)) + near(q(2)) + near(q(3)) + near(q(4)) > 0
            if (any_near) then
                nsel = nsel + 1
                cid(4 * nsel - 3:4 * nsel) = cid(4 * c - 3:4 * c)
                la_all(nsel) = la_all(c)
                lb_all(nsel) = lb_all(c)
                do j = 1, 4
                    if (loc(q(j)) == 0) then
                        nl = nl + 1
                        loc(q(j)) = nl
                        glob(nl) = q(j)
                    end if
                end do
            end if
        end do
        ids => itake(ws, 4 * nsel)
        dy => take(ws, 4 * nsel)
        la => la_all(1:nsel)
        lb => lb_all(1:nsel)
        do c = 1, nsel
            do j = 1, 4
                ids((j - 1) * nsel + c) = loc(t%gid(cid(4 * (c - 1) + j)))
                dy((j - 1) * nsel + c) = t%shf(cid(4 * (c - 1) + j)) * t%pitch
            end do
        end do
        scale = 0.0d0
        do c = 1, nsel
            scale = scale + la(c) * lb(c)
        end do
        scale = sqrt(scale / nsel)
        ncorner = 4.0d0 * nsel
        h => take(ws, nl)
        h = huge(1.0d0)
        do c = 1, nsel
            do j = 1, 4
                cnt = ids((j - 1) * nsel + c)
                h(cnt) = min(h(cnt), min(la(c), lb(c)))
            end do
        end do

        Xl => take(ws, 2 * nl)
        gl => take(ws, 2 * nl)
        do j = 1, nl
            Xl(j) = X(1, glob(j))
            Xl(nl + j) = X(2, glob(j))
        end do
        ! Free components as local (node, coordinate) slots, and their weights
        z => take(ws, nv)
        z0 => take(ws, nv)
        W => take(ws, nv)
        slot => itake(ws, nv)
        do v = 1, t%n_node
            if (vmap(2 * v - 1) /= 0) slot(vmap(2 * v - 1)) = loc(v)
            if (vmap(2 * v) /= 0) slot(vmap(2 * v)) = nl + loc(v)
        end do
        do j = 1, nv
            z0(j) = Xl(slot(j)) / scale
            cnt = slot(j)
            if (cnt > nl) cnt = cnt - nl
            W(j) = o%taper * (dble(ring(glob(cnt))) / dble(max(o%rings, 1)))**2 &
                * (scale / h(cnt))**2
        end do
        z = z0
        nfev = 0
        if (present(f_ends)) then
            continue
        end if
        call lbfgs(nv, z, o%max_iter, o%gtol, ws, n_it)
        if (present(f_ends)) then
            call fg_value(z0, f_ends(1))
            call fg_value(z, f_ends(2))
        end if
        do j = 1, nv
            Xl(slot(j)) = z(j) * scale
        end do
        do j = 1, nl
            X(1, glob(j)) = Xl(j)
            X(2, glob(j)) = Xl(nl + j)
        end do
        call release(ws, mr, mi)

    contains

        subroutine fg_value(zz, f)
            real(dp), intent(in) :: zz(nv)
            real(dp), intent(out) :: f
            real(dp), pointer, contiguous :: gg(:)
            gg => take(ws, nv)
            call fg(zz, f, gg)
        end subroutine

        subroutine fg(zz, f, g)
            real(dp), intent(in) :: zz(nv)
            real(dp), intent(out) :: f, g(nv)
            integer :: jj
            real(dp) :: dz
            nfev = nfev + 1
            do jj = 1, nv
                Xl(slot(jj)) = zz(jj) * scale
            end do
            call cost(Xl, nl, ids, dy, la, lb, nsel, o%power, o%w_size, f, gl)
            f = f / ncorner
            do jj = 1, nv
                dz = zz(jj) - z0(jj)
                g(jj) = gl(slot(jj)) * scale / ncorner + 2.0d0 * W(jj) * dz / ncorner
                f = f + W(jj) * dz * dz / ncorner
            end do
        end subroutine

        subroutine lbfgs(n, x, max_iter, gtol, ws_, n_iter)
            ! Limited-memory BFGS, ten pairs, a strong Wolfe line search;
            ! stops once no gradient component is above gtol, after
            ! max_iter iterations, or when the line search fails twice.
            integer, intent(in) :: n, max_iter
            real(dp), intent(inout) :: x(n)
            real(dp), intent(in) :: gtol
            type(arena), intent(inout) :: ws_
            integer, intent(out) :: n_iter
            integer, parameter :: mem = 10
            real(dp), pointer, contiguous :: g(:), d(:), xn(:), gn(:), S(:, :), Y(:, :), rho(:), al(:)
            real(dp), pointer, contiguous :: tmp(:)
            real(dp) :: f, fn, stp, gd, gam, bt, dn
            integer :: it, np_, head, jj, kk, fails
            logical :: ok

            tmp => take(ws_, n * mem)
            S(1:n, 1:mem) => tmp
            tmp => take(ws_, n * mem)
            Y(1:n, 1:mem) => tmp
            g => take(ws_, n)
            d => take(ws_, n)
            xn => take(ws_, n)
            gn => take(ws_, n)
            rho => take(ws_, mem)
            al => take(ws_, mem)
            call fg(x, f, g)
            np_ = 0
            head = 0
            fails = 0
            n_iter = 0
            do it = 1, max_iter
                if (maxval(abs(g)) <= gtol) exit
                ! Two-loop recursion
                d = -g
                do jj = 0, np_ - 1
                    kk = modulo(head - 1 - jj, mem) + 1
                    al(kk) = rho(kk) * dot_product(S(:, kk), d)
                    d = d - al(kk) * Y(:, kk)
                end do
                if (np_ > 0) then
                    kk = modulo(head - 1, mem) + 1
                    gam = dot_product(S(:, kk), Y(:, kk)) / dot_product(Y(:, kk), Y(:, kk))
                    d = gam * d
                end if
                do jj = np_ - 1, 0, -1
                    kk = modulo(head - 1 - jj, mem) + 1
                    bt = rho(kk) * dot_product(Y(:, kk), d)
                    d = d + (al(kk) - bt) * S(:, kk)
                end do
                gd = dot_product(g, d)
                if (gd >= 0.0d0) then
                    d = -g
                    gd = dot_product(g, d)
                    np_ = 0
                end if
                if (np_ == 0) then
                    dn = sqrt(dot_product(d, d))
                    stp = 1.0d0 / dn
                    if (it > 1) stp = min(1.0d0, stp)
                else
                    stp = 1.0d0
                end if
                call wolfe(n, x, f, g, d, gd, stp, xn, fn, gn, ok)
                n_iter = it
                if (.not. ok) then
                    fails = fails + 1
                    np_ = 0
                    if (fails >= 2) exit
                    cycle
                end if
                fails = 0
                kk = modulo(head, mem) + 1
                S(:, kk) = xn - x
                Y(:, kk) = gn - g
                bt = dot_product(S(:, kk), Y(:, kk))
                ! Kept unless the curvature is lost in rounding, against
                ! the descent along the step
                if (bt > epsilon(1.0d0) * (-dot_product(g, S(:, kk)))) then
                    rho(kk) = 1.0d0 / bt
                    head = kk
                    np_ = min(np_ + 1, mem)
                end if
                x = xn
                f = fn
                g = gn
            end do
        end subroutine

        subroutine wolfe(n, x, f, g, d, gd0, stp, xn, fn, gn, ok)
            ! A step along d by the line search of Mor\'e and Thuente, as
            ! L-BFGS-B searches: sufficient decrease 1e-3, curvature 0.9,
            ! interval tolerance 0.1, at most 20 evaluations; ok if it
            ! converged or stopped on its tolerances, not if out of
            ! evaluations.
            integer, intent(in) :: n
            real(dp), intent(in) :: x(n), f, g(n), d(n), gd0
            real(dp), intent(inout) :: stp
            real(dp), intent(out) :: xn(n), fn, gn(n)
            logical, intent(out) :: ok
            real(dp), parameter :: ftol = 1.0d-3, gtol_ = 0.9d0, xtol = 0.1d0
            real(dp), parameter :: stpmin = 0.0d0, stpmax = 1.0d10
            real(dp), parameter :: xtrapl = 1.1d0, xtrapu = 4.0d0
            real(dp) :: finit, ginit, gtest, width, width1, stx, fx, gx, sty, fy, gy
            real(dp) :: stmin, stmax, fv, gv, ftest, fm, fxm, fym, gm, gxm, gym
            integer :: ev, stage
            logical :: brackt
            ok = .false.
            brackt = .false.
            stage = 1
            finit = f
            ginit = gd0
            gtest = ftol * ginit
            width = stpmax - stpmin
            width1 = 2.0d0 * width
            stx = 0.0d0
            fx = finit
            gx = ginit
            sty = 0.0d0
            fy = finit
            gy = ginit
            stmin = 0.0d0
            stmax = stp + xtrapu * stp
            do ev = 1, 20
                xn = x + stp * d
                call fg(xn, fv, gn)
                gv = dot_product(gn, d)
                fn = fv
                ftest = finit + stp * gtest
                if (stage == 1 .and. fv <= ftest .and. gv >= 0.0d0) stage = 2
                if (brackt .and. (stp <= stmin .or. stp >= stmax)) then
                    ok = .true.
                    return
                end if
                if (brackt .and. stmax - stmin <= xtol * stmax) then
                    ok = .true.
                    return
                end if
                if (stp == stpmax .and. fv <= ftest .and. gv <= gtest) then
                    ok = .true.
                    return
                end if
                if (stp == stpmin .and. (fv > ftest .or. gv >= gtest)) then
                    ok = .true.
                    return
                end if
                if (fv <= ftest .and. abs(gv) <= gtol_ * (-ginit)) then
                    ok = .true.
                    return
                end if
                if (stage == 1 .and. fv <= fx .and. fv > ftest) then
                    fm = fv - stp * gtest
                    fxm = fx - stx * gtest
                    fym = fy - sty * gtest
                    gm = gv - gtest
                    gxm = gx - gtest
                    gym = gy - gtest
                    call cstep(stx, fxm, gxm, sty, fym, gym, stp, fm, gm, brackt, stmin, stmax)
                    fx = fxm + stx * gtest
                    fy = fym + sty * gtest
                    gx = gxm + gtest
                    gy = gym + gtest
                else
                    call cstep(stx, fx, gx, sty, fy, gy, stp, fv, gv, brackt, stmin, stmax)
                end if
                if (brackt) then
                    if (abs(sty - stx) >= 0.66d0 * width1) stp = stx + 0.5d0 * (sty - stx)
                    width1 = width
                    width = abs(sty - stx)
                    stmin = min(stx, sty)
                    stmax = max(stx, sty)
                else
                    stmin = stp + xtrapl * (stp - stx)
                    stmax = stp + xtrapu * (stp - stx)
                end if
                stp = max(stp, stpmin)
                stp = min(stp, stpmax)
                if ((brackt .and. (stp <= stmin .or. stp >= stmax)) .or. &
                        (brackt .and. stmax - stmin <= xtol * stmax)) stp = stx
            end do
        end subroutine

    end subroutine polish

    pure subroutine cstep(stx, fx, dx, sty, fy, dy, stp, fp, dp_, brackt, stpmin, stpmax)
        ! One step of the safeguarded interval update of the Mor\'e-Thuente
        ! line search: the new trial step from the best step stx, the other
        ! end sty, and the step stp just tried.
        real(dp), intent(inout) :: stx, fx, dx, sty, fy, dy, stp
        real(dp), intent(in) :: fp, dp_, stpmin, stpmax
        logical, intent(inout) :: brackt
        real(dp) :: sgnd, theta, s, gamma, p, q, r, stpc, stpq, stpf
        sgnd = dp_ * (dx / abs(dx))
        if (fp > fx) then
            theta = 3.0d0 * (fx - fp) / (stp - stx) + dx + dp_
            s = max(abs(theta), abs(dx), abs(dp_))
            gamma = s * sqrt(max(0.0d0, (theta / s)**2 - (dx / s) * (dp_ / s)))
            if (stp < stx) gamma = -gamma
            p = (gamma - dx) + theta
            q = ((gamma - dx) + gamma) + dp_
            r = p / q
            stpc = stx + r * (stp - stx)
            stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0d0) * (stp - stx)
            if (abs(stpc - stx) < abs(stpq - stx)) then
                stpf = stpc
            else
                stpf = stpc + (stpq - stpc) / 2.0d0
            end if
            brackt = .true.
        else if (sgnd < 0.0d0) then
            theta = 3.0d0 * (fx - fp) / (stp - stx) + dx + dp_
            s = max(abs(theta), abs(dx), abs(dp_))
            gamma = s * sqrt(max(0.0d0, (theta / s)**2 - (dx / s) * (dp_ / s)))
            if (stp > stx) gamma = -gamma
            p = (gamma - dp_) + theta
            q = ((gamma - dp_) + gamma) + dx
            r = p / q
            stpc = stp + r * (stx - stp)
            stpq = stp + (dp_ / (dp_ - dx)) * (stx - stp)
            if (abs(stpc - stp) > abs(stpq - stp)) then
                stpf = stpc
            else
                stpf = stpq
            end if
            brackt = .true.
        else if (abs(dp_) < abs(dx)) then
            theta = 3.0d0 * (fx - fp) / (stp - stx) + dx + dp_
            s = max(abs(theta), abs(dx), abs(dp_))
            gamma = s * sqrt(max(0.0d0, (theta / s)**2 - (dx / s) * (dp_ / s)))
            if (stp > stx) gamma = -gamma
            p = (gamma - dp_) + theta
            q = (gamma + (dx - dp_)) + gamma
            r = p / q
            if (r < 0.0d0 .and. gamma /= 0.0d0) then
                stpc = stp + r * (stx - stp)
            else if (stp > stx) then
                stpc = stpmax
            else
                stpc = stpmin
            end if
            stpq = stp + (dp_ / (dp_ - dx)) * (stx - stp)
            if (brackt) then
                if (abs(stpc - stp) < abs(stpq - stp)) then
                    stpf = stpc
                else
                    stpf = stpq
                end if
                if (stp > stx) then
                    stpf = min(stp + 0.66d0 * (sty - stp), stpf)
                else
                    stpf = max(stp + 0.66d0 * (sty - stp), stpf)
                end if
            else
                if (abs(stpc - stp) > abs(stpq - stp)) then
                    stpf = stpc
                else
                    stpf = stpq
                end if
                stpf = min(stpmax, stpf)
                stpf = max(stpmin, stpf)
            end if
        else
            if (brackt) then
                theta = 3.0d0 * (fp - fy) / (sty - stp) + dy + dp_
                s = max(abs(theta), abs(dy), abs(dp_))
                gamma = s * sqrt(max(0.0d0, (theta / s)**2 - (dy / s) * (dp_ / s)))
                if (stp > sty) gamma = -gamma
                p = (gamma - dp_) + theta
                q = ((gamma - dp_) + gamma) + dy
                r = p / q
                stpc = stp + r * (sty - stp)
                stpf = stpc
            else if (stp > stx) then
                stpf = stpmax
            else
                stpf = stpmin
            end if
        end if
        if (fp > fx) then
            sty = stp
            fy = fp
            dy = dp_
        else
            if (sgnd < 0.0d0) then
                sty = stx
                fy = fx
                dy = dx
            end if
            stx = stp
            fx = fp
            dx = dp_
        end if
        stp = stpf
    end subroutine

    pure real(dp) function cubic_min(a, fa, ga, b, fb, gb)
        ! Minimiser of the cubic through (a, fa, ga) and (b, fb, gb), or the
        ! midpoint if it has none.
        real(dp), intent(in) :: a, fa, ga, b, fb, gb
        real(dp) :: d1, d2, r
        d1 = ga + gb - 3.0d0 * (fa - fb) / (a - b)
        r = d1 * d1 - ga * gb
        if (r < 0.0d0 .or. a == b) then
            cubic_min = 0.5d0 * (a + b)
            return
        end if
        d2 = sign(1.0d0, b - a) * sqrt(r)
        if (abs(gb - ga + 2.0d0 * d2) < 1.0d-300) then
            cubic_min = 0.5d0 * (a + b)
            return
        end if
        cubic_min = b - (b - a) * (gb + d2 - d1) / (gb - ga + 2.0d0 * d2)
    end function

    subroutine cost(Xl, nl, ids, dy, la, lb, nc, power, w_size, f, g)
        ! The target-matrix cost of ember's polish_cost, on local nodes:
        ! Xl(nl, 2), ids(nc, 4) counted from one.
        integer, intent(in) :: nl, nc
        real(dp), intent(in) :: Xl(nl, 2), dy(nc, 4), la(nc), lb(nc), power, w_size
        integer, intent(in) :: ids(nc, 4)
        real(dp), intent(out) :: f, g(nl, 2)
        integer, parameter :: ap(4) = (/ 2, 2, 3, 3 /), am(4) = (/ 1, 1, 4, 4 /)
        integer, parameter :: bp(4) = (/ 4, 3, 3, 4 /), bm(4) = (/ 1, 2, 2, 1 /)
        integer :: c, q, k, n(4)
        real(dp) :: Px(4), Py(4), tax, tay, tbx, tby, det, root, dreg, dd
        real(dp) :: nrm2, mu, dmu, dF, gax, gay, gbx, gby, eps2
        eps2 = polish_eps**2
        f = 0.0d0
        g = 0.0d0
        do c = 1, nc
            do k = 1, 4
                n(k) = ids(c, k)
                Px(k) = Xl(n(k), 1)
                Py(k) = Xl(n(k), 2) + dy(c, k)
            end do
            do q = 1, 4
                tax = (Px(ap(q)) - Px(am(q))) / la(c)
                tay = (Py(ap(q)) - Py(am(q))) / la(c)
                tbx = (Px(bp(q)) - Px(bm(q))) / lb(c)
                tby = (Py(bp(q)) - Py(bm(q))) / lb(c)
                det = tax * tby - tay * tbx
                root = sqrt(det**2 + eps2)
                dreg = 0.5d0 * (det + root)
                dd = 0.5d0 * (1.0d0 + det / root)
                nrm2 = tax**2 + tay**2 + tbx**2 + tby**2
                mu = nrm2 / (2.0d0 * dreg)
                if (power == 4.0d0) then
                    dmu = 4.0d0 * mu**3
                    f = f + (mu * mu)**2
                else
                    dmu = power * mu**(power - 1.0d0)
                    f = f + mu**power
                end if
                f = f + w_size * 0.5d0 * (dreg + 1.0d0 / dreg)
                dF = (-dmu * mu / dreg + w_size * 0.5d0 * (1.0d0 - 1.0d0 / dreg**2)) * dd
                gax = ((dmu / dreg) * tax + dF * tby) / la(c)
                gay = ((dmu / dreg) * tay - dF * tbx) / la(c)
                gbx = ((dmu / dreg) * tbx - dF * tay) / lb(c)
                gby = ((dmu / dreg) * tby + dF * tax) / lb(c)
                g(n(ap(q)), 1) = g(n(ap(q)), 1) + gax
                g(n(ap(q)), 2) = g(n(ap(q)), 2) + gay
                g(n(am(q)), 1) = g(n(am(q)), 1) - gax
                g(n(am(q)), 2) = g(n(am(q)), 2) - gay
                g(n(bp(q)), 1) = g(n(bp(q)), 1) + gbx
                g(n(bp(q)), 2) = g(n(bp(q)), 2) + gby
                g(n(bm(q)), 1) = g(n(bm(q)), 1) - gbx
                g(n(bm(q)), 2) = g(n(bm(q)), 2) - gby
            end do
        end do
    end subroutine

end module ohp_polish
