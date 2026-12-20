! Elliptic sweeps of one blade-to-blade plane with the blade's nodes drawn to the
! spacing wanted and the grid evened round the corners of the O block

subroutine settle_sweeps(X, Xold, sg, ss, &
        irr, irr_ptr, irr_col, irr_w, irr_c, &
        sld, sld_ptr, sld_col, sld_w, sld_c, &
        cp_node, cp_corner, cp_dy, cp_f, &
        wn0, wn1, dy0, dy1, line, s_line, seg0, seg1, &
        s_tab, c_tab, w_edge, w_mid, width, s_LE, least, a_tab, room, w_pair, &
        k_pair, st_ptr, st_corner, st_line, st_ldy, st_node, st_dy, st_pair, st_part, &
        st_fade, turn, grow, &
        ln_node, ln_dy, out_node, out_dy, d_wall, n_cell, pull, &
        pitch, orth, relax, every, n_sweep, m_irr, m_sld, m_cp, m_st, status, &
        n_node, n_reg, n_irr, n_irr_nb, n_sld, n_sld_nb, n_cp, n_w, n_line, &
        n_tab, n_st, n_spoke, n_stn, n_ln, n_lk, n_d)
    ! Sweeps by winslow_sweeps, the wall nodes held through them, and after
    ! every `every` of them:
    !   1. the wall nodes moved along the wall line to balance two pulls, as
    !      space_wall does. The last sweep before is made with no orth, which
    !      puts the node outside a wall node on the normal, the foot of its
    !      perpendicular then wherever the wall node is already;
    !   2. the grid round each of the m_st corners evened, as even_corner does;
    !   3. if pull is above zero, the lines out from the wall stretched, as
    !      stretch_lines does.
    !
    ! Arguments shared with winslow_sweeps are as there. Those of 1 to 3 are
    ! as in space_wall, even_corner and stretch_lines, the nodes of corner m
    ! being entries st_ptr(m) + 1 to st_ptr(m + 1).

    implicit none
    !f2py threadsafe

    integer, intent(in) :: n_node, n_reg, n_irr, n_irr_nb, n_sld, n_sld_nb
    integer, intent(in) :: n_cp, n_w, n_line, n_tab, n_st, n_spoke, n_stn
    integer, intent(in) :: n_ln, n_lk, n_d, n_cell
    integer, intent(in) :: every, n_sweep, m_irr, m_sld, m_cp, m_st
    integer, intent(out) :: status
    real, intent(inout) :: X(n_node, 2), Xold(n_node, 2)
    integer, intent(in) :: sg(n_reg, 9), ss(n_reg, 9)
    integer, intent(in) :: irr(n_irr), irr_ptr(n_irr + 1), irr_col(n_irr_nb)
    real, intent(in) :: irr_w(n_irr_nb), irr_c(n_irr)
    integer, intent(in) :: sld(n_sld), sld_ptr(n_sld + 1), sld_col(n_sld_nb)
    real, intent(in) :: sld_w(n_sld_nb), sld_c(n_sld)
    integer, intent(in) :: cp_node(n_cp), cp_corner(n_cp)
    real, intent(in) :: cp_dy(n_cp), cp_f(n_cp)
    integer, intent(in) :: wn0(n_w), wn1(n_w)
    real, intent(in) :: dy0(n_w), dy1(n_w)
    double precision, intent(in) :: line(n_line, 2), s_line(n_line)
    integer, intent(inout) :: seg0(n_w), seg1(n_w)
    double precision, intent(in) :: s_tab(n_tab), c_tab(n_tab)
    double precision, intent(in) :: w_edge, w_mid, width, s_LE, least
    double precision, intent(in) :: a_tab(n_tab), room(n_tab), w_pair
    integer, intent(in) :: k_pair
    integer, intent(in) :: st_ptr(n_st + 1), st_corner(n_st)
    integer, intent(in) :: st_line(n_st, n_spoke), st_node(n_stn), st_pair(n_stn, 2)
    real, intent(in) :: st_ldy(n_st, n_spoke), st_dy(n_stn), st_part(n_stn)
    real, intent(in) :: st_fade(n_stn), turn, grow
    integer, intent(in) :: ln_node(n_ln, n_lk), out_node(n_ln, 2)
    real, intent(in) :: ln_dy(n_ln, n_lk), out_dy(n_ln, 2)
    double precision, intent(in) :: d_wall(n_d), pull
    real, intent(in) :: pitch, orth, relax

    integer :: n_left, n_now, m, a, b

    status = 0

    n_left = n_sweep
    do while (n_left > 0)
        n_now = min(n_left, every)
        if (n_now > 1) call sweeps(n_now - 1, orth)
        if (status /= 0) return
        call sweeps(1, 0.0)
        if (status /= 0) return
        if (w_edge >= 0.0d0) call space_wall(X, wn0, wn1, dy0, dy1, line, s_line, &
            seg0, seg1, s_tab, c_tab, w_edge, w_mid, width, s_LE, least, &
            a_tab, room, w_pair, k_pair, n_node, n_w, n_line, n_tab)
        do m = 1, m_st
            a = st_ptr(m) + 1
            b = st_ptr(m + 1)
            call even_corner(X, st_corner(m), st_line(m, :), st_ldy(m, :), &
                st_node(a:b), st_dy(a:b), st_pair(a:b, :), st_part(a:b), &
                st_fade(a:b), turn, grow, n_node, n_spoke, b - a + 1)
        end do
        if (pull > 0.0d0) call stretch_lines(X, ln_node, ln_dy, out_node, &
            out_dy, d_wall, seg0, n_cell, pull, n_node, n_ln, n_lk, n_d)
        n_left = n_left - n_now
    end do

contains

    subroutine sweeps(n, orth_now)
        integer, intent(in) :: n
        real, intent(in) :: orth_now
        call winslow_sweeps(X, Xold, sg, ss, irr, irr_ptr, irr_col, irr_w, irr_c, &
            sld, sld_ptr, sld_col, sld_w, sld_c, cp_node, cp_corner, cp_dy, cp_f, &
            wn0, wn1, dy0, dy1, line, s_line, seg0, pitch, orth_now, relax, n, &
            m_irr, m_sld, m_cp, status, &
            n_node, n_reg, n_irr, n_irr_nb, n_sld, n_sld_nb, n_cp, n_w, n_line)
    end subroutine sweeps

end subroutine settle_sweeps

subroutine winslow_sweeps(X, Xold, sg, ss, &
        irr, irr_ptr, irr_col, irr_w, irr_c, &
        sld, sld_ptr, sld_col, sld_w, sld_c, &
        cp_node, cp_corner, cp_dy, cp_f, &
        wn0, wn1, dy0, dy1, line, s_line, seg0, &
        pitch, orth, relax, n_sweep, m_irr, m_sld, m_cp, status, &
        n_node, n_reg, n_irr, n_irr_nb, n_sld, n_sld_nb, n_cp, n_w, n_line)
    ! Point-Jacobi sweeps of Winslow's equations, in place on X, the wall nodes
    ! held where they are.
    !
    ! Each sweep, in turn:
    !   1. every regular node to the solution of its nine-point stencil, and
    !      every singular point to its weighted row, both from the coordinates
    !      the sweep started from;
    !   2. every sliding node to the weighted mean y of its row, plus a
    !      constant, from the coordinates after 1;
    !   3. every node near a corner drawn towards it, by a factor it keeps of
    !      its distance;
    !   4. every node outside a wall node drawn towards the wall's outward
    !      normal at it, at the distance it lies from it, by a factor orth of
    !      the way, which squares the grid at the wall. Outward is away from the
    !      inside of the closed wall line, by the sense it winds in. Zero orth
    !      leaves this out;
    !   5. if relax is not one, every node but the wall nodes moved back to
    !      relax of the way from where the sweep found it to where 1 to 4 put
    !      it: under-relaxed, the sweeps damp the node-to-node oscillation that
    !      plain point-Jacobi leaves undamped where the grid is skewed, and
    !      converge to the same grid.
    !
    ! The kernel knows nothing of blocks: it works through
    ! the node numbers and pitch shifts it is given, counted from zero. Rows
    ! of singular and sliding nodes are compressed sparse rows. The wall line
    ! is closed, its last point its first, and so are the wall nodes; the nearest
    ! sample of it to each is kept in seg0.
    !
    ! Coordinates are single precision; the wall line and arc lengths along it
    ! are double. The groups' counts m_irr, m_sld and m_cp are given apart
    ! from their arrays' lengths, which f2py will not let be zero: an empty
    ! group comes as one unused entry.
    !
    ! Xold is the caller's scratch for 5, untouched when relax is one.
    !
    ! status is zero, or one if a coordinate is not finite, NaN or infinite,
    ! as given, when X is left as given, or two if after the last sweep.

    implicit none

    integer, intent(in) :: n_node, n_reg, n_irr, n_irr_nb, n_sld, n_sld_nb
    integer, intent(in) :: n_cp, n_w, n_line, n_sweep, m_irr, m_sld, m_cp
    integer, intent(out) :: status
    real, intent(inout) :: X(n_node, 2), Xold(n_node, 2)
    integer, intent(in) :: sg(n_reg, 9), ss(n_reg, 9)
    integer, intent(in) :: irr(n_irr), irr_ptr(n_irr + 1), irr_col(n_irr_nb)
    real, intent(in) :: irr_w(n_irr_nb), irr_c(n_irr)
    integer, intent(in) :: sld(n_sld), sld_ptr(n_sld + 1), sld_col(n_sld_nb)
    real, intent(in) :: sld_w(n_sld_nb), sld_c(n_sld)
    integer, intent(in) :: cp_node(n_cp), cp_corner(n_cp)
    real, intent(in) :: cp_dy(n_cp), cp_f(n_cp)
    integer, intent(in) :: wn0(n_w), wn1(n_w)
    real, intent(in) :: dy0(n_w), dy1(n_w)
    double precision, intent(in) :: line(n_line, 2), s_line(n_line)
    integer, intent(inout) :: seg0(n_w)
    real, intent(in) :: pitch, orth, relax

    real :: Xnew(n_reg, 2), Xirr(n_irr, 2), y_sld(n_sld), held(n_w, 2)
    real :: normal(n_w, 2)
    double precision :: s, S_all, fx, fy, gx, gy, tn, sense, ds_line
    real :: xE, yE, xN, yN, xW, yW, xS, yS, xNE, yNE, xNW, yNW, xSW, ySW
    real :: xSE, ySE, xi_x, xi_y, eta_x, eta_y, a, b, c, r
    real :: xc, yc, ax, ay, bx, by, dist
    integer :: it, n, i, q

    status = 0
    if (.not. finite()) then
        status = 1
        return
    end if

    do i = 1, n_w
        held(i, :) = X(wn0(i) + 1, :)
    end do
    if (orth > 0.0) then
        ! The sense the wall line winds in, from its signed area: outward is to
        ! the right of the way it runs if anticlockwise, the left if clockwise.
        sense = 0.0d0
        do i = 1, n_line - 1
            sense = sense + line(i, 1) * line(i + 1, 2) - line(i + 1, 1) * line(i, 2)
        end do
        sense = sign(1.0d0, sense)
        S_all = s_line(n_line)
        ds_line = S_all / dble(max(n_line - 1, 1))
        do i = 1, n_w - 1
            call near_line(dble(held(i, 1)), dble(held(i, 2) + dy0(i)), &
                line, s_line, seg0(i), s, n_line)
            call along(modulo(s + ds_line, S_all), line, s_line, fx, fy, n_line)
            call along(modulo(s - ds_line, S_all), line, s_line, gx, gy, n_line)
            tn = sqrt((fx - gx)**2 + (fy - gy)**2)
            normal(i, 1) = real(sense * (fy - gy) / tn)
            normal(i, 2) = -real(sense * (fx - gx) / tn)
        end do
    end if

    do it = 1, n_sweep

        if (relax /= 1.0) Xold = X

        ! 1. Regular nodes and singular points, from X as it is.
        do n = 1, n_reg
            xE = X(sg(n, 2) + 1, 1)
            yE = X(sg(n, 2) + 1, 2) + ss(n, 2) * pitch
            xNE = X(sg(n, 3) + 1, 1)
            yNE = X(sg(n, 3) + 1, 2) + ss(n, 3) * pitch
            xN = X(sg(n, 4) + 1, 1)
            yN = X(sg(n, 4) + 1, 2) + ss(n, 4) * pitch
            xNW = X(sg(n, 5) + 1, 1)
            yNW = X(sg(n, 5) + 1, 2) + ss(n, 5) * pitch
            xW = X(sg(n, 6) + 1, 1)
            yW = X(sg(n, 6) + 1, 2) + ss(n, 6) * pitch
            xSW = X(sg(n, 7) + 1, 1)
            ySW = X(sg(n, 7) + 1, 2) + ss(n, 7) * pitch
            xS = X(sg(n, 8) + 1, 1)
            yS = X(sg(n, 8) + 1, 2) + ss(n, 8) * pitch
            xSE = X(sg(n, 9) + 1, 1)
            ySE = X(sg(n, 9) + 1, 2) + ss(n, 9) * pitch

            xi_x = 0.5 * (xE - xW)
            xi_y = 0.5 * (yE - yW)
            eta_x = 0.5 * (xN - xS)
            eta_y = 0.5 * (yN - yS)
            a = eta_x * eta_x + eta_y * eta_y
            b = xi_x * eta_x + xi_y * eta_y
            c = xi_x * xi_x + xi_y * xi_y
            r = 1.0 / (2.0 * (a + c))

            Xnew(n, 1) = (a * (xE + xW) + c * (xN + xS) &
                - 0.5 * b * (xNE - xSE + xSW - xNW)) * r
            Xnew(n, 2) = (a * (yE + yW) + c * (yN + yS) &
                - 0.5 * b * (yNE - ySE + ySW - yNW)) * r
        end do

        do n = 1, m_irr
            Xirr(n, 1) = 0.0
            Xirr(n, 2) = irr_c(n)
            do q = irr_ptr(n) + 1, irr_ptr(n + 1)
                Xirr(n, 1) = Xirr(n, 1) + irr_w(q) * X(irr_col(q) + 1, 1)
                Xirr(n, 2) = Xirr(n, 2) + irr_w(q) * X(irr_col(q) + 1, 2)
            end do
        end do

        do n = 1, n_reg
            X(sg(n, 1) + 1, :) = Xnew(n, :)
        end do
        do n = 1, m_irr
            X(irr(n) + 1, :) = Xirr(n, :)
        end do

        ! 2. Sliding nodes in y.
        do n = 1, m_sld
            y_sld(n) = sld_c(n)
            do q = sld_ptr(n) + 1, sld_ptr(n + 1)
                y_sld(n) = y_sld(n) + sld_w(q) * X(sld_col(q) + 1, 2)
            end do
        end do
        do n = 1, m_sld
            X(sld(n) + 1, 2) = y_sld(n)
        end do

        ! 3. Nodes near the corners drawn in.
        do n = 1, m_cp
            xc = X(cp_corner(n) + 1, 1)
            yc = X(cp_corner(n) + 1, 2) + cp_dy(n)
            X(cp_node(n) + 1, 1) = xc + (X(cp_node(n) + 1, 1) - xc) * cp_f(n)
            X(cp_node(n) + 1, 2) = yc + (X(cp_node(n) + 1, 2) - yc) * cp_f(n)
        end do

        ! 4. Nodes outside the wall nodes to the normal, the last wall node
        ! being the first again.
        if (orth > 0.0) then
            do i = 1, n_w - 1
                ax = held(i, 1)
                ay = held(i, 2) + dy0(i)
                bx = X(wn1(i) + 1, 1)
                by = X(wn1(i) + 1, 2) + dy1(i)
                dist = sqrt((bx - ax)**2 + (by - ay)**2)
                X(wn1(i) + 1, 1) = bx + orth * (ax + dist * normal(i, 1) - bx)
                X(wn1(i) + 1, 2) = by + orth * (ay + dist * normal(i, 2) - by) - dy1(i)
            end do
        end if

        ! 5. Under-relaxed, the wall nodes where they were.
        if (relax /= 1.0) X = Xold + relax * (X - Xold)
        do i = 1, n_w
            X(wn0(i) + 1, :) = held(i, :)
        end do

    end do
    if (.not. finite()) status = 2

contains

    logical function finite()
        ! Whether every coordinate is finite: one is NaN or infinite if and
        ! only if its exponent bits are all set. Tested on the bits, as
        ! -Ofast lets the compiler assume no real is NaN or infinite, and
        ! drop a test on the values.
        integer, parameter :: expo = int(z'7F800000')
        integer :: ii, jj
        finite = .true.
        do jj = 1, 2
            do ii = 1, n_node
                if (iand(transfer(X(ii, jj), 0), expo) == expo) then
                    finite = .false.
                    return
                end if
            end do
        end do
    end function finite

end subroutine winslow_sweeps

subroutine space_wall(X, wn0, wn1, dy0, dy1, line, s_line, seg0, seg1, &
        s_tab, c_tab, w_edge, w_mid, width, s_LE, least, a_tab, room, w_pair, &
        k_pair, n_node, n_w, n_line, n_tab)
    ! Move the wall nodes round the closed wall line to balance up to three pulls: to
    ! the foot of the perpendicular from the node outside each, which squares
    ! the grid to the wall, and to gaps all the same multiple of the cell
    ! wanted where they are. No node is tied to a place, so whichever are at an
    ! edge are drawn together there.
    !
    ! With c counted in cells wanted from the start of the line, c_tab at arc
    ! lengths s_tab, and d its departure from an even count, the least of
    !   sum (c_i - foot_i)^2 + sum w_i (d_i+1 - d_i)^2
    ! round the ring, w_i falling from w_edge at the edges, at no arc length
    ! and at s_LE, to w_mid between, as a Gaussian of width `width`.
    !
    ! The pull to the feet grows with how far they are, and that to even gaps no
    ! further than a gap of nothing, so alone they let a thin edge, which is the
    ! nearest of the wall to many nodes, gather them all. With `least` above zero
    ! a gap under that fraction of the even one is also sprung back to it, with
    ! w_least, stiff enough to be a stop. Which gaps are is found by solving again
    ! until they are the same.
    !
    ! With w_pair above zero, also level with the node each faces across the
    ! blade, i and j adding up to k_pair counted from zero. Two are level if
    ! their a_tab, rising along s_tab, add up to nothing or to a whole turn.
    ! Where they are out by more than `room`, the mean of it at the two,
    !   sum w_pair (c_i - level_i)^2
    ! is added, level_i where node i is with half the rest of that undone.
    implicit none
    integer, intent(in) :: n_node, n_w, n_line, n_tab
    real, intent(inout) :: X(n_node, 2)
    integer, intent(in) :: wn0(n_w), wn1(n_w)
    real, intent(in) :: dy0(n_w), dy1(n_w)
    double precision, intent(in) :: line(n_line, 2), s_line(n_line)
    integer, intent(inout) :: seg0(n_w), seg1(n_w)
    double precision, intent(in) :: s_tab(n_tab), c_tab(n_tab)
    double precision, intent(in) :: w_edge, w_mid, width, s_LE, least
    double precision, intent(in) :: a_tab(n_tab), room(n_tab), w_pair
    integer, intent(in) :: k_pair
    double precision :: level(n_w), slack(n_w), out, turn
    double precision :: s0(n_w), s1(n_w), w(n_w), dg(n_w), up(n_w), lw(n_w)
    double precision :: rhs(n_w), d(n_w), S, total, mid, e, c, t, qx, qy
    double precision :: lw1(n_w), dg1(n_w), up1(n_w), rhs1(n_w), short
    double precision, parameter :: w_least = 1.0d3
    logical :: on(n_w), now
    integer :: i, j, n, it, n_new

    n = n_w - 1
    S = s_line(n_line)
    total = c_tab(n_tab)
    do i = 1, n
        call near_line(dble(X(wn0(i) + 1, 1)), dble(X(wn0(i) + 1, 2) + dy0(i)), &
            line, s_line, seg0(i), s0(i), n_line)
        call near_line(dble(X(wn1(i) + 1, 1)), dble(X(wn1(i) + 1, 2) + dy1(i)), &
            line, s_line, seg1(i), s1(i), n_line)
        ! Rising round the ring, and the foot on its own node's turn
        if (i > 1) s0(i) = s0(i) - S * anint((s0(i) - s0(i - 1)) / S)
        s1(i) = s1(i) - S * anint((s1(i) - s0(i)) / S)
    end do
    s0(n + 1) = s0(1) + S

    do i = 1, n
        mid = 0.5d0 * (s0(i) + s0(i + 1))
        e = min(abs(mid - S * anint(mid / S)), &
            abs(mid - s_LE - S * anint((mid - s_LE) / S)))
        w(i) = w_mid + (w_edge - w_mid) * exp(-(e / width)**2)
        rhs(i) = wanted(s1(i)) - dble(i - 1) * total / dble(n)
    end do
    do i = 1, n
        lw(i) = -w(modulo(i - 2, n) + 1)
        up(i) = -w(i)
        dg(i) = 1.0d0 - lw(i) - up(i)
    end do
    if (w_pair > 0.0d0) then
        turn = a_tab(n_tab) - a_tab(1)
        do i = 1, n
            t = s0(i) - S * floor(s0(i) / S)
            level(i) = lookup(s_tab, a_tab, t)
            slack(i) = lookup(s_tab, room, t)
        end do
        do i = 1, n
            j = modulo(k_pair - i + 1, n) + 1
            out = level(i) + level(j)
            out = out - turn * anint(out / turn)
            e = abs(out) - 0.5d0 * (slack(i) + slack(j))
            if (e <= 0.0d0) cycle
            ! Back to an arc length, on the turn the node is on
            t = level(i) - 0.5d0 * sign(e, out)
            c = floor((t - a_tab(1)) / turn)
            t = lookup(a_tab, s_tab, t - c * turn) + (c + floor(s0(i) / S)) * S
            dg(i) = dg(i) + w_pair
            rhs(i) = rhs(i) + w_pair * (wanted(t) - dble(i - 1) * total / dble(n))
        end do
    end if
    lw1(1:n) = lw(1:n)
    dg1(1:n) = dg(1:n)
    up1(1:n) = up(1:n)
    rhs1(1:n) = rhs(1:n)
    call solve_ring(lw1, dg1, up1, rhs1, d, n)
    if (least > 0.0d0) then
        ! A gap's departure from the even one, total / n, at the least it may be
        short = (least - 1.0d0) * total / dble(n)
        on = .false.
        do it = 1, 30
            n_new = 0
            do i = 1, n
                now = d(modulo(i, n) + 1) - d(i) < short
                if (now .neqv. on(i)) n_new = n_new + 1
                on(i) = now
            end do
            if (n_new == 0) exit
            lw1(1:n) = lw(1:n)
            dg1(1:n) = dg(1:n)
            up1(1:n) = up(1:n)
            rhs1(1:n) = rhs(1:n)
            do i = 1, n
                if (.not. on(i)) cycle
                j = modulo(i, n) + 1
                dg1(i) = dg1(i) + w_least
                dg1(j) = dg1(j) + w_least
                up1(i) = up1(i) - w_least
                lw1(j) = lw1(j) - w_least
                rhs1(i) = rhs1(i) - w_least * short
                rhs1(j) = rhs1(j) + w_least * short
            end do
            call solve_ring(lw1, dg1, up1, rhs1, d, n)
        end do
    end if

    do i = 1, n
        c = d(i) + dble(i - 1) * total / dble(n)
        t = c - total * floor(c / total)
        call along(lookup(c_tab, s_tab, t), line, s_line, qx, qy, n_line)
        X(wn0(i) + 1, 1) = real(qx)
        X(wn0(i) + 1, 2) = real(qy) - dy0(i)
    end do

contains

    double precision function wanted(at)
        ! Cells wanted from the start of the line to arc length `at`.
        double precision, intent(in) :: at
        double precision :: turns
        turns = floor(at / S)
        wanted = lookup(s_tab, c_tab, at - turns * S) + turns * total
    end function wanted

    double precision function lookup(xt, yt, at)
        ! Linear in the table yt of rising xt.
        double precision, intent(in) :: xt(n_tab), yt(n_tab), at
        integer :: lo, hi, m
        lo = 1
        hi = n_tab
        do while (hi - lo > 1)
            m = (lo + hi) / 2
            if (xt(m) <= at) then
                lo = m
            else
                hi = m
            end if
        end do
        lookup = yt(lo) + (yt(hi) - yt(lo)) &
            * min(max((at - xt(lo)) / (xt(hi) - xt(lo)), 0.0d0), 1.0d0)
    end function lookup

end subroutine space_wall

subroutine even_corner(X, corner, lines, ldy, node, dy, pair, part, fade, &
        turn, grow, n_node, n_spoke, n_stn)
    ! Turn and stretch the grid round one corner towards its lines leaving it at
    ! even angles, by `turn` of the way, and as long as each other next to it, by
    ! `grow` of the way in the logarithm.
    !
    ! `lines` are the nodes next to the corner, one on each line out of it, and
    ! `ldy` what brings them beside it in y. Each node of `node`, brought beside
    ! it by `dy`, moves as the two lines `pair` either side of it do, `part` of
    ! the way from the first to the second, less by `fade` the further out.
    ! Nodes and lines are counted from zero.
    implicit none
    integer, intent(in) :: n_node, n_spoke, n_stn, corner
    real, intent(inout) :: X(n_node, 2)
    integer, intent(in) :: lines(n_spoke), node(n_stn), pair(n_stn, 2)
    real, intent(in) :: ldy(n_spoke), dy(n_stn), part(n_stn), fade(n_stn)
    real, intent(in) :: turn, grow
    double precision, parameter :: two_pi = 6.283185307179586d0
    double precision :: ang(n_spoke), size(n_spoke), want(n_spoke), cx, cy, ux, uy
    double precision :: a, g, cs, sn, dx, dyy, mean
    integer :: i, j, rank, p, q

    cx = X(corner + 1, 1)
    cy = X(corner + 1, 2)
    do i = 1, n_spoke
        ux = X(lines(i) + 1, 1) - cx
        uy = X(lines(i) + 1, 2) + ldy(i) - cy
        ang(i) = atan2(uy, ux)
        size(i) = 0.5d0 * log(ux * ux + uy * uy)
    end do
    cs = 0.0d0
    sn = 0.0d0
    do i = 1, n_spoke
        ! Its place in order round the corner
        rank = 0
        do j = 1, n_spoke
            if (ang(j) < ang(i)) rank = rank + 1
        end do
        want(i) = two_pi * dble(rank) / dble(n_spoke) - ang(i)
        cs = cs + cos(want(i))
        sn = sn + sin(want(i))
    end do
    mean = atan2(sn, cs)
    do i = 1, n_spoke
        want(i) = want(i) - mean
        want(i) = want(i) - two_pi * anint(want(i) / two_pi)
    end do
    size = sum(size) / dble(n_spoke) - size

    do i = 1, n_stn
        p = pair(i, 1) + 1
        q = pair(i, 2) + 1
        a = fade(i) * turn * ((1.0 - part(i)) * want(p) + part(i) * want(q))
        g = exp(fade(i) * grow * ((1.0 - part(i)) * size(p) + part(i) * size(q)))
        cs = g * cos(a)
        sn = g * sin(a)
        dx = X(node(i) + 1, 1) - cx
        dyy = X(node(i) + 1, 2) + dy(i) - cy
        X(node(i) + 1, 1) = real(cx + cs * dx - sn * dyy)
        X(node(i) + 1, 2) = real(cy + sn * dx + cs * dyy - dy(i))
    end do
end subroutine even_corner

subroutine stretch_lines(X, node, dy, out, out_dy, d_wall, seg, n_cell, pull, &
        n_node, n_ln, n_lk, n_d)
    ! Stretch each line out from the wall, node(i, :) from the wall node on,
    ! about its wall node towards the length that n_cell cells growing at one
    ! rate fill, from the wall cell to half the gap from its last node to the
    ! nodes further out, the mean of the two of out(i, :): by `pull` of the way
    ! in the logarithm, evened over neighbouring lines round the ring as a
    ! Gaussian one line wide, and by no more than a fifth. The wall cell is
    ! d_wall at sample seg(i) of the wall line. Nodes and samples are counted
    ! from zero, and dy brings each node beside the wall node in y.
    implicit none
    integer, intent(in) :: n_node, n_ln, n_lk, n_d, n_cell
    real, intent(inout) :: X(n_node, 2)
    integer, intent(in) :: node(n_ln, n_lk), out(n_ln, 2), seg(n_ln)
    real, intent(in) :: dy(n_ln, n_lk), out_dy(n_ln, 2)
    double precision, intent(in) :: d_wall(n_d), pull
    double precision :: P(2, n_lk), want(n_ln), w(-4:4), L, h, d, g
    integer :: i, j, k

    w = [(exp(-0.5d0 * dble(k * k)), k = -4, 4)]
    w = w / sum(w)
    do i = 1, n_ln
        call line_at(i)
        L = 0.0d0
        do k = 2, n_lk
            L = L + hypot(P(1, k) - P(1, k - 1), P(2, k) - P(2, k - 1))
        end do
        h = 0.0d0
        do j = 1, 2
            h = h + 0.25d0 * hypot(dble(X(out(i, j) + 1, 1)) - P(1, n_lk), &
                dble(X(out(i, j) + 1, 2)) + dble(out_dy(i, j)) - P(2, n_lk))
        end do
        d = d_wall(modulo(seg(i), n_d) + 1)
        h = max(h, 1.02d0 * d)
        want(i) = log((h - d) / ((h / d)**(1.0d0 / dble(n_cell)) - 1.0d0) / L)
    end do
    do i = 1, n_ln
        g = 0.0d0
        do k = -4, 4
            g = g + w(k) * want(modulo(i - 1 + k, n_ln) + 1)
        end do
        g = exp(min(max(pull * g, -0.2d0), 0.2d0))
        call line_at(i)
        do k = 2, n_lk
            X(node(i, k) + 1, 1) = real(P(1, 1) + g * (P(1, k) - P(1, 1)))
            X(node(i, k) + 1, 2) = real(P(2, 1) + g * (P(2, k) - P(2, 1)) &
                - dble(dy(i, k)))
        end do
    end do

contains

    subroutine line_at(i)
        integer, intent(in) :: i
        integer :: k
        do k = 1, n_lk
            P(1, k) = dble(X(node(i, k) + 1, 1))
            P(2, k) = dble(X(node(i, k) + 1, 2)) + dble(dy(i, k))
        end do
    end subroutine line_at

end subroutine stretch_lines

subroutine solve_ring(lw, dg, up, rhs, x, n)
    ! Solve lw(i) x(i-1) + dg(i) x(i) + up(i) x(i+1) = rhs(i) round a ring.
    implicit none
    integer, intent(in) :: n
    double precision, intent(in) :: lw(n), dg(n), up(n), rhs(n)
    double precision, intent(out) :: x(n)
    double precision :: b(n), u(n), z(n), gam, fac
    gam = -dg(1)
    b = dg
    b(1) = dg(1) - gam
    b(n) = dg(n) - up(n) * lw(1) / gam
    call thomas(b, rhs, x)
    u = 0.0d0
    u(1) = gam
    u(n) = up(n)
    call thomas(b, u, z)
    fac = (x(1) + lw(1) * x(n) / gam) / (1.0d0 + z(1) + lw(1) * z(n) / gam)
    x = x - fac * z
contains
    subroutine thomas(diag, r, y)
        double precision, intent(in) :: diag(n), r(n)
        double precision, intent(out) :: y(n)
        double precision :: g(n), bet
        integer :: i
        bet = diag(1)
        y(1) = r(1) / bet
        do i = 2, n
            g(i) = up(i - 1) / bet
            bet = diag(i) - lw(i) * g(i)
            y(i) = (r(i) - lw(i) * y(i - 1)) / bet
        end do
        do i = n - 1, 1, -1
            y(i) = y(i) - g(i + 1) * y(i + 1)
        end do
    end subroutine thomas
end subroutine solve_ring

subroutine near_line(px, py, line, s_line, k, s, n_line)
    ! Arc length of the point on the closed line nearest (px, py): the nearest
    ! of some 300 samples round it and of sample k, counted from zero, then stepping
    ! to the nearest there, then on the segments beside it. Stepping from k alone
    ! can stop on the wrong side of the line, as on a grid that starts folded.
    implicit none
    integer, intent(in) :: n_line
    double precision, intent(in) :: px, py, line(n_line, 2), s_line(n_line)
    integer, intent(inout) :: k
    double precision, intent(out) :: s
    integer :: m, j, ka, way, stride
    double precision :: d, dn, ax, ay, bx, by, t, best
    m = n_line - 1
    k = modulo(k, m)
    d = dist2(k)
    stride = max(1, m / 300)
    do j = 0, m - 1, stride
        dn = dist2(j)
        if (dn < d) then
            k = j
            d = dn
        end if
    end do
    do way = 1, -1, -2
        do j = 1, m
            dn = dist2(modulo(k + way, m))
            if (.not. (dn < d)) exit
            k = modulo(k + way, m)
            d = dn
        end do
    end do
    best = huge(1.0d0)
    s = s_line(k + 1)
    do j = -1, 0
        ka = modulo(k + j, m) + 1
        ax = line(ka, 1)
        ay = line(ka, 2)
        bx = line(ka + 1, 1)
        by = line(ka + 1, 2)
        t = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) &
            / ((bx - ax)**2 + (by - ay)**2)
        t = min(max(t, 0.0d0), 1.0d0)
        dn = (ax + t * (bx - ax) - px)**2 + (ay + t * (by - ay) - py)**2
        if (dn < best) then
            best = dn
            s = s_line(ka) + t * (s_line(ka + 1) - s_line(ka))
        end if
    end do
contains
    double precision function dist2(i)
        integer, intent(in) :: i
        dist2 = (line(i + 1, 1) - px)**2 + (line(i + 1, 2) - py)**2
    end function dist2
end subroutine near_line

subroutine along(s, line, s_line, qx, qy, n_line)
    ! The point on the line at arc length s, from zero to its whole length.
    implicit none
    integer, intent(in) :: n_line
    double precision, intent(in) :: s, line(n_line, 2), s_line(n_line)
    double precision, intent(out) :: qx, qy
    integer :: lo, hi, m
    double precision :: t
    lo = 1
    hi = n_line
    do while (hi - lo > 1)
        m = (lo + hi) / 2
        if (s_line(m) <= s) then
            lo = m
        else
            hi = m
        end if
    end do
    t = (s - s_line(lo)) / (s_line(hi) - s_line(lo))
    qx = line(lo, 1) + t * (line(hi, 1) - line(lo, 1))
    qy = line(lo, 2) + t * (line(hi, 2) - line(lo, 2))
end subroutine along
