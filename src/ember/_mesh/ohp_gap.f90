! The two blocks of a blade's tip gap on one surface of constant span, from a few
! numbers, and how good they are: see ember/_ohmesh.py.

subroutine radius_level(P, inward, wall, t_O, start, camber, r, along, np, nw, nc, r_max)
    ! The largest circle inside the blade touching it at each of P, and how far
    ! along the camber line the offset face is.
    implicit none
    integer, intent(in) :: np, nw, nc
    double precision, intent(in) :: P(np, 2), inward(np, 2), wall(nw, 2), t_O
    double precision, intent(in) :: camber(nc, 2), start(nc)
    double precision, intent(out) :: r(np), along(np), r_max
    !f2py threadsafe
    double precision :: h2, len, dx, dy, along_n, d2, best, qx, qy, sx, sy, u, e, a, b
    integer :: i, k
    len = 0.0d0
    do k = 2, nw
        len = len + hypot(wall(k, 1) - wall(k - 1, 1), wall(k, 2) - wall(k - 1, 2))
    end do
    h2 = (len / dble(nw - 1))**2
    do i = 1, np
        best = huge(1.0d0)
        do k = 1, nw
            dx = wall(k, 1) - P(i, 1)
            dy = wall(k, 2) - P(i, 2)
            along_n = dx * inward(i, 1) + dy * inward(i, 2)
            d2 = dx * dx + dy * dy
            if (along_n > 0.0d0 .and. d2 > h2) best = min(best, d2 / (2.0d0 * along_n))
        end do
        r(i) = best
    end do
    r(np) = r(1)
    r_max = maxval(r)
    a = 2.0d0 * t_O * r_max
    do i = 1, np
        b = 0.5d0 * r(i)
        e = (a**(-4) + b**(-4))**(-0.25d0)
        qx = P(i, 1) + e * inward(i, 1)
        qy = P(i, 2) + e * inward(i, 2)
        best = huge(1.0d0)
        do k = 1, nc - 1
            sx = camber(k + 1, 1) - camber(k, 1)
            sy = camber(k + 1, 2) - camber(k, 2)
            dx = qx - camber(k, 1)
            dy = qy - camber(k, 2)
            u = min(max((dx * sx + dy * sy) / (sx * sx + sy * sy), 0.0d0), 1.0d0)
            d2 = (dx - u * sx)**2 + (dy - u * sy)**2
            if (d2 < best) then
                best = d2
                along(i) = start(k) + u * (start(k + 1) - start(k))
            end if
        end do
    end do
end subroutine radius_level

subroutine gap_blocks(W, s, normal, d_wall, P, inward, r, along, S_all, r_max, &
        first, places, c, x, match, O, H, ok, nw, ng, nf, ni, nk, no)
    ! The O block (nw, no, 2) and the H block (ni, nk, 2) from corners `c`, counted
    ! from zero, and numbers `x`; `ok` is zero if they are out of order. With
    ! `match`, the far side's nodes are the O block's own, one to one.
    implicit none
    integer, intent(in) :: nw, ng, nf, ni, nk, no, c(4), match
    double precision, intent(in) :: W(nw, 2), s(nw), normal(nw, 2), d_wall(nw)
    double precision, intent(in) :: P(ng, 2), inward(ng, 2), r(ng), along(ng)
    double precision, intent(in) :: S_all, r_max, first(nf), places(nf, no), x(8)
    double precision, intent(out) :: O(nw, no, 2), H(ni, nk, 2)
    integer, intent(out) :: ok
    !f2py threadsafe
    double precision :: half(4), moved(nw), face(nw, 2), nose(nk, 2)
    double precision :: tail(nw - c(4) + c(1), 2), round(nw - c(4) + c(1)), lower(ni, 2), upper(ni, 2), far(ni, 2)
    double precision :: c_lo(ni), c_far(c(4) - c(3) + 1), at(ni), go(ni)
    double precision :: reach, even, square, L, mx, my, f, u, a, b, fade, span, e
    double precision :: w1, w2, near, back, q
    integer :: i, j, k, m, lo, hi, n, n_far, nt
    ok = 0
    nt = nw - c(4) + c(1)
    if (nt /= nk) return
    O = 0.0d0
    H = 0.0d0
    n = nw - 1
    reach = x(6)
    even = x(7)
    square = x(8)
    do i = 1, 4
        half(i) = table(r, s(c(i) + 1))
    end do
    moved = s
    do j = 1, 3, 2
        a = s(c(j) + 1)
        b = s(c(j + 1) + 1)
        do i = c(j) + 1, c(j + 1) + 1
            moved(i) = s(i) + x(j + 1) * half(j) * exp(-(s(i) - a) / (reach * half(j))) &
                + x(j + 2) * half(j + 1) * exp((s(i) - b) / (reach * half(j + 1)))
            if (i > c(j) + 1) then
                if (moved(i) <= moved(i - 1)) return
            end if
        end do
    end do
    do i = 1, nw
        call inner(moved(i), face(i, 1), face(i, 2))
    end do
    call straight(face(c(2) + 1, :), face(c(3) + 1, :), s(c(2) + 1:c(3) + 1), nose, nk)
    m = n - c(4) + 1
    round(1:m) = s(c(4) + 1:nw)
    round(m + 1:nt) = s(2:c(1) + 1) + S_all
    call straight(face(c(4) + 1, :), face(c(1) + 1, :), round, tail, nt)
    face(c(2) + 1:c(3) + 1, :) = nose
    face(c(4) + 1:nw, :) = tail(1:m, :)
    face(1:c(1) + 1, :) = tail(m:nt, :)

    do i = 1, nw
        L = hypot(W(i, 1) - face(i, 1), W(i, 2) - face(i, 2))
        mx = W(i, 1) + 0.5d0 * square * L * normal(i, 1) &
            + 0.5d0 * (1.0d0 - square) * (face(i, 1) - W(i, 1))
        my = W(i, 2) + 0.5d0 * square * L * normal(i, 2) &
            + 0.5d0 * (1.0d0 - square) * (face(i, 2) - W(i, 2))
        f = min(max(d_wall(i) / L, first(1)), first(nf))
        call find(first, nf, f, lo)
        f = (f - first(lo)) / (first(lo + 1) - first(lo))
        do k = 1, no
            u = places(lo, k) + f * (places(lo + 1, k) - places(lo, k))
            O(i, no + 1 - k, 1) = (1.0d0 - u)**2 * W(i, 1) + 2.0d0 * u * (1.0d0 - u) * mx &
                + u * u * face(i, 1)
            O(i, no + 1 - k, 2) = (1.0d0 - u)**2 * W(i, 2) + 2.0d0 * u * (1.0d0 - u) * my &
                + u * u * face(i, 2)
        end do
    end do

    n_far = c(4) - c(3) + 1
    do i = 1, ni
        j = c(2) + 2 - i
        lower(i, :) = face(j, :)
    end do
    if (match /= 0) then
        do i = 1, ni
            far(i, :) = face(c(3) + i, :)
        end do
        upper = far
    else
        ! How far along the camber line the nodes are, and a little of how far along
        ! the side: the former stands still where the nearest point of the line is
        ! the joint of two of its stretches, however well the nodes are in order
        do i = 1, ni
            j = c(2) + 2 - i
            c_lo(i) = table(along, moved(j)) + 1.0d-3 * (moved(c(2) + 1) - moved(j))
            if (i > 1) then
                if (c_lo(i) <= c_lo(i - 1)) return
            end if
        end do
        do i = 1, n_far
            j = c(3) + i
            c_far(i) = table(along, moved(j)) + 1.0d-3 * (moved(j) - moved(c(3) + 1))
            if (i > 1) then
                if (c_far(i) <= c_far(i - 1)) return
            end if
        end do
        span = c_lo(ni) - c_lo(1)
        a = (c_far(1) - c_lo(1)) / span
        b = (c_far(n_far) - c_lo(ni)) / span
        fade = max(0.5d0 * (half(2) + half(3)) / span, 0.02d0) * 4.0d0
        do i = 1, ni
            f = (c_lo(i) - c_lo(1)) / span
            at(i) = f + a * exp(-f / fade) + b * exp((f - 1.0d0) / fade)
            at(i) = min(max(at(i), a), 1.0d0 + b)
        end do
        at(1) = a
        at(ni) = 1.0d0 + b
        do i = 2, ni
            if (at(i) <= at(i - 1)) return
        end do
        c_far = (c_far - c_lo(1)) / span
        do i = 2, ni - 1
            call find(c_far, n_far, at(i), lo)
            f = (at(i) - c_far(lo)) / (c_far(lo + 1) - c_far(lo))
            q = moved(c(3) + lo) + f * (moved(c(3) + lo + 1) - moved(c(3) + lo))
            call inner(q, upper(i, 1), upper(i, 2))
        end do
        upper(1, :) = face(c(3) + 1, :)
        upper(ni, :) = face(c(4) + 1, :)
    end if

    go(1) = 0.0d0
    do i = 2, ni
        go(i) = go(i - 1) + hypot(lower(i, 1) - lower(i - 1, 1), lower(i, 2) - lower(i - 1, 2))
    end do
    w1 = hypot(upper(1, 1) - lower(1, 1), upper(1, 2) - lower(1, 2))
    w2 = hypot(upper(ni, 1) - lower(ni, 1), upper(ni, 2) - lower(ni, 2))
    do k = 1, nk
        f = dble(k - 1) / dble(nk - 1)
        do i = 1, ni
            near = exp(-(go(i) / w1)**2)
            back = exp(-((go(ni) - go(i)) / w2)**2)
            if (i == ni) near = 0.0d0
            if (i == 1) back = 0.0d0
            do j = 1, 2
                a = lower(1, j) + f * (upper(1, j) - lower(1, j))
                b = lower(ni, j) + f * (upper(ni, j) - lower(ni, j))
                H(i, k, j) = lower(i, j) + f * (upper(i, j) - lower(i, j)) &
                    + near * (nose(k, j) - a) + back * (tail(nk + 1 - k, j) - b)
            end do
        end do
    end do
    ok = 1

contains

    double precision function table(v, at_s)
        double precision, intent(in) :: v(ng), at_s
        double precision :: g
        integer :: i0
        g = modulo(at_s, S_all) / S_all * dble(ng - 1)
        i0 = min(int(g), ng - 2)
        table = v(i0 + 1) + (g - dble(i0)) * (v(i0 + 2) - v(i0 + 1))
    end function table

    subroutine inner(at_s, qx, qy)
        double precision, intent(in) :: at_s
        double precision, intent(out) :: qx, qy
        double precision :: ta, tb
        ta = 2.0d0 * x(1) * r_max
        tb = 0.5d0 * table(r, at_s)
        e = (ta**(-4) + tb**(-4))**(-0.25d0)
        qx = table(P(:, 1), at_s) + e * table(inward(:, 1), at_s)
        qy = table(P(:, 2), at_s) + e * table(inward(:, 2), at_s)
    end subroutine inner

    subroutine straight(A0, B0, places_s, out, np)
        integer, intent(in) :: np
        double precision, intent(in) :: A0(2), B0(2), places_s(np)
        double precision, intent(out) :: out(np, 2)
        double precision :: g
        integer :: i1
        do i1 = 1, np
            g = (places_s(i1) - places_s(1)) / (places_s(np) - places_s(1))
            g = even * dble(i1 - 1) / dble(np - 1) + (1.0d0 - even) * g
            out(i1, :) = A0 + g * (B0 - A0)
        end do
    end subroutine straight

    subroutine find(v, nv, at_v, i0)
        ! The entry of rising `v` at or before `at_v`, not its last.
        integer, intent(in) :: nv
        double precision, intent(in) :: v(nv), at_v
        integer, intent(out) :: i0
        integer :: mid
        i0 = 1
        hi = nv
        do while (hi - i0 > 1)
            mid = (i0 + hi) / 2
            if (v(mid) <= at_v) then
                i0 = mid
            else
                hi = mid
            end if
        end do
    end subroutine find

end subroutine gap_blocks

subroutine gap_score(W, s, normal, d_wall, P, inward, r, along, S_all, r_max, &
        first, places, c, x, match, by_step, value, nw, ng, nf, no)
    ! How bad the blocks are: the greatest departure from square of any corner
    ! [deg], smoothed, and `by_step` for every factor of e that cells side by side
    ! along either block differ by, smoothed too; 1000 if there are none.
    implicit none
    integer, intent(in) :: nw, ng, nf, no, c(4), match
    double precision, intent(in) :: W(nw, 2), s(nw), normal(nw, 2), d_wall(nw)
    double precision, intent(in) :: P(ng, 2), inward(ng, 2), r(ng), along(ng)
    double precision, intent(in) :: S_all, r_max, first(nf), places(nf, no), x(8), by_step
    double precision, intent(out) :: value
    !f2py threadsafe
    double precision :: O(nw, no, 2), H(c(2) - c(1) + 1, c(3) - c(2) + 1, 2)
    double precision :: off(4, nw, no + nw), step(nw, no + nw), top, total, top_s, total_s
    integer :: ok, ni, nk, i, k, q
    value = 1.0d3
    ni = c(2) - c(1) + 1
    nk = c(3) - c(2) + 1
    call gap_blocks(W, s, normal, d_wall, P, inward, r, along, S_all, r_max, &
        first, places, c, x, match, O, H, ok, nw, ng, nf, ni, nk, no)
    if (ok /= 1) return
    off = -1.0d0
    step = -1.0d0
    call measure(O, nw, no, 0)
    if (ok == 0) return
    call measure(H, ni, nk, no)
    if (ok == 0) return
    top = maxval(off(:, :, 1:no + nk))
    top_s = maxval(step(:, 1:no + nk))
    total = 0.0d0
    total_s = 0.0d0
    do k = 1, no + nk
        do i = 1, nw
            do q = 1, 4
                ! What is far under the greatest adds nothing
                if (off(q, i, k) > top - 40.0d0 .and. off(q, i, k) >= 0.0d0) &
                    total = total + exp((off(q, i, k) - top) / 2.0d0)
            end do
            if (step(i, k) >= 0.0d0) total_s = total_s + exp((step(i, k) - top_s) / 0.1d0)
        end do
    end do
    value = top + 2.0d0 * log(total) + by_step * (top_s + 0.1d0 * log(total_s))

contains

    subroutine measure(B, n1, n2, k0)
        integer, intent(in) :: n1, n2, k0
        double precision, intent(in) :: B(n1, n2, 2)
        double precision :: ux(2), uy(2), vx(2), vy(2), len(n1), deg
        integer :: i1, k1, a1, b1
        deg = 180.0d0 / acos(-1.0d0)
        do k1 = 1, n2
            do i1 = 1, n1 - 1
                len(i1) = hypot(B(i1 + 1, k1, 1) - B(i1, k1, 1), &
                    B(i1 + 1, k1, 2) - B(i1, k1, 2))
                if (.not. len(i1) > 0.0d0) then
                    ok = 0
                    return
                end if
                len(i1) = log(len(i1))
            end do
            do i1 = 1, n1 - 2
                step(i1, k0 + k1) = abs(len(i1 + 1) - len(i1))
            end do
            if (k1 == n2) cycle
            do i1 = 1, n1 - 1
                ux = B(i1 + 1, k1:k1 + 1, 1) - B(i1, k1:k1 + 1, 1)
                uy = B(i1 + 1, k1:k1 + 1, 2) - B(i1, k1:k1 + 1, 2)
                vx = B(i1:i1 + 1, k1 + 1, 1) - B(i1:i1 + 1, k1, 1)
                vy = B(i1:i1 + 1, k1 + 1, 2) - B(i1:i1 + 1, k1, 2)
                do a1 = 1, 2
                    do b1 = 1, 2
                        off(2 * a1 + b1 - 2, i1, k0 + k1) = abs(90.0d0 - deg * atan2( &
                            ux(a1) * vy(b1) - uy(a1) * vx(b1), &
                            ux(a1) * vx(b1) + uy(a1) * vy(b1)))
                    end do
                end do
            end do
        end do
    end subroutine measure

end subroutine gap_score
