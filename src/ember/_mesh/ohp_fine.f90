! K2: the planes of one row of the passage mesher refined, the blocks to a
! mixing plane respaced across span, and the control planes polished once
! refined, the rest carried: as OHPassage.mesh_row has them from the coarse
! planes to the extrusion, for the settings it is tuned with.

module ohp_fine

    use ohp_base
    use ohp_polish
    implicit none

    integer, parameter :: n_mat = 22
    integer, parameter :: m_P_lo = 17, m_P_out = 18, m_Pin_far = 19, m_Pout_far = 20, &
        m_O_face = 21, m_spline_O = 22

    ! Real settings
    integer, parameter :: q_d_wall = 1, q_geometric_O_match = 2, q_o_match_smooth = 3, &
        q_o_corner_width = 4, q_beyond_O_match = 5, q_beyond_O_smooth = 6, &
        q_beyond_O_cells = 7, q_ends_corner = 8, q_ends_smooth = 9, q_ends_slack = 10, &
        q_ER_mix = 11, q_dn_smooth_spf = 12, q_polish_below = 13, q_polish_fine_below = 14, &
        q_polish_power = 15, q_polish_taper = 16, q_polish_gtol = 17, n_qt = 17
    ! Integer settings
    integer, parameter :: p_n_wall = 1, p_nk_O = 2, p_i3 = 3, p_i4 = 4, p_i1 = 5, p_i2 = 6, &
        p_front0 = 7, p_front1 = 8, p_dn = 9, p_up = 10, p_rings = 11, p_hold_fine = 12, &
        p_max_iter = 13, p_smooth = 14, p_symmetric = 15, n_pt = 15

    type blk
        real(dp), pointer, contiguous :: x(:, :, :) => null()
        integer :: ni = 0, nk = 0
    end type

    type k2_row
        type(ptopo) :: tc, tf
        real(dp), pointer, contiguous :: mats(:) => null()
        integer :: mtab(3, n_mat) = 0
        integer :: fshp(2, 8) = 0
        integer :: pa(5) = 0, pb(5) = 0, pof(6) = 0
        real(dp), pointer, contiguous :: upc(:) => null(), kappa(:) => null()
        real(dp), pointer, contiguous :: f_in(:) => null(), f_out(:) => null()
        integer :: nw = 0
        real(dp) :: qt(n_qt) = 0.0d0
        integer :: pt(n_pt) = 0
    end type

contains

    !
    ! MATRICES AND BLOCKS
    !

    logical function has(r, m)
        type(k2_row), intent(in) :: r
        integer, intent(in) :: m
        has = r%mtab(2, m) > 0
    end function

    subroutine apply_i(r, m, A, B)
        ! B(2, nk, rows) = matrix m along i of A(2, nk, cols).
        type(k2_row), intent(in) :: r
        integer, intent(in) :: m
        type(blk), intent(in) :: A
        type(blk), intent(inout) :: B
        integer :: o, nr, nc, q, i, k
        real(dp) :: w
        o = r%mtab(1, m)
        nr = r%mtab(2, m)
        nc = r%mtab(3, m)
        if (nc /= A%ni .or. nr /= B%ni .or. A%nk /= B%nk) error stop "ohp apply_i: shapes"
        B%x = 0.0d0
        do i = 1, nc
            do q = 1, nr
                w = r%mats(o + (i - 1) * nr + q)
                if (w == 0.0d0) cycle
                do k = 1, A%nk
                    B%x(1, k, q) = B%x(1, k, q) + w * A%x(1, k, i)
                    B%x(2, k, q) = B%x(2, k, q) + w * A%x(2, k, i)
                end do
            end do
        end do
    end subroutine

    subroutine apply_k(r, m, A, B)
        ! B(2, rows, ni) = matrix m along k of A(2, cols, ni).
        type(k2_row), intent(in) :: r
        integer, intent(in) :: m
        type(blk), intent(in) :: A
        type(blk), intent(inout) :: B
        integer :: o, nr, nc, q, i, k
        real(dp) :: w
        o = r%mtab(1, m)
        nr = r%mtab(2, m)
        nc = r%mtab(3, m)
        if (nc /= A%nk .or. nr /= B%nk .or. A%ni /= B%ni) error stop "ohp apply_k: shapes"
        B%x = 0.0d0
        do i = 1, A%ni
            do k = 1, nc
                do q = 1, nr
                    w = r%mats(o + (k - 1) * nr + q)
                    B%x(1, q, i) = B%x(1, q, i) + w * A%x(1, k, i)
                    B%x(2, q, i) = B%x(2, q, i) + w * A%x(2, k, i)
                end do
            end do
        end do
    end subroutine

    function new_blk(ws, nk, ni) result(B)
        type(arena), intent(inout) :: ws
        integer, intent(in) :: nk, ni
        type(blk) :: B
        B%x => take3(ws, 2, nk, ni)
        B%nk = nk
        B%ni = ni
    end function

    real(dp) function dist(a, b)
        real(dp), intent(in) :: a(2), b(2)
        dist = sqrt((a(1) - b(1))**2 + (a(2) - b(2))**2)
    end function

    subroutine along_arc(B, f, m, per_line, out)
        ! As `_along_arc`: each line along i of B moved to fractions f of its
        ! arc length, f(m) for every line or f(m, nk) for each.
        type(blk), intent(in) :: B
        integer, intent(in) :: m
        real(dp), intent(in) :: f(m, *)
        logical, intent(in) :: per_line
        type(blk), intent(inout) :: out
        real(dp) :: s(B%ni), T, w, dd
        integer :: k, q, lo, l
        do k = 1, B%nk
            s(1) = 0.0d0
            do q = 2, B%ni
                s(q) = s(q - 1) + dist(B%x(:, k, q), B%x(:, k, q - 1))
            end do
            l = 1
            if (per_line) l = k
            do q = 1, m
                T = s(B%ni) * f(q, l)
                lo = locate(s, B%ni, T)
                dd = s(lo + 1) - s(lo)
                w = (T - s(lo)) / max(dd, 1.0d-300)
                out%x(:, k, q) = B%x(:, k, lo) + w * (B%x(:, k, lo + 1) - B%x(:, k, lo))
            end do
            out%x(:, k, 1) = B%x(:, k, 1)
            out%x(:, k, m) = B%x(:, k, B%ni)
        end do
    end subroutine

    subroutine restretch_lines_k(B, c0, c1, w, ws)
        ! As `_restretch_lines` on the lines along k of B, one per i:
        ! double-sided stretching between end cells c0 and c1, blended with
        ! the nodes as they were by w, per line.
        type(blk), intent(inout) :: B
        real(dp), intent(in) :: c0(B%ni), c1(B%ni), w(B%ni)
        type(arena), intent(inout) :: ws
        integer(8) :: mr, mi
        real(dp), pointer, contiguous :: s(:, :), T(:, :), X(:, :, :), Y(:, :, :), f0(:), f1(:)
        integer :: i, k, n
        real(dp) :: L
        logical :: ok
        call mark(ws, mr, mi)
        n = B%nk
        s => take2(ws, n, B%ni)
        T => take2(ws, n, B%ni)
        X => take3(ws, 2, n, B%ni)
        Y => take3(ws, 2, n, B%ni)
        f0 => take(ws, B%ni)
        f1 => take(ws, B%ni)
        do i = 1, B%ni
            s(1, i) = 0.0d0
            do k = 2, n
                s(k, i) = s(k - 1, i) + max(dist(B%x(:, k, i), B%x(:, k - 1, i)), 1.0d-300)
            end do
            L = s(n, i)
            f0(i) = min(c0(i) / L, 1.0d0 / 3.0d0)
            f1(i) = min(c1(i) / L, 1.0d0 / 3.0d0)
        end do
        call smooth_many(f0, f1, B%ni, n, T, ok)
        do i = 1, B%ni
            T(:, i) = (1.0d0 - w(i)) * s(:, i) + w(i) * s(n, i) * T(:, i)
            T(1, i) = s(1, i)
            T(n, i) = s(n, i)
        end do
        X = B%x
        call along_lines(X, s, n, B%ni, T, n, Y)
        B%x = Y
        call release(ws, mr, mi)
    end subroutine

    !
    ! ONE PLANE
    !

    subroutine beyond_O(r, O, P, LE, TE, out)
        ! As `_beyond_O`.
        type(k2_row), intent(in) :: r
        type(blk), intent(in) :: O, P, LE, TE
        real(dp), intent(out) :: out(O%ni)
        real(dp) :: cnt(O%ni)
        integer :: n, i3, i4, i1, i2, q, i
        n = O%ni
        i3 = r%pt(p_i3)
        i4 = r%pt(p_i4)
        i1 = r%pt(p_i1)
        i2 = r%pt(p_i2)
        out = 0.0d0
        cnt = 0.0d0
        ! O block indices from zero, as idx in `_beyond_O`
        do q = 0, i2 - i1
            i = i1 + q
            out(i + 1) = out(i + 1) + dist(P%x(:, 2, q + 1), P%x(:, 1, q + 1))
            cnt(i + 1) = cnt(i + 1) + 1.0d0
        end do
        do q = 0, i4 - i3
            i = i4 - q
            out(i + 1) = out(i + 1) + dist(P%x(:, P%nk - 1, q + 1), P%x(:, P%nk, q + 1))
            cnt(i + 1) = cnt(i + 1) + 1.0d0
        end do
        do q = 0, i1 - i4
            i = i4 + q
            out(i + 1) = out(i + 1) + dist(LE%x(:, q + 1, LE%ni - 1), LE%x(:, q + 1, LE%ni))
            cnt(i + 1) = cnt(i + 1) + 1.0d0
        end do
        q = 0
        do i = i3, 0, -1
            q = q + 1
            out(i + 1) = out(i + 1) + dist(TE%x(:, q, 2), TE%x(:, q, 1))
            cnt(i + 1) = cnt(i + 1) + 1.0d0
        end do
        do i = n - 2, i2, -1
            q = q + 1
            out(i + 1) = out(i + 1) + dist(TE%x(:, q, 2), TE%x(:, q, 1))
            cnt(i + 1) = cnt(i + 1) + 1.0d0
        end do
        cnt(n) = cnt(1)
        out(n) = out(1)
        out = out / cnt
    end subroutine

    subroutine corner_spokes(r, face, n, P, LE, TE, ic, cells)
        ! As `_corner_spokes`: each corner's i, from zero, in the order i1,
        ! i2, i4, i3, and its four first cells, face-, face+, P, LE or TE.
        type(k2_row), intent(in) :: r
        integer, intent(in) :: n
        real(dp), intent(in) :: face(2, n)
        type(blk), intent(in) :: P, LE, TE
        integer, intent(out) :: ic(4)
        real(dp), intent(out) :: cells(4, 4)
        integer :: c, i
        ic = (/ r%pt(p_i1), r%pt(p_i2), r%pt(p_i4), r%pt(p_i3) /)
        do c = 1, 4
            i = ic(c) + 1
            cells(1, c) = dist(face(:, i - 1), face(:, i))
            cells(2, c) = dist(face(:, i), face(:, i + 1))
        end do
        cells(3, 1) = dist(P%x(:, 1, 1), P%x(:, 2, 1))
        cells(4, 1) = dist(LE%x(:, LE%nk, LE%ni), LE%x(:, LE%nk, LE%ni - 1))
        cells(3, 2) = dist(P%x(:, 1, P%ni), P%x(:, 2, P%ni))
        cells(4, 2) = dist(TE%x(:, TE%nk, 1), TE%x(:, TE%nk, 2))
        cells(3, 3) = dist(P%x(:, P%nk, 1), P%x(:, P%nk - 1, 1))
        cells(4, 3) = dist(LE%x(:, 1, LE%ni), LE%x(:, 1, LE%ni - 1))
        cells(3, 4) = dist(P%x(:, P%nk, P%ni), P%x(:, P%nk - 1, P%ni))
        cells(4, 4) = dist(TE%x(:, 1, 1), TE%x(:, 1, 2))
    end subroutine

    subroutine refine_plane(r, Bc, W, nw, sec, nsec, cm_mp, cm_r, nm, wsym, match, Bf, ws)
        ! As `_refined` with respace_dn off: the coarse blocks Bc of one plane,
        ! its blade W(2, nw), section outline sec(2, nsec), and conformal map
        ! samples, refined into Bf, whose shapes are set.
        type(k2_row), intent(in) :: r
        type(blk), intent(in) :: Bc(8)
        integer, intent(in) :: nw, nsec, nm
        real(dp), intent(in) :: W(2, nw), sec(2, nsec), cm_mp(nm), cm_r(nm), wsym
        logical, intent(in) :: match
        type(blk), intent(inout) :: Bf(8)
        type(arena), intent(inout) :: ws
        integer(8) :: mr, mi
        type(blk) :: T1, T2, T3, dense(8), Os
        real(dp), pointer, contiguous :: s_W(:), s_sec(:), s_c(:), s_f(:), pts(:, :), nrm(:, :)
        real(dp), pointer, contiguous :: s_lo(:), s_up(:), tmp(:), L(:), f0(:), f1(:), Tq(:, :)
        real(dp), pointer, contiguous :: sl(:, :), q(:), wk(:), beyond(:), g1(:), face(:, :)
        integer :: b, nic, nif, i, k, p, a, bb, m, o, nh, nk, nspl, j, ic(4), c, n_ring
        real(dp) :: SS, Ssec, t, wgt, cc, speed, dq, target_, sig
        real(dp) :: cells(4, 4)

        call mark(ws, mr, mi)
        if (nw < 3) error stop "ohp refine_plane: wall"
        s_W => take(ws, nw)
        call cum_arc(W, nw, s_W)
        SS = s_W(nw)
        s_sec => take(ws, nsec)
        call cum_arc(sec, nsec, s_sec)
        Ssec = s_sec(nsec)

        ! The blade nodes refined along the blade through where they lie
        nic = Bc(1)%ni
        nif = r%fshp(1, 1)
        pts => take2(ws, 2, nic)
        s_c => take(ws, nic)
        do i = 1, nic
            pts(:, i) = Bc(1)%x(:, 1, i)
        end do
        call wall_arc(W, s_W, nw, pts, nic, s_c)
        s_f => take(ws, nif)
        o = 0
        do p = 1, 5
            a = r%pa(p) + 1
            bb = r%pb(p) + 1
            m = r%pof(p + 1) - r%pof(p)
            tmp => take(ws, m)
            call pchip_unit(s_c(a:bb), bb - a + 1, r%upc(r%pof(p) + 1:r%pof(p + 1)), m, tmp)
            if (p == 1) then
                s_f(1:m) = tmp
                o = m
            else
                s_f(o + 1:o + m - 1) = tmp(2:m)
                o = o + m - 1
            end if
        end do
        if (o /= nif) error stop "ohp refine_plane: blade nodes out of step"
        if (r%pt(p_symmetric) /= 0) then
            nh = (nic - 1) / 2
            m = size(r%kappa)
            s_lo => take(ws, m)
            s_up => take(ws, m)
            tmp => take(ws, nh + 1)
            call pchip_unit(s_c(1:nh + 1), nh + 1, r%kappa, m, s_lo)
            do i = 1, nh + 1
                tmp(i) = s_c(nic - i + 1)
            end do
            call pchip_unit(tmp, nh + 1, r%kappa, m, s_up)
            if (2 * m - 1 /= nif) error stop "ohp refine_plane: halves out of step"
            do i = 1, m
                s_f(i) = (1.0d0 - wsym) * s_f(i) + wsym * s_lo(i)
            end do
            do i = 2, m
                s_f(m + i - 1) = (1.0d0 - wsym) * s_f(m + i - 1) + wsym * s_up(m - i + 1)
            end do
        end if

        ! Each block along i and k
        do b = 1, 8
            Bf(b)%x = 0.0d0
            select case (b)
            case (2)
                ! Along each side as the O block it meets, blended across; then
                ! across from as ahead of the blade to as behind it
                T1 = new_blk(ws, Bc(2)%nk, r%mtab(2, 3))
                T2 = new_blk(ws, Bc(2)%nk, r%mtab(2, 3))
                call apply_i(r, 3, Bc(2), T1)
                call apply_i(r, m_P_lo, Bc(2), T2)
                do k = 1, Bc(2)%nk
                    wgt = dble(k - 1) / dble(max(Bc(2)%nk - 1, 1))
                    T1%x(:, k, :) = T1%x(:, k, :) * (1.0d0 - wgt) + T2%x(:, k, :) * wgt
                end do
                T2 = new_blk(ws, r%mtab(2, 4), T1%ni)
                T3 = new_blk(ws, r%mtab(2, 4), T1%ni)
                call apply_k(r, 4, T1, T2)
                call apply_k(r, m_P_out, T1, T3)
                do i = 1, T1%ni
                    t = smoothstep(dble(i - 1) / dble(max(T1%ni - 1, 1)))
                    Bf(2)%x(:, :, i) = T2%x(:, :, i) * (1.0d0 - t) + T3%x(:, :, i) * t
                end do
            case (4, 6)
                T1 = new_blk(ws, Bc(b)%nk, r%mtab(2, 2 * b - 1))
                call apply_i(r, 2 * b - 1, Bc(b), T1)
                T2 = new_blk(ws, r%mtab(2, 2 * b), T1%ni)
                T3 = new_blk(ws, r%mtab(2, 2 * b), T1%ni)
                call apply_k(r, 2 * b, T1, T2)
                if (b == 4) then
                    call apply_k(r, m_Pin_far, T1, T3)
                else
                    call apply_k(r, m_Pout_far, T1, T3)
                end if
                dense(b) = new_blk(ws, T2%nk, T2%ni)
                do i = 1, T1%ni
                    t = smoothstep(dble(i - 1) / dble(max(T1%ni - 1, 1)))
                    if (b == 4) t = 1.0d0 - t
                    dense(b)%x(:, :, i) = T2%x(:, :, i) * (1.0d0 - t) + T3%x(:, :, i) * t
                end do
            case (1)
                T1 = new_blk(ws, Bc(1)%nk, r%mtab(2, 1))
                T2 = new_blk(ws, Bc(1)%nk, r%mtab(2, 1))
                call apply_i(r, 1, Bc(1), T1)
                call apply_i(r, m_O_face, Bc(1), T2)
                Os = new_blk(ws, Bc(1)%nk, T1%ni)
                do k = 1, Bc(1)%nk
                    wgt = smoothstep(dble(k - 1) / dble(max(Bc(1)%nk - 1, 1)))
                    Os%x(:, k, :) = T1%x(:, k, :) * (1.0d0 - wgt) + T2%x(:, k, :) * wgt
                end do
            case default
                ! LE, TE, up, dn: along i if refined so, then along k
                T1 = Bc(b)
                if (has(r, 2 * b - 1)) then
                    T1 = new_blk(ws, Bc(b)%nk, r%mtab(2, 2 * b - 1))
                    call apply_i(r, 2 * b - 1, Bc(b), T1)
                end if
                if (has(r, 2 * b)) then
                    T2 = new_blk(ws, r%mtab(2, 2 * b), T1%ni)
                    call apply_k(r, 2 * b, T1, T2)
                    T1 = T2
                end if
                if (b == 3 .or. b == 5) then
                    dense(b) = new_blk(ws, T1%nk, T1%ni)
                    dense(b)%x = T1%x
                else
                    Bf(b)%x = T1%x
                end if
            end select
        end do

        ! Along the blocks ahead of and behind the blade, at the layout's
        ! fractions of each line's length
        call along_arc(dense(3), r%f_in, size(r%f_in), .false., Bf(3))
        call along_arc(dense(4), r%f_in, size(r%f_in), .false., Bf(4))
        call along_arc(dense(5), r%f_out, size(r%f_out), .false., Bf(5))
        call along_arc(dense(6), r%f_out, size(r%f_out), .false., Bf(6))

        ! The O block to the blade and clustered off it
        nrm => take2(ws, 2, nif)
        do i = 1, nif
            call at_arc(W, s_W, nw, modulo(s_f(i), SS), Os%x(:, 1, i))
            call wall_normal(W, s_W, nw, r%pt(p_n_wall), s_f(i), nrm(:, i))
        end do
        do i = r%pt(p_front0) + 1, r%pt(p_front1) + 1
            sig = modulo(s_f(i), SS) * (Ssec / SS)
            call at_arc(sec, s_sec, nsec, sig, Os%x(:, 1, i))
            call wall_normal(sec, s_sec, nsec, r%pt(p_n_wall), sig, nrm(:, i))
        end do
        ! Each line a cubic spline through its coarse nodes, leaving the
        ! blade along its normal
        T1 = new_blk(ws, Os%nk + 1, nif)
        do i = 1, nif
            T1%x(:, 1:Os%nk, i) = Os%x(:, :, i)
            speed = dist(Os%x(:, 2, i), Os%x(:, 1, i))
            T1%x(:, Os%nk + 1, i) = nrm(:, i) * speed
        end do
        nspl = r%mtab(2, m_spline_O)
        T2 = new_blk(ws, nspl, nif)
        call apply_k(r, m_spline_O, T1, T2)
        nk = r%pt(p_nk_O)
        sl => take2(ws, nspl, nif)
        L => take(ws, nif)
        f0 => take(ws, nif)
        do i = 1, nif
            sl(1, i) = 0.0d0
            do k = 2, nspl
                sl(k, i) = sl(k - 1, i) + dist(T2%x(:, k, i), T2%x(:, k - 1, i))
            end do
            L(i) = sl(nspl, i)
            f0(i) = min(max(r%qt(q_d_wall) / interp1(T2%x(1, 1, i), cm_mp, cm_r, nm) / L(i), &
                1.0d-12), 1.0d0 / dble(nk - 1))
        end do
        Tq => take2(ws, nk, nif)
        call geometric_many(f0, nif, nk, Tq)
        if (r%qt(q_geometric_O_match) > 1.0d0) then
            g1 => take(ws, nif)
            f1 => take(ws, nif)
            beyond => take(ws, nif)
            n_ring = nif - 1
            q => take(ws, n_ring)
            wk => take(ws, n_ring)
            do i = 1, nif
                g1(i) = Tq(nk, i) - Tq(nk - 1, i)
            end do
            cc = log(r%qt(q_geometric_O_match))
            call beyond_O(r, Bf(1), Bf(2), Bf(3), Bf(5), beyond)
            do i = 1, n_ring
                q(i) = min(max(log(beyond(i) / L(i) / g1(i)), -cc), cc)
            end do
            call circ_gauss(q, n_ring, r%qt(q_o_match_smooth), wk)
            q = wk
            if (r%qt(q_o_corner_width) > 0.0d0) then
                face => take2(ws, 2, nif)
                face = T2%x(:, nspl, :)
                call corner_spokes(r, face, nif, Bf(2), Bf(3), Bf(5), ic, cells)
                do c = 1, 4
                    target_ = exp(sum(log(cells(:, c))) / 4.0d0)
                    i = ic(c) + 1
                    dq = min(max(log(target_ / L(i) / g1(i)), -cc), cc) - q(i)
                    do j = 1, n_ring
                        t = abs(modulo(j - i + n_ring / 2, n_ring) - n_ring / 2)
                        t = min(max(t / r%qt(q_o_corner_width), 0.0d0), 1.0d0)
                        q(j) = q(j) + dq * (1.0d0 - t * t * (3.0d0 - 2.0d0 * t))
                    end do
                end do
                q = min(max(q, -cc), cc)
            end if
            do i = 1, n_ring
                f1(i) = g1(i) * exp(q(i))
            end do
            f1(nif) = g1(nif) * exp(q(1))
            call log_quadratic_many(f0, f1, nif, nk, Tq)
        end if
        do i = 1, nif
            Tq(:, i) = L(i) * Tq(:, i)
        end do
        Bf(1)%x = 0.0d0
        call along_lines(T2%x, sl, nspl, nif, Tq, nk, Bf(1)%x)

        if (match .and. r%qt(q_beyond_O_match) > 1.0d0) call match_beyond_O(r, Bf, dense, ws)
        if (match) call geometric_ends(r, Bf, dense, ws)
        call release(ws, mr, mi)
    end subroutine

    subroutine circ_gauss(q, n, sigma, out)
        ! q smoothed round a ring by a Gaussian over -3 sigma .. 3 sigma, as
        ! the padded convolution of `_refined` makes it.
        integer, intent(in) :: n
        real(dp), intent(in) :: q(n), sigma
        real(dp), intent(out) :: out(n)
        integer :: h, i, j
        real(dp) :: wt(-1000:1000), tot, x0
        h = int(3.0d0 * sigma)
        h = min(h, 1000)
        tot = 0.0d0
        x0 = -3.0d0 * sigma
        do j = -h, h
            wt(j) = exp(-0.5d0 * ((x0 + dble(j + h)) / sigma)**2)
            tot = tot + wt(j)
        end do
        do i = 1, n
            out(i) = 0.0d0
            do j = -h, h
                out(i) = out(i) + wt(j) * q(modulo(i + j - 1, n) + 1)
            end do
            out(i) = out(i) / tot
        end do
    end subroutine

    subroutine match_beyond_O(r, Bf, dense, ws)
        ! As `_match_beyond_O` with `dense`: the passage block's lines across
        ! the pitch, and those of the blocks ahead of and behind it, and of
        ! their dense lines, stretched afresh to the O block's outer cells.
        type(k2_row), intent(in) :: r
        type(blk), intent(inout) :: Bf(8), dense(8)
        type(arena), intent(inout) :: ws
        integer(8) :: mr, mi
        real(dp), pointer, contiguous :: a(:), t0(:), t1(:), g(:), gs(:), ones(:)
        integer :: n, i3, i4, i1, i2, nP, i
        real(dp) :: cap, frac, sigma
        call mark(ws, mr, mi)
        cap = log(r%qt(q_beyond_O_match))
        frac = r%qt(q_beyond_O_cells)
        sigma = r%qt(q_beyond_O_smooth)
        n = Bf(1)%ni
        i3 = r%pt(p_i3)
        i4 = r%pt(p_i4)
        i1 = r%pt(p_i1)
        i2 = r%pt(p_i2)
        a => take(ws, n)
        do i = 1, n
            a(i) = dist(Bf(1)%x(:, Bf(1)%nk, i), Bf(1)%x(:, Bf(1)%nk - 1, i))
        end do
        nP = Bf(2)%ni
        t0 => take(ws, nP)
        t1 => take(ws, nP)
        g => take(ws, nP)
        gs => take(ws, nP)
        ! k = 0 of the passage block on the upper side, k = -1 on the lower
        do i = 1, nP
            t0(i) = first_k(Bf(2), i, .false.)
            g(i) = min(max(log(a(i1 + i) / max(t0(i), 1.0d-300)), -cap), cap)
        end do
        call smooth_g()
        do i = 1, nP
            t0(i) = t0(i) * exp(g(i))
        end do
        do i = 1, nP
            t1(i) = first_k(Bf(2), i, .true.)
            g(i) = min(max(log(a(i4 - (i - 1) + 1) / max(t1(i), 1.0d-300)), -cap), cap)
        end do
        call smooth_g()
        do i = 1, nP
            t1(i) = t1(i) * exp(g(i))
        end do
        call across(Bf(4), t0(1), t1(1), .true.)
        call across(Bf(6), t0(nP), t1(nP), .false.)
        call across(dense(4), t0(1), t1(1), .true.)
        call across(dense(6), t0(nP), t1(nP), .false.)
        ones => take(ws, nP)
        ones = 1.0d0
        call restretch_lines_k(Bf(2), t0, t1, ones, ws)
        call release(ws, mr, mi)
    contains
        subroutine smooth_g()
            if (sigma > 0.0d0 .and. nP > 1) then
                call gauss_nearest(g, nP, sigma, gs)
                g = gs
            end if
        end subroutine
        subroutine across(B, cell0, cell1, blade_last)
            type(blk), intent(inout) :: B
            real(dp), intent(in) :: cell0, cell1
            logical, intent(in) :: blade_last
            real(dp), pointer, contiguous :: c0(:), c1(:), w(:)
            integer :: ii
            real(dp) :: f, nf, tt
            c0 => take(ws, B%ni)
            c1 => take(ws, B%ni)
            w => take(ws, B%ni)
            nf = frac * (B%ni - 1)
            do ii = 1, B%ni
                if (blade_last) then
                    tt = dble(B%ni - ii)
                else
                    tt = dble(ii - 1)
                end if
                tt = min(max(tt / max(nf, 1.0d0), 0.0d0), 1.0d0)
                w(ii) = 1.0d0 - tt * tt * (3.0d0 - 2.0d0 * tt)
                f = first_k(B, ii, .false.)
                c0(ii) = f * exp(min(max(log(cell0 / max(f, 1.0d-300)), -cap), cap))
                f = first_k(B, ii, .true.)
                c1(ii) = f * exp(min(max(log(cell1 / max(f, 1.0d-300)), -cap), cap))
            end do
            call restretch_lines_k(B, c0, c1, w, ws)
        end subroutine
    end subroutine

    real(dp) function first_k(B, i, at_end)
        ! The cell at the start (or end) of line i along k of B.
        type(blk), intent(in) :: B
        integer, intent(in) :: i
        logical, intent(in) :: at_end
        if (at_end) then
            first_k = dist(B%x(:, B%nk, i), B%x(:, B%nk - 1, i))
        else
            first_k = dist(B%x(:, 1, i), B%x(:, 2, i))
        end if
    end function

    subroutine geometric_ends(r, Bf, dense, ws)
        ! As `_geometric_ends`.
        type(k2_row), intent(in) :: r
        type(blk), intent(inout) :: Bf(8), dense(8)
        type(arena), intent(inout) :: ws
        integer(8) :: mr, mi
        real(dp), pointer, contiguous :: outer(:), fP(:), lP(:), d0(:), f0(:), lg(:), gs(:), F(:, :)
        real(dp), pointer, contiguous :: both(:), tmp(:), f0s(:, :), ff(:, :)
        integer :: n, i3, i4, i1, i2, i, k, nk, nm, b, pair, name, nkP, q
        real(dp) :: w, c1, c4, c2, c3, med, c, t, lenk, e0, e1
        integer :: names(2, 2)
        call mark(ws, mr, mi)
        n = Bf(1)%ni
        i3 = r%pt(p_i3)
        i4 = r%pt(p_i4)
        i1 = r%pt(p_i1)
        i2 = r%pt(p_i2)
        outer => take(ws, n)
        do i = 1, n
            outer(i) = dist(Bf(1)%x(:, Bf(1)%nk, i), Bf(1)%x(:, Bf(1)%nk - 1, i))
        end do
        nkP = Bf(2)%nk
        fP => take(ws, nkP)
        lP => take(ws, nkP)
        do k = 1, nkP
            fP(k) = dist(Bf(2)%x(:, k, 2), Bf(2)%x(:, k, 1))
            lP(k) = dist(Bf(2)%x(:, k, Bf(2)%ni), Bf(2)%x(:, k, Bf(2)%ni - 1))
        end do
        w = r%qt(q_ends_corner)
        c1 = outer(i1 + 1)**(1.0d0 - w) * fP(1)**w
        c4 = outer(i4 + 1)**(1.0d0 - w) * fP(nkP)**w
        c2 = outer(i2 + 1)**(1.0d0 - w) * lP(1)**w
        c3 = outer(i3 + 1)**(1.0d0 - w) * lP(nkP)**w
        ! First cells and their fractions of each dense line, for LE, Pin, TE,
        ! Pout in turn, block b = 3, 4, 5, 6
        nm = max(Bf(3)%nk, Bf(4)%nk, Bf(5)%nk, Bf(6)%nk)
        f0s => take2(ws, nm, 6)
        d0 => take(ws, nm)
        lg => take(ws, nm)
        gs => take(ws, nm)
        do b = 3, 6
            nk = dense(b)%nk
            select case (b)
            case (3)
                d0(1) = c4
                do q = 2, nk - 1
                    d0(q) = outer(i4 + q)
                end do
                d0(nk) = c1
            case (5)
                d0(1) = c3
                q = 1
                do i = i3 - 1, 0, -1
                    q = q + 1
                    d0(q) = outer(i + 1)
                end do
                do i = n - 2, i2 + 1, -1
                    q = q + 1
                    d0(q) = outer(i + 1)
                end do
                if (q /= nk - 1) error stop "ohp geometric_ends: rear out of step"
                d0(nk) = c2
            case (4)
                d0(1) = c1
                d0(2:nk - 1) = fP(2:nk - 1)
                d0(nk) = c4
            case (6)
                d0(1) = c2
                d0(2:nk - 1) = lP(2:nk - 1)
                d0(nk) = c3
            end select
            if ((b == 4 .or. b == 6) .and. r%qt(q_ends_smooth) > 0.0d0) then
                lg(1:nk) = log(d0(1:nk))
                call gauss_nearest(lg, nk, r%qt(q_ends_smooth), gs)
                e0 = lg(1) - gs(1)
                e1 = lg(nk) - gs(nk)
                do q = 1, nk
                    t = dble(q - 1) / dble(max(nk - 1, 1))
                    gs(q) = gs(q) + e0 * (1.0d0 - t) + e1 * t
                end do
                d0(1:nk) = exp(gs(1:nk))
            end if
            do k = 1, nk
                lenk = 0.0d0
                do i = 2, dense(b)%ni
                    lenk = lenk + dist(dense(b)%x(:, k, i), dense(b)%x(:, k, i - 1))
                end do
                f0s(k, b) = d0(k) / lenk
            end do
        end do
        ! One median for each pair, the lines they share spaced alike
        c = r%qt(q_ends_slack)
        names = reshape((/ 3, 4, 5, 6 /), (/ 2, 2 /))
        do pair = 1, 2
            nk = dense(names(1, pair))%nk + dense(names(2, pair))%nk
            both => take(ws, nk)
            tmp => take(ws, nk)
            both(1:dense(names(1, pair))%nk) = log(f0s(1:dense(names(1, pair))%nk, names(1, pair)))
            both(dense(names(1, pair))%nk + 1:nk) = &
                log(f0s(1:dense(names(2, pair))%nk, names(2, pair)))
            med = exp(median(both, nk, tmp))
            do name = 1, 2
                b = names(name, pair)
                do k = 1, dense(b)%nk
                    f0s(k, b) = min(max(med, f0s(k, b) / c), f0s(k, b) * c)
                end do
            end do
        end do
        do b = 3, 6
            nk = dense(b)%nk
            f0 => take(ws, nk)
            f0 = f0s(1:nk, b)
            F => take2(ws, Bf(b)%ni, nk)
            call geometric_free(f0, nk, Bf(b)%ni, F)
            if (b == 3 .or. b == 4) then
                ff => take2(ws, Bf(b)%ni, nk)
                do k = 1, nk
                    do i = 1, Bf(b)%ni
                        ff(i, k) = 1.0d0 - F(Bf(b)%ni - i + 1, k)
                    end do
                end do
                F = ff
            end if
            call along_arc(dense(b), F, Bf(b)%ni, .true., Bf(b))
        end do
        call release(ws, mr, mi)
    end subroutine

    !
    ! THE ROW
    !

    subroutine scatter_coarse(r, Xc, Bc, ws)
        ! The coarse blocks of a plane, its nodes Xc(2, n_node).
        type(k2_row), intent(in) :: r
        real(dp), intent(in) :: Xc(2, r%tc%n_node)
        type(blk), intent(inout) :: Bc(8)
        type(arena), intent(inout) :: ws
        integer :: b
        do b = 1, 8
            Bc(b) = new_blk(ws, r%tc%nk(b), r%tc%ni(b))
            call scatter_block(r%tc, Xc, b, Bc(b)%x)
        end do
    end subroutine

    subroutine fine_blocks(r, out, Bf)
        ! The fine blocks as views of one plane's output, in order, each
        ! a C-order (ni, nk, 2).
        type(k2_row), intent(in) :: r
        real(dp), intent(inout), target, contiguous :: out(:)
        type(blk), intent(inout) :: Bf(8)
        integer :: b, o, n
        o = 0
        do b = 1, 8
            Bf(b)%ni = r%fshp(1, b)
            Bf(b)%nk = r%fshp(2, b)
            n = 2 * Bf(b)%ni * Bf(b)%nk
            Bf(b)%x(1:2, 1:Bf(b)%nk, 1:Bf(b)%ni) => out(o + 1:o + n)
            o = o + n
        end do
    end subroutine

    subroutine dn_fractions(lines, nl, ni, faces, lasts, nf, ER, f)
        ! As `_dn_fractions`: lines(2, nl, ni), each from where it meets the
        ! faces(2, nf) whose last cells are lasts; f(ni, nl).
        integer, intent(in) :: nl, ni, nf
        real(dp), intent(in) :: lines(2, nl, ni), faces(2, nf), lasts(nf), ER
        real(dp), intent(out) :: f(ni, nl)
        integer :: k, q, n, it, near
        real(dp) :: s(ni), L, d0, lo, hi, top, tot, first, cells(ni - 1)
        logical :: short, long
        n = ni - 1
        do k = 1, nl
            near = nearest_sample(faces, nf, lines(1, k, 1), lines(2, k, 1))
            d0 = lasts(near)
            s(1) = 0.0d0
            do q = 2, ni
                s(q) = s(q - 1) + dist(lines(:, k, q), lines(:, k, q - 1))
            end do
            L = s(ni)
            tot = 0.0d0
            do q = 0, n - 1
                tot = tot + d0 * ER**q
            end do
            short = n * d0 >= L
            long = (.not. short) .and. tot < L
            first = min(L * (ER - 1.0d0) / (ER**n - 1.0d0), d0 * ER)
            lo = d0
            hi = d0 * ER**(n - 1)
            do it = 1, 60
                top = 0.5d0 * (lo + hi)
                tot = 0.0d0
                do q = 0, n - 1
                    tot = tot + min(d0 * ER**q, top)
                end do
                if (tot < L) then
                    lo = top
                else
                    hi = top
                end if
            end do
            top = 0.5d0 * (lo + hi)
            do q = 0, n - 1
                cells(q + 1) = min(d0 * ER**q, top)
                if (long) cells(q + 1) = first * ER**q
            end do
            cells = cells * (L / sum(cells))
            if (short) cells = L / n
            f(1, k) = 0.0d0
            do q = 1, n
                f(q + 1, k) = f(q, k) + cells(q)
            end do
            f(:, k) = f(:, k) / f(ni, k)
        end do
    end subroutine

    subroutine dn_apply(B, f)
        ! As `_dn_apply`: each line along i of B to fractions f(ni, nk).
        type(blk), intent(inout) :: B
        real(dp), intent(in) :: f(B%ni, B%nk)
        real(dp) :: s(B%ni), X(2, B%ni), T
        integer :: k, q, c
        do k = 1, B%nk
            s(1) = 0.0d0
            do q = 2, B%ni
                s(q) = s(q - 1) + dist(B%x(:, k, q), B%x(:, k, q - 1))
            end do
            X = B%x(:, k, :)
            do q = 1, B%ni
                T = f(q, k) * s(B%ni)
                do c = 1, 2
                    B%x(c, k, q) = interp1(T, s, X(c, :), B%ni)
                end do
            end do
        end do
    end subroutine

    subroutine mix_fractions(Bf, up, ER, f, ws)
        ! The fractions of the block to a mixing plane behind the blade (up
        ! false) or ahead of it, f(ni, nk) of block 8 or 7.
        type(blk), intent(in) :: Bf(8)
        logical, intent(in) :: up
        real(dp), intent(in) :: ER
        real(dp), intent(out) :: f(:, :)
        type(arena), intent(inout) :: ws
        integer(8) :: mr, mi
        real(dp), pointer, contiguous :: lines(:, :, :), faces(:, :), lasts(:), fr(:, :)
        integer :: b, ni, nk, nf, q, k, o, e
        call mark(ws, mr, mi)
        if (up) then
            b = 7
        else
            b = 8
        end if
        ni = Bf(b)%ni
        nk = Bf(b)%nk
        lines => take3(ws, 2, nk, ni)
        do q = 1, ni
            if (up) then
                lines(:, :, q) = Bf(b)%x(:, :, ni - q + 1)
            else
                lines(:, :, q) = Bf(b)%x(:, :, q)
            end if
        end do
        nf = Bf(5)%nk + Bf(6)%nk
        if (up) nf = Bf(3)%nk + Bf(4)%nk
        faces => take2(ws, 2, nf)
        lasts => take(ws, nf)
        o = 0
        do e = 1, 2
            if (up) then
                q = 2 + e
            else
                q = 4 + e
            end if
            do k = 1, Bf(q)%nk
                o = o + 1
                if (up) then
                    faces(:, o) = Bf(q)%x(:, k, 1)
                    lasts(o) = dist(Bf(q)%x(:, k, 1), Bf(q)%x(:, k, 2))
                else
                    faces(:, o) = Bf(q)%x(:, k, Bf(q)%ni)
                    lasts(o) = dist(Bf(q)%x(:, k, Bf(q)%ni), Bf(q)%x(:, k, Bf(q)%ni - 1))
                end if
            end do
        end do
        fr => take2(ws, ni, nk)
        call dn_fractions(lines, nk, ni, faces, lasts, nf, ER, fr)
        if (up) then
            do k = 1, nk
                do q = 1, ni
                    f(q, k) = 1.0d0 - fr(ni - q + 1, k)
                end do
            end do
        else
            f(1:ni, 1:nk) = fr
        end if
        call release(ws, mr, mi)
    end subroutine

    subroutine k2_rowrun(r, mode, jsel, match, ns, xs, nw, walls, nsm, secs, nsec, nmm, cmmp, cmr, &
            nm, wsym, spf, n_ctrl, jctrl, nftot, nout, out, worst, ws)
        ! Mode 0: plane jsel alone refined, as `_refined`, into out(:, 1).
        ! Mode 1: every plane refined, the blocks to a mixing plane respaced
        ! across span, the poor control planes polished and the polish
        ! carried to the rest, as `mesh_row` does them, into out(:, j); with
        ! the worst cell corner of each block of each plane.
        !$ use omp_lib
        type(k2_row), intent(in) :: r
        integer, intent(in) :: mode, jsel, ns, nw, nsm, nmm, n_ctrl, nftot, nout
        logical, intent(in) :: match
        real(sp), intent(in) :: xs(2, r%tc%n_node, ns)
        real(dp), intent(in) :: walls(2, nw, ns), secs(2, nsm, ns), cmmp(nmm, ns), cmr(nmm, ns)
        real(dp), intent(in) :: wsym(ns), spf(ns)
        integer, intent(in) :: nsec(ns), nm(ns), jctrl(n_ctrl)
        real(dp), intent(inout), target :: out(nftot, nout)
        real(dp), intent(out) :: worst(8, nout)
        type(arena), intent(inout) :: ws
        integer(8) :: mr, mi, mr2, mi2
        type(blk) :: Bc(8), Bf(8), Bg(8)
        real(dp), pointer, contiguous :: Xc(:, :), Fs(:, :, :), Fm(:, :), wt(:), Xf(:, :), sh(:, :, :)
        real(dp), pointer, contiguous :: Xp(:, :), Xl(:, :), Xpl(:, :)
        integer, pointer, contiguous :: poor(:), hold(:), poorl(:)
        type(arena), allocatable :: subs(:)
        integer :: nth, tid
        integer :: j, jj, b, key, ni, nk, kc, ka, kbb, n_poor, n_it, i, k
        real(dp) :: amin, wgt, tot, tq, t_all
        type(polish_opts) :: o
        logical :: up

        ohp_timers = 0.0d0
        t_all = wtime()
        call mark(ws, mr, mi)
        Xc => take2(ws, 2, r%tc%n_node)
        if (mode == 0) then
            j = jsel
            Xc = dble(xs(:, :, j))
            call scatter_coarse(r, Xc, Bc, ws)
            call fine_blocks(r, out(:, 1), Bf)
            call refine_plane(r, Bc, walls(:, :, j), nw, secs(:, :, j), nsec(j), cmmp(:, j), &
                cmr(:, j), nm(j), wsym(j), match, Bf, ws)
            do b = 1, 8
                call block_min_angle(Bf(b)%x, Bf(b)%nk, Bf(b)%ni, worst(b, 1))
            end do
            call release(ws, mr, mi)
            return
        end if

        nth = 1
        !$ nth = omp_get_max_threads()
        allocate(subs(nth))
        call arena_split(ws, nth, subs)
        !$omp parallel do schedule(dynamic) default(shared) private(j, tid, mr2, mi2, Xl, Bc, Bf)
        do j = 1, ns
            tid = 1
            !$ tid = omp_get_thread_num() + 1
            call mark(subs(tid), mr2, mi2)
            Xl => take2(subs(tid), 2, r%tc%n_node)
            Xl = dble(xs(:, :, j))
            call scatter_coarse(r, Xl, Bc, subs(tid))
            call fine_blocks(r, out(:, j), Bf)
            call refine_plane(r, Bc, walls(:, :, j), nw, secs(:, :, j), nsec(j), cmmp(:, j), &
                cmr(:, j), nm(j), wsym(j), match, Bf, subs(tid))
            call release(subs(tid), mr2, mi2)
        end do
        !$omp end parallel do
        call arena_join(ws, nth, subs)
        ohp_timers(1) = wtime() - t_all
        tq = wtime()
        ! The blocks between the blade and a mixing plane, behind and ahead,
        ! respaced along i by fractions smoothed across span
        wt => take(ws, ns)
        do key = 1, 2
            up = key == 2
            if (up .and. r%pt(p_up) == 0) cycle
            if ((.not. up) .and. r%pt(p_dn) == 0) cycle
            b = 8
            if (up) b = 7
            ni = r%fshp(1, b)
            nk = r%fshp(2, b)
            Fs => take3(ws, ni, nk, ns)
            Fm => take2(ws, ni, nk)
            do j = 1, ns
                call fine_blocks(r, out(:, j), Bf)
                call mix_fractions(Bf, up, r%qt(q_ER_mix), Fs(:, :, j), ws)
            end do
            do j = 1, ns
                tot = 0.0d0
                do jj = 1, ns
                    wt(jj) = exp(-0.5d0 * ((spf(j) - spf(jj)) / r%qt(q_dn_smooth_spf))**2)
                    tot = tot + wt(jj)
                end do
                Fm = 0.0d0
                do jj = 1, ns
                    Fm = Fm + (wt(jj) / tot) * Fs(:, :, jj)
                end do
                call fine_blocks(r, out(:, j), Bf)
                call dn_apply(Bf(b), Fm)
            end do
        end do

        ohp_timers(2) = wtime() - tq
        tq = wtime()
        ! The control planes polished once refined where a cell is poor,
        ! the moves carried to the planes between
        if (r%qt(q_polish_below) > 0.0d0) then
            sh => take3(ws, 2, r%tf%n_node, n_ctrl)
            hold => itake(ws, r%tf%n_node)
            do i = 1, r%fshp(1, 1)
                do k = 1, min(r%pt(p_hold_fine) + 1, r%fshp(2, 1))
                    hold(r%tf%gid(r%tf%off(1) + (i - 1) * r%fshp(2, 1) + k)) = 1
                end do
            end do
            o%rings = r%pt(p_rings)
            o%max_iter = r%pt(p_max_iter)
            o%smooth = r%pt(p_smooth)
            o%power = r%qt(q_polish_power)
            o%taper = r%qt(q_polish_taper)
            o%gtol = r%qt(q_polish_gtol)
            o%w_size = 1.0d0
            call arena_split(ws, nth, subs)
            !$omp parallel do schedule(dynamic) default(shared) &
            !$omp private(kc, j, tid, mr2, mi2, Bf, amin, wgt, b, Xl, Xpl, poorl, n_poor, n_it)
            do kc = 1, n_ctrl
                tid = 1
                !$ tid = omp_get_thread_num() + 1
                j = jctrl(kc)
                call mark(subs(tid), mr2, mi2)
                Xl => take2(subs(tid), 2, r%tf%n_node)
                Xpl => take2(subs(tid), 2, r%tf%n_node)
                poorl => itake(subs(tid), r%tf%n_node)
                call fine_blocks(r, out(:, j), Bf)
                amin = 90.0d0
                do b = 1, 8
                    call block_min_angle(Bf(b)%x, Bf(b)%nk, Bf(b)%ni, wgt)
                    amin = min(amin, wgt)
                end do
                call gather_plane(Bf, Xl)
                sh(:, :, kc) = 0.0d0
                if (amin < r%qt(q_polish_fine_below)) then
                    call poor_nodes(r%tf, Xl, r%qt(q_polish_below), poorl, n_poor)
                    if (n_poor > 0) then
                        Xpl = Xl
                        call polish(r%tf, Xpl, poorl, hold, o, subs(tid), n_it)
                        sh(:, :, kc) = Xpl - Xl
                    end if
                end if
                call release(subs(tid), mr2, mi2)
            end do
            !$omp end parallel do
            call arena_join(ws, nth, subs)
            call arena_split(ws, nth, subs)
            !$omp parallel do schedule(dynamic) default(shared) &
            !$omp private(j, kc, ka, kbb, wgt, tid, mr2, mi2, Bf, b, Xl)
            do j = 1, ns
                tid = 1
                !$ tid = omp_get_thread_num() + 1
                call mark(subs(tid), mr2, mi2)
                Xl => take2(subs(tid), 2, r%tf%n_node)
                call fine_blocks(r, out(:, j), Bf)
                call gather_plane(Bf, Xl)
                kc = 1
                do while (jctrl(kc) < j)
                    kc = kc + 1
                end do
                if (jctrl(kc) == j) then
                    Xl = Xl + sh(:, :, kc)
                else
                    ka = kc - 1
                    kbb = kc
                    wgt = (spf(j) - spf(jctrl(ka))) / (spf(jctrl(kbb)) - spf(jctrl(ka)))
                    Xl = Xl + (1.0d0 - wgt) * sh(:, :, ka) + wgt * sh(:, :, kbb)
                end if
                do b = 1, 8
                    call scatter_block(r%tf, Xl, b, Bf(b)%x)
                end do
                call release(subs(tid), mr2, mi2)
            end do
            !$omp end parallel do
            call arena_join(ws, nth, subs)
        end if
        ohp_timers(3) = wtime() - tq
        tq = wtime()
        !$omp parallel do schedule(dynamic) default(shared) private(j, b, Bf)
        do j = 1, ns
            call fine_blocks(r, out(:, j), Bf)
            do b = 1, 8
                call block_min_angle(Bf(b)%x, Bf(b)%nk, Bf(b)%ni, worst(b, j))
            end do
        end do
        !$omp end parallel do
        deallocate(subs)
        ohp_timers(4) = wtime() - tq
        ohp_timers(8) = wtime() - t_all
        call release(ws, mr, mi)
        if (.false.) Bg = Bf
    contains
        subroutine gather_plane(B_, X_)
            type(blk), intent(in) :: B_(8)
            real(dp), intent(inout) :: X_(2, r%tf%n_node)
            integer :: bq
            do bq = 1, 8
                call gather_block(r%tf, B_(bq)%x, bq, X_)
            end do
        end subroutine
    end subroutine

end module ohp_fine
