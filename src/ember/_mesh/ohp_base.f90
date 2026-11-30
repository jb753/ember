! Scratch arena and numerical helpers shared by the passage mesher kernels.
!
! Every kernel takes its scratch from one real and one integer work array the
! caller allocates, carved up in stack order by `take` and handed back by
! `release`. A work array too small for a request is not an error: the
! request is met from the heap instead, freed when the kernel finishes, and
! the high-water mark returned, so the caller can size the next call.

module ohp_base

    implicit none

    integer, parameter :: dp = kind(1.0d0)
    integer, parameter :: sp = kind(1.0)
    real(dp), parameter :: pi = 3.141592653589793238462643d0

    type heap_r
        real(dp), pointer, contiguous :: p(:) => null()
    end type
    type heap_i
        integer, pointer, contiguous :: p(:) => null()
    end type
    type heap_s
        real(sp), pointer, contiguous :: p(:) => null()
    end type

    type arena
        real(dp), pointer, contiguous :: r(:) => null()
        integer, pointer, contiguous :: iw(:) => null()
        real(sp), pointer, contiguous :: s(:) => null()
        integer(8) :: topr = 0, topi = 0, tops = 0, highr = 0, highi = 0, highs = 0
        integer :: nhr = 0, nhi = 0, nhs = 0
        type(heap_r) :: hr(64)
        type(heap_i) :: hi(64)
        type(heap_s) :: hs(64)
        integer :: nmark = 0
        integer(8) :: cr = 0, ciw = 0, cs = 0
        integer(8) :: marks(256) = 0
    end type

    ! Wall-clock seconds spent in each part of a kernel, for profiling
    real(dp) :: ohp_timers(16) = 0.0d0

contains

    real(dp) function wtime()
        integer(8) :: c, rate
        call system_clock(c, rate)
        wtime = dble(c) / dble(rate)
    end function

    !
    ! ARENA
    !

    subroutine arena_init(a, r, iw, s)
        type(arena), intent(inout) :: a
        real(dp), intent(in), target, contiguous :: r(:)
        integer, intent(in), target, contiguous :: iw(:)
        real(sp), intent(in), target, contiguous :: s(:)
        a%r => r
        a%iw => iw
        a%s => s
        a%topr = 0
        a%topi = 0
        a%tops = 0
        a%highr = 0
        a%highi = 0
        a%highs = 0
        a%nhr = 0
        a%nhi = 0
        a%nhs = 0
        a%nmark = 0
    end subroutine

    subroutine arena_split(a, nth, subs)
        ! The free space of `a` shared equally between nth arenas for as many
        ! threads, which `a` must not take from until `arena_join`.
        type(arena), intent(inout) :: a
        integer, intent(in) :: nth
        type(arena), intent(inout) :: subs(nth)
        integer(8) :: pr, pi, ps, lo
        integer :: t
        pr = max(size(a%r, kind=8) - a%topr, 0_8) / nth
        pi = max(size(a%iw, kind=8) - a%topi, 0_8) / nth
        ps = max(size(a%s, kind=8) - a%tops, 0_8) / nth
        do t = 1, nth
            lo = a%topr + (t - 1) * pr
            subs(t)%r => a%r(lo + 1:lo + pr)
            lo = a%topi + (t - 1) * pi
            subs(t)%iw => a%iw(lo + 1:lo + pi)
            lo = a%tops + (t - 1) * ps
            subs(t)%s => a%s(lo + 1:lo + ps)
            subs(t)%topr = 0
            subs(t)%topi = 0
            subs(t)%tops = 0
            subs(t)%highr = 0
            subs(t)%highi = 0
            subs(t)%highs = 0
            subs(t)%nhr = 0
            subs(t)%nhi = 0
            subs(t)%nhs = 0
            subs(t)%nmark = 0
        end do
    end subroutine

    subroutine arena_join(a, nth, subs)
        ! Back from `arena_split`: what the threads needed counted against `a`.
        type(arena), intent(inout) :: a
        integer, intent(in) :: nth
        type(arena), intent(inout) :: subs(nth)
        integer :: t
        integer(8) :: hr_, hi_, hs_
        hr_ = 0
        hi_ = 0
        hs_ = 0
        do t = 1, nth
            hr_ = max(hr_, subs(t)%highr)
            hi_ = max(hi_, subs(t)%highi)
            hs_ = max(hs_, subs(t)%highs)
            call arena_finish(subs(t))
        end do
        a%highr = max(a%highr, a%topr + nth * hr_)
        a%highi = max(a%highi, a%topi + nth * hi_)
        a%highs = max(a%highs, a%tops + nth * hs_)
    end subroutine

    subroutine arena_finish(a)
        type(arena), intent(inout) :: a
        integer :: q
        do q = 1, a%nhr
            deallocate(a%hr(q)%p)
        end do
        do q = 1, a%nhi
            deallocate(a%hi(q)%p)
        end do
        do q = 1, a%nhs
            deallocate(a%hs(q)%p)
        end do
        a%nhr = 0
        a%nhi = 0
        a%nhs = 0
    end subroutine

    function take(a, n) result(p)
        ! `n` reals of scratch, zeroed.
        type(arena), intent(inout) :: a
        integer, intent(in) :: n
        real(dp), pointer, contiguous :: p(:)
        integer(8) :: n8
        n8 = max(n, 1)
        if (a%topr + n8 <= size(a%r, kind=8)) then
            p => a%r(a%topr + 1:a%topr + n8)
        else
            ! Beyond the work array: from the heap, in chunks served in turn
            if (a%nhr == 0) then
                call new_chunk()
            else if (a%cr + n8 > size(a%hr(a%nhr)%p, kind=8)) then
                call new_chunk()
            end if
            p => a%hr(a%nhr)%p(a%cr + 1:a%cr + n8)
            a%cr = a%cr + n8
        end if
        a%topr = a%topr + n8
        a%highr = max(a%highr, a%topr)
        p = 0.0d0
    contains
        subroutine new_chunk()
            a%nhr = a%nhr + 1
            if (a%nhr > size(a%hr)) error stop "ohp arena: too many heap chunks"
            allocate(a%hr(a%nhr)%p(max(n8, 4194304_8)))
            a%cr = 0
        end subroutine
    end function

    function itake(a, n) result(p)
        ! `n` integers of scratch, zeroed.
        type(arena), intent(inout) :: a
        integer, intent(in) :: n
        integer, pointer, contiguous :: p(:)
        integer(8) :: n8
        n8 = max(n, 1)
        if (a%topi + n8 <= size(a%iw, kind=8)) then
            p => a%iw(a%topi + 1:a%topi + n8)
        else
            ! Beyond the work array: from the heap, in chunks served in turn
            if (a%nhi == 0) then
                call new_chunk()
            else if (a%ciw + n8 > size(a%hi(a%nhi)%p, kind=8)) then
                call new_chunk()
            end if
            p => a%hi(a%nhi)%p(a%ciw + 1:a%ciw + n8)
            a%ciw = a%ciw + n8
        end if
        a%topi = a%topi + n8
        a%highi = max(a%highi, a%topi)
        p = 0
    contains
        subroutine new_chunk()
            a%nhi = a%nhi + 1
            if (a%nhi > size(a%hi)) error stop "ohp arena: too many heap chunks"
            allocate(a%hi(a%nhi)%p(max(n8, 4194304_8)))
            a%ciw = 0
        end subroutine
    end function

    function stake(a, n) result(p)
        ! `n` single precision reals of scratch, zeroed.
        type(arena), intent(inout) :: a
        integer, intent(in) :: n
        real(sp), pointer, contiguous :: p(:)
        integer(8) :: n8
        n8 = max(n, 1)
        if (a%tops + n8 <= size(a%s, kind=8)) then
            p => a%s(a%tops + 1:a%tops + n8)
        else
            ! Beyond the work array: from the heap, in chunks served in turn
            if (a%nhs == 0) then
                call new_chunk()
            else if (a%cs + n8 > size(a%hs(a%nhs)%p, kind=8)) then
                call new_chunk()
            end if
            p => a%hs(a%nhs)%p(a%cs + 1:a%cs + n8)
            a%cs = a%cs + n8
        end if
        a%tops = a%tops + n8
        a%highs = max(a%highs, a%tops)
        p = 0.0
    contains
        subroutine new_chunk()
            a%nhs = a%nhs + 1
            if (a%nhs > size(a%hs)) error stop "ohp arena: too many heap chunks"
            allocate(a%hs(a%nhs)%p(max(n8, 4194304_8)))
            a%cs = 0
        end subroutine
    end function

    function take2(a, n1, n2) result(p)
        type(arena), intent(inout) :: a
        integer, intent(in) :: n1, n2
        real(dp), pointer, contiguous :: p(:, :), q(:)
        q => take(a, n1 * n2)
        p(1:n1, 1:n2) => q
    end function

    function take3(a, n1, n2, n3) result(p)
        type(arena), intent(inout) :: a
        integer, intent(in) :: n1, n2, n3
        real(dp), pointer, contiguous :: p(:, :, :), q(:)
        q => take(a, n1 * n2 * n3)
        p(1:n1, 1:n2, 1:n3) => q
    end function

    function take4(a, n1, n2, n3, n4) result(p)
        type(arena), intent(inout) :: a
        integer, intent(in) :: n1, n2, n3, n4
        real(dp), pointer, contiguous :: p(:, :, :, :), q(:)
        q => take(a, n1 * n2 * n3 * n4)
        p(1:n1, 1:n2, 1:n3, 1:n4) => q
    end function

    function itake2(a, n1, n2) result(p)
        type(arena), intent(inout) :: a
        integer, intent(in) :: n1, n2
        integer, pointer, contiguous :: p(:, :), q(:)
        q => itake(a, n1 * n2)
        p(1:n1, 1:n2) => q
    end function

    function stake2(a, n1, n2) result(p)
        type(arena), intent(inout) :: a
        integer, intent(in) :: n1, n2
        real(sp), pointer, contiguous :: p(:, :), q(:)
        q => stake(a, n1 * n2)
        p(1:n1, 1:n2) => q
    end function

    subroutine mark(a, mr, mi)
        ! The real and integer tops, the single precision top in a%mark_s.
        type(arena), intent(inout) :: a
        integer(8), intent(out) :: mr, mi
        mr = a%topr
        mi = a%topi
        a%nmark = a%nmark + 1
        a%marks(a%nmark) = a%tops
    end subroutine

    subroutine release(a, mr, mi)
        ! Back to a mark, the last not yet released. Heap pieces stay until
        ! `arena_finish`.
        type(arena), intent(inout) :: a
        integer(8), intent(in) :: mr, mi
        a%topr = mr
        a%topi = mi
        a%tops = a%marks(a%nmark)
        a%nmark = a%nmark - 1
    end subroutine

    !
    ! ONE-DIMENSIONAL HELPERS
    !

    pure function smoothstep(x) result(y)
        real(dp), intent(in) :: x
        real(dp) :: y, t
        t = min(max(x, 0.0d0), 1.0d0)
        y = t * t * (3.0d0 - 2.0d0 * t)
    end function

    pure integer function locate(xp, n, x)
        ! Index lo in [1, n - 1] with xp(lo) <= x < xp(lo + 1), clamped,
        ! xp ascending: as np.searchsorted(xp[1:-1], x, side="right") + 1.
        integer, intent(in) :: n
        real(dp), intent(in) :: xp(n), x
        integer :: lo, hi, mid
        lo = 1
        hi = n
        if (n < 2) then
            locate = 1
            return
        end if
        do while (hi - lo > 1)
            mid = (lo + hi) / 2
            if (xp(mid) <= x) then
                lo = mid
            else
                hi = mid
            end if
        end do
        locate = lo
    end function

    pure real(dp) function interp1(x, xp, fp, n)
        ! As np.interp: linear, held at the end values beyond the ends.
        integer, intent(in) :: n
        real(dp), intent(in) :: x, xp(n), fp(n)
        integer :: lo
        real(dp) :: d
        if (x <= xp(1)) then
            interp1 = fp(1)
            return
        end if
        if (x >= xp(n)) then
            interp1 = fp(n)
            return
        end if
        lo = locate(xp, n, x)
        d = xp(lo + 1) - xp(lo)
        if (d > 0.0d0) then
            interp1 = fp(lo) + (x - xp(lo)) / d * (fp(lo + 1) - fp(lo))
        else
            interp1 = fp(lo)
        end if
    end function

    subroutine cum_arc(P, n, s)
        ! Arc length to each of n points P(2, n), from zero.
        integer, intent(in) :: n
        real(dp), intent(in) :: P(2, n)
        real(dp), intent(out) :: s(n)
        integer :: i
        s(1) = 0.0d0
        do i = 2, n
            s(i) = s(i - 1) + sqrt((P(1, i) - P(1, i - 1))**2 + (P(2, i) - P(2, i - 1))**2)
        end do
    end subroutine

    pure subroutine at_arc(P, s_P, n, s, q)
        ! The point q(2) on polyline P(2, n), arc lengths s_P, at arc length s.
        integer, intent(in) :: n
        real(dp), intent(in) :: P(2, n), s_P(n), s
        real(dp), intent(out) :: q(2)
        integer :: lo
        real(dp) :: t, d
        if (s <= s_P(1)) then
            q = P(:, 1)
            return
        end if
        if (s >= s_P(n)) then
            q = P(:, n)
            return
        end if
        lo = locate(s_P, n, s)
        d = s_P(lo + 1) - s_P(lo)
        t = 0.0d0
        if (d > 0.0d0) t = (s - s_P(lo)) / d
        q = P(:, lo) + t * (P(:, lo + 1) - P(:, lo))
    end subroutine

    pure integer function nearest_sample(P, n, x, y)
        ! The sample of P(2, n) nearest (x, y), the first of equals.
        integer, intent(in) :: n
        real(dp), intent(in) :: P(2, n), x, y
        integer :: i
        real(dp) :: d, best
        best = huge(1.0d0)
        nearest_sample = 1
        do i = 1, n
            d = (P(1, i) - x)**2 + (P(2, i) - y)**2
            if (d < best) then
                best = d
                nearest_sample = i
            end if
        end do
    end function

    pure real(dp) function project(P, s_P, n, x, y)
        ! As `_project`: arc length of the point of P(2, n) nearest (x, y), on
        ! the segment either side of the nearest sample.
        integer, intent(in) :: n
        real(dp), intent(in) :: P(2, n), s_P(n), x, y
        integer :: k, a, b, q
        real(dp) :: abx, aby, t, d, best
        k = nearest_sample(P, n, x, y)
        k = min(max(k, 2), n - 1)
        best = huge(1.0d0)
        project = 0.0d0
        do q = 0, 1
            a = k - 1 + q
            b = a + 1
            abx = P(1, b) - P(1, a)
            aby = P(2, b) - P(2, a)
            t = ((x - P(1, a)) * abx + (y - P(2, a)) * aby) / (abx * abx + aby * aby)
            t = min(max(t, 0.0d0), 1.0d0)
            d = sqrt((P(1, a) + t * abx - x)**2 + (P(2, a) + t * aby - y)**2)
            if (d < best) then
                best = d
                project = s_P(a) + t * (s_P(b) - s_P(a))
            end if
        end do
    end function

    subroutine wall_arc(W, s_W, nw, pts, m, s)
        ! As `_wall_arc`: where pts(2, m) lie along the closed line W(2, nw),
        ! unwrapped to increase from the first, the last closing on it.
        integer, intent(in) :: nw, m
        real(dp), intent(in) :: W(2, nw), s_W(nw), pts(2, m)
        real(dp), intent(out) :: s(m)
        integer :: i, half
        real(dp) :: SS
        SS = s_W(nw)
        do i = 1, m
            s(i) = project(W, s_W, nw, pts(1, i), pts(2, i))
        end do
        half = m / 2
        do i = 1, half
            if (s(i) > 0.75d0 * SS) s(i) = s(i) - SS
        end do
        do i = half + 1, m
            if (s(i) < 0.25d0 * SS) s(i) = s(i) + SS
        end do
        s(m) = s(1) + SS
    end subroutine

    subroutine wall_normal(W, s_W, nw, n_wall, s, nrm)
        ! As `_wall_normals` at one arc length: outward unit normal of the
        ! closed line W(2, nw) from the chord across +-S / n_wall.
        integer, intent(in) :: nw, n_wall
        real(dp), intent(in) :: W(2, nw), s_W(nw), s
        real(dp), intent(out) :: nrm(2)
        real(dp) :: SS, eps, a(2), b(2), t(2), tn
        SS = s_W(nw)
        eps = SS / dble(n_wall)
        call at_arc(W, s_W, nw, modulo(s + eps, SS), a)
        call at_arc(W, s_W, nw, modulo(s - eps, SS), b)
        t = a - b
        tn = sqrt(t(1)**2 + t(2)**2)
        t = t / tn
        nrm(1) = -t(2)
        nrm(2) = t(1)
    end subroutine

    subroutine pchip_unit(y, n, t, m, out)
        ! As `_pchip_unit`: PCHIP through y at knots 0 .. n - 1, at t(m).
        integer, intent(in) :: n, m
        real(dp), intent(in) :: y(n), t(m)
        real(dp), intent(out) :: out(m)
        real(dp) :: d(n), mm(max(n - 1, 1)), e, m0, m1, whmean, x, c2, c3
        integer :: i, k, end_, sgn
        do i = 1, n - 1
            mm(i) = y(i + 1) - y(i)
        end do
        if (n == 2) then
            d(1) = mm(1)
            d(2) = mm(1)
        else
            d = 0.0d0
            do i = 2, n - 1
                if (sign(1.0d0, mm(i)) == sign(1.0d0, mm(i - 1)) .and. mm(i) /= 0.0d0 &
                        .and. mm(i - 1) /= 0.0d0) then
                    whmean = (3.0d0 / mm(i - 1) + 3.0d0 / mm(i)) / 6.0d0
                    d(i) = 1.0d0 / whmean
                end if
            end do
            do end_ = 1, 2
                if (end_ == 1) then
                    m0 = mm(1)
                    m1 = mm(2)
                else
                    m0 = mm(n - 1)
                    m1 = mm(n - 2)
                end if
                e = (3.0d0 * m0 - m1) / 2.0d0
                if (sgnf(e) /= sgnf(m0)) then
                    e = 0.0d0
                else if (sgnf(m0) /= sgnf(m1) .and. abs(e) > 3.0d0 * abs(m0)) then
                    e = 3.0d0 * m0
                end if
                if (end_ == 1) then
                    d(1) = e
                else
                    d(n) = e
                end if
            end do
        end if
        do i = 1, m
            k = int(floor(t(i)))
            k = min(max(k, 0), n - 2)
            x = t(i) - k
            sgn = k + 1
            c2 = 3.0d0 * mm(sgn) - 2.0d0 * d(sgn) - d(sgn + 1)
            c3 = d(sgn) + d(sgn + 1) - 2.0d0 * mm(sgn)
            out(i) = ((c3 * x + c2) * x + d(sgn)) * x + y(sgn)
        end do
    contains
        pure integer function sgnf(v)
            ! np.sign
            real(dp), intent(in) :: v
            if (v > 0.0d0) then
                sgnf = 1
            else if (v < 0.0d0) then
                sgnf = -1
            else
                sgnf = 0
            end if
        end function
    end subroutine

    subroutine gauss_nearest(g, n, sigma, out)
        ! As scipy.ndimage.gaussian_filter1d(g, sigma, mode="nearest").
        integer, intent(in) :: n
        real(dp), intent(in) :: g(n), sigma
        real(dp), intent(out) :: out(n)
        integer :: r, i, j, q
        real(dp) :: w(-400:400), tot
        r = int(4.0d0 * sigma + 0.5d0)
        r = min(r, 400)
        tot = 0.0d0
        do j = -r, r
            w(j) = exp(-0.5d0 * (dble(j) / sigma)**2)
            tot = tot + w(j)
        end do
        w(-r:r) = w(-r:r) / tot
        do i = 1, n
            out(i) = 0.0d0
            do j = -r, r
                q = min(max(i + j, 1), n)
                out(i) = out(i) + w(j) * g(q)
            end do
        end do
    end subroutine

    subroutine gauss_wrap(g, n, sigma, out)
        ! As scipy.ndimage.gaussian_filter1d(g, sigma, mode="wrap").
        integer, intent(in) :: n
        real(dp), intent(in) :: g(n), sigma
        real(dp), intent(out) :: out(n)
        integer :: r, i, j, q
        real(dp) :: w(-400:400), tot
        r = int(4.0d0 * sigma + 0.5d0)
        r = min(r, 400)
        tot = 0.0d0
        do j = -r, r
            w(j) = exp(-0.5d0 * (dble(j) / sigma)**2)
            tot = tot + w(j)
        end do
        w(-r:r) = w(-r:r) / tot
        do i = 1, n
            out(i) = 0.0d0
            do j = -r, r
                q = modulo(i + j - 1, n) + 1
                out(i) = out(i) + w(j) * g(q)
            end do
        end do
    end subroutine

    subroutine sort_real(a, n)
        ! Ascending, in place: insertion sort below 32, else heap sort.
        integer, intent(in) :: n
        real(dp), intent(inout) :: a(n)
        integer :: i, j, k, root, child, last
        real(dp) :: v
        if (n < 32) then
            do i = 2, n
                v = a(i)
                j = i - 1
                do while (j >= 1)
                    if (a(j) <= v) exit
                    a(j + 1) = a(j)
                    j = j - 1
                end do
                a(j + 1) = v
            end do
            return
        end if
        do k = n / 2, 1, -1
            root = k
            last = n
            call sift()
        end do
        do last = n - 1, 1, -1
            v = a(1)
            a(1) = a(last + 1)
            a(last + 1) = v
            root = 1
            call sift()
        end do
    contains
        subroutine sift()
            real(dp) :: t
            do
                child = 2 * root
                if (child > last) exit
                if (child < last) then
                    if (a(child + 1) > a(child)) child = child + 1
                end if
                if (a(root) < a(child)) then
                    t = a(root)
                    a(root) = a(child)
                    a(child) = t
                    root = child
                else
                    exit
                end if
            end do
        end subroutine
    end subroutine

    real(dp) function median(a, n, tmp)
        ! np.median of a(n), sorting a copy in tmp(n).
        integer, intent(in) :: n
        real(dp), intent(in) :: a(n)
        real(dp), intent(inout) :: tmp(n)
        tmp = a
        call sort_real(tmp, n)
        if (mod(n, 2) == 1) then
            median = tmp(n / 2 + 1)
        else
            median = 0.5d0 * (tmp(n / 2) + tmp(n / 2 + 1))
        end if
    end function

    !
    ! CLUSTERING
    !

    subroutine geometric_many(f0, nl, n, x)
        ! As `_geometric_many`: x(n, nl), from 0 to 1, first cell f0, one ratio.
        integer, intent(in) :: nl, n
        real(dp), intent(in) :: f0(nl)
        real(dp), intent(out) :: x(n, nl)
        integer :: l, it, k, m
        real(dp) :: lo, hi, r, v, den
        m = n - 1
        do l = 1, nl
            lo = 1.0d0
            hi = 10.0d0
            do it = 1, 60
                r = 0.5d0 * (lo + hi)
                if (r > 1.0d0) then
                    v = f0(l) * expm1d(m * log(r)) / (r - 1.0d0)
                    if (v > 1.0d0) then
                        hi = r
                    else
                        lo = r
                    end if
                else
                    lo = r
                end if
            end do
            r = 0.5d0 * (lo + hi)
            if (f0(l) * m >= 1.0d0 - 1.0d-12 .or. r <= 1.0d0) then
                do k = 0, m
                    x(k + 1, l) = dble(k) / dble(m)
                end do
            else
                den = expm1d(m * log(r))
                do k = 0, m
                    x(k + 1, l) = expm1d(k * log(r)) / den
                end do
            end if
            x(n, l) = 1.0d0
        end do
    end subroutine

    subroutine log_quadratic_many(f0, f1, nl, n, x)
        ! As `_log_quadratic_many`.
        integer, intent(in) :: nl, n
        real(dp), intent(in) :: f0(nl), f1(nl)
        real(dp), intent(out) :: x(n, nl)
        integer :: l, it, k, nc, m
        real(dp) :: lo, hi, beta, g, tot
        nc = n - 1
        m = max(nc - 1, 1)
        do l = 1, nl
            g = log(f1(l) / f0(l))
            lo = -1.0d0
            hi = 1.0d0
            do it = 1, 80
                beta = 0.5d0 * (lo + hi)
                tot = 0.0d0
                do k = 0, nc - 1
                    tot = tot + f0(l) * exp(min(g * k / m + beta * k * (m - k), 700.0d0))
                end do
                if (tot > 1.0d0) then
                    hi = beta
                else
                    lo = beta
                end if
            end do
            beta = 0.5d0 * (lo + hi)
            x(1, l) = 0.0d0
            do k = 0, nc - 1
                x(k + 2, l) = x(k + 1, l) + f0(l) * exp(min(g * k / m + beta * k * (m - k), 700.0d0))
            end do
            x(:, l) = x(:, l) / x(n, l)
        end do
    end subroutine

    subroutine geometric_free(f0, nl, n, x)
        ! As `_geometric_free`: x(n, nl).
        integer, intent(in) :: nl, n
        real(dp), intent(in) :: f0(nl)
        real(dp), intent(out) :: x(n, nl)
        integer :: l, it, k, m
        real(dp) :: lo, hi, q, lim, rm
        m = n - 1
        lim = log(10.0d0)
        do l = 1, nl
            lo = -lim
            hi = lim
            do it = 1, 60
                q = 0.5d0 * (lo + hi)
                if (f0(l) * ramp(dble(m), q) > 1.0d0) then
                    hi = q
                else
                    lo = q
                end if
            end do
            q = 0.5d0 * (lo + hi)
            rm = ramp(dble(m), q)
            do k = 0, m
                x(k + 1, l) = ramp(dble(k), q) / rm
            end do
            x(1, l) = 0.0d0
            x(n, l) = 1.0d0
        end do
    contains
        pure real(dp) function ramp(kk, qq)
            real(dp), intent(in) :: kk, qq
            if (abs(qq) < 1.0d-12) then
                ramp = kk
            else
                ramp = expm1d(kk * qq) / expm1d(qq)
            end if
        end function
    end subroutine

    subroutine smooth_many(dx0, dx1, nl, n, x, ok)
        ! As clusterfunc.double.smooth_many: x(n, nl).
        integer, intent(in) :: nl, n
        real(dp), intent(in) :: dx0(nl), dx1(nl)
        real(dp), intent(out) :: x(n, nl)
        logical, intent(out) :: ok
        integer :: l, it, k
        real(dp) :: t, c, g, T_, eb, step, line, bump, e
        ok = .true.
        do l = 1, nl
            c = 0.0d0
            do it = 1, 200
                T_ = 0.0d0
                eb = 0.0d0
                do k = 0, n - 2
                    t = dble(k) / dble(n - 2)
                    line = log(dx0(l)) + log(dx1(l) / dx0(l)) * t
                    bump = t * (1.0d0 - t)
                    e = exp(line + c * bump)
                    T_ = T_ + e
                    eb = eb + e * bump
                end do
                g = log(T_)
                if (abs(g) < 1.0d-14) exit
                step = -g * T_ / max(eb, 1.0d-300)
                c = c + min(max(step, -8.0d0), 8.0d0)
                if (it == 200) ok = .false.
            end do
            x(1, l) = 0.0d0
            do k = 0, n - 2
                t = dble(k) / dble(n - 2)
                line = log(dx0(l)) + log(dx1(l) / dx0(l)) * t
                bump = t * (1.0d0 - t)
                x(k + 2, l) = x(k + 1, l) + exp(line + c * bump)
            end do
            x(:, l) = x(:, l) / x(n, l)
        end do
    end subroutine

    pure real(dp) function expm1d(v)
        real(dp), intent(in) :: v
        if (abs(v) < 1.0d-5) then
            expm1d = v + 0.5d0 * v * v + v * v * v / 6.0d0
        else
            expm1d = exp(v) - 1.0d0
        end if
    end function

    !
    ! BLOCKS, HELD AS B(2, nk, ni): THE LAYOUT OF A C-ORDER (ni, nk, 2)
    !

    subroutine block_min_angle(B, nk, ni, amin)
        ! Least worst-corner angle of the cells of B, as `_cell_angles`, degrees.
        integer, intent(in) :: nk, ni
        real(dp), intent(in) :: B(2, nk, ni)
        real(dp), intent(out) :: amin
        integer :: i, k
        amin = 90.0d0
        do i = 1, ni - 1
            do k = 1, nk - 1
                amin = min(amin, cell_angle(B(:, k, i), B(:, k, i + 1), &
                    B(:, k + 1, i + 1), B(:, k + 1, i)))
            end do
        end do
    end subroutine

    pure real(dp) function cell_angle(c0, c1, c2, c3)
        ! Worst corner of the cell with corners c0..c3 in turn, folded onto
        ! 0 to 90 degrees.
        real(dp), intent(in) :: c0(2), c1(2), c2(2), c3(2)
        real(dp) :: c(2, 0:3), u(2), v(2), cs, ang
        integer :: q
        c(:, 0) = c0
        c(:, 1) = c1
        c(:, 2) = c2
        c(:, 3) = c3
        cell_angle = 90.0d0
        do q = 0, 3
            u = c(:, modulo(q + 1, 4)) - c(:, q)
            v = c(:, modulo(q - 1, 4)) - c(:, q)
            cs = (u(1) * v(1) + u(2) * v(2)) / max(sqrt(u(1)**2 + u(2)**2) &
                * sqrt(v(1)**2 + v(2)**2), 1.0d-300)
            cs = min(max(cs, -1.0d0), 1.0d0)
            ang = acos(cs) * 180.0d0 / pi
            cell_angle = min(cell_angle, 90.0d0 - abs(90.0d0 - ang))
        end do
    end function

    subroutine along_lines(X, s, n, nl, T, m, out)
        ! As `_along`: each line l of X(2, n, nl), at arc lengths s(n, nl),
        ! with its nodes moved to arc lengths T(m, nl), linearly, held at the
        ! end values beyond the ends.
        integer, intent(in) :: n, nl, m
        real(dp), intent(in) :: X(2, n, nl), s(n, nl), T(m, nl)
        real(dp), intent(out) :: out(2, m, nl)
        integer :: l, q, lo
        real(dp) :: d, w
        do l = 1, nl
            do q = 1, m
                if (T(q, l) <= s(1, l)) then
                    out(:, q, l) = X(:, 1, l)
                else if (T(q, l) >= s(n, l)) then
                    out(:, q, l) = X(:, n, l)
                else
                    lo = locate(s(:, l), n, T(q, l))
                    d = s(lo + 1, l) - s(lo, l)
                    w = 0.0d0
                    if (d > 0.0d0) w = (T(q, l) - s(lo, l)) / d
                    out(:, q, l) = X(:, lo, l) + w * (X(:, lo + 1, l) - X(:, lo, l))
                end if
            end do
        end do
    end subroutine

end module ohp_base
