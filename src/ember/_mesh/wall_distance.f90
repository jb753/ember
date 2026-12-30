! Distance from points to the wall faces near them: see _calculate_wdist_row in
! ember/grid.py.

pure function near_edge(p, a, b) result(d2)
    ! Squared distance from p to the straight line from a to b.
    implicit none
    double precision, intent(in) :: p(3), a(3), b(3)
    double precision :: d2, ab(3), ap(3), u
    ab = b - a
    ap = p - a
    u = min(max(dot_product(ap, ab) / max(dot_product(ab, ab), tiny(1.0d0)), 0.0d0), 1.0d0)
    ap = ap - u * ab
    d2 = dot_product(ap, ap)
end function near_edge

function near_triangle(p, a, b, c) result(d2)
    ! Squared distance from p to the triangle a, b, c, which may have no area: the
    ! distance to its plane if p is over it, and else to the nearest of its edges.
    implicit none
    double precision, intent(in) :: p(3), a(3), b(3), c(3)
    double precision :: d2, ab(3), ac(3), ap(3), n(3), nn, v, w, near_edge
    external near_edge
    ab = b - a
    ac = c - a
    ap = p - a
    n = [ab(2) * ac(3) - ab(3) * ac(2), ab(3) * ac(1) - ab(1) * ac(3), &
        ab(1) * ac(2) - ab(2) * ac(1)]
    nn = dot_product(n, n)
    ! nn times how far p is towards c, and towards b
    v = n(1) * (ab(2) * ap(3) - ab(3) * ap(2)) + n(2) * (ab(3) * ap(1) - ab(1) * ap(3)) &
        + n(3) * (ab(1) * ap(2) - ab(2) * ap(1))
    w = n(1) * (ap(2) * ac(3) - ap(3) * ac(2)) + n(2) * (ap(3) * ac(1) - ap(1) * ac(3)) &
        + n(3) * (ap(1) * ac(2) - ap(2) * ac(1))
    if (nn > 0.0d0 .and. v >= 0.0d0 .and. w >= 0.0d0 .and. v + w <= nn) then
        d2 = dot_product(ap, n)**2 / nn
    else
        d2 = min(near_edge(p, a, b), near_edge(p, b, c), near_edge(p, c, a))
    end if
end function near_triangle

subroutine wall_face_distance(xyz, wall, face, near, d, n, nw, nf, m)
    ! Lower d, the distance from each point to the nearest wall node, to that to the
    ! nearest of the faces that meet at the m wall nodes nearest the point. Nodes are
    ! counted from zero, and an index past the last, for no such node, is passed over.
    ! A face is four nodes in order round it, taken as two triangles. It is left out
    ! unless the sphere round it comes nearer than the best so far, which spares most
    ! of them if d comes in no larger than the most that is of interest.
    implicit none
    integer, intent(in) :: n, nw, nf, m
    double precision, intent(in) :: xyz(3, n), wall(3, nw)
    integer, intent(in) :: face(4, nf), near(m, n)
    double precision, intent(inout) :: d(n)
    !f2py threadsafe
    double precision :: best, near_triangle, e(3)
    integer :: i, j, k, q, node, c(4), n_seen, seen(64)
    integer, allocatable :: start(:), at(:)
    double precision, allocatable :: centre(:, :), radius(:)
    external near_triangle

    ! The faces that meet at each node, by node
    allocate(start(nw + 1), at(4 * nf))
    start = 0
    do q = 1, nf
        do k = 1, 4
            start(face(k, q) + 1) = start(face(k, q) + 1) + 1
        end do
    end do
    do i = 2, nw
        start(i) = start(i) + start(i - 1)
    end do
    start(nw + 1) = 4 * nf
    do q = nf, 1, -1
        do k = 1, 4
            at(start(face(k, q) + 1)) = q
            start(face(k, q) + 1) = start(face(k, q) + 1) - 1
        end do
    end do

    allocate(centre(3, nf), radius(nf))
    do q = 1, nf
        c = face(:, q) + 1
        centre(:, q) = 0.25d0 * (wall(:, c(1)) + wall(:, c(2)) + wall(:, c(3)) + wall(:, c(4)))
        radius(q) = 0.0d0
        do k = 1, 4
            e = wall(:, c(k)) - centre(:, q)
            radius(q) = max(radius(q), sqrt(dot_product(e, e)))
        end do
    end do

    ! Each point on its own, so the distances do not depend on the number of threads
    !$omp parallel do schedule(static) default(shared) if(n >= 4096) &
    !$omp private(i, j, k, q, node, c, n_seen, seen, best, e)
    do i = 1, n
        if (.not. d(i) > 0.0d0 .or. near(1, i) >= nw) cycle
        best = d(i)
        n_seen = 0
        do j = 1, m
            node = near(j, i) + 1
            if (node > nw) exit
            do k = start(node) + 1, start(node + 1)
                q = at(k)
                if (any(seen(:n_seen) == q)) cycle
                if (n_seen < size(seen)) then
                    n_seen = n_seen + 1
                    seen(n_seen) = q
                end if
                e = xyz(:, i) - centre(:, q)
                if (dot_product(e, e) >= (best + radius(q))**2) cycle
                c = face(:, q) + 1
                best = min(best, sqrt(min(near_triangle(xyz(:, i), wall(:, c(1)), wall(:, c(2)), wall(:, c(3))), &
                        near_triangle(xyz(:, i), wall(:, c(1)), wall(:, c(3)), wall(:, c(4))))))
            end do
        end do
        d(i) = best
    end do
    !$omp end parallel do
end subroutine wall_face_distance
