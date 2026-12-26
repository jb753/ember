! Setting up an unstructured mesh, ember.unstructured: matching the faces of its
! cells, areas and volumes, and who is next to whom. These run once for a mesh.
!
! Indices of nodes, faces and cells come from numpy and count from zero. The
! exception is i_cell_face, which counts from one so that its sign can say which
! way the face points: positive into the cell, negative out of it. A list in
! compressed rows has those of row i, from one, at start(i)+1 to start(i+1).
!
! Sorting is by counting on the row and insertion within it, as a row has a few tens
! of items. Coordinates are single, and areas worked out in double, as the volume
! of a cell is a small difference of them.


! Where each row starts, from the size of row i in start(i+1)
subroutine row_starts(start, n)
    implicit none
    integer, intent(in) :: n
    integer, intent(inout) :: start(n+1)
    integer :: i
    start(1) = 0
    do i = 1, n
        start(i+1) = start(i+1) + start(i)
    end do
end subroutine row_starts


! Pairs (row, col) as compressed rows, in the same order within a row
subroutine us_rows(row, col, start, sorted, n, m)
    implicit none
    integer, intent(in) :: n, m
    integer, intent(in) :: row(m), col(m)
    integer, intent(inout) :: start(n+1), sorted(m)
    integer :: i, k
    start = 0
    do k = 1, m
        start(row(k)+2) = start(row(k)+2) + 1
    end do
    call row_starts(start, n)
    ! Each start moves up to the next as its row fills, and then goes back
    do k = 1, m
        i = row(k) + 1
        start(i) = start(i) + 1
        sorted(start(i)) = col(k)
    end do
    do i = n, 2, -1
        start(i) = start(i-1)
    end do
    start(1) = 0
end subroutine us_rows


! Bring together the copies of each face, one from each cell on it, where side s of
! cell c is copy s + ns*c, counting from zero. Copies come out in the order of their
! least three nodes, the first the row and the others the key. n_face counts the
! faces with one copy, with two and with more, and bad is a copy of the first of
! those with more.
subroutine us_sort_faces(i_cell, corner, start, fill, order, key, n_face, bad, &
        n, nn, nc, nv, ns, m)
    implicit none
    integer, intent(in) :: n, nn, nc, nv, ns, m
    integer, intent(in) :: i_cell(nn, nc), corner(nv, ns)
    integer, intent(inout) :: start(n+1), fill(n), order(m), key(2, m)
    integer, intent(out) :: n_face(3), bad
    integer :: c, s, i, k, v, w, a1, a2, a3, copies
    start = 0
    do c = 1, nc
        do s = 1, ns
            a1 = i_cell(corner(1, s) + 1, c)
            do v = 2, nv
                a1 = min(a1, i_cell(corner(v, s) + 1, c))
            end do
            start(a1+2) = start(a1+2) + 1
        end do
    end do
    call row_starts(start, n)
    fill = 0
    do c = 1, nc
        do s = 1, ns
            a1 = huge(1)
            a2 = a1
            a3 = a1
            do v = 1, nv
                w = i_cell(corner(v, s) + 1, c)
                if (w < a1) then
                    a3 = a2
                    a2 = a1
                    a1 = w
                else if (w < a2) then
                    a3 = a2
                    a2 = w
                else if (w < a3) then
                    a3 = w
                end if
            end do
            i = a1 + 1
            k = start(i) + fill(i)
            fill(i) = fill(i) + 1
            do while (k > start(i))
                if (key(1, k) < a2) exit
                if (key(1, k) == a2 .and. key(2, k) <= a3) exit
                key(1, k+1) = key(1, k)
                key(2, k+1) = key(2, k)
                order(k+1) = order(k)
                k = k - 1
            end do
            key(1, k+1) = a2
            key(2, k+1) = a3
            order(k+1) = s - 1 + ns*(c - 1)
        end do
    end do
    n_face = 0
    bad = -1
    do i = 1, n
        k = start(i) + 1
        do while (k <= start(i+1))
            copies = 1
            do while (k + copies <= start(i+1))
                if (key(1, k+copies) /= key(1, k)) exit
                if (key(2, k+copies) /= key(2, k)) exit
                copies = copies + 1
            end do
            if (copies > 2 .and. bad < 0) bad = order(k)
            n_face(min(copies, 3)) = n_face(min(copies, 3)) + 1
            k = k + copies
        end do
    end do
end subroutine us_sort_faces


! The faces from what us_sort_faces leaves, those between two cells first
subroutine us_match_faces(i_cell, corner, start, order, key, n_two, i_face, &
        i_face_cell, n, nn, nc, nv, ns, m, nf)
    implicit none
    integer, intent(in) :: n, nn, nc, nv, ns, m, nf, n_two
    integer, intent(in) :: i_cell(nn, nc), corner(nv, ns)
    integer, intent(in) :: start(n+1), order(m), key(2, m)
    integer, intent(inout) :: i_face(nv, nf), i_face_cell(2, nf)
    integer :: i, k, f, v, c, s, one, two
    logical :: same
    two = 0
    one = n_two
    do i = 1, n
        k = start(i) + 1
        do while (k <= start(i+1))
            same = .false.
            if (k < start(i+1)) then
                same = key(1, k+1) == key(1, k) .and. key(2, k+1) == key(2, k)
            end if
            c = order(k) / ns
            s = order(k) - ns*c
            if (same) then
                two = two + 1
                f = two
                i_face_cell(2, f) = order(k+1) / ns
                k = k + 2
            else
                one = one + 1
                f = one
                i_face_cell(2, f) = -1
                k = k + 1
            end if
            i_face_cell(1, f) = c
            do v = 1, nv
                i_face(v, f) = i_cell(corner(v, s+1) + 1, c+1)
            end do
        end do
    end do
end subroutine us_match_faces


! Faces of each cell: those it is the first cell of and then the others. Every cell
! must have ns of them.
subroutine us_cell_faces(i_face_cell, n_two, i_cell_face, fill, ns, nc, nf)
    implicit none
    integer, intent(in) :: ns, nc, nf, n_two
    integer, intent(in) :: i_face_cell(2, nf)
    integer, intent(inout) :: i_cell_face(ns, nc), fill(nc)
    integer :: f, c
    fill = 0
    do f = 1, nf
        c = i_face_cell(1, f) + 1
        fill(c) = fill(c) + 1
        i_cell_face(fill(c), c) = -f
    end do
    do f = 1, n_two
        c = i_face_cell(2, f) + 1
        fill(c) = fill(c) + 1
        i_cell_face(fill(c), c) = f
    end do
end subroutine us_cell_faces


! Nodes of each cell, ascending, from its faces. n_bad counts the cells whose faces
! do not share nn nodes, three faces to a node.
subroutine us_cell_nodes(i_face, i_cell_face, i_cell_node, n_bad, nv, nf, ns, nc, nn)
    implicit none
    integer, intent(in) :: nv, nf, ns, nc, nn
    integer, intent(in) :: i_face(nv, nf), i_cell_face(ns, nc)
    integer, intent(inout) :: i_cell_node(nn, nc)
    integer, intent(out) :: n_bad
    integer :: c, s, v, k, f, w, found, times(nn)
    logical :: ok
    n_bad = 0
    do c = 1, nc
        found = 0
        ok = .true.
        do s = 1, ns
            f = abs(i_cell_face(s, c))
            corners: do v = 1, nv
                w = i_face(v, f)
                do k = 1, found
                    if (i_cell_node(k, c) == w) then
                        times(k) = times(k) + 1
                        cycle corners
                    end if
                end do
                if (found == nn) then
                    ok = .false.
                    cycle corners
                end if
                ! Put it in its place among those so far
                k = found
                do while (k > 0)
                    if (i_cell_node(k, c) < w) exit
                    i_cell_node(k+1, c) = i_cell_node(k, c)
                    times(k+1) = times(k)
                    k = k - 1
                end do
                i_cell_node(k+1, c) = w
                times(k+1) = 1
                found = found + 1
            end do corners
        end do
        do k = 1, found
            ok = ok .and. times(k) == 3
        end do
        if (.not. ok .or. found /= nn) n_bad = n_bad + 1
    end do
end subroutine us_cell_nodes


! Area vector of a triangle or quadrilateral in x, r and r*theta, with theta from its
! mean over the corners: see ember.block._get_da_poly. Also the mean position.
subroutine face_area(xrt, i, dA, centre, nv, n)
    implicit none
    integer, intent(in) :: nv, n
    real, intent(in) :: xrt(3, n)
    integer, intent(in) :: i(nv)
    double precision, intent(out) :: dA(3), centre(3)
    double precision :: y(3, 4), a(3), b(3)
    integer :: v
    do v = 1, nv
        y(:, v) = xrt(:, i(v) + 1)
    end do
    if (nv == 3) y(:, 4) = y(:, 1)
    centre = y(:, 1) + y(:, 2) + y(:, 3)
    if (nv == 4) centre = centre + y(:, 4)
    centre = centre / nv
    do v = 1, 4
        y(3, v) = y(2, v) * (y(3, v) - centre(3))
    end do
    a = y(:, 3) - y(:, 1)
    b = y(:, 4) - y(:, 2)
    dA(1) = 0.5d0 * (b(2)*a(3) - b(3)*a(2))
    dA(2) = 0.5d0 * (b(3)*a(1) - b(1)*a(3))
    dA(3) = 0.5d0 * (b(1)*a(2) - b(2)*a(1))
end subroutine face_area


! Turn over any face whose area points into its first cell
subroutine us_orient(xrt, i_cell_node, i_face_cell, i_face, n, nn, nc, nv, nf)
    implicit none
    integer, intent(in) :: n, nn, nc, nv, nf
    real, intent(in) :: xrt(3, n)
    integer, intent(in) :: i_cell_node(nn, nc), i_face_cell(2, nf)
    integer, intent(inout) :: i_face(nv, nf)
    double precision :: dA(3), centre(3), cell(3)
    integer :: f, k, c, w
    do f = 1, nf
        call face_area(xrt, i_face(1, f), dA, centre, nv, n)
        c = i_face_cell(1, f) + 1
        cell = 0d0
        do k = 1, nn
            cell = cell + xrt(:, i_cell_node(k, c) + 1)
        end do
        cell = centre - cell/nn
        if (dA(1)*cell(1) + dA(2)*cell(2) + dA(3)*cell(3)*centre(2) < 0d0) then
            do k = 1, nv/2
                w = i_face(k, f)
                i_face(k, f) = i_face(nv+1-k, f)
                i_face(nv+1-k, f) = w
            end do
        end if
    end do
end subroutine us_orient


! Area vector of every face
subroutine us_face_area(xrt, i_face, dA, n, nv, nf)
    implicit none
    integer, intent(in) :: n, nv, nf
    real, intent(in) :: xrt(3, n)
    integer, intent(in) :: i_face(nv, nf)
    real, intent(inout) :: dA(3, nf)
    double precision :: area(3), centre(3)
    integer :: f
    do f = 1, nf
        call face_area(xrt, i_face(1, f), area, centre, nv, n)
        dA(:, f) = real(area)
    end do
end subroutine us_face_area


! Volume of every cell by the divergence theorem, with the area of a face about its
! own mean angle and the position about the cell's
subroutine us_cell_volume(xrt, i_face, i_cell_face, vol, n, nv, nf, ns, nc)
    implicit none
    integer, intent(in) :: n, nv, nf, ns, nc
    real, intent(in) :: xrt(3, n)
    integer, intent(in) :: i_face(nv, nf), i_cell_face(ns, nc)
    real, intent(inout) :: vol(nc)
    double precision :: dA(3, 6), centre(3, 6), t, rt, r, total
    integer :: c, s, v, f, i
    do c = 1, nc
        t = 0d0
        do s = 1, ns
            f = abs(i_cell_face(s, c))
            call face_area(xrt, i_face(1, f), dA(1, s), centre(1, s), nv, n)
            t = t + centre(3, s)/ns
        end do
        total = 0d0
        do s = 1, ns
            f = abs(i_cell_face(s, c))
            rt = 0d0
            do v = 1, nv
                i = i_face(v, f) + 1
                r = xrt(2, i)
                rt = rt + r*(xrt(3, i) - t)
            end do
            total = total - sign(1, i_cell_face(s, c)) * (centre(1, s)*dA(1, s) &
                + 0.5d0*centre(2, s)*dA(2, s) + rt/nv*dA(3, s))
        end do
        vol(c) = real(total / 3d0)
    end do
end subroutine us_cell_volume


! Nodes above each that are joined to it by the side of a face, ascending, with room
! in upper for every side of every face. They are packed to the front of it.
subroutine us_edges(i_face, start, fill, upper, n, nv, nf, m)
    implicit none
    integer, intent(in) :: n, nv, nf, m
    integer, intent(in) :: i_face(nv, nf)
    integer, intent(inout) :: start(n+1), fill(n), upper(m)
    integer :: f, v, a, b, i, k, l, last
    start = 0
    do f = 1, nf
        do v = 1, nv
            i = min(i_face(v, f), i_face(mod(v, nv) + 1, f))
            start(i+2) = start(i+2) + 1
        end do
    end do
    call row_starts(start, n)
    fill = 0
    do f = 1, nf
        sides: do v = 1, nv
            a = i_face(v, f)
            b = i_face(mod(v, nv) + 1, f)
            i = min(a, b) + 1
            b = max(a, b)
            last = start(i) + fill(i)
            k = last
            do while (k > start(i))
                if (upper(k) == b) cycle sides
                if (upper(k) < b) exit
                k = k - 1
            end do
            do l = last, k + 1, -1
                upper(l+1) = upper(l)
            end do
            upper(k+1) = b
            fill(i) = fill(i) + 1
        end do sides
    end do
    last = 0
    do i = 1, n
        k = start(i)
        start(i) = last
        do l = 1, fill(i)
            upper(last+l) = upper(k+l)
        end do
        last = last + fill(i)
    end do
    start(n+1) = last
end subroutine us_edges


! All the nodes joined to each, ascending, from those above it
subroutine us_both_ways(start_upper, upper, start, fill, i_other, n, ne, m)
    implicit none
    integer, intent(in) :: n, ne, m
    integer, intent(in) :: start_upper(n+1), upper(ne)
    integer, intent(inout) :: start(n+1), fill(n), i_other(m)
    integer :: i, j, k
    do i = 1, n
        start(i+1) = start_upper(i+1) - start_upper(i)
    end do
    do k = 1, ne
        start(upper(k)+2) = start(upper(k)+2) + 1
    end do
    call row_starts(start, n)
    ! Going up through the nodes, those below one are all in before those above it
    fill = 0
    do i = 1, n
        do k = start_upper(i) + 1, start_upper(i+1)
            j = upper(k) + 1
            fill(i) = fill(i) + 1
            i_other(start(i) + fill(i)) = j - 1
            fill(j) = fill(j) + 1
            i_other(start(j) + fill(j)) = i - 1
        end do
    end do
end subroutine us_both_ways


! Neighbours of each node in the filter, as us_smooth takes them. First those that are
! on every patch the node is on, on having a bit for each. Then, for each patch it is
! on, a pair of nodes: that most nearly straight off the patch, and that most nearly
! straight on from there, both on all the other patches of the node. The last of
! start_row numbers the nodes that have pairs, from 0, and is -1 for others.
! Entries start_on(i)+1 to start_on(i+1) of bit_on and normal_on are the patches that
! node i is on, and the normals out of the volume there.
subroutine us_smooth_rows(start, i_other, on, start_on, bit_on, normal_on, xrt, &
        start_row, row, n, m, n_on, n_row)
    implicit none
    integer, intent(in) :: n, m, n_on, n_row
    integer, intent(in) :: start(n+1), i_other(m), start_on(n+1), bit_on(n_on)
    integer(8), intent(in) :: on(n)
    real, intent(in) :: normal_on(3, n_on), xrt(3, n)
    integer, intent(inout) :: start_row(4, n), row(n_row)
    integer(8) :: others
    integer :: i, k, p, last, next, beyond, n_pair
    real :: d(3)
    last = 0
    n_pair = 0
    do i = 1, n
        start_row(1, i) = last
        do k = start(i) + 1, start(i+1)
            if (iand(on(i), not(on(i_other(k)+1))) /= 0) cycle
            last = last + 1
            row(last) = i_other(k)
        end do
        start_row(2, i) = last
        do p = start_on(i) + 1, start_on(i+1)
            others = ibclr(on(i), bit_on(p))
            next = straight(i, -normal_on(:, p), others, bit_on(p))
            if (next == 0) cycle
            d = step(i, next)
            beyond = straight(next, d, others, -1)
            if (beyond == 0) cycle
            row(last+1) = next - 1
            row(last+2) = beyond - 1
            last = last + 2
        end do
        start_row(3, i) = last
        start_row(4, i) = -1
        if (start_row(3, i) == start_row(2, i)) cycle
        start_row(4, i) = n_pair
        n_pair = n_pair + 1
    end do

contains

    ! From one node to another, in length
    function step(a, b) result(d)
        integer, intent(in) :: a, b
        real :: d(3)
        d = xrt(:, b) - xrt(:, a)
        d(3) = d(3) * 0.5e0 * (xrt(2, a) + xrt(2, b))
    end function step

    ! Neighbour of node a nearest to a direction, on some patches and off another
    function straight(a, direction, patches, bit_off) result(best)
        integer, intent(in) :: a, bit_off
        real, intent(in) :: direction(3)
        integer(8), intent(in) :: patches
        integer :: best, k, b
        real :: d(3), along, most
        best = 0
        most = 0e0
        do k = start(a) + 1, start(a+1)
            b = i_other(k) + 1
            if (iand(patches, not(on(b))) /= 0) cycle
            if (bit_off >= 0) then
                if (btest(on(b), bit_off)) cycle
            end if
            d = step(a, b)
            along = sum(d * direction) / max(sqrt(sum(d*d)), tiny(1e0))
            if (along <= most) cycle
            most = along
            best = b
        end do
    end function straight
end subroutine us_smooth_rows


! What us_timestep_tet needs of the areas S of the edges at each node, i_node being the
! lower end and i_other the upper, and of the boundary faces i_face of area dA. An
! edge counts at both ends, and a corner of a boundary face for 4/3 of its area.
! With T the sum of S S / |S| times its trace, the metric is its diagonal, twice what
! is off it, and the root of its largest eigenvalue.
subroutine us_edge_metric(i_node, i_other, S, i_face, dA, metric, n, ne, nb)
    implicit none
    integer, intent(in) :: n, ne, nb
    integer, intent(in) :: i_node(ne), i_other(ne), i_face(3, nb)
    real, intent(in) :: S(4, ne), dA(3, nb)
    real, intent(inout) :: metric(8, n)
    real :: t(6), q, p, d(3), det
    integer :: k, v, i
    metric = 0e0
    do k = 1, ne
        call outer(S(1, k), 1e0, t)
        metric(1:6, i_node(k)+1) = metric(1:6, i_node(k)+1) + t
        metric(1:6, i_other(k)+1) = metric(1:6, i_other(k)+1) + t
    end do
    do k = 1, nb
        call outer(dA(1, k), 4e0/3e0, t)
        do v = 1, 3
            i = i_face(v, k) + 1
            metric(1:6, i) = metric(1:6, i) + t
        end do
    end do
    do i = 1, n
        t = metric(1:6, i) * (metric(1, i) + metric(2, i) + metric(3, i))
        q = (t(1) + t(2) + t(3)) / 3e0
        ! Largest root of the cubic, scaled by the trace so as not to underflow
        d = t(1:3)/q - 1e0
        metric(1:3, i) = t(1:3)
        metric(4:6, i) = 2e0 * t(4:6)
        t(4:6) = t(4:6) / q
        p = sqrt((sum(d**2) + 2e0*sum(t(4:6)**2)) / 6e0)
        det = d(1)*(d(2)*d(3) - t(6)**2) - t(4)*(t(4)*d(3) - t(6)*t(5)) &
            + t(5)*(t(4)*t(6) - d(2)*t(5))
        if (p > 0e0) det = det / (2e0*p**3)
        det = max(-1e0, min(1e0, det))
        metric(7, i) = sqrt(q * (1e0 + 2e0*p*cos(acos(det)/3e0)))
    end do
end subroutine us_edge_metric


! S S / |S| times a factor: the diagonal, then xr, xt and rt
subroutine outer(S, factor, t)
    implicit none
    real, intent(in) :: S(3), factor
    real, intent(out) :: t(6)
    real :: f
    f = factor / max(sqrt(S(1)**2 + S(2)**2 + S(3)**2), tiny(1e0))
    t(1) = f*S(1)*S(1)
    t(2) = f*S(2)*S(2)
    t(3) = f*S(3)*S(3)
    t(4) = f*S(1)*S(2)
    t(5) = f*S(1)*S(3)
    t(6) = f*S(2)*S(3)
end subroutine outer


! Which groups are next to which, ascending: those with nodes joined to nodes of the
! other. first and member are the nodes of each group in compressed rows.
subroutine us_group_rows(start, i_other, i_group, first, member, mark, start_group, &
        other_group, n, m, ng)
    implicit none
    integer, intent(in) :: n, m, ng
    integer, intent(in) :: start(n+1), i_other(m), i_group(n)
    integer, intent(in) :: first(ng+1), member(n)
    integer, intent(inout) :: mark(ng), start_group(ng+1), other_group(m)
    integer :: g, h, i, k, l, p, last
    mark = 0
    last = 0
    start_group(1) = 0
    do g = 1, ng
        mark(g) = g
        do l = first(g) + 1, first(g+1)
            i = member(l) + 1
            do k = start(i) + 1, start(i+1)
                h = i_group(i_other(k) + 1) + 1
                if (mark(h) == g) cycle
                mark(h) = g
                p = last
                do while (p > start_group(g))
                    if (other_group(p) < h - 1) exit
                    other_group(p+1) = other_group(p)
                    p = p - 1
                end do
                other_group(p+1) = h - 1
                last = last + 1
            end do
        end do
        start_group(g+1) = last
    end do
end subroutine us_group_rows
