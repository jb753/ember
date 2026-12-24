! Kernels of the unstructured solver, ember.unstructured_solver.
!
! Layout. Everything indexed by node, face or cell is reached through an index
! list, so the components of one item sit together and not those of its
! neighbours in the list. A state is x(8, n), with the five conserved variables
! in their usual order and then three zeros, and each kernel works on one item
! at a time in vectors of eight, or of four for a flux. The arrays should be
! aligned to 32 bytes, and the zeros must stay zero: they are carried through the
! arithmetic with the rest, where junk would raise floating-point assists.
!
! Loops over the components of an item are marked `omp simd`, and those over a
! list `novector`. Left alone GCC packs items together with shuffles and stores
! them at one width to read back at another, which stalls: march_range took 170 ns
! a node that way. Fluxes over an edge took 80 ns a node per stage written out
! in scalars and 45 as here, the same kernel in intrinsics taking 39.
!
! In edge_range and march_range the components have one loop between other loops,
! not two in a row. -floop-nest-optimize takes two and turns them back into
! scalars, in a section marked cold: 80 ns for edge_range and 45 for march_range,
! against 45 and 9. The other kernels are no worse for it. After any change, time
! them in the real build (tools/run_unstructured_duct.py).
!
! Indices of nodes, faces and cells come from numpy and count from zero. The
! exception is i_cell_face, which counts from one so that its sign can say
! which way the face points: positive into the cell, negative out of it.
!
! Fluxes. q(8, n) holds Vx, Vr, r*Vt, ho and then rho*Vx, rho*Vr,
! rho*(Vt/r - Omega), P - P_offset, and an area S(4) its x and r parts, r times its
! theta part, and Omega times that. With m = mf . S the mass flow, the flow of
! the rest is m*(Vx, Vr, r*Vt, ho) + (P - P_offset)*S.
!
! Residuals are summed over the cells round each node, the time step having been
! divided by their number. On hexahedra that is a loop over faces, one over
! cells and one over nodes. On tetrahedra the flow through every face inside the
! mesh cancels from the sum but for that the average over a face leaves out the
! node opposite, and what is left is a flux along each edge: see
! docs/dev/unstructured_tets.md.
!
! Threads. Kernels gather, each item written by the thread that has it, but for
! edge_range. That adds to both ends of an edge, so the nodes are cut into parts,
! one to a thread, and the edges between parts are listed for each apart.
!
! Each kernel hands ranges of items to a noinline helper, for the reason given
! in omp_pool.f90.
module unstructured_helpers
    implicit none
    private
    public :: primitive_range, pack_range, edge_range, cut_range, boundary_range
    public :: face_range, wall_face_range, cell_range, node_sum_range
    public :: cell_step_range, node_step_range
    public :: march_range, second_diff_range, fourth_diff_range
    public :: US_CHUNK, US_OMP_MIN

    ! Items handed to a thread at once, and the fewest worth threading
    integer, parameter :: US_CHUNK = 4096
    integer, parameter :: US_OMP_MIN = 32768

contains

    ! Density and internal energy, for the equation of state
    subroutine primitive_range(cons, r, rho, u, i0, i1, n)
        implicit none
        !GCC$ ATTRIBUTES noinline :: primitive_range
        integer, intent(in) :: i0, i1, n
        real, intent(in) :: cons(8, n), r(n)
        real, intent(inout) :: rho(n), u(n)
        integer :: i
        real :: Vx, Vr, Vt
        do i = i0, i1
            rho(i) = cons(1, i)
            Vx = cons(2, i) / cons(1, i)
            Vr = cons(3, i) / cons(1, i)
            Vt = cons(4, i) / cons(1, i) / r(i)
            u(i) = cons(5, i) / cons(1, i) - 0.5e0 * (Vx*Vx + Vr*Vr + Vt*Vt)
        end do
    end subroutine primitive_range

    ! What the fluxes average, in the order given above, and the polar source of
    ! radial momentum. K is what the pressure terms of the residual leave of a
    ! uniform unit pressure, less its sign, so that uniform pressure balances.
    subroutine pack_range(cons, r, P, K, P_offset, Omega, q, source, i0, i1, n)
        implicit none
        !GCC$ ATTRIBUTES noinline :: pack_range
        integer, intent(in) :: i0, i1, n
        real, intent(in) :: cons(8, n), r(n), P(n), K(n), P_offset, Omega
        real, intent(inout) :: q(8, n), source(n)
        integer :: i
        real :: rho_inv, rVt, rhoVt_r
        do i = i0, i1
            rho_inv = 1e0 / cons(1, i)
            q(1, i) = cons(2, i) * rho_inv
            q(2, i) = cons(3, i) * rho_inv
            rVt = cons(4, i) * rho_inv
            rhoVt_r = cons(4, i) / (r(i) * r(i))
            q(3, i) = rVt
            q(4, i) = (cons(5, i) + P(i)) * rho_inv
            q(5, i) = cons(2, i)
            q(6, i) = cons(3, i)
            q(7, i) = rhoVt_r - Omega * cons(1, i)
            q(8, i) = P(i) - P_offset
            source(i) = K(i) * (q(8, i) + rVt * rhoVt_r)
        end do
    end subroutine pack_range

    ! Nodal residuals from the edges within a part, nodes i0 to i1, and the
    ! source, starting from zero. Row i holds the edges from i to nodes above it, with the area
    ! out of the other end.
    subroutine edge_range(q, source, start, i_other, S, resid, i0, i1, n, ne)
        implicit none
        !GCC$ ATTRIBUTES noinline :: edge_range
        integer, intent(in) :: i0, i1, n, ne
        integer, intent(in) :: start(n+1), i_other(ne)
        real, intent(in) :: q(8, n), source(n), S(4, ne)
        real, intent(inout) :: resid(8, n)
        integer :: i, j, k, m
        real :: mdot, w, P, f, total(4), total_mass
        do i = i0, i1
            do m = 1, 8
                resid(m, i) = 0e0
            end do
        end do
        !GCC$ novector
        do i = i0, i1
            total = 0e0
            total_mass = 0e0
            !GCC$ novector
            do k = start(i) + 1, start(i+1)
                j = i_other(k) + 1
                mdot = (q(5, i) + q(5, j)) * S(1, k) &
                     + (q(6, i) + q(6, j)) * S(2, k) &
                     + (q(7, i) + q(7, j)) * S(3, k)
                w = 0.5e0 * mdot
                P = q(8, i) + q(8, j)
                !$omp simd private(f)
                do m = 1, 4
                    f = w * (q(m, i) + q(m, j)) + P * S(m, k)
                    total(m) = total(m) + f
                    resid(m+1, j) = resid(m+1, j) - f
                end do
                total_mass = total_mass + mdot
                resid(1, j) = resid(1, j) - mdot
            end do
            !$omp simd
            do m = 1, 4
                resid(m+1, i) = resid(m+1, i) + total(m)
            end do
            resid(1, i) = resid(1, i) + total_mass
            resid(3, i) = resid(3, i) + source(i)
        end do
    end subroutine edge_range

    ! The same for edges to another part, written at the first end only
    subroutine cut_range(q, i_cut, S, resid, k0, k1, n, nk)
        implicit none
        !GCC$ ATTRIBUTES noinline :: cut_range
        integer, intent(in) :: k0, k1, n, nk
        integer, intent(in) :: i_cut(2, nk)
        real, intent(in) :: q(8, n), S(4, nk)
        real, intent(inout) :: resid(8, n)
        integer :: i, j, k, m
        real :: mdot, w, P
        !GCC$ novector
        do k = k0, k1
            i = i_cut(1, k) + 1
            j = i_cut(2, k) + 1
            mdot = (q(5, i) + q(5, j)) * S(1, k) &
                 + (q(6, i) + q(6, j)) * S(2, k) &
                 + (q(7, i) + q(7, j)) * S(3, k)
            w = 0.5e0 * mdot
            P = q(8, i) + q(8, j)
            !$omp simd
            do m = 1, 4
                resid(m+1, i) = resid(m+1, i) + (w * (q(m, i) + q(m, j)) + P * S(m, k))
            end do
            resid(1, i) = resid(1, i) + mdot
        end do
    end subroutine cut_range

    ! Flow out through the boundary, once for each node of each face, that node
    ! first in i_corner. The weights 1, 1/6, 1/6 are what the sum over cells
    ! leaves, and add to 4/3. No mass crosses if is_open is zero.
    subroutine boundary_range(q, i_corner, S, is_open, resid, k0, k1, n, nk)
        implicit none
        !GCC$ ATTRIBUTES noinline :: boundary_range
        integer, intent(in) :: k0, k1, n, nk
        integer, intent(in) :: i_corner(3, nk)
        real, intent(in) :: q(8, n), S(4, nk), is_open(nk)
        real, intent(inout) :: resid(8, n)
        real, parameter :: sixth = 1e0 / 6e0
        integer :: i, i2, i3, k, m
        real :: mdot, w, P, a(8)
        !GCC$ novector
        do k = k0, k1
            i = i_corner(1, k) + 1
            i2 = i_corner(2, k) + 1
            i3 = i_corner(3, k) + 1
            !$omp simd
            do m = 1, 8
                a(m) = q(m, i) + sixth * (q(m, i2) + q(m, i3))
            end do
            mdot = is_open(k) * (a(5) * S(1, k) + a(6) * S(2, k) + a(7) * S(3, k))
            w = 0.75e0 * mdot
            P = a(8)
            !$omp simd
            do m = 1, 4
                resid(m+1, i) = resid(m+1, i) - (w * a(m) + P * S(m, k))
            end do
            resid(1, i) = resid(1, i) - mdot
        end do
    end subroutine boundary_range

    ! Flow through each quadrilateral face, in the direction of its area
    subroutine face_range(q, i_face, S, flow, f0, f1, n, nf)
        implicit none
        !GCC$ ATTRIBUTES noinline :: face_range
        integer, intent(in) :: f0, f1, n, nf
        integer, intent(in) :: i_face(4, nf)
        real, intent(in) :: q(8, n), S(4, nf)
        real, intent(inout) :: flow(8, nf)
        integer :: f, m, i1, i2, i3, i4
        real :: mdot, w, P
        !GCC$ novector
        do f = f0, f1
            i1 = i_face(1, f) + 1
            i2 = i_face(2, f) + 1
            i3 = i_face(3, f) + 1
            i4 = i_face(4, f) + 1
            mdot = 0.25e0 * ( &
                (q(5, i1) + q(5, i2) + q(5, i3) + q(5, i4)) * S(1, f) &
              + (q(6, i1) + q(6, i2) + q(6, i3) + q(6, i4)) * S(2, f) &
              + (q(7, i1) + q(7, i2) + q(7, i3) + q(7, i4)) * S(3, f))
            w = 0.25e0 * mdot
            P = 0.25e0 * (q(8, i1) + q(8, i2) + q(8, i3) + q(8, i4))
            !$omp simd
            do m = 1, 4
                flow(m+1, f) = w * (q(m, i1) + q(m, i2) + q(m, i3) + q(m, i4)) &
                             + P * S(m, f)
            end do
            flow(1, f) = mdot
        end do
    end subroutine face_range

    ! Flow through each wall face, over what face_range left there: no mass,
    ! and so only the pressure terms
    subroutine wall_face_range(q, i_face, S, i_wall, flow, w0, w1, n, nf, nw)
        implicit none
        !GCC$ ATTRIBUTES noinline :: wall_face_range
        integer, intent(in) :: w0, w1, n, nf, nw
        integer, intent(in) :: i_face(4, nf), i_wall(nw)
        real, intent(in) :: q(8, n), S(4, nf)
        real, intent(inout) :: flow(8, nf)
        integer :: w, f, m
        real :: P
        !GCC$ novector
        do w = w0, w1
            f = i_wall(w) + 1
            P = 0.25e0 * (q(8, i_face(1, f) + 1) + q(8, i_face(2, f) + 1) &
                        + q(8, i_face(3, f) + 1) + q(8, i_face(4, f) + 1))
            flow(1, f) = 0e0
            !$omp simd
            do m = 1, 4
                flow(m+1, f) = P * S(m, f)
            end do
        end do
    end subroutine wall_face_range

    ! Net flow into each hexahedral cell
    subroutine cell_range(flow, i_cell_face, resid, c0, c1, nf, nc)
        implicit none
        !GCC$ ATTRIBUTES noinline :: cell_range
        integer, intent(in) :: c0, c1, nf, nc
        integer, intent(in) :: i_cell_face(6, nc)
        real, intent(in) :: flow(8, nf)
        real, intent(inout) :: resid(8, nc)
        integer :: c, i, f, m
        real :: total(8), way
        !GCC$ novector
        do c = c0, c1
            total = 0e0
            !GCC$ novector
            do i = 1, 6
                f = abs(i_cell_face(i, c))
                way = real(sign(1, i_cell_face(i, c)))
                !$omp simd
                do m = 1, 8
                    total(m) = total(m) + way * flow(m, f)
                end do
            end do
            !$omp simd
            do m = 1, 8
                resid(m, c) = total(m)
            end do
        end do
    end subroutine cell_range

    ! Nodal residuals from those of the cells round each node, and the source
    subroutine node_sum_range(resid_cell, source, start, i_cell, resid, i0, i1, &
            n, nc, nnc)
        implicit none
        !GCC$ ATTRIBUTES noinline :: node_sum_range
        integer, intent(in) :: i0, i1, n, nc, nnc
        integer, intent(in) :: start(n+1), i_cell(nnc)
        real, intent(in) :: resid_cell(8, nc), source(n)
        real, intent(inout) :: resid(8, n)
        integer :: i, k, c, m
        real :: t(8)
        !GCC$ novector
        do i = i0, i1
            t = 0e0
            !GCC$ novector
            do k = start(i) + 1, start(i+1)
                c = i_cell(k) + 1
                !$omp simd
                do m = 1, 8
                    t(m) = t(m) + resid_cell(m, c)
                end do
            end do
            !$omp simd
            do m = 1, 8
                resid(m, i) = t(m)
            end do
            resid(3, i) = resid(3, i) + source(i)
        end do
    end subroutine node_sum_range

    ! Time step over volume of each cell, from the largest spectral radius over
    ! its faces, with the mean velocity and speed of sound of its nodes
    subroutine cell_step_range(q, r, a, Omega, S, area, i_cell_node, i_cell_face, &
            dt_cell, c0, c1, n, nf, nc, nkn, nkf)
        implicit none
        !GCC$ ATTRIBUTES noinline :: cell_step_range
        integer, intent(in) :: c0, c1, n, nf, nc, nkn, nkf
        integer, intent(in) :: i_cell_node(nkn, nc), i_cell_face(nkf, nc)
        real, intent(in) :: q(8, n), r(n), a(n), Omega, S(4, nf), area(nf)
        real, intent(inout) :: dt_cell(nc)
        integer :: c, i, j, m, f
        real :: V(4), a_c, r_c, w, W_c, lam
        w = 1e0 / real(nkn)
        !GCC$ novector
        do c = c0, c1
            V = 0e0
            a_c = 0e0
            r_c = 0e0
            !GCC$ novector
            do i = 1, nkn
                j = i_cell_node(i, c) + 1
                !$omp simd
                do m = 1, 4
                    V(m) = V(m) + q(m, j)
                end do
                a_c = a_c + a(j)
                r_c = r_c + r(j)
            end do
            a_c = w * a_c
            r_c = w * r_c
            ! Angular velocity of the flow past the mesh
            W_c = w * V(3) / (r_c * r_c) - Omega
            lam = 0e0
            !GCC$ novector
            do i = 1, nkf
                f = abs(i_cell_face(i, c))
                lam = max(lam, a_c * area(f) &
                    + abs(w * (V(1) * S(1, f) + V(2) * S(2, f)) + W_c * S(3, f)))
            end do
            dt_cell(c) = 1e0 / lam
        end do
    end subroutine cell_step_range

    ! Least time step over volume of the cells round each node, over their number
    subroutine node_step_range(dt_cell, start, i_cell, dt_node, i0, i1, n, nc, nnc)
        implicit none
        !GCC$ ATTRIBUTES noinline :: node_step_range
        integer, intent(in) :: i0, i1, n, nc, nnc
        integer, intent(in) :: start(n+1), i_cell(nnc)
        real, intent(in) :: dt_cell(nc)
        real, intent(inout) :: dt_node(n)
        integer :: i, k
        real :: dt
        !GCC$ novector
        do i = i0, i1
            dt = huge(dt)
            !GCC$ novector
            do k = start(i) + 1, start(i+1)
                dt = min(dt, dt_cell(i_cell(k) + 1))
            end do
            dt_node(i) = dt / real(start(i+1) - start(i))
        end do
    end subroutine node_step_range

    ! Advance from cons0 by scale*dt*((1 + lag)*resid - lag*rprev), limited by
    ! the reciprocal means rmean, and sum the size of the unlimited change
    subroutine march_range(cons, cons0, resid, rprev, dt_node, scale, lag, rmean, &
            sum_abs, i0, i1, n)
        implicit none
        !GCC$ ATTRIBUTES noinline :: march_range
        integer, intent(in) :: i0, i1, n
        real, intent(in) :: cons0(8, n), resid(8, n), rprev(8, n), dt_node(n)
        real, intent(in) :: scale, lag, rmean(8)
        real, intent(inout) :: cons(8, n), sum_abs(8)
        integer :: i, m
        real :: d(8), total(8), w, dt, lag1
        total = 0e0
        lag1 = 1e0 + lag
        !GCC$ novector
        do i = i0, i1
            dt = scale * dt_node(i)
            !$omp simd
            do m = 1, 8
                d(m) = dt * (lag1 * resid(m, i) - lag * rprev(m, i))
            end do
            w = max(abs(d(1)) * rmean(1), abs(d(2)) * rmean(2), abs(d(3)) * rmean(3), &
                    abs(d(4)) * rmean(4), abs(d(5)) * rmean(5))
            w = 1e0 / (1e0 + w)
            !$omp simd
            do m = 1, 8
                total(m) = total(m) + abs(d(m))
                cons(m, i) = cons0(m, i) + w * d(m)
            end do
        end do
        do m = 1, 8
            sum_abs(m) = sum_abs(m) + total(m)
        end do
    end subroutine march_range

    ! First pass of the filter. With L x the mean over the neighbours that count
    ! less the value here, store in g the part of the fourth-order term that
    ! goes to each of those neighbours, and in filt all but what this node
    ! will take from others.
    subroutine second_diff_range(x, start, i_node, n_free, sf2, sf4, g, filt, &
            i0, i1, n, nnn)
        implicit none
        !GCC$ ATTRIBUTES noinline :: second_diff_range
        integer, intent(in) :: i0, i1, n, nnn
        integer, intent(in) :: start(4, n), i_node(nnn), n_free(n)
        real, intent(in) :: x(8, n), sf2, sf4
        real, intent(inout) :: g(8, n), filt(8, n)
        integer :: i, j, k, m, count
        real :: t(8), d, w, wg, wf
        !GCC$ novector
        do i = i0, i1
            count = start(3, i) - start(1, i)
            t = 0e0
            !GCC$ novector
            do k = start(1, i) + 1, start(3, i)
                j = i_node(k) + 1
                !$omp simd
                do m = 1, 8
                    t(m) = t(m) + x(m, j)
                end do
            end do
            w = 1e0 / real(max(count, 1))
            d = real(n_free(i))
            if (count == 0) d = 0e0
            wg = sf4 * d * d * w / 1.5e0
            wf = sf2 * d + sf4 * d * d / 1.5e0
            !$omp simd
            do m = 1, 8
                t(m) = w * t(m) - x(m, i)
                g(m, i) = wg * t(m)
                filt(m, i) = x(m, i) + wf * t(m)
            end do
        end do
    end subroutine second_diff_range

    ! Second pass: take from every node this one is a neighbour of
    subroutine fourth_diff_range(g, filt, start, i_node, x, i0, i1, n, nnn)
        implicit none
        !GCC$ ATTRIBUTES noinline :: fourth_diff_range
        integer, intent(in) :: i0, i1, n, nnn
        integer, intent(in) :: start(4, n), i_node(nnn)
        real, intent(in) :: g(8, n), filt(8, n)
        real, intent(inout) :: x(8, n)
        integer :: i, j, k, m
        real :: t(8)
        !GCC$ novector
        do i = i0, i1
            !$omp simd
            do m = 1, 8
                t(m) = filt(m, i)
            end do
            !GCC$ novector
            do k = start(2, i) + 1, start(4, i)
                j = i_node(k) + 1
                !$omp simd
                do m = 1, 8
                    t(m) = t(m) - g(m, j)
                end do
            end do
            !$omp simd
            do m = 1, 8
                x(m, i) = t(m)
            end do
        end do
    end subroutine fourth_diff_range

end module unstructured_helpers


subroutine us_primitive(cons, r, rho, u, n)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n
    real, intent(in) :: cons(8, n), r(n)
    real, intent(inout) :: rho(n), u(n)
    integer :: i
    !$omp parallel do schedule(static) default(shared) if(n >= US_OMP_MIN)
    do i = 1, n, US_CHUNK
        call primitive_range(cons, r, rho, u, i, min(i + US_CHUNK - 1, n), n)
    end do
    !$omp end parallel do
end subroutine us_primitive


subroutine us_pack(cons, r, P, K, P_offset, Omega, q, source, n)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n
    real, intent(in) :: cons(8, n), r(n), P(n), K(n), P_offset, Omega
    real, intent(inout) :: q(8, n), source(n)
    integer :: i
    !$omp parallel do schedule(static) default(shared) if(n >= US_OMP_MIN)
    do i = 1, n, US_CHUNK
        call pack_range(cons, r, P, K, P_offset, Omega, q, source, i, &
            min(i + US_CHUNK - 1, n), n)
    end do
    !$omp end parallel do
end subroutine us_pack


! Area of each edge of a mesh of tetrahedra. In a cell with faces of area A_i
! and A_j opposite nodes i and j, pointing out, the edge from i to j has (A_j -
! A_i)/6. Row i of start and i_other holds the edges to nodes above i, ascending.
subroutine us_edge_area(i_cell_node, i_cell_face, i_face, dA, start, i_other, S, &
        n, nf, nc, ne)
    implicit none
    integer, intent(in) :: n, nf, nc, ne
    integer, intent(in) :: i_cell_node(4, nc), i_cell_face(4, nc), i_face(3, nf)
    integer, intent(in) :: start(n+1), i_other(ne)
    real, intent(in) :: dA(3, nf)
    real, intent(inout) :: S(4, ne)
    integer :: c, i, j, f, lo, hi, opposite, k
    real :: w
    S = 0e0
    do c = 1, nc
        do i = 1, 4
            f = abs(i_cell_face(i, c))
            opposite = sum(i_cell_node(:, c)) - sum(i_face(:, f))
            do j = 1, 3
                lo = min(opposite, i_face(j, f))
                hi = max(opposite, i_face(j, f))
                w = real(sign(1, -i_cell_face(i, c))) / 6e0
                if (opposite == lo) w = -w
                do k = start(lo+1) + 1, start(lo+2)
                    if (i_other(k) == hi) exit
                end do
                S(1:3, k) = S(1:3, k) + w * dA(:, f)
            end do
        end do
    end do
end subroutine us_edge_area


! Residual summed over the cells round each node, on tetrahedra. Part p has
! nodes part(p)+1 to part(p+1), edges to other parts part_cut(p)+1 to
! part_cut(p+1), and corners of boundary faces likewise.
subroutine us_residual_tet(q, source, start, i_other, S, i_cut, S_cut, &
        i_corner, S_corner, is_open, part, part_cut, part_corner, resid, &
        n, ne, nk, nb, np)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n, ne, nk, nb, np
    real, intent(in) :: q(8, n), source(n)
    integer, intent(in) :: start(n+1), i_other(ne), i_cut(2, nk), i_corner(3, nb)
    real, intent(in) :: S(4, ne), S_cut(4, nk), S_corner(4, nb), is_open(nb)
    integer, intent(in) :: part(np+1), part_cut(np+1), part_corner(np+1)
    real, intent(inout) :: resid(8, n)
    integer :: p
    !$omp parallel do schedule(static, 1) default(shared) if(np > 1)
    do p = 1, np
        call edge_range(q, source, start, i_other, S, resid, &
            part(p) + 1, part(p+1), n, ne)
        call cut_range(q, i_cut, S_cut, resid, part_cut(p) + 1, part_cut(p+1), n, nk)
        call boundary_range(q, i_corner, S_corner, is_open, resid, &
            part_corner(p) + 1, part_corner(p+1), n, nb)
    end do
    !$omp end parallel do
end subroutine us_residual_tet


! Residual summed over the cells round each node, on hexahedra, by way of the
! flow through each face and the residual of each cell
subroutine us_residual_hex(q, source, i_face, S, i_wall, n_wall, &
        i_cell_face, start, i_cell, flow, resid_cell, resid, n, nf, nc, nw, nnc)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n, nf, nc, nw, nnc
    real, intent(in) :: q(8, n), source(n), S(4, nf)
    integer, intent(in) :: i_face(4, nf), i_cell_face(6, nc)
    integer, intent(in) :: i_wall(nw), n_wall  ! Only the first n_wall count
    integer, intent(in) :: start(n+1), i_cell(nnc)
    real, intent(inout) :: flow(8, nf), resid_cell(8, nc), resid(8, n)
    integer :: i
    !$omp parallel default(shared) if(n >= US_OMP_MIN)
    !$omp do schedule(static)
    do i = 1, nf, US_CHUNK
        call face_range(q, i_face, S, flow, i, min(i + US_CHUNK - 1, nf), n, nf)
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, n_wall, US_CHUNK
        call wall_face_range(q, i_face, S, i_wall, flow, i, &
            min(i + US_CHUNK - 1, n_wall), n, nf, nw)
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, nc, US_CHUNK
        call cell_range(flow, i_cell_face, resid_cell, i, &
            min(i + US_CHUNK - 1, nc), nf, nc)
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, n, US_CHUNK
        call node_sum_range(resid_cell, source, start, i_cell, resid, i, &
            min(i + US_CHUNK - 1, n), n, nc, nnc)
    end do
    !$omp end do
    !$omp end parallel
end subroutine us_residual_hex


! Time step over volume of every cell, and what each node takes from them
subroutine us_timestep(q, r, a, Omega, S, area, i_cell_node, i_cell_face, start, &
        i_cell, dt_cell, dt_node, n, nf, nc, nnc, nkn, nkf)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n, nf, nc, nnc, nkn, nkf
    real, intent(in) :: q(8, n), r(n), a(n), Omega, S(4, nf), area(nf)
    integer, intent(in) :: i_cell_node(nkn, nc), i_cell_face(nkf, nc)
    integer, intent(in) :: start(n+1), i_cell(nnc)
    real, intent(inout) :: dt_cell(nc), dt_node(n)
    integer :: i
    !$omp parallel default(shared) if(n >= US_OMP_MIN)
    !$omp do schedule(static)
    do i = 1, nc, US_CHUNK
        call cell_step_range(q, r, a, Omega, S, area, i_cell_node, i_cell_face, &
            dt_cell, i, min(i + US_CHUNK - 1, nc), n, nf, nc, nkn, nkf)
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, n, US_CHUNK
        call node_step_range(dt_cell, start, i_cell, dt_node, i, &
            min(i + US_CHUNK - 1, n), n, nc, nnc)
    end do
    !$omp end do
    !$omp end parallel
end subroutine us_timestep


! One Runge-Kutta stage, lag = 0 and scale = alpha*cfl, or one scree step,
! lag = 1 and scale = cfl. The change of each node is limited as
! damp_increment in scree.f90 limits that of a cell, with the same rfac: the
! reciprocal of dampin times the mean change, from the last call and free of
! its scale.
subroutine us_march(cons, cons0, resid, rprev, dt_node, scale, lag, dampin, rfac, n)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n
    real, intent(inout) :: cons(8, n)
    real, intent(in) :: cons0(8, n), resid(8, n), rprev(8, n), dt_node(n)
    real, intent(in) :: scale, lag, dampin
    real, intent(inout) :: rfac(8)
    real :: sum_abs(8), rmean(8)
    integer :: i, m
    sum_abs = 0e0
    rmean = rfac / scale
    !$omp parallel do schedule(static) default(shared) reduction(+:sum_abs) &
    !$omp if(n >= US_OMP_MIN)
    do i = 1, n, US_CHUNK
        call march_range(cons, cons0, resid, rprev, dt_node, scale, lag, rmean, &
            sum_abs, i, min(i + US_CHUNK - 1, n), n)
    end do
    !$omp end parallel do
    do m = 1, 8
        if (dampin > 0e0 .and. sum_abs(m) > 0e0) then
            rfac(m) = real(n) * scale / (dampin * sum_abs(m))
        else
            rfac(m) = 0e0
        end if
    end do
end subroutine us_march


! Take the momentum normal to the wall out of every wall node, by a projection
! that allows for two or three walls meeting there. The walls turn with the mesh,
! so it is the momentum relative to that which has none.
subroutine us_wall(cons, r, Omega, i_node, proj, n, nw)
    implicit none
    integer, intent(in) :: n, nw
    real, intent(inout) :: cons(8, n)
    real, intent(in) :: r(n), Omega, proj(3, 3, nw)
    integer, intent(in) :: i_node(nw)
    integer :: w, i
    real :: mx, mr, mt, mt_wall
    do w = 1, nw
        i = i_node(w) + 1
        mt_wall = Omega * cons(1, i) * r(i)
        mx = cons(2, i)
        mr = cons(3, i)
        mt = cons(4, i) / r(i) - mt_wall
        cons(2, i) = proj(1, 1, w)*mx + proj(2, 1, w)*mr + proj(3, 1, w)*mt
        cons(3, i) = proj(1, 2, w)*mx + proj(2, 2, w)*mr + proj(3, 2, w)*mt
        cons(4, i) = r(i) * (mt_wall &
            + proj(1, 3, w)*mx + proj(2, 3, w)*mr + proj(3, 3, w)*mt)
    end do
end subroutine us_wall


! Second and fourth-order filter,
!
!     x <- x + sf2 * d * L x - (2/3) * sf4 * L^T d^2 L x
!
! with d = n_free the directions a node is free to move in, and L x the mean
! over the neighbours on every boundary patch the node is on, less its own value.
! Those neighbours of node i are entries start(1,i)+1 to start(3,i) of i_node.
! Entries start(2,i)+1 to start(4,i) are the nodes that count i as a neighbour,
! which is what the transpose of L sums over.
subroutine us_smooth(x, start, i_node, n_free, sf2, sf4, g, filt, n, nnn)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n, nnn
    real, intent(inout) :: x(8, n)
    integer, intent(in) :: start(4, n), i_node(nnn), n_free(n)
    real, intent(in) :: sf2, sf4
    real, intent(inout) :: g(8, n), filt(8, n)
    integer :: i
    !$omp parallel default(shared) if(n >= US_OMP_MIN)
    !$omp do schedule(static)
    do i = 1, n, US_CHUNK
        call second_diff_range(x, start, i_node, n_free, sf2, sf4, g, filt, &
            i, min(i + US_CHUNK - 1, n), n, nnn)
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, n, US_CHUNK
        call fourth_diff_range(g, filt, start, i_node, x, &
            i, min(i + US_CHUNK - 1, n), n, nnn)
    end do
    !$omp end do
    !$omp end parallel
end subroutine us_smooth
