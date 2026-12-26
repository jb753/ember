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
! a node that way.
!
! In march_range the components have one loop between other loops, not two in a
! row. -floop-nest-optimize takes two and turns them back into scalars, in a
! section marked cold: 45 ns a node against 9. The other kernels are no worse for
! it. After any change, time them in the real build
! (tools/run_unstructured_duct.py).
!
! The loops over the neighbours of a node are in unstructured.c.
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
! ember_us_edge_range. That adds to both ends of an edge, so the nodes are cut into
! parts, one to a thread, and the edges between parts are listed for each apart.
!
! Each kernel hands ranges of items to a noinline helper, for the reason given
! in omp_pool.f90.
module unstructured_helpers
    implicit none
    private
    public :: primitive_range, pack_range, cut_range, boundary_range
    public :: wall_face_range
    public :: edge_step_range, cell_step_range, node_step_range
    public :: extrapolate_range, march_range
    public :: change_range, fine_sum_range, coarse_sum_range, coarse_step_range
    public :: spread_range, add_coarse_range
    public :: ember_us_edge_range, ember_us_face_range, ember_us_cell_range
    public :: ember_us_node_sum_range, ember_us_implicit_range
    public :: ember_us_second_diff_range, ember_us_fourth_diff_range
    public :: US_CHUNK, US_CHUNK_GROUP, US_OMP_MIN

    ! Items handed to a thread at once, and the fewest worth threading
    integer, parameter :: US_CHUNK = 4096
    integer, parameter :: US_OMP_MIN = 32768
    ! Groups of nodes, about eight to a group
    integer, parameter :: US_CHUNK_GROUP = 512

    ! See unstructured.c
    interface
        subroutine ember_us_edge_range(q, source, start, i_other, S, resid, i0, i1) &
                bind(C, name="ember_us_edge_range")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(in) :: q(*), source(*), S(*)
            integer(c_int32_t), intent(in) :: start(*), i_other(*)
            real(c_float), intent(inout) :: resid(*)
            integer(c_int32_t), value, intent(in) :: i0, i1
        end subroutine ember_us_edge_range
        subroutine ember_us_face_range(q, i_face, S, flow, f0, f1) &
                bind(C, name="ember_us_face_range")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(in) :: q(*), S(*)
            integer(c_int32_t), intent(in) :: i_face(*)
            real(c_float), intent(inout) :: flow(*)
            integer(c_int32_t), value, intent(in) :: f0, f1
        end subroutine ember_us_face_range
        subroutine ember_us_cell_range(flow, i_cell_face, resid, c0, c1) &
                bind(C, name="ember_us_cell_range")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(in) :: flow(*)
            integer(c_int32_t), intent(in) :: i_cell_face(*)
            real(c_float), intent(inout) :: resid(*)
            integer(c_int32_t), value, intent(in) :: c0, c1
        end subroutine ember_us_cell_range
        subroutine ember_us_node_sum_range(resid_cell, source, start, i_cell, resid, &
                i0, i1) bind(C, name="ember_us_node_sum_range")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(in) :: resid_cell(*), source(*)
            integer(c_int32_t), intent(in) :: start(*), i_cell(*)
            real(c_float), intent(inout) :: resid(*)
            integer(c_int32_t), value, intent(in) :: i0, i1
        end subroutine ember_us_node_sum_range
        subroutine ember_us_implicit_range(b, x, start, i_other, sf, y, i0, i1) &
                bind(C, name="ember_us_implicit_range")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(in) :: b(*), x(*)
            integer(c_int32_t), intent(in) :: start(*), i_other(*)
            real(c_float), value, intent(in) :: sf
            real(c_float), intent(inout) :: y(*)
            integer(c_int32_t), value, intent(in) :: i0, i1
        end subroutine ember_us_implicit_range
        subroutine ember_us_second_diff_range(x, start, i_node, gain, sf2_P, sf2_T, &
                s2_max, adaptive, g, off, i0, i1) &
                bind(C, name="ember_us_second_diff_range")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(in) :: x(*), gain(*)
            integer(c_int32_t), intent(in) :: start(*), i_node(*)
            real(c_float), value, intent(in) :: sf2_P, sf2_T, s2_max
            integer(c_int32_t), value, intent(in) :: adaptive
            real(c_float), intent(inout) :: g(*), off(*)
            integer(c_int32_t), value, intent(in) :: i0, i1
        end subroutine ember_us_second_diff_range
        subroutine ember_us_fourth_diff_range(g, off, start, i_node, gain, rate, &
                sf4, adaptive, x, i0, i1) bind(C, name="ember_us_fourth_diff_range")
            use iso_c_binding, only: c_int32_t, c_float
            real(c_float), intent(in) :: g(*), off(*), gain(*), rate(*)
            integer(c_int32_t), intent(in) :: start(*), i_node(*)
            real(c_float), value, intent(in) :: sf4
            integer(c_int32_t), value, intent(in) :: adaptive
            real(c_float), intent(inout) :: x(*)
            integer(c_int32_t), value, intent(in) :: i0, i1
        end subroutine ember_us_fourth_diff_range
    end interface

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

    ! Nodal residuals from the edges to another part, written at the first end
    ! only, that being the one the area points into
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

    ! Flow through each wall face, over what ember_us_face_range left there: no mass,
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

    ! Time step over volume of each node of a mesh of tetrahedra, over the number of
    ! cells round it, from its metric: see us_timestep_tet
    subroutine edge_step_range(q, r, a, Omega, metric, dt_node, i0, i1, n)
        implicit none
        !GCC$ ATTRIBUTES noinline :: edge_step_range
        integer, intent(in) :: i0, i1, n
        real, intent(in) :: q(8, n), r(n), a(n), Omega, metric(8, n)
        real, intent(inout) :: dt_node(n)
        integer :: i
        real :: Vx, Vr, Vt, square
        do i = i0, i1
            Vx = q(1, i)
            Vr = q(2, i)
            Vt = q(3, i) / r(i) - Omega * r(i)
            square = Vx * (metric(1, i) * Vx + metric(4, i) * Vr + metric(5, i) * Vt) &
                   + Vr * (metric(2, i) * Vr + metric(6, i) * Vt) &
                   + Vt * metric(3, i) * Vt
            dt_node(i) = 1e0 / (sqrt(max(square, 0e0)) + a(i) * metric(7, i))
        end do
    end subroutine edge_step_range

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

    ! Residual extrapolated half a step for the scree scheme, keeping the last
    subroutine extrapolate_range(resid, rprev, lag, i0, i1, n)
        implicit none
        !GCC$ ATTRIBUTES noinline :: extrapolate_range
        integer, intent(in) :: i0, i1, n
        real, intent(inout) :: resid(8, n), rprev(8, n)
        real, intent(in) :: lag
        integer :: i, m
        real :: now
        !GCC$ novector
        do i = i0, i1
            !$omp simd private(now)
            do m = 1, 8
                now = resid(m, i)
                resid(m, i) = now + lag * (now - rprev(m, i))
                rprev(m, i) = now
            end do
        end do
    end subroutine extrapolate_range

    ! Advance from cons0 by scale*dt*resid, limited by the reciprocal means rmean,
    ! and sum the size of the unlimited change
    subroutine march_range(cons, cons0, resid, dt_node, scale, rmean, sum_abs, &
            i0, i1, n)
        implicit none
        !GCC$ ATTRIBUTES noinline :: march_range
        integer, intent(in) :: i0, i1, n
        real, intent(in) :: cons0(8, n), resid(8, n), dt_node(n)
        real, intent(in) :: scale, rmean(8)
        real, intent(inout) :: cons(8, n), sum_abs(8)
        integer :: i, m
        real :: d(8), total(8), w, dt
        total = 0e0
        !GCC$ novector
        do i = i0, i1
            dt = scale * dt_node(i)
            !$omp simd
            do m = 1, 8
                d(m) = dt * resid(m, i)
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

    ! The residual that would have made the change of the last step without its
    ! coarse correction, summed over each group, and then x0 = x
    subroutine change_range(x, x0, dt_node, cfl, start, i_member, rate, corr, &
            change, g0, g1, n, ng, nm)
        implicit none
        !GCC$ ATTRIBUTES noinline :: change_range
        integer, intent(in) :: g0, g1, n, ng, nm
        real, intent(in) :: x(8, n), dt_node(n), cfl, rate(ng), corr(8, ng)
        integer, intent(in) :: start(ng+1), i_member(nm)
        real, intent(inout) :: x0(8, n), change(8, ng)
        integer :: g, i, k, m
        real :: t(8), w
        !GCC$ novector
        do g = g0, g1
            !$omp simd
            do m = 1, 8
                t(m) = -rate(g) * corr(m, g)
            end do
            !GCC$ novector
            do k = start(g) + 1, start(g+1)
                i = i_member(k) + 1
                w = 1e0 / (cfl * dt_node(i))
                !$omp simd
                do m = 1, 8
                    t(m) = t(m) + w * (x(m, i) - x0(m, i))
                    x0(m, i) = x(m, i)
                end do
            end do
            !$omp simd
            do m = 1, 8
                change(m, g) = t(m)
            end do
        end do
    end subroutine change_range

    ! Residual summed over the nodes of each group, plus the lagged term. That
    ! follows the difference of `change` from the sums of the last step at the rate
    ! rf, and memory holds what it needs of both.
    subroutine fine_sum_range(resid, start, i_member, change, rf, memory, corr, &
            g0, g1, n, ng, nm)
        implicit none
        !GCC$ ATTRIBUTES noinline :: fine_sum_range
        integer, intent(in) :: g0, g1, n, ng, nm
        real, intent(in) :: resid(8, n), change(8, ng), rf
        integer, intent(in) :: start(ng+1), i_member(nm)
        real, intent(inout) :: memory(8, ng), corr(8, ng)
        integer :: g, i, k, m
        real :: t(8), lagged
        !GCC$ novector
        do g = g0, g1
            t = 0e0
            !GCC$ novector
            do k = start(g) + 1, start(g+1)
                i = i_member(k) + 1
                !$omp simd
                do m = 1, 8
                    t(m) = t(m) + resid(m, i)
                end do
            end do
            !$omp simd private(lagged)
            do m = 1, 8
                lagged = rf * change(m, g) + memory(m, g)
                memory(m, g) = (1e0 - rf) * lagged - rf * t(m)
                corr(m, g) = t(m) + lagged
            end do
        end do
    end subroutine fine_sum_range

    ! Sum over each group of groups
    subroutine coarse_sum_range(corr, start, i_member, g0, g1, ng, nm)
        implicit none
        !GCC$ ATTRIBUTES noinline :: coarse_sum_range
        integer, intent(in) :: g0, g1, ng, nm
        integer, intent(in) :: start(ng+1), i_member(nm)
        real, intent(inout) :: corr(8, ng)
        integer :: g, i, k, m
        real :: t(8)
        !GCC$ novector
        do g = g0, g1
            t = 0e0
            !GCC$ novector
            do k = start(g) + 1, start(g+1)
                i = i_member(k) + 1
                !$omp simd
                do m = 1, 8
                    t(m) = t(m) + corr(m, i)
                end do
            end do
            !$omp simd
            do m = 1, 8
                corr(m, g) = t(m)
            end do
        end do
    end subroutine coarse_sum_range

    ! Correction of each group from its residual
    subroutine coarse_step_range(corr, dt_group, g0, g1, ng)
        implicit none
        !GCC$ ATTRIBUTES noinline :: coarse_step_range
        integer, intent(in) :: g0, g1, ng
        real, intent(in) :: dt_group(ng)
        real, intent(inout) :: corr(8, ng)
        integer :: g, m
        !GCC$ novector
        do g = g0, g1
            !$omp simd
            do m = 1, 8
                corr(m, g) = dt_group(g) * corr(m, g)
            end do
        end do
    end subroutine coarse_step_range

    ! Add the correction of each group of groups to those in it
    subroutine spread_range(corr, start, i_member, g0, g1, ng, nm)
        implicit none
        !GCC$ ATTRIBUTES noinline :: spread_range
        integer, intent(in) :: g0, g1, ng, nm
        integer, intent(in) :: start(ng+1), i_member(nm)
        real, intent(inout) :: corr(8, ng)
        integer :: g, i, k, m
        !GCC$ novector
        do g = g0, g1
            !GCC$ novector
            do k = start(g) + 1, start(g+1)
                i = i_member(k) + 1
                !$omp simd
                do m = 1, 8
                    corr(m, i) = corr(m, i) + corr(m, g)
                end do
            end do
        end do
    end subroutine spread_range

    ! Add to each residual what makes the correction of its group
    subroutine add_coarse_range(corr, i_group, dt_node, resid, i0, i1, n, ng)
        implicit none
        !GCC$ ATTRIBUTES noinline :: add_coarse_range
        integer, intent(in) :: i0, i1, n, ng
        integer, intent(in) :: i_group(n)
        real, intent(in) :: corr(8, ng), dt_node(n)
        real, intent(inout) :: resid(8, n)
        integer :: i, g, m
        real :: w
        !GCC$ novector
        do i = i0, i1
            g = i_group(i) + 1
            w = 1e0 / dt_node(i)
            !$omp simd
            do m = 1, 8
                resid(m, i) = resid(m, i) + w * corr(m, g)
            end do
        end do
    end subroutine add_coarse_range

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
        call ember_us_edge_range(q, source, start, i_other, S, resid, &
            part(p) + 1, part(p+1))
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
        call ember_us_face_range(q, i_face, S, flow, i, min(i + US_CHUNK - 1, nf))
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
        call ember_us_cell_range(flow, i_cell_face, resid_cell, i, &
            min(i + US_CHUNK - 1, nc))
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, n, US_CHUNK
        call ember_us_node_sum_range(resid_cell, source, start, i_cell, resid, i, &
            min(i + US_CHUNK - 1, n))
    end do
    !$omp end do
    !$omp end parallel
end subroutine us_residual_hex


! Time step at the nodes of a mesh of tetrahedra, over volume and the number of
! cells round each, being the reciprocal of
!
!     |T|^(1/2) (V . T . V)^(1/2) + a (|T| Lambda)^(1/2),
!     T = sum over the edges at the node of S S / |S|,
!
! with |T| the trace and Lambda the largest eigenvalue. By the inequality of
! Cauchy and Schwarz that is no less than the sum over edges of |V . S| but for a
! factor that a cube has at 3^(1/2) in the second term. metric holds |T|*T, as xx,
! rr, tt and twice xr, xt and rt, then (|T| Lambda)^(1/2).
subroutine us_timestep_tet(q, r, a, Omega, metric, dt_node, n)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n
    real, intent(in) :: q(8, n), r(n), a(n), Omega, metric(8, n)
    real, intent(inout) :: dt_node(n)
    integer :: i
    !$omp parallel do schedule(static) default(shared) if(n >= US_OMP_MIN)
    do i = 1, n, US_CHUNK
        call edge_step_range(q, r, a, Omega, metric, dt_node, i, &
            min(i + US_CHUNK - 1, n), n)
    end do
    !$omp end parallel do
end subroutine us_timestep_tet


! Time step over volume of every hexahedron, and what each node takes from them
subroutine us_timestep_hex(q, r, a, Omega, S, area, i_cell_node, i_cell_face, start, &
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
end subroutine us_timestep_hex


! Residual for a scree step, resid + lag*(resid - rprev), and rprev = resid
subroutine us_extrapolate(resid, rprev, lag, n)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n
    real, intent(inout) :: resid(8, n), rprev(8, n)
    real, intent(in) :: lag
    integer :: i
    !$omp parallel do schedule(static) default(shared) if(n >= US_OMP_MIN)
    do i = 1, n, US_CHUNK
        call extrapolate_range(resid, rprev, lag, i, min(i + US_CHUNK - 1, n), n)
    end do
    !$omp end parallel do
end subroutine us_extrapolate


! One Runge-Kutta stage, scale = alpha*cfl, or one scree step, scale = cfl. The
! change of each node is limited as damp_increment in scree.f90 limits that of a
! cell, with the same rfac: the reciprocal of dampin times the mean change, from
! the last call and free of its scale.
subroutine us_march(cons, cons0, resid, dt_node, scale, dampin, rfac, n)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n
    real, intent(inout) :: cons(8, n)
    real, intent(in) :: cons0(8, n), resid(8, n), dt_node(n)
    real, intent(in) :: scale, dampin
    real, intent(inout) :: rfac(8)
    real :: sum_abs(8), rmean(8)
    integer :: i, m
    sum_abs = 0e0
    rmean = rfac / scale
    !$omp parallel do schedule(static) default(shared) reduction(+:sum_abs) &
    !$omp if(n >= US_OMP_MIN)
    do i = 1, n, US_CHUNK
        call march_range(cons, cons0, resid, dt_node, scale, rmean, sum_abs, &
            i, min(i + US_CHUNK - 1, n), n)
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


! Implicit smoothing of the residual: two Jacobi sweeps of
!
!     y - sf * L y = resid
!
! from y = resid, L y being the mean over all the neighbours less the value here.
subroutine us_smooth_resid(resid, start, i_other, sf, work, y, n, nnn)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n, nnn
    real, intent(in) :: resid(8, n), sf
    integer, intent(in) :: start(n+1), i_other(nnn)
    real, intent(inout) :: work(8, n), y(8, n)
    integer :: i
    !$omp parallel default(shared) if(n >= US_OMP_MIN)
    !$omp do schedule(static)
    do i = 1, n, US_CHUNK
        call ember_us_implicit_range(resid, resid, start, i_other, sf, work, &
            i, min(i + US_CHUNK - 1, n))
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, n, US_CHUNK
        call ember_us_implicit_range(resid, work, start, i_other, sf, y, &
            i, min(i + US_CHUNK - 1, n))
    end do
    !$omp end do
    !$omp end parallel
end subroutine us_smooth_resid


! Gather nodes into groups of a node and up to seven of its neighbours that are in
! none yet, going through the nodes in order. A node with fewer than three such
! joins the group of a neighbour. Groups count from zero.
subroutine us_group(start, i_other, i_group, n_group, n, nnn)
    implicit none
    integer, intent(in) :: n, nnn
    integer, intent(in) :: start(n+1), i_other(nnn)
    integer, intent(inout) :: i_group(n)
    integer, intent(out) :: n_group
    integer :: i, j, k, n_free, i_free(7), joined
    i_group = -1
    n_group = 0
    do i = 1, n
        if (i_group(i) >= 0) cycle
        n_free = 0
        joined = -1
        do k = start(i) + 1, start(i+1)
            j = i_other(k) + 1
            if (i_group(j) < 0) then
                n_free = n_free + 1
                i_free(n_free) = j
                if (n_free == 7) exit
            else if (joined < 0) then
                joined = i_group(j)
            end if
        end do
        if (n_free < 3 .and. joined >= 0) then
            i_group(i) = joined
            cycle
        end if
        i_group(i) = n_group
        do k = 1, n_free
            i_group(i_free(k)) = n_group
        end do
        n_group = n_group + 1
    end do
end subroutine us_group


! What the lagged term of us_coarse needs of the step just taken, from x0 to x:
! the residual that would have made the change, less the coarse correction that
! corr still holds, summed over each group of nodes. Then x0 = x.
subroutine us_coarse_change(x, x0, dt_node, cfl, start, i_member, rate, corr, &
        change, n1, n, ng, nm)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n1, n, ng, nm
    real, intent(in) :: x(8, n), dt_node(n), cfl, rate(ng), corr(8, ng)
    integer, intent(in) :: start(ng+1), i_member(nm)
    real, intent(inout) :: x0(8, n), change(8, n1)
    integer :: g
    !$omp parallel do schedule(static) default(shared) if(n >= US_OMP_MIN)
    do g = 1, n1, US_CHUNK_GROUP
        call change_range(x, x0, dt_node, cfl, start, i_member, rate, corr, change, &
            g, min(g + US_CHUNK_GROUP - 1, n1), n, ng, nm)
    end do
    !$omp end parallel do
end subroutine us_coarse_change


! Sum over the nodes of every group of 1/dt, the time step of a group being the
! reciprocal of that, and dt_group = gain/rate
subroutine us_coarse_timestep(dt_node, start, i_member, level, gain, rate, dt_group, &
        n, nl, ng, nm)
    implicit none
    integer, intent(in) :: n, nl, ng, nm
    real, intent(in) :: dt_node(n), gain(ng)
    integer, intent(in) :: start(ng+1), i_member(nm), level(nl+1)
    real, intent(inout) :: rate(ng), dt_group(ng)
    integer :: g, k
    real :: t
    do g = 1, level(2)
        t = 0e0
        do k = start(g) + 1, start(g+1)
            t = t + 1e0 / dt_node(i_member(k) + 1)
        end do
        rate(g) = t
    end do
    do g = level(2) + 1, ng
        t = 0e0
        do k = start(g) + 1, start(g+1)
            t = t + rate(i_member(k) + 1)
        end do
        rate(g) = t
    end do
    do g = 1, ng
        dt_group(g) = gain(g) / rate(g)
    end do
end subroutine us_coarse_timestep


! Multigrid by sums over groups of nodes, as multigrid.f90 has by sums over blocks
! of cells. Level l has groups level(l)+1 to level(l+1), whose members are nodes at
! the first level and after that groups of the level before, by their place in
! corr. The residual is summed over each group and times its dt_group makes the
! correction, the same for every node in the group. It comes back as the residual
! that makes the same change, so that smoothing the residual smooths it too.
!
! The lagged term is that of mg_lag.f90. Once converged the sums do not vanish, as
! the residual balances the filter and the boundary conditions, so they are
! corrected by the change of the step before, which does. With first set there was
! none: the sums are only recorded.
subroutine us_coarse(resid, dt_node, i_group, start, i_member, level, dt_group, &
        change, rf, memory, corr, first, n1, n, nl, ng, nm)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n1, n, nl, ng, nm
    real, intent(inout) :: resid(8, n), memory(8, n1), corr(8, ng)
    real, intent(in) :: dt_node(n), dt_group(ng), change(8, n1), rf
    integer, intent(in) :: i_group(n), start(ng+1), i_member(nm), level(nl+1)
    logical, intent(in) :: first
    integer :: i, l
    !$omp parallel default(shared) private(l) if(n >= US_OMP_MIN)
    !$omp do schedule(static)
    do i = 1, n1, US_CHUNK_GROUP
        call fine_sum_range(resid, start, i_member, change, rf, memory, corr, &
            i, min(i + US_CHUNK_GROUP - 1, n1), n, ng, nm)
    end do
    !$omp end do
    if (first) then
        !$omp single
        corr = 0e0
        !$omp end single
    else
        do l = 2, nl
            !$omp do schedule(static)
            do i = level(l) + 1, level(l+1), US_CHUNK_GROUP
                call coarse_sum_range(corr, start, i_member, &
                    i, min(i + US_CHUNK_GROUP - 1, level(l+1)), ng, nm)
            end do
            !$omp end do
        end do
        !$omp do schedule(static)
        do i = 1, ng, US_CHUNK
            call coarse_step_range(corr, dt_group, i, min(i + US_CHUNK - 1, ng), ng)
        end do
        !$omp end do
        do l = nl, 2, -1
            !$omp do schedule(static)
            do i = level(l) + 1, level(l+1), US_CHUNK_GROUP
                call spread_range(corr, start, i_member, &
                    i, min(i + US_CHUNK_GROUP - 1, level(l+1)), ng, nm)
            end do
            !$omp end do
        end do
        !$omp do schedule(static)
        do i = 1, n, US_CHUNK
            call add_coarse_range(corr, i_group, dt_node, resid, &
                i, min(i + US_CHUNK - 1, n), n, ng)
        end do
        !$omp end do
    end if
    !$omp end parallel
end subroutine us_coarse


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


! Second and fourth-order filter, which is that of smooth.f90 for a wave along one
! direction of the mesh:
!
!     x <- x + rate * ( sf2 * D - (2/3) * sf4 * d * L D ),    D = d * L x,
!
! with L x the mean over the neighbours on every boundary patch the node is on, less
! its own value, and d = gain, which makes D half a second difference. Those
! neighbours of node i are entries start(1,i)+1 to start(2,i) of i_node. Entries
! start(2,i)+1 to start(3,i) are two for each patch that i is on: node j straight off
! it and node k straight on from there, on all of its other patches. Such a pair takes
! (sf2 + sf4 / 6) * (x_i - 2 x_j + x_k) from the change. off has a place for the sum of
! those differences at each node with any, which start(4,i) numbers from 0. It is
! negative at a node with none.
! rate is the time step of the node over that of the structured solver.
!
! With adaptive over 0, sf2_P and sf2_T are weights on a sensor at each node,
!
!     sf2 = min(max(sf2_P * nu(P), sf2_T * nu(T)), s2_max),
!     nu(Q) = |d L Q| / max(2 Q + d L Q, Q),
!
! or that of a node j if larger, and sf4 falls to max(sf4 - sf2, 0). There is one
! sensor to a node and not one to each direction. Without, sf2 is sf2_P. Components 6
! to 8 of x are not smoothed but end as zero.
subroutine us_smooth(x, P, T, start, i_node, gain, rate, sf2_P, sf2_T, sf4, s2_max, &
        adaptive, g, off, n, nnn, n_off)
    use unstructured_helpers
    implicit none
    integer, intent(in) :: n, nnn, n_off, adaptive
    real, intent(inout) :: x(8, n)
    integer, intent(in) :: start(4, n), i_node(nnn)
    real, intent(in) :: P(n), T(n), gain(n), rate(n), sf2_P, sf2_T, sf4, s2_max
    real, intent(inout) :: g(8, n), off(8, n_off)
    integer :: i
    !$omp parallel default(shared) if(n >= US_OMP_MIN)
    if (adaptive > 0) then
        !$omp do schedule(static)
        do i = 1, n
            x(6, i) = P(i)
            x(7, i) = T(i)
        end do
        !$omp end do
    end if
    !$omp do schedule(static)
    do i = 1, n, US_CHUNK
        call ember_us_second_diff_range(x, start, i_node, gain, sf2_P, sf2_T, &
            s2_max, adaptive, g, off, i, min(i + US_CHUNK - 1, n))
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, n, US_CHUNK
        call ember_us_fourth_diff_range(g, off, start, i_node, gain, rate, sf4, &
            adaptive, x, i, min(i + US_CHUNK - 1, n))
    end do
    !$omp end do
    !$omp end parallel
end subroutine us_smooth
