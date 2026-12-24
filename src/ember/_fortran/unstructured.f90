! Kernels of the tetrahedral solver, ember.tet_solver.
!
! Layout. Everything indexed by node, face or cell is reached through an index
! list, so the components of one item sit together: cons(5, n) and not
! cons(n, 5). One item is then one cache line or two, however scattered the
! items are.
!
! Indices of nodes, faces and cells come from numpy and count from zero. The
! exception is i_cell_face, which counts from one so that its sign can say
! which way the face points: positive into the cell, negative out of it.
!
! Gather, not scatter. Each loop writes only to its own item, so threads never
! write to the same place and the result does not depend on how many there are.
! The one sum over the whole mesh, in tet_march, is the exception.
!
! novector. GCC would otherwise pack the five components of an item into vectors
! of four and eight, with junk in the lanes left over: arithmetic on the junk
! raises floating-point assists, and reading it back at another width stalls. On
! a duct of 300 000 nodes that took march_range from 12 ns a node to 200 and
! doubled node_mean_range (perf stat -e fp_assist.any,ld_blocks.store_forward).
! face_range and cell_range do not suffer from it and are 10% faster packed, so
! they are not marked. Time each loop both ways, in the real build, if it changes.
!
! Each kernel hands ranges of items to a noinline helper, for the reason given
! in omp_pool.f90.
module tet_helpers
    implicit none
    private
    public :: primitive_range, pack_range, face_range, wall_face_range
    public :: cell_range, cell_step_range, node_step_range, node_mean_range
    public :: march_range, second_diff_range, fourth_diff_range
    public :: TET_CHUNK, TET_OMP_MIN

    ! Items handed to a thread at once, and the fewest worth threading
    integer, parameter :: TET_CHUNK = 4096
    integer, parameter :: TET_OMP_MIN = 32768

contains

    ! Density and internal energy, for the equation of state
    subroutine primitive_range(cons, r, rho, u, i0, i1, n)
        implicit none
        !GCC$ ATTRIBUTES noinline :: primitive_range
        integer, intent(in) :: i0, i1, n
        real, intent(in) :: cons(5, n), r(n)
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

    ! What the face flows average over the nodes of a face: the mass fluxes
    ! mf(3) of residual.f90 and then its per-mass factors pm(6)
    subroutine pack_range(cons, r, P, P_offset, Omega, q, i0, i1, n)
        implicit none
        !GCC$ ATTRIBUTES noinline :: pack_range
        integer, intent(in) :: i0, i1, n
        real, intent(in) :: cons(5, n), r(n), P(n), P_offset, Omega
        real, intent(inout) :: q(9, n)
        integer :: i
        real :: rho_inv, dP
        do i = i0, i1
            rho_inv = 1e0 / cons(1, i)
            dP = P(i) - P_offset
            q(1, i) = cons(2, i)
            q(2, i) = cons(3, i)
            q(3, i) = cons(4, i) / r(i) - Omega * cons(1, i) * r(i)
            q(4, i) = cons(2, i) * rho_inv
            q(5, i) = cons(3, i) * rho_inv
            q(6, i) = cons(4, i) * rho_inv
            q(7, i) = (cons(5, i) + P(i)) * rho_inv
            q(8, i) = dP
            q(9, i) = r(i) * dP
        end do
    end subroutine pack_range

    ! Flow through each face, in the direction of its area
    subroutine face_range(q, Omega, i_face, dA, flow, f0, f1, n, nf)
        implicit none
        !GCC$ ATTRIBUTES noinline :: face_range
        integer, intent(in) :: f0, f1, n, nf
        integer, intent(in) :: i_face(3, nf)
        real, intent(in) :: q(9, n), dA(4, nf), Omega
        real, intent(inout) :: flow(5, nf)
        real, parameter :: third = 1e0 / 3e0
        integer :: f, a, b, c
        real :: mdot, dPt
        do f = f0, f1
            a = i_face(1, f) + 1
            b = i_face(2, f) + 1
            c = i_face(3, f) + 1
            mdot = third * ((q(1, a) + q(1, b) + q(1, c)) * dA(1, f) &
                          + (q(2, a) + q(2, b) + q(2, c)) * dA(2, f) &
                          + (q(3, a) + q(3, b) + q(3, c)) * dA(3, f))
            dPt = (q(9, a) + q(9, b) + q(9, c)) * dA(3, f)
            flow(1, f) = mdot
            flow(2, f) = third * ((q(4, a) + q(4, b) + q(4, c)) * mdot &
                                + (q(8, a) + q(8, b) + q(8, c)) * dA(1, f))
            flow(3, f) = third * ((q(5, a) + q(5, b) + q(5, c)) * mdot &
                                + (q(8, a) + q(8, b) + q(8, c)) * dA(2, f))
            flow(4, f) = third * ((q(6, a) + q(6, b) + q(6, c)) * mdot + dPt)
            flow(5, f) = third * ((q(7, a) + q(7, b) + q(7, c)) * mdot + Omega * dPt)
        end do
    end subroutine face_range

    ! Flow through each wall face, over what face_range left there: no mass,
    ! and so only the pressure terms
    subroutine wall_face_range(q, Omega, i_face, dA, i_wall, flow, w0, w1, n, nf, nw)
        implicit none
        !GCC$ ATTRIBUTES noinline :: wall_face_range
        integer, intent(in) :: w0, w1, n, nf, nw
        integer, intent(in) :: i_face(3, nf), i_wall(nw)
        real, intent(in) :: q(9, n), dA(4, nf), Omega
        real, intent(inout) :: flow(5, nf)
        real, parameter :: third = 1e0 / 3e0
        integer :: w, f, a, b, c
        real :: dP, dPt
        !GCC$ novector
        do w = w0, w1
            f = i_wall(w) + 1
            a = i_face(1, f) + 1
            b = i_face(2, f) + 1
            c = i_face(3, f) + 1
            dP = third * (q(8, a) + q(8, b) + q(8, c))
            dPt = third * (q(9, a) + q(9, b) + q(9, c)) * dA(3, f)
            flow(1, f) = 0e0
            flow(2, f) = dP * dA(1, f)
            flow(3, f) = dP * dA(2, f)
            flow(4, f) = dPt
            flow(5, f) = Omega * dPt
        end do
    end subroutine wall_face_range

    ! Net flow into each cell from its four faces, plus the source of radial
    ! momentum
    subroutine cell_range(flow, i_cell_face, source, resid, c0, c1, nf, nc)
        implicit none
        !GCC$ ATTRIBUTES noinline :: cell_range
        integer, intent(in) :: c0, c1, nf, nc
        integer, intent(in) :: i_cell_face(4, nc)
        real, intent(in) :: flow(5, nf), source(nc)
        real, intent(inout) :: resid(5, nc)
        integer :: c, f1, f2, f3, f4, m
        real :: s1, s2, s3, s4
        do c = c0, c1
            s1 = real(sign(1, i_cell_face(1, c)))
            s2 = real(sign(1, i_cell_face(2, c)))
            s3 = real(sign(1, i_cell_face(3, c)))
            s4 = real(sign(1, i_cell_face(4, c)))
            f1 = abs(i_cell_face(1, c))
            f2 = abs(i_cell_face(2, c))
            f3 = abs(i_cell_face(3, c))
            f4 = abs(i_cell_face(4, c))
            do m = 1, 5
                resid(m, c) = s1*flow(m, f1) + s2*flow(m, f2) &
                            + s3*flow(m, f3) + s4*flow(m, f4)
            end do
            resid(3, c) = resid(3, c) + source(c)
        end do
    end subroutine cell_range

    ! Time step over volume of each cell, from the largest spectral radius over
    ! its faces, and the polar source of radial momentum. Both take averages
    ! of the conserved variables to the cell, as set_timestep_sources does.
    subroutine cell_step_range(cons, r, P, a, P_offset, Omega, vol, dA, &
            i_cell_node, i_cell_face, dt_cell, source, c0, c1, n, nf, nc)
        implicit none
        !GCC$ ATTRIBUTES noinline :: cell_step_range
        integer, intent(in) :: c0, c1, n, nf, nc
        integer, intent(in) :: i_cell_node(4, nc), i_cell_face(4, nc)
        real, intent(in) :: cons(5, n), r(n), P(n), a(n), P_offset, Omega
        real, intent(in) :: vol(nc), dA(4, nf)
        real, intent(inout) :: dt_cell(nc), source(nc)
        integer :: c, i, f, n1, n2, n3, n4
        real :: rho, Vx, Vr, Vt, Vt_rel, r_c, P_c, a_c, lam
        !GCC$ novector
        do c = c0, c1
            n1 = i_cell_node(1, c) + 1
            n2 = i_cell_node(2, c) + 1
            n3 = i_cell_node(3, c) + 1
            n4 = i_cell_node(4, c) + 1
            rho = 0.25e0 * (cons(1, n1) + cons(1, n2) + cons(1, n3) + cons(1, n4))
            Vx = 0.25e0 * (cons(2, n1) + cons(2, n2) + cons(2, n3) + cons(2, n4)) / rho
            Vr = 0.25e0 * (cons(3, n1) + cons(3, n2) + cons(3, n3) + cons(3, n4)) / rho
            r_c = 0.25e0 * (r(n1) + r(n2) + r(n3) + r(n4))
            Vt = 0.25e0 * (cons(4, n1) + cons(4, n2) + cons(4, n3) + cons(4, n4)) &
                 / (rho * r_c)
            P_c = 0.25e0 * (P(n1) + P(n2) + P(n3) + P(n4))
            a_c = 0.25e0 * (a(n1) + a(n2) + a(n3) + a(n4))
            Vt_rel = Vt - Omega * r_c
            lam = 0e0
            do i = 1, 4
                f = abs(i_cell_face(i, c))
                lam = max(lam, a_c * dA(4, f) &
                    + abs(Vx * dA(1, f) + Vr * dA(2, f) + Vt_rel * dA(3, f)))
            end do
            dt_cell(c) = 1e0 / lam
            source(c) = vol(c) * ((P_c - P_offset) + rho * Vt * Vt) / r_c
        end do
    end subroutine cell_step_range

    ! Least time step over volume of the cells round each node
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
            dt_node(i) = dt
        end do
    end subroutine node_step_range

    ! Mean residual of the cells round each node
    subroutine node_mean_range(resid, start, i_cell, rbar, i0, i1, n, nc, nnc)
        implicit none
        !GCC$ ATTRIBUTES noinline :: node_mean_range
        integer, intent(in) :: i0, i1, n, nc, nnc
        integer, intent(in) :: start(n+1), i_cell(nnc)
        real, intent(in) :: resid(5, nc)
        real, intent(inout) :: rbar(5, n)
        integer :: i, k, c
        real :: s1, s2, s3, s4, s5, w
        !GCC$ novector
        do i = i0, i1
            s1 = 0e0
            s2 = 0e0
            s3 = 0e0
            s4 = 0e0
            s5 = 0e0
            !GCC$ novector
            do k = start(i) + 1, start(i+1)
                c = i_cell(k) + 1
                s1 = s1 + resid(1, c)
                s2 = s2 + resid(2, c)
                s3 = s3 + resid(3, c)
                s4 = s4 + resid(4, c)
                s5 = s5 + resid(5, c)
            end do
            w = 1e0 / real(start(i+1) - start(i))
            rbar(1, i) = w * s1
            rbar(2, i) = w * s2
            rbar(3, i) = w * s3
            rbar(4, i) = w * s4
            rbar(5, i) = w * s5
        end do
    end subroutine node_mean_range

    ! Advance from cons0 by scale*dt*((1 + lag)*rbar - lag*rprev), limited by
    ! the reciprocal means rmean, and sum the size of the unlimited change
    subroutine march_range(cons, cons0, rbar, rprev, dt_node, scale, lag, rmean, &
            sum_abs, i0, i1, n)
        implicit none
        !GCC$ ATTRIBUTES noinline :: march_range
        integer, intent(in) :: i0, i1, n
        real, intent(in) :: cons0(5, n), rbar(5, n), rprev(5, n), dt_node(n)
        real, intent(in) :: scale, lag, rmean(5)
        real, intent(inout) :: cons(5, n), sum_abs(5)
        integer :: i
        real :: d1, d2, d3, d4, d5, s1, s2, s3, s4, s5, w, dt, lag1
        s1 = 0e0
        s2 = 0e0
        s3 = 0e0
        s4 = 0e0
        s5 = 0e0
        lag1 = 1e0 + lag
        !GCC$ novector
        do i = i0, i1
            dt = scale * dt_node(i)
            d1 = dt * (lag1 * rbar(1, i) - lag * rprev(1, i))
            d2 = dt * (lag1 * rbar(2, i) - lag * rprev(2, i))
            d3 = dt * (lag1 * rbar(3, i) - lag * rprev(3, i))
            d4 = dt * (lag1 * rbar(4, i) - lag * rprev(4, i))
            d5 = dt * (lag1 * rbar(5, i) - lag * rprev(5, i))
            s1 = s1 + abs(d1)
            s2 = s2 + abs(d2)
            s3 = s3 + abs(d3)
            s4 = s4 + abs(d4)
            s5 = s5 + abs(d5)
            w = max(abs(d1) * rmean(1), abs(d2) * rmean(2), abs(d3) * rmean(3), &
                    abs(d4) * rmean(4), abs(d5) * rmean(5))
            w = 1e0 / (1e0 + w)
            cons(1, i) = cons0(1, i) + w * d1
            cons(2, i) = cons0(2, i) + w * d2
            cons(3, i) = cons0(3, i) + w * d3
            cons(4, i) = cons0(4, i) + w * d4
            cons(5, i) = cons0(5, i) + w * d5
        end do
        sum_abs(1) = sum_abs(1) + s1
        sum_abs(2) = sum_abs(2) + s2
        sum_abs(3) = sum_abs(3) + s3
        sum_abs(4) = sum_abs(4) + s4
        sum_abs(5) = sum_abs(5) + s5
    end subroutine march_range

    ! First pass of the filter. With L x the mean over the neighbours that count
    ! less the value here, store in g the part of the fourth-order term that
    ! goes to each of those neighbours, and in filt all but what this node
    ! will take from others.
    subroutine second_diff_range(cons, start, i_node, n_free, sf2, sf4, g, filt, &
            i0, i1, n, nnn)
        implicit none
        !GCC$ ATTRIBUTES noinline :: second_diff_range
        integer, intent(in) :: i0, i1, n, nnn
        integer, intent(in) :: start(4, n), i_node(nnn), n_free(n)
        real, intent(in) :: cons(5, n), sf2, sf4
        real, intent(inout) :: g(5, n), filt(5, n)
        integer :: i, j, k, m, count
        real :: s1, s2, s3, s4, s5, d, w, wg, wf
        !GCC$ novector
        do i = i0, i1
            count = start(3, i) - start(1, i)
            if (count == 0 .or. n_free(i) == 0) then
                do m = 1, 5
                    g(m, i) = 0e0
                    filt(m, i) = cons(m, i)
                end do
                cycle
            end if
            s1 = 0e0
            s2 = 0e0
            s3 = 0e0
            s4 = 0e0
            s5 = 0e0
            !GCC$ novector
            do k = start(1, i) + 1, start(3, i)
                j = i_node(k) + 1
                s1 = s1 + cons(1, j)
                s2 = s2 + cons(2, j)
                s3 = s3 + cons(3, j)
                s4 = s4 + cons(4, j)
                s5 = s5 + cons(5, j)
            end do
            w = 1e0 / real(count)
            d = real(n_free(i))
            wg = sf4 * d * d * w / 1.5e0
            wf = sf2 * d + sf4 * d * d / 1.5e0
            s1 = w * s1 - cons(1, i)
            s2 = w * s2 - cons(2, i)
            s3 = w * s3 - cons(3, i)
            s4 = w * s4 - cons(4, i)
            s5 = w * s5 - cons(5, i)
            g(1, i) = wg * s1
            g(2, i) = wg * s2
            g(3, i) = wg * s3
            g(4, i) = wg * s4
            g(5, i) = wg * s5
            filt(1, i) = cons(1, i) + wf * s1
            filt(2, i) = cons(2, i) + wf * s2
            filt(3, i) = cons(3, i) + wf * s3
            filt(4, i) = cons(4, i) + wf * s4
            filt(5, i) = cons(5, i) + wf * s5
        end do
    end subroutine second_diff_range

    ! Second pass: take from every node this one is a neighbour of
    subroutine fourth_diff_range(g, filt, start, i_node, cons, i0, i1, n, nnn)
        implicit none
        !GCC$ ATTRIBUTES noinline :: fourth_diff_range
        integer, intent(in) :: i0, i1, n, nnn
        integer, intent(in) :: start(4, n), i_node(nnn)
        real, intent(in) :: g(5, n), filt(5, n)
        real, intent(inout) :: cons(5, n)
        integer :: i, j, k
        real :: s1, s2, s3, s4, s5
        !GCC$ novector
        do i = i0, i1
            s1 = filt(1, i)
            s2 = filt(2, i)
            s3 = filt(3, i)
            s4 = filt(4, i)
            s5 = filt(5, i)
            !GCC$ novector
            do k = start(2, i) + 1, start(4, i)
                j = i_node(k) + 1
                s1 = s1 - g(1, j)
                s2 = s2 - g(2, j)
                s3 = s3 - g(3, j)
                s4 = s4 - g(4, j)
                s5 = s5 - g(5, j)
            end do
            cons(1, i) = s1
            cons(2, i) = s2
            cons(3, i) = s3
            cons(4, i) = s4
            cons(5, i) = s5
        end do
    end subroutine fourth_diff_range

end module tet_helpers


subroutine tet_primitive(cons, r, rho, u, n)
    use tet_helpers
    implicit none
    integer, intent(in) :: n
    real, intent(in) :: cons(5, n), r(n)
    real, intent(inout) :: rho(n), u(n)
    integer :: i
    !$omp parallel do schedule(static) default(shared) if(n >= TET_OMP_MIN)
    do i = 1, n, TET_CHUNK
        call primitive_range(cons, r, rho, u, i, min(i + TET_CHUNK - 1, n), n)
    end do
    !$omp end parallel do
end subroutine tet_primitive


! Residual of every cell: the net flow in through its faces plus its source.
! The scratch q and flow holds nodal averages and face flows on return.
subroutine tet_residual(cons, r, P, P_offset, Omega, i_face, dA, i_wall, &
        i_cell_face, source, q, flow, resid, n, nf, nc, nw)
    use tet_helpers
    implicit none
    integer, intent(in) :: n, nf, nc, nw
    real, intent(in) :: cons(5, n), r(n), P(n), P_offset, Omega
    integer, intent(in) :: i_face(3, nf)
    real, intent(in) :: dA(4, nf)          ! x, r, theta parts and size
    integer, intent(in) :: i_wall(nw)      ! Faces no mass crosses
    integer, intent(in) :: i_cell_face(4, nc)
    real, intent(in) :: source(nc)
    real, intent(inout) :: q(9, n), flow(5, nf), resid(5, nc)
    integer :: i
    !$omp parallel default(shared) if(n >= TET_OMP_MIN)
    !$omp do schedule(static)
    do i = 1, n, TET_CHUNK
        call pack_range(cons, r, P, P_offset, Omega, q, i, &
            min(i + TET_CHUNK - 1, n), n)
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, nf, TET_CHUNK
        call face_range(q, Omega, i_face, dA, flow, i, &
            min(i + TET_CHUNK - 1, nf), n, nf)
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, nw, TET_CHUNK
        call wall_face_range(q, Omega, i_face, dA, i_wall, flow, i, &
            min(i + TET_CHUNK - 1, nw), n, nf, nw)
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, nc, TET_CHUNK
        call cell_range(flow, i_cell_face, source, resid, i, &
            min(i + TET_CHUNK - 1, nc), nf, nc)
    end do
    !$omp end do
    !$omp end parallel
end subroutine tet_residual


! Time step over volume of every cell and node, and the polar source
subroutine tet_timestep(cons, r, P, a, P_offset, Omega, vol, dA, i_cell_node, &
        i_cell_face, start, i_cell, dt_cell, dt_node, source, n, nf, nc, nnc)
    use tet_helpers
    implicit none
    integer, intent(in) :: n, nf, nc, nnc
    real, intent(in) :: cons(5, n), r(n), P(n), a(n), P_offset, Omega
    real, intent(in) :: vol(nc), dA(4, nf)
    integer, intent(in) :: i_cell_node(4, nc), i_cell_face(4, nc)
    integer, intent(in) :: start(n+1), i_cell(nnc)
    real, intent(inout) :: dt_cell(nc), dt_node(n), source(nc)
    integer :: i
    !$omp parallel default(shared) if(n >= TET_OMP_MIN)
    !$omp do schedule(static)
    do i = 1, nc, TET_CHUNK
        call cell_step_range(cons, r, P, a, P_offset, Omega, vol, dA, &
            i_cell_node, i_cell_face, dt_cell, source, i, &
            min(i + TET_CHUNK - 1, nc), n, nf, nc)
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, n, TET_CHUNK
        call node_step_range(dt_cell, start, i_cell, dt_node, i, &
            min(i + TET_CHUNK - 1, n), n, nc, nnc)
    end do
    !$omp end do
    !$omp end parallel
end subroutine tet_timestep


subroutine tet_node_mean(resid, start, i_cell, rbar, n, nc, nnc)
    use tet_helpers
    implicit none
    integer, intent(in) :: n, nc, nnc
    real, intent(in) :: resid(5, nc)
    integer, intent(in) :: start(n+1), i_cell(nnc)
    real, intent(inout) :: rbar(5, n)
    integer :: i
    !$omp parallel do schedule(static) default(shared) if(n >= TET_OMP_MIN)
    do i = 1, n, TET_CHUNK
        call node_mean_range(resid, start, i_cell, rbar, i, &
            min(i + TET_CHUNK - 1, n), n, nc, nnc)
    end do
    !$omp end parallel do
end subroutine tet_node_mean


! One Runge-Kutta stage, lag = 0 and scale = alpha*cfl, or one scree step,
! lag = 1 and scale = cfl. The change of each node is limited as
! damp_increment in scree.f90 limits that of a cell, with the same rfac: the
! reciprocal of dampin times the mean change, from the last call and free of
! its scale.
subroutine tet_march(cons, cons0, rbar, rprev, dt_node, scale, lag, dampin, rfac, n)
    use tet_helpers
    implicit none
    integer, intent(in) :: n
    real, intent(inout) :: cons(5, n)
    real, intent(in) :: cons0(5, n), rbar(5, n), rprev(5, n), dt_node(n)
    real, intent(in) :: scale, lag, dampin
    real, intent(inout) :: rfac(5)
    real :: sum_abs(5), rmean(5)
    integer :: i, m
    sum_abs = 0e0
    rmean = rfac / scale
    !$omp parallel do schedule(static) default(shared) reduction(+:sum_abs) &
    !$omp if(n >= TET_OMP_MIN)
    do i = 1, n, TET_CHUNK
        call march_range(cons, cons0, rbar, rprev, dt_node, scale, lag, rmean, &
            sum_abs, i, min(i + TET_CHUNK - 1, n), n)
    end do
    !$omp end parallel do
    do m = 1, 5
        if (dampin > 0e0 .and. sum_abs(m) > 0e0) then
            rfac(m) = real(n) * scale / (dampin * sum_abs(m))
        else
            rfac(m) = 0e0
        end if
    end do
end subroutine tet_march


! Take the momentum normal to the wall out of every wall node, by a projection
! that allows for two or three walls meeting there
subroutine tet_wall(cons, r, i_node, proj, n, nw)
    implicit none
    integer, intent(in) :: n, nw
    real, intent(inout) :: cons(5, n)
    real, intent(in) :: r(n), proj(3, 3, nw)
    integer, intent(in) :: i_node(nw)
    integer :: w, i
    real :: mx, mr, mt
    do w = 1, nw
        i = i_node(w) + 1
        mx = cons(2, i)
        mr = cons(3, i)
        mt = cons(4, i) / r(i)
        cons(2, i) = proj(1, 1, w)*mx + proj(2, 1, w)*mr + proj(3, 1, w)*mt
        cons(3, i) = proj(1, 2, w)*mx + proj(2, 2, w)*mr + proj(3, 2, w)*mt
        cons(4, i) = r(i) * (proj(1, 3, w)*mx + proj(2, 3, w)*mr + proj(3, 3, w)*mt)
    end do
end subroutine tet_wall


! Second and fourth-order filter,
!
!     x <- x + sf2 * d * L x - (2/3) * sf4 * L^T d^2 L x
!
! with d = n_free the directions a node is free to move in, and L x the mean
! over the neighbours on every boundary patch the node is on, less its own value.
! Those neighbours of node i are entries start(1,i)+1 to start(3,i) of i_node.
! Entries start(2,i)+1 to start(4,i) are the nodes that count i as a neighbour,
! which is what the transpose of L sums over.
subroutine tet_smooth(cons, start, i_node, n_free, sf2, sf4, g, filt, n, nnn)
    use tet_helpers
    implicit none
    integer, intent(in) :: n, nnn
    real, intent(inout) :: cons(5, n)
    integer, intent(in) :: start(4, n), i_node(nnn), n_free(n)
    real, intent(in) :: sf2, sf4
    real, intent(inout) :: g(5, n), filt(5, n)
    integer :: i
    !$omp parallel default(shared) if(n >= TET_OMP_MIN)
    !$omp do schedule(static)
    do i = 1, n, TET_CHUNK
        call second_diff_range(cons, start, i_node, n_free, sf2, sf4, g, filt, &
            i, min(i + TET_CHUNK - 1, n), n, nnn)
    end do
    !$omp end do
    !$omp do schedule(static)
    do i = 1, n, TET_CHUNK
        call fourth_diff_range(g, filt, start, i_node, cons, &
            i, min(i + TET_CHUNK - 1, n), n, nnn)
    end do
    !$omp end do
    !$omp end parallel
end subroutine tet_smooth
