! PROTOTYPE: hold wall-node velocity tangent to the wall.
!
! ember's walls are Denton style: a wall face carries no mass flux, but nothing
! constrains the velocity of a node on it. On a smooth wall the two agree; on a
! convex edge, and where two walls meet, a node's velocity is free to point into
! the solid (547 m/s into the blade at the hub corner of a round trailing edge).
!
! For each listed wall node, remove the component of momentum along each of
! its nm(w) orthonormal wall normals nrm(:, a, w), in the frame rotating at
! omega (the block's, so a blade surface moving with the block is
! impermeable to the relative velocity). Components are (x, r, theta), as the
! face area vectors are. The internal energy is held: the total energy drops
! by exactly the kinetic energy removed, so pressure and temperature do not
! change. Called on the conserved state after each stage, before the boundary
! conditions. No allocation.
subroutine wall_tangent(cons, r, ijk, nrm, nm, omega, ni, nj, nk, np, nw)
    implicit none
    integer, intent(in) :: ni, nj, nk, np, nw
    real, intent(inout) :: cons(ni, nj, nk, np)
    real, intent(in)    :: r(ni, nj, nk)
    integer, intent(in) :: ijk(3, nw), nm(nw)
    real, intent(in)    :: nrm(3, 3, nw)
    real, intent(in)    :: omega
    integer :: w, a, i, j, k
    real :: rho, m(3), ke0, ke1, d, ub

    !$omp parallel do schedule(static) default(shared) &
    !$omp private(w, a, i, j, k, rho, m, ke0, ke1, d, ub) if(nw >= 4096)
    do w = 1, nw
        i = ijk(1, w)
        j = ijk(2, w)
        k = ijk(3, w)
        rho = cons(i, j, k, 1)
        m(1) = cons(i, j, k, 2)
        m(2) = cons(i, j, k, 3)
        m(3) = cons(i, j, k, 4) / r(i, j, k)
        ke0 = 0.5e0 * (m(1) * m(1) + m(2) * m(2) + m(3) * m(3)) / rho
        ! Relative to the frame, remove the normal components, back again
        ub = rho * omega * r(i, j, k)
        m(3) = m(3) - ub
        do a = 1, nm(w)
            d = m(1) * nrm(1, a, w) + m(2) * nrm(2, a, w) + m(3) * nrm(3, a, w)
            m(1) = m(1) - d * nrm(1, a, w)
            m(2) = m(2) - d * nrm(2, a, w)
            m(3) = m(3) - d * nrm(3, a, w)
        end do
        m(3) = m(3) + ub
        ke1 = 0.5e0 * (m(1) * m(1) + m(2) * m(2) + m(3) * m(3)) / rho
        cons(i, j, k, 2) = m(1)
        cons(i, j, k, 3) = m(2)
        cons(i, j, k, 4) = m(3) * r(i, j, k)
        cons(i, j, k, 5) = cons(i, j, k, 5) - (ke0 - ke1)
    end do
    !$omp end parallel do
end subroutine wall_tangent
