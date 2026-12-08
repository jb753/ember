! Block setter operations for efficient state updates

subroutine set_rho_u_vxrt_write(rho, u, vx, vr, vt, r, out, n)
    ! Fused counterpart of Block.set_rho_u_Vxrt_nd's numpy body: computes the
    ! five conserved columns from non-dimensional state and velocity in one
    ! pass, into a caller-owned contiguous buffer (Block.scratch). The
    ! caller still has to copy the result into Block._data itself -- that
    ! target is a non-contiguous slice for a patch's block_view, which f2py
    ! refuses to accept directly as an intent(inout) argument -- but doing
    ! the arithmetic in one fused pass rather than the numpy chain is still a
    ! net win even after that copy (see block.py's set_rho_u_Vxrt_nd).
    !
    ! Flat over the n = ni*nj*nk nodes, because the operation is pointwise
    ! and the commonest caller is a patch face one i-plane thick, on which an
    ! (i,j,k) nest with i innermost runs a one-trip inner loop and does not
    ! vectorise.
    !
    ! rho, u, vx, vr, vt, r : (n)     non-dimensional state and velocity
    ! out                   : (n,5)   out: [rho, rhoVx, rhoVr, rhorVt, rhoe]

    implicit none

    integer, intent(in) :: n
    real, intent(in) :: rho(n), u(n)
    real, intent(in) :: vx(n), vr(n), vt(n), r(n)
    real, intent(inout) :: out(n,5)

    integer :: i
    real :: e

    do i = 1, n
        e = 0.5 * (vx(i)**2 + vr(i)**2 + vt(i)**2) + u(i)
        out(i,1) = rho(i)
        out(i,2) = rho(i) * vx(i)
        out(i,3) = rho(i) * vr(i)
        out(i,4) = rho(i) * r(i) * vt(i)
        out(i,5) = rho(i) * e
    end do

end subroutine set_rho_u_vxrt_write
