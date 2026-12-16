! A pressure sensor to weight the multigrid correction down locally
! (Solver.sensor_mgrid).
!
! The block-sum coarse correction can drive the march unstable where the flow
! expands hard round a convex edge (the tip of a radial compressor over its
! leading edge, the hub corner of a round trailing edge). There the pressure
! field is sharply curved, which the JST sensor measures:
! |P+ - 2P + P-| / (P+ + 2P + P-), here the largest over the three index
! directions, 0 across a block face.
!
! For each cube of b**3 cells (b = 2**levels, the coarse block the correction
! is summed over) take the largest sensor s over the (b+1)**3 nodes its cells
! touch, and set the weight
!     w = s0 / (s0 + s),
! about 1 where the cube's flow is smooth and falling where it is not. The
! weight is written into each of the cube's (b/2)**3 level-1 cells, w1, which
! the RK kernels apply to the level-1 sums and to the collapsed correction
! injected back; level-1 cells outside every whole cube are left as they are.
! cube holds the cube maxima between the passes (persistent, no allocation).
! nlow returns the fine cells weighted below 0.5.
subroutine mg_sensor_weight(P, w1, cube, s0, b, nlow, &
        ni, nj, nk, nc1i, nc1j, nc1k, nbi, nbj, nbk)
    implicit none
    integer, intent(in) :: ni, nj, nk, nc1i, nc1j, nc1k, nbi, nbj, nbk, b
    real, intent(in)    :: P(ni, nj, nk), s0
    real, intent(inout) :: w1(nc1i, nc1j, nc1k)
    real, intent(inout) :: cube(nbi, nbj, nbk)
    integer, intent(out) :: nlow
    integer :: i, j, k, ib, jb, kb, h
    real :: smax, s, num, den

    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(ib, jb, kb, i, j, k, smax, num, den) if(nbi*nbj*nbk >= 64)
    do kb = 1, nbk
        do jb = 1, nbj
            do ib = 1, nbi
                smax = 0e0
                do k = (kb-1)*b + 1, kb*b + 1
                    do j = (jb-1)*b + 1, jb*b + 1
                        do i = (ib-1)*b + 1, ib*b + 1
                            if (i > 1 .and. i < ni) then
                                num = abs(P(i+1,j,k) - 2e0*P(i,j,k) + P(i-1,j,k))
                                den = P(i+1,j,k) + 2e0*P(i,j,k) + P(i-1,j,k)
                                smax = max(smax, num / den)
                            end if
                            if (j > 1 .and. j < nj) then
                                num = abs(P(i,j+1,k) - 2e0*P(i,j,k) + P(i,j-1,k))
                                den = P(i,j+1,k) + 2e0*P(i,j,k) + P(i,j-1,k)
                                smax = max(smax, num / den)
                            end if
                            if (k > 1 .and. k < nk) then
                                num = abs(P(i,j,k+1) - 2e0*P(i,j,k) + P(i,j,k-1))
                                den = P(i,j,k+1) + 2e0*P(i,j,k) + P(i,j,k-1)
                                smax = max(smax, num / den)
                            end if
                        end do
                    end do
                end do
                cube(ib, jb, kb) = smax
            end do
        end do
    end do
    !$omp end parallel do

    h = b / 2
    nlow = 0
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(ib, jb, kb, i, j, k, s) reduction(+:nlow) &
    !$omp if(nbi*nbj*nbk >= 64)
    do kb = 1, nbk
        do jb = 1, nbj
            do ib = 1, nbi
                s = s0 / (s0 + cube(ib, jb, kb))
                if (s < 0.5e0) nlow = nlow + b*b*b
                do k = (kb-1)*h + 1, kb*h
                    do j = (jb-1)*h + 1, jb*h
                        do i = (ib-1)*h + 1, ib*h
                            w1(i, j, k) = s
                        end do
                    end do
                end do
            end do
        end do
    end do
    !$omp end parallel do
end subroutine mg_sensor_weight
