! PROTOTYPE: a pressure sensor to weight the multigrid correction down locally.
!
! The block-sum coarse correction drives the march unstable at a few places
! where the flow expands hard round a convex edge (the tip of a radial
! compressor over its leading edge, the hub corner of a round trailing edge).
! There the pressure field is sharply curved, which the JST sensor measures:
! |P+ - 2P + P-| / (P+ + 2P + P-), here the largest over the three index
! directions, 0 across a block face.
!
! For each cell take the largest sensor of its eight nodes, then the largest
! over the cell's cube of b**3 cells (b = 2**levels, the coarse block the
! correction is summed over), then over that cube and its neighbours within
! ndil cubes (0: the cube alone), and set the weight
!     w = 1 / (1 + (s / s0)**pw),
! about 1 where the cube's flow is smooth and falling quickly where it is not.
! The solver scales the residual entering the coarse sums, and the coarse
! correction injected back, by w. Written in place into w, which holds the
! cell values on the way; no allocation. nlow returns the cells below 0.5.
subroutine mg_sensor_weight(P, w, s0, pw, b, ndil, nlow, ni, nj, nk)
    implicit none
    integer, intent(in) :: ni, nj, nk, b, ndil
    real, intent(in)    :: P(ni, nj, nk), s0, pw
    real, intent(inout) :: w(ni-1, nj-1, nk-1)
    integer, intent(out) :: nlow
    integer :: i, j, k, di, dj, dk, ib, jb, kb, nbi, nbj, nbk
    real :: smax, s

    ! Cell values: the largest nodal sensor over the cell's eight nodes
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(i, j, k, di, dj, dk, smax, s) if((ni-1)*(nj-1)*(nk-1) >= 32768)
    do k = 1, nk-1
        do j = 1, nj-1
            do i = 1, ni-1
                smax = 0e0
                do dk = 0, 1
                    do dj = 0, 1
                        do di = 0, 1
                            call node_sensor(i+di, j+dj, k+dk, s)
                            smax = max(smax, s)
                        end do
                    end do
                end do
                w(i, j, k) = smax
            end do
        end do
    end do
    !$omp end parallel do

    ! Cube maximum parked in each cube's first cell, the largest over the cube
    ! and its neighbours within ndil cubes in its second, then the weight from
    ! that written back over the cube. Every cube has b >= 2 cells a side, so
    ! the two parking cells are distinct; no scratch is needed.
    nbi = (ni-1) / b
    nbj = (nj-1) / b
    nbk = (nk-1) / b
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(ib, jb, kb, i, j, k, smax) if(nbi*nbj*nbk >= 512)
    do kb = 1, nbk
        do jb = 1, nbj
            do ib = 1, nbi
                smax = 0e0
                do k = (kb-1)*b + 1, kb*b
                    do j = (jb-1)*b + 1, jb*b
                        do i = (ib-1)*b + 1, ib*b
                            smax = max(smax, w(i, j, k))
                        end do
                    end do
                end do
                w((ib-1)*b + 1, (jb-1)*b + 1, (kb-1)*b + 1) = smax
            end do
        end do
    end do
    !$omp end parallel do
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(ib, jb, kb, i, j, k, smax) if(nbi*nbj*nbk >= 512)
    do kb = 1, nbk
        do jb = 1, nbj
            do ib = 1, nbi
                smax = 0e0
                do k = max(1, kb-ndil), min(nbk, kb+ndil)
                    do j = max(1, jb-ndil), min(nbj, jb+ndil)
                        do i = max(1, ib-ndil), min(nbi, ib+ndil)
                            smax = max(smax, w((i-1)*b + 1, (j-1)*b + 1, (k-1)*b + 1))
                        end do
                    end do
                end do
                w((ib-1)*b + 2, (jb-1)*b + 1, (kb-1)*b + 1) = smax
            end do
        end do
    end do
    !$omp end parallel do
    nlow = 0
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(ib, jb, kb, i, j, k, s) reduction(+:nlow) &
    !$omp if(nbi*nbj*nbk >= 512)
    do kb = 1, nbk
        do jb = 1, nbj
            do ib = 1, nbi
                s = w((ib-1)*b + 2, (jb-1)*b + 1, (kb-1)*b + 1)
                s = 1e0 / (1e0 + (s / s0)**pw)
                if (s < 0.5e0) nlow = nlow + b*b*b
                do k = (kb-1)*b + 1, kb*b
                    do j = (jb-1)*b + 1, jb*b
                        do i = (ib-1)*b + 1, ib*b
                            w(i, j, k) = s
                        end do
                    end do
                end do
            end do
        end do
    end do
    !$omp end parallel do

contains

    subroutine node_sensor(ii, jj, kk, sv)
        integer, intent(in) :: ii, jj, kk
        real, intent(out) :: sv
        real :: num, den
        sv = 0e0
        if (ii > 1 .and. ii < ni) then
            num = abs(P(ii+1, jj, kk) - 2e0 * P(ii, jj, kk) + P(ii-1, jj, kk))
            den = P(ii+1, jj, kk) + 2e0 * P(ii, jj, kk) + P(ii-1, jj, kk)
            sv = max(sv, num / den)
        end if
        if (jj > 1 .and. jj < nj) then
            num = abs(P(ii, jj+1, kk) - 2e0 * P(ii, jj, kk) + P(ii, jj-1, kk))
            den = P(ii, jj+1, kk) + 2e0 * P(ii, jj, kk) + P(ii, jj-1, kk)
            sv = max(sv, num / den)
        end if
        if (kk > 1 .and. kk < nk) then
            num = abs(P(ii, jj, kk+1) - 2e0 * P(ii, jj, kk) + P(ii, jj, kk-1))
            den = P(ii, jj, kk+1) + 2e0 * P(ii, jj, kk) + P(ii, jj, kk-1)
            sv = max(sv, num / den)
        end if
    end subroutine node_sensor

end subroutine mg_sensor_weight



! PROTOTYPE: mg_sensor_weight, written straight into the weight per level-1
! cell, w1, that the RK kernels take. A cube of b**3 cells spans the
! (b+1)**3 nodes its cells touch, so its maximum is taken over those nodes
! directly: each node's sensor is evaluated (1 + 1/b)**3 times on average,
! not 8. cube holds the cube maxima between the passes (persistent, no
! allocation). The weight per cube fills its (b/2)**3 level-1 cells; level-1
! cells outside every whole cube are left as they are. nlow returns the fine
! cells below 0.5.
subroutine mg_sensor_weight1(P, w1, cube, s0, pw, b, ndil, nlow, &
        ni, nj, nk, nc1i, nc1j, nc1k, nbi, nbj, nbk)
    implicit none
    integer, intent(in) :: ni, nj, nk, nc1i, nc1j, nc1k, nbi, nbj, nbk, b, ndil
    real, intent(in)    :: P(ni, nj, nk), s0, pw
    real, intent(inout) :: w1(nc1i, nc1j, nc1k)
    real, intent(inout) :: cube(nbi, nbj, nbk)
    integer, intent(out) :: nlow
    integer :: i, j, k, ib, jb, kb, h
    real :: smax, s, num, den, x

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
    !$omp private(ib, jb, kb, i, j, k, s, x) reduction(+:nlow) &
    !$omp if(nbi*nbj*nbk >= 64)
    do kb = 1, nbk
        do jb = 1, nbj
            do ib = 1, nbi
                if (ndil > 0) then
                    s = 0e0
                    do k = max(1, kb-ndil), min(nbk, kb+ndil)
                        do j = max(1, jb-ndil), min(nbj, jb+ndil)
                            do i = max(1, ib-ndil), min(nbi, ib+ndil)
                                s = max(s, cube(i, j, k))
                            end do
                        end do
                    end do
                else
                    s = cube(ib, jb, kb)
                end if
                x = s / s0
                if (pw == 1e0) then
                    s = 1e0 / (1e0 + x)
                else if (pw == 2e0) then
                    s = 1e0 / (1e0 + x*x)
                else
                    s = 1e0 / (1e0 + x**pw)
                end if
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
end subroutine mg_sensor_weight1
