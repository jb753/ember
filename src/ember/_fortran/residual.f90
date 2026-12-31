! Mean size of each component of the residual over the cells of a block, for the
! convergence monitors.
subroutine residual_mean_abs(du, mean, nci, ncj, nck)
    implicit none

    integer, intent(in) :: nci, ncj, nck
    real, intent(in)    :: du(nci, ncj, nck, 5)
    real, intent(out)   :: mean(5)

    integer :: i, j, k, m
    real    :: row, total

    do m = 1, 5
        total = 0.0
        !$omp parallel do schedule(static) default(shared) private(i, j, row) &
        !$omp reduction(+:total) if(nci*ncj*nck >= 4096)
        do k = 1, nck
            do j = 1, ncj
                row = 0.0
                do i = 1, nci
                    row = row + abs(du(i, j, k, m))
                end do
                total = total + row
            end do
        end do
        !$omp end parallel do
        mean(m) = total / (real(nci)*real(ncj)*real(nck))
    end do

end subroutine residual_mean_abs
