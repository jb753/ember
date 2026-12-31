! OpenMP support shared by the threaded kernels.
!
! Every line that touches OpenMP is either a !$omp directive or a !$ sentinel,
! so without -fopenmp (EMBER_OPENMP=0; see setup.py) this
! module compiles to a one-thread stub and every kernel runs its serial path.
!
! Out-of-line bodies. A parallel region only splits the work into ranges and
! calls a NOINLINE helper (!GCC$ ATTRIBUTES noinline, after implicit none)
! once per range, with the arrays as explicit-shape dummies. Written inline,
! GCC outlines a region's body into its own function and passes the shared
! arrays through a struct of pointers, so it can no longer prove them
! disjoint: loops go back behind runtime overlap tests, some stop vectorizing,
! and large bodies run slower even where the vectorization report is
! unchanged. Measured at ONE thread against the serial build, that cost
! 2-8% on IRS, the RK multigrid stage and the viscous pair; out of line it is
! gone. Check a new threaded kernel the same way: diff the link-stage opt
! report (EMBER_OPT_REPORT) of EMBER_OPENMP=0 against the default build.

module omp_pool

    implicit none

contains

    ! Subroutines rather than functions throughout: f2py wraps module
    ! procedures, and its function wrappers do not build under -Werror.
    subroutine pool_nthreads(nt)
        !$ use omp_lib
        integer, intent(out) :: nt
        nt = 1
        !$ nt = omp_get_max_threads()
    end subroutine pool_nthreads

    ! Threads for the regions this (calling) thread starts from now on; a no-op
    ! in a serial build. ember.util calls it once at import to make one thread
    ! the default when OMP_NUM_THREADS is unset; the tests use it to vary the
    ! count in-process.
    subroutine pool_set_nthreads(nt)
        !$ use omp_lib
        integer, intent(in) :: nt
        if (nt < 1) return
        !$ call omp_set_num_threads(nt)
    end subroutine pool_set_nthreads

    ! Threaded fill and copy, for the full-volume memsets and memcpys the
    ! Python side does every step (the RK snapshot, the body-force zero, the
    ! constant transport fields). Serial numpy runs these at one core's
    ! bandwidth; on a two-socket machine that is a sixth of what the threads
    ! can pull. Exact, so the result cannot depend on the thread count. Static
    ! schedule over aligned blocks, so a thread touches the same pages of a
    ! volume as it does in the kernels that walk it in k.
    subroutine omp_fill(x, n, v)
        integer, intent(in) :: n
        real, intent(inout) :: x(n)
        real, intent(in) :: v
        integer :: i, ib
        !$omp parallel do schedule(static) default(shared) private(i) if(n >= 65536)
        do ib = 1, n, 4096
            do i = ib, min(ib + 4095, n)
                x(i) = v
            end do
        end do
        !$omp end parallel do
    end subroutine omp_fill

    subroutine omp_copy(src, dst, n)
        integer, intent(in) :: n
        real, intent(in) :: src(n)
        real, intent(inout) :: dst(n)
        integer :: i, ib
        !$omp parallel do schedule(static) default(shared) private(i) if(n >= 65536)
        do ib = 1, n, 4096
            do i = ib, min(ib + 4095, n)
                dst(i) = src(i)
            end do
        end do
        !$omp end parallel do
    end subroutine omp_copy

end module omp_pool
