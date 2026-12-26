! OpenMP support shared by the threaded kernels.
!
! Every line that touches OpenMP is either a !$omp directive or a !$ sentinel,
! so without -fopenmp (EMBER_OPENMP=0; see setup.py) this
! module compiles to a one-thread stub and every kernel runs its serial path.
!
! The pool. The rolling-buffer kernels (set_residual, set_visc_force,
! mg_fine_scatter) carry per-walk scratch that the caller carves from the
! block's arena -- ONE copy, which is right for one thread. Under OpenMP each
! thread walks its own tile and needs its own copy. Thread 0 keeps using the
! caller's buffer; thread t >= 1 takes column t of `tpool`, an extra
! (npool, ntp) argument the caller owns (ember._buffers.omp_pool: one grow-only
! array per process, so nothing is allocated per step, here or there). A
! column is first touched by its own thread, so on a NUMA machine its pages
! land on that thread's node. A pool too small for the tile, or with too
! few columns, caps the thread count rather than failing (pool_threads).
!
! Tiling. A rolling walk is split into (j-panel, k-chunk) tiles. A k-chunk
! re-primes its own rolling plane at its low end -- one plane of redundant
! work per chunk -- and recomputes exactly the values the serial walk would
! have carried in, so the threaded result is bitwise identical to the serial
! one at any thread count.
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

    subroutine pool_tid(tid)
        !$ use omp_lib
        integer, intent(out) :: tid
        tid = 0
        !$ tid = omp_get_thread_num()
    end subroutine pool_tid

    ! Threads a kernel may use given a pool of ntp columns of npool reals,
    ! when each extra thread needs nneed of them.
    subroutine pool_threads(npool, ntp, nneed, nt)
        integer, intent(in) :: npool, ntp, nneed
        integer, intent(out) :: nt
        call pool_nthreads(nt)
        if (npool < nneed) then
            nt = 1
        else
            nt = max(1, min(nt, ntp + 1))
        end if
    end subroutine pool_threads

    ! Number of k-chunks for a walk of npanel j-panels over nkc cell planes on
    ! nt threads: enough chunks that every thread gets a tile, and no chunk
    ! thinner than kmin planes (the re-prime is one plane per chunk).
    subroutine pool_nkchunk(npanel, nkc, nt, kmin, nch)
        integer, intent(in) :: npanel, nkc, nt, kmin
        integer, intent(out) :: nch
        nch = (nt + npanel - 1) / npanel
        nch = max(1, min(nch, nkc / max(kmin, 1)))
    end subroutine pool_nkchunk

    ! Split a walk of njc cell rows by nkc cell planes into npanel j-panels of
    ! at most jbw rows by nch k-chunks, for nt threads. On entry jbw is the
    ! widest panel the cache allows; on return, the width to use. A block thin
    ! in k has too few planes for a chunk a thread, so its panels are narrowed
    ! instead. Both cost repeated work, one plane a chunk and jdup rows a
    ! panel: of the splits by number of chunks, take the one whose busiest
    ! thread has least to do. No chunk is thinner than kmin planes, nor panel
    ! narrower than 4 rows unless jbw is.
    subroutine pool_tiles(njc, nkc, nt, kmin, jdup, jbw, npanel, nch)
        integer, intent(in) :: njc, nkc, nt, kmin, jdup
        integer, intent(inout) :: jbw
        integer, intent(out) :: npanel, nch
        integer :: c, np, w, cost, best, jcap
        jcap = jbw
        npanel = (njc + jcap - 1) / jcap
        nch = 1
        if (nt <= 1) return
        best = huge(best)
        do c = 1, max(1, min(nt, nkc / max(kmin, 1)))
            np = max((njc + jcap - 1) / jcap, (nt + c - 1) / c)
            w = max((njc + np - 1) / np, min(4, jcap))
            np = (njc + w - 1) / w
            cost = (w + jdup) * ((nkc + c - 1) / c + 1) * ((np*c + nt - 1) / nt)
            if (cost < best) then
                best = cost
                jbw = w
                npanel = np
                nch = c
            end if
        end do
    end subroutine pool_tiles

    ! Cell-plane range [k0, k1] of chunk c (0-based) out of nch over 1..nkc.
    subroutine pool_krange(c, nch, nkc, k0, k1)
        integer, intent(in) :: c, nch, nkc
        integer, intent(out) :: k0, k1
        k0 = 1 + (c * nkc) / nch
        k1 = ((c + 1) * nkc) / nch
    end subroutine pool_krange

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
