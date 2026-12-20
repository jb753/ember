! Lagged total-change correction for the block-sum multigrid
! (Solver.lag_mgrid).
!
! ember's dissipation is a post-step filter, so at a fixed point the march
! increment does not vanish: it balances the filter and the boundary, periodic
! and non-matching applications. The residual's cube sums then stay nonzero,
! and so does the coarse correction built from them -- a persistent push that
! the fine level has to undo every step.
!
! The correction restricts instead
!
!     S1(q^{n+1}) + L^{n+1},
!     L^{n+1} = rf (A - S1(q^n)) + (1 - rf) L^n,   A = S1(M e^n) / (cfl dt_vol),
!
! with e^n = U^{n+1} - U^n - P(c^n) the realised total nodal change of step n
! without its coarse part c^n, P the cell-to-node scatter (cell_to_node) and M
! its transpose normalised per cell, so that M reproduces constants. At a
! fixed point q repeats and e = -P(c), so c = 0 is the only consistent
! correction, whatever M is: only e is converted, and e vanishes at
! convergence. Away from one, the input is about q + M d / (cfl dt), d the
! filter and boundary change, plus a cube-face leakage fix.
!
! L is a step old, and at rf = 1 that delay can drive a mode whose sign flips
! every step, as at the blade tip of an O-H compressor. rf < 1 averages it out
! of L. mg_restrict_levels does the relaxing, stage by stage.
!
! W holds U^n + P(c^n) between steps: mg_lag_capture forms A from cons - W and
! then copies W = cons, mg_lag_add_coarse adds P(c^n) after the march.


! A = S1(M ((cons - w) / (cfl P(dt_vol)))) per level-1 cube, then w = cons.
!
! M at a cell: the scatter weight of each of its eight nodes, a(i) b(j) c(k)
! with 1/2 for an interior node index and 1 for a boundary one, normalised by
! the cell's sum of them, (a(i) + a(i+1)) (b(j) + b(j+1)) (c(k) + c(k+1)).
!
! The change is divided by the time step at each NODE, P(dt_vol) -- the mean
! over the cells round it, as the scatter weights it -- before M, not by the
! cell's own after. A fine increment P(cfl dt q) of uniform q then converts
! back to exactly q whatever dt does across the cell. Dividing by the cell's
! dt instead weights each neighbour's increment by its dt over this cell's,
! which at a clustered wall, where dt falls by the expansion ratio per cell,
! inflates the cube sums there: a lagged term the next step's sums no longer
! cancel, and on the clustered duct a wall mode that grew at 2 levels.
!
! Both the weights and the normalisation are products over the three index
! directions, and a cube's cells are a product set, so the cube sum is
!
!     A = sum over the cube's 3x3x3 nodes of ka kb kc g (cons - w),
!
! g = 1 / (cfl P(dt_vol)) at the node and ka the sum, over the cube's cells
! along i that hold the node, of a(i) / (a(ic) + a(ic+1)): 1/2, 1, 1/2 for
! the cube's three node offsets away from the block's faces, and 2/3, 5/6 or
! 5/6, 2/3 at them (kweights). g is worked out once per node into the
! caller's gn, from the eight cells round it with the indices clamped to the
! block: a clamped duplicate keeps each direction's mean, so the mean of the
! eight is the scatter's weighted mean, with no branch per node.
!
! Four passes: gn, w = g (cons - w), the cube sums, and w = cons. Forming the
! scaled change in w itself leaves the cube sums, which read each node up to
! eight times, one array to read rather than three. The copy is its own
! pass because nodes on cube faces are read by both neighbouring cubes, so w
! must not change under the second.
!
! The threading thresholds are lower than for a plain copy, at about 20 ns of
! work per node: blocks of a few thousand nodes already gain.
subroutine mg_lag_capture(cons, w, dt_vol, cfl, rde, gn, &
        ni, nj, nk, np, nc1i, nc1j, nc1k)
    implicit none
    integer, intent(in) :: ni, nj, nk, np, nc1i, nc1j, nc1k
    real, intent(in)    :: cons(ni, nj, nk, np)
    real, intent(inout) :: w(ni, nj, nk, np)
    real, intent(in)    :: dt_vol(ni-1, nj-1, nk-1)
    real, intent(in)    :: cfl
    real, intent(inout) :: rde(nc1i, nc1j, nc1k, np)
    ! Scratch: g = 1 / (cfl P(dt_vol)) per node
    real, intent(inout) :: gn(ni, nj, nk)
    integer :: ip, i, j, k, ib, jb, kb, oj, ok, j0, j1, k0, k1, i0, i1
    real :: ka0, ka1, ka2, kj(0:2), kk(0:2), wjk, c8

    c8 = 8e0 / cfl

    ! g at every node
    !$omp parallel do schedule(static) default(shared) &
    !$omp private(j, i, j0, j1, k0, k1, i0, i1) if(ni*nj*nk >= 4096)
    do k = 1, nk
        k0 = max(k-1, 1)
        k1 = min(k, nk-1)
        do j = 1, nj
            j0 = max(j-1, 1)
            j1 = min(j, nj-1)
            do i = 2, ni-1
                gn(i,j,k) = c8 / ( &
                    dt_vol(i-1,j0,k0) + dt_vol(i,j0,k0) &
                    + dt_vol(i-1,j1,k0) + dt_vol(i,j1,k0) &
                    + dt_vol(i-1,j0,k1) + dt_vol(i,j0,k1) &
                    + dt_vol(i-1,j1,k1) + dt_vol(i,j1,k1))
            end do
            do i = 1, ni, ni-1
                i0 = max(i-1, 1)
                i1 = min(i, ni-1)
                gn(i,j,k) = c8 / ( &
                    dt_vol(i0,j0,k0) + dt_vol(i1,j0,k0) &
                    + dt_vol(i0,j1,k0) + dt_vol(i1,j1,k0) &
                    + dt_vol(i0,j0,k1) + dt_vol(i1,j0,k1) &
                    + dt_vol(i0,j1,k1) + dt_vol(i1,j1,k1))
            end do
        end do
    end do
    !$omp end parallel do

    ! The scaled change, in place
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(i, j) if(ni*nj*nk >= 4096)
    do ip = 1, np
        do k = 1, nk
            do j = 1, nj
                do i = 1, ni
                    w(i,j,k,ip) = gn(i,j,k) * (cons(i,j,k,ip) - w(i,j,k,ip))
                end do
            end do
        end do
    end do
    !$omp end parallel do

    ! Cube sums, node rows along i at stride 2
    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(jb, ib, i, j, k, oj, ok, ka0, ka1, ka2, kj, kk, wjk) &
    !$omp if(nc1i*nc1j*nc1k >= 512)
    do ip = 1, np
        do kb = 1, nc1k
            call kweights(kb, nc1k, kk(0), kk(1), kk(2))
            do jb = 1, nc1j
                call kweights(jb, nc1j, kj(0), kj(1), kj(2))
                do ib = 1, nc1i
                    rde(ib,jb,kb,ip) = 0e0
                end do
                do ok = 0, 2
                    k = 2*kb - 1 + ok
                    do oj = 0, 2
                        j = 2*jb - 1 + oj
                        wjk = kj(oj) * kk(ok)
                        do ib = 1, nc1i
                            call kweights(ib, nc1i, ka0, ka1, ka2)
                            i = 2*ib - 1
                            rde(ib,jb,kb,ip) = rde(ib,jb,kb,ip) + wjk * ( &
                                ka0 * w(i,j,k,ip) + ka1 * w(i+1,j,k,ip) &
                                + ka2 * w(i+2,j,k,ip))
                        end do
                    end do
                end do
            end do
        end do
    end do
    !$omp end parallel do

    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(i, j) if(ni*nj*nk >= 4096)
    do ip = 1, np
        do k = 1, nk
            do j = 1, nj
                do i = 1, ni
                    w(i,j,k,ip) = cons(i,j,k,ip)
                end do
            end do
        end do
    end do
    !$omp end parallel do

contains

    ! Weights of a cube's three node offsets along one direction, cube ib of
    ! nb: the node's scatter weight over the normalisation of each of the
    ! cube's two cells holding it, summed. The middle node is never on a
    ! block face (the block has 2 nb cells), so only the cube's end nodes can
    ! take the boundary weight 1.
    pure subroutine kweights(ib, nb, k0, k1, k2)
        integer, intent(in) :: ib, nb
        real, intent(out) :: k0, k1, k2
        real :: a0, a2
        a0 = merge(1e0, 0.5e0, ib == 1)
        a2 = merge(1e0, 0.5e0, ib == nb)
        k0 = a0 / (a0 + 0.5e0)
        k1 = 0.5e0 / (a0 + 0.5e0) + 0.5e0 / (0.5e0 + a2)
        k2 = a2 / (0.5e0 + a2)
    end subroutine kweights
end subroutine mg_lag_capture


! w += P(inject(c1)): the coarse correction, constant over each level-1 cube's
! eight fine cells, scattered to the nodes as cell_to_node does. A node takes
! the mean over the fine cells round it, and along each direction those have
! parent cubes n/2 and (n+1)/2 (the cell before the node and the one after),
! clamped to the block: one cube inside a cube, two on a cube face. A clamped
! duplicate keeps each direction's mean, so the eight-term mean is the
! scatter's, with no branch per node.
!
! Along i the nodes are taken in pairs, 2 ib in the middle of cube ib and
! 2 ib + 1 on its face with the next, so that the loop's subscripts are linear
! in ib and it vectorises. The block's end nodes lie in one cube each.
subroutine mg_lag_add_coarse(w, c1, ni, nj, nk, np, nc1i, nc1j, nc1k)
    implicit none
    integer, intent(in) :: ni, nj, nk, np, nc1i, nc1j, nc1k
    real, intent(inout) :: w(ni, nj, nk, np)
    real, intent(in)    :: c1(nc1i, nc1j, nc1k, np)
    integer :: ip, ib, j, k, b0, b1, d0, d1
    real :: s0, s1

    !$omp parallel do collapse(2) schedule(static) default(shared) &
    !$omp private(ib, j, b0, b1, d0, d1, s0, s1) if(ni*nj*nk >= 4096)
    do ip = 1, np
        do k = 1, nk
            do j = 1, nj
                d0 = max(k/2, 1)
                d1 = min((k+1)/2, nc1k)
                b0 = max(j/2, 1)
                b1 = min((j+1)/2, nc1j)
                w(1,j,k,ip) = w(1,j,k,ip) + 0.25e0 * ( &
                    c1(1,b0,d0,ip) + c1(1,b1,d0,ip) &
                    + c1(1,b0,d1,ip) + c1(1,b1,d1,ip))
                do ib = 1, nc1i-1
                    s0 = c1(ib,b0,d0,ip) + c1(ib,b1,d0,ip) &
                        + c1(ib,b0,d1,ip) + c1(ib,b1,d1,ip)
                    s1 = c1(ib+1,b0,d0,ip) + c1(ib+1,b1,d0,ip) &
                        + c1(ib+1,b0,d1,ip) + c1(ib+1,b1,d1,ip)
                    w(2*ib,j,k,ip) = w(2*ib,j,k,ip) + 0.25e0 * s0
                    w(2*ib+1,j,k,ip) = w(2*ib+1,j,k,ip) + 0.125e0 * (s0 + s1)
                end do
                s0 = 0.25e0 * ( &
                    c1(nc1i,b0,d0,ip) + c1(nc1i,b1,d0,ip) &
                    + c1(nc1i,b0,d1,ip) + c1(nc1i,b1,d1,ip))
                w(ni-1,j,k,ip) = w(ni-1,j,k,ip) + s0
                w(ni,j,k,ip) = w(ni,j,k,ip) + s0
            end do
        end do
    end do
    !$omp end parallel do
end subroutine mg_lag_add_coarse
