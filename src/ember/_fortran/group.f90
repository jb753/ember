! Groups of nodes for the multigrid of the implicit solver, ember._implicit.
!
! Nodes come from numpy and count from zero. The neighbours of node i, from one, are
! entries start(i)+1 to start(i+1) of i_other.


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
