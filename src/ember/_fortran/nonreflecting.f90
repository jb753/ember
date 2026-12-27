! Fused characteristic recombination for NonReflectingPatch._recombine.
!
! Replaces the chain of np.stack + 3x matvec + np.where in
! ember.nonreflecting.NonReflectingPatch._recombine with a single pass per
! node: subtract the reference primitive from both the previous and the
! freshly marched state, transform each into characteristics via p2c, blend
! per characteristic component by mask_out (1.0 keeps the marched value,
! 0.0 keeps the previous one), then transform back to primitives via c2p and
! add the reference primitive back.
!
! Two variants, mirroring matvec.f90's matvec5_bcast_{j,k}: the reference
! primitive, p2c, c2p and mask_out vary along the patch's span_dim only and
! are constant (size 1) along the other two axes, matching
! Patch._span_bcast's convention. Which variant to call is selected once per
! patch, from span_dim, not per call. No _bcast_i variant: a patch that would
! need one spans along i, which NonReflectingPatch._check_face refuses rather
! than mis-dispatching. Every boundary of a duct indexed along the flow is a
! face of constant i, which can only span along j or k.
!
! The marched state comes in as the conserved variables, not as primitives:
! the velocities are kinematics, the same for every fluid, so they are
! formed here per node, and only the pressure -- the one EOS-dependent
! primitive -- is passed in, evaluated by the caller through its Fluid.
! Vt is (rho*r*Vt / rho) / r, the order Block._vel_nd_uninit divides in.

subroutine nonreflecting_recombine_bcast_j(cons, r, p, prim_prev, &
                                            ref_prim, p2c, c2p, mask_out, &
                                            dchic_out, prim_out, ni, nj, nk)
    ! cons           : (ni,nj,nk,5)    marched conserved: rho, rhoVx, rhoVr, rhorVt, rhoe
    ! r              : (ni,nj,nk)      radius
    ! p              : (ni,nj,nk)      marched pressure, from the caller's Fluid
    ! prim_prev      : (ni,nj,nk,5)    patch's held incoming-characteristic state
    ! ref_prim       : (1,nj,1,5)      reference primitive, broadcast over i,k
    ! p2c, c2p       : (1,nj,1,5,5)    characteristic transforms, broadcast over i,k
    ! mask_out       : (1,nj,1,5)      1.0 keeps the marched characteristic, 0.0 the previous one
    ! dchic_out      : (ni,nj,nk,5)    out: blended characteristic deviation
    ! prim_out       : (ni,nj,nk,5)    out: recombined primitive

    implicit none

    integer, intent(in) :: ni, nj, nk
    real, intent(in) :: cons(ni,nj,nk,5), r(ni,nj,nk), p(ni,nj,nk)
    real, intent(in) :: prim_prev(ni,nj,nk,5)
    real, intent(in) :: ref_prim(1,nj,1,5)
    real, intent(in) :: p2c(1,nj,1,5,5)
    real, intent(in) :: c2p(1,nj,1,5,5)
    real, intent(in) :: mask_out(1,nj,1,5)
    real, intent(inout) :: dchic_out(ni,nj,nk,5)
    real, intent(inout) :: prim_out(ni,nj,nk,5)

    integer :: i, j, k
    real :: dp1, dp2, dp3, dp4, dp5
    real :: dm1, dm2, dm3, dm4, dm5
    real :: cp1, cp2, cp3, cp4, cp5
    real :: cm1, cm2, cm3, cm4, cm5
    real :: d1, d2, d3, d4, d5
    real :: rho

    ! j innermost: the face is one i-plane (ni = 1), so an i-inner loop is
    ! one trip long and nothing vectorises; along j every operand is unit
    ! stride (or, for the k-broadcast coefficients, invariant).
    !$omp parallel do schedule(static) default(shared) if(ni*nj*nk >= 512) &
    !$omp private(i, j, dp1, dp2, dp3, dp4, dp5, dm1, dm2, dm3, dm4, dm5) &
    !$omp private(cp1, cp2, cp3, cp4, cp5, cm1, cm2, cm3, cm4, cm5) &
    !$omp private(d1, d2, d3, d4, d5, rho)
    do k = 1, nk
        do i = 1, ni
            do j = 1, nj
                dp1 = prim_prev(i,j,k,1) - ref_prim(1,j,1,1)
                dp2 = prim_prev(i,j,k,2) - ref_prim(1,j,1,2)
                dp3 = prim_prev(i,j,k,3) - ref_prim(1,j,1,3)
                dp4 = prim_prev(i,j,k,4) - ref_prim(1,j,1,4)
                dp5 = prim_prev(i,j,k,5) - ref_prim(1,j,1,5)

                rho = cons(i,j,k,1)
                dm1 = rho - ref_prim(1,j,1,1)
                dm2 = cons(i,j,k,2) / rho - ref_prim(1,j,1,2)
                dm3 = cons(i,j,k,3) / rho - ref_prim(1,j,1,3)
                dm4 = cons(i,j,k,4) / rho / r(i,j,k) - ref_prim(1,j,1,4)
                dm5 = p(i,j,k)   - ref_prim(1,j,1,5)

                cp1 = p2c(1,j,1,1,1)*dp1 + p2c(1,j,1,1,2)*dp2 + p2c(1,j,1,1,3)*dp3 + p2c(1,j,1,1,4)*dp4 + p2c(1,j,1,1,5)*dp5
                cp2 = p2c(1,j,1,2,1)*dp1 + p2c(1,j,1,2,2)*dp2 + p2c(1,j,1,2,3)*dp3 + p2c(1,j,1,2,4)*dp4 + p2c(1,j,1,2,5)*dp5
                cp3 = p2c(1,j,1,3,1)*dp1 + p2c(1,j,1,3,2)*dp2 + p2c(1,j,1,3,3)*dp3 + p2c(1,j,1,3,4)*dp4 + p2c(1,j,1,3,5)*dp5
                cp4 = p2c(1,j,1,4,1)*dp1 + p2c(1,j,1,4,2)*dp2 + p2c(1,j,1,4,3)*dp3 + p2c(1,j,1,4,4)*dp4 + p2c(1,j,1,4,5)*dp5
                cp5 = p2c(1,j,1,5,1)*dp1 + p2c(1,j,1,5,2)*dp2 + p2c(1,j,1,5,3)*dp3 + p2c(1,j,1,5,4)*dp4 + p2c(1,j,1,5,5)*dp5

                cm1 = p2c(1,j,1,1,1)*dm1 + p2c(1,j,1,1,2)*dm2 + p2c(1,j,1,1,3)*dm3 + p2c(1,j,1,1,4)*dm4 + p2c(1,j,1,1,5)*dm5
                cm2 = p2c(1,j,1,2,1)*dm1 + p2c(1,j,1,2,2)*dm2 + p2c(1,j,1,2,3)*dm3 + p2c(1,j,1,2,4)*dm4 + p2c(1,j,1,2,5)*dm5
                cm3 = p2c(1,j,1,3,1)*dm1 + p2c(1,j,1,3,2)*dm2 + p2c(1,j,1,3,3)*dm3 + p2c(1,j,1,3,4)*dm4 + p2c(1,j,1,3,5)*dm5
                cm4 = p2c(1,j,1,4,1)*dm1 + p2c(1,j,1,4,2)*dm2 + p2c(1,j,1,4,3)*dm3 + p2c(1,j,1,4,4)*dm4 + p2c(1,j,1,4,5)*dm5
                cm5 = p2c(1,j,1,5,1)*dm1 + p2c(1,j,1,5,2)*dm2 + p2c(1,j,1,5,3)*dm3 + p2c(1,j,1,5,4)*dm4 + p2c(1,j,1,5,5)*dm5

                d1 = mask_out(1,j,1,1)*cm1 + (1.0 - mask_out(1,j,1,1))*cp1
                d2 = mask_out(1,j,1,2)*cm2 + (1.0 - mask_out(1,j,1,2))*cp2
                d3 = mask_out(1,j,1,3)*cm3 + (1.0 - mask_out(1,j,1,3))*cp3
                d4 = mask_out(1,j,1,4)*cm4 + (1.0 - mask_out(1,j,1,4))*cp4
                d5 = mask_out(1,j,1,5)*cm5 + (1.0 - mask_out(1,j,1,5))*cp5

                dchic_out(i,j,k,1) = d1
                dchic_out(i,j,k,2) = d2
                dchic_out(i,j,k,3) = d3
                dchic_out(i,j,k,4) = d4
                dchic_out(i,j,k,5) = d5

                prim_out(i,j,k,1) = ref_prim(1,j,1,1) + c2p(1,j,1,1,1)*d1 + c2p(1,j,1,1,2)*d2 &
                    + c2p(1,j,1,1,3)*d3 + c2p(1,j,1,1,4)*d4 + c2p(1,j,1,1,5)*d5
                prim_out(i,j,k,2) = ref_prim(1,j,1,2) + c2p(1,j,1,2,1)*d1 + c2p(1,j,1,2,2)*d2 &
                    + c2p(1,j,1,2,3)*d3 + c2p(1,j,1,2,4)*d4 + c2p(1,j,1,2,5)*d5
                prim_out(i,j,k,3) = ref_prim(1,j,1,3) + c2p(1,j,1,3,1)*d1 + c2p(1,j,1,3,2)*d2 &
                    + c2p(1,j,1,3,3)*d3 + c2p(1,j,1,3,4)*d4 + c2p(1,j,1,3,5)*d5
                prim_out(i,j,k,4) = ref_prim(1,j,1,4) + c2p(1,j,1,4,1)*d1 + c2p(1,j,1,4,2)*d2 &
                    + c2p(1,j,1,4,3)*d3 + c2p(1,j,1,4,4)*d4 + c2p(1,j,1,4,5)*d5
                prim_out(i,j,k,5) = ref_prim(1,j,1,5) + c2p(1,j,1,5,1)*d1 + c2p(1,j,1,5,2)*d2 &
                    + c2p(1,j,1,5,3)*d3 + c2p(1,j,1,5,4)*d4 + c2p(1,j,1,5,5)*d5
            end do
        end do
    end do
    !$omp end parallel do

end subroutine nonreflecting_recombine_bcast_j


subroutine nonreflecting_recombine_bcast_k(cons, r, p, prim_prev, &
                                            ref_prim, p2c, c2p, mask_out, &
                                            dchic_out, prim_out, ni, nj, nk)
    ! As nonreflecting_recombine_bcast_j, but the reference primitive, p2c,
    ! c2p and mask_out vary along k and broadcast over i,j:
    ! ref_prim/mask_out (1,1,nk,5), p2c/c2p (1,1,nk,5,5).

    implicit none

    integer, intent(in) :: ni, nj, nk
    real, intent(in) :: cons(ni,nj,nk,5), r(ni,nj,nk), p(ni,nj,nk)
    real, intent(in) :: prim_prev(ni,nj,nk,5)
    real, intent(in) :: ref_prim(1,1,nk,5)
    real, intent(in) :: p2c(1,1,nk,5,5)
    real, intent(in) :: c2p(1,1,nk,5,5)
    real, intent(in) :: mask_out(1,1,nk,5)
    real, intent(inout) :: dchic_out(ni,nj,nk,5)
    real, intent(inout) :: prim_out(ni,nj,nk,5)

    integer :: i, j, k
    real :: dp1, dp2, dp3, dp4, dp5
    real :: dm1, dm2, dm3, dm4, dm5
    real :: cp1, cp2, cp3, cp4, cp5
    real :: cm1, cm2, cm3, cm4, cm5
    real :: d1, d2, d3, d4, d5
    real :: rho

    ! j innermost: the face is one i-plane (ni = 1), so an i-inner loop is
    ! one trip long and nothing vectorises; along j every operand is unit
    ! stride (or, for the k-broadcast coefficients, invariant).
    !$omp parallel do schedule(static) default(shared) if(ni*nj*nk >= 512) &
    !$omp private(i, j, dp1, dp2, dp3, dp4, dp5, dm1, dm2, dm3, dm4, dm5) &
    !$omp private(cp1, cp2, cp3, cp4, cp5, cm1, cm2, cm3, cm4, cm5) &
    !$omp private(d1, d2, d3, d4, d5, rho)
    do k = 1, nk
        do i = 1, ni
            do j = 1, nj
                dp1 = prim_prev(i,j,k,1) - ref_prim(1,1,k,1)
                dp2 = prim_prev(i,j,k,2) - ref_prim(1,1,k,2)
                dp3 = prim_prev(i,j,k,3) - ref_prim(1,1,k,3)
                dp4 = prim_prev(i,j,k,4) - ref_prim(1,1,k,4)
                dp5 = prim_prev(i,j,k,5) - ref_prim(1,1,k,5)

                rho = cons(i,j,k,1)
                dm1 = rho - ref_prim(1,1,k,1)
                dm2 = cons(i,j,k,2) / rho - ref_prim(1,1,k,2)
                dm3 = cons(i,j,k,3) / rho - ref_prim(1,1,k,3)
                dm4 = cons(i,j,k,4) / rho / r(i,j,k) - ref_prim(1,1,k,4)
                dm5 = p(i,j,k)   - ref_prim(1,1,k,5)

                cp1 = p2c(1,1,k,1,1)*dp1 + p2c(1,1,k,1,2)*dp2 + p2c(1,1,k,1,3)*dp3 + p2c(1,1,k,1,4)*dp4 + p2c(1,1,k,1,5)*dp5
                cp2 = p2c(1,1,k,2,1)*dp1 + p2c(1,1,k,2,2)*dp2 + p2c(1,1,k,2,3)*dp3 + p2c(1,1,k,2,4)*dp4 + p2c(1,1,k,2,5)*dp5
                cp3 = p2c(1,1,k,3,1)*dp1 + p2c(1,1,k,3,2)*dp2 + p2c(1,1,k,3,3)*dp3 + p2c(1,1,k,3,4)*dp4 + p2c(1,1,k,3,5)*dp5
                cp4 = p2c(1,1,k,4,1)*dp1 + p2c(1,1,k,4,2)*dp2 + p2c(1,1,k,4,3)*dp3 + p2c(1,1,k,4,4)*dp4 + p2c(1,1,k,4,5)*dp5
                cp5 = p2c(1,1,k,5,1)*dp1 + p2c(1,1,k,5,2)*dp2 + p2c(1,1,k,5,3)*dp3 + p2c(1,1,k,5,4)*dp4 + p2c(1,1,k,5,5)*dp5

                cm1 = p2c(1,1,k,1,1)*dm1 + p2c(1,1,k,1,2)*dm2 + p2c(1,1,k,1,3)*dm3 + p2c(1,1,k,1,4)*dm4 + p2c(1,1,k,1,5)*dm5
                cm2 = p2c(1,1,k,2,1)*dm1 + p2c(1,1,k,2,2)*dm2 + p2c(1,1,k,2,3)*dm3 + p2c(1,1,k,2,4)*dm4 + p2c(1,1,k,2,5)*dm5
                cm3 = p2c(1,1,k,3,1)*dm1 + p2c(1,1,k,3,2)*dm2 + p2c(1,1,k,3,3)*dm3 + p2c(1,1,k,3,4)*dm4 + p2c(1,1,k,3,5)*dm5
                cm4 = p2c(1,1,k,4,1)*dm1 + p2c(1,1,k,4,2)*dm2 + p2c(1,1,k,4,3)*dm3 + p2c(1,1,k,4,4)*dm4 + p2c(1,1,k,4,5)*dm5
                cm5 = p2c(1,1,k,5,1)*dm1 + p2c(1,1,k,5,2)*dm2 + p2c(1,1,k,5,3)*dm3 + p2c(1,1,k,5,4)*dm4 + p2c(1,1,k,5,5)*dm5

                d1 = mask_out(1,1,k,1)*cm1 + (1.0 - mask_out(1,1,k,1))*cp1
                d2 = mask_out(1,1,k,2)*cm2 + (1.0 - mask_out(1,1,k,2))*cp2
                d3 = mask_out(1,1,k,3)*cm3 + (1.0 - mask_out(1,1,k,3))*cp3
                d4 = mask_out(1,1,k,4)*cm4 + (1.0 - mask_out(1,1,k,4))*cp4
                d5 = mask_out(1,1,k,5)*cm5 + (1.0 - mask_out(1,1,k,5))*cp5

                dchic_out(i,j,k,1) = d1
                dchic_out(i,j,k,2) = d2
                dchic_out(i,j,k,3) = d3
                dchic_out(i,j,k,4) = d4
                dchic_out(i,j,k,5) = d5

                prim_out(i,j,k,1) = ref_prim(1,1,k,1) + c2p(1,1,k,1,1)*d1 + c2p(1,1,k,1,2)*d2 &
                    + c2p(1,1,k,1,3)*d3 + c2p(1,1,k,1,4)*d4 + c2p(1,1,k,1,5)*d5
                prim_out(i,j,k,2) = ref_prim(1,1,k,2) + c2p(1,1,k,2,1)*d1 + c2p(1,1,k,2,2)*d2 &
                    + c2p(1,1,k,2,3)*d3 + c2p(1,1,k,2,4)*d4 + c2p(1,1,k,2,5)*d5
                prim_out(i,j,k,3) = ref_prim(1,1,k,3) + c2p(1,1,k,3,1)*d1 + c2p(1,1,k,3,2)*d2 &
                    + c2p(1,1,k,3,3)*d3 + c2p(1,1,k,3,4)*d4 + c2p(1,1,k,3,5)*d5
                prim_out(i,j,k,4) = ref_prim(1,1,k,4) + c2p(1,1,k,4,1)*d1 + c2p(1,1,k,4,2)*d2 &
                    + c2p(1,1,k,4,3)*d3 + c2p(1,1,k,4,4)*d4 + c2p(1,1,k,4,5)*d5
                prim_out(i,j,k,5) = ref_prim(1,1,k,5) + c2p(1,1,k,5,1)*d1 + c2p(1,1,k,5,2)*d2 &
                    + c2p(1,1,k,5,3)*d3 + c2p(1,1,k,5,4)*d4 + c2p(1,1,k,5,5)*d5
            end do
        end do
    end do
    !$omp end parallel do

end subroutine nonreflecting_recombine_bcast_k


! One under-relaxed step of the incoming characteristics, for
! NonReflectingPatch.advance, whose docstring has the relations. The change is taken
! back to primitives and added to the state it is of.
!
! Nodes are reached by span station s and pitch station p, at 1 + (s-1)*ds +
! (p-1)*dp of the face, so one kernel serves a face of any orientation. Which
! way the interior lies decides the harmonic relation that is live, and `coef`
! holds the coefficients of that one:
!   interior on the +n side (inside > 0), for stations the flow enters:
!     1-4 inverse of (ho, s) against c_down and c_s, by columns; 5-6 (ho, s)
!     against c_r; 7-8 (ho, s) against c_t; 9 c_up and 10 its transform in c_t
!   interior on the -n side, for stations the flow leaves:
!     1 c_t, 2 its transform, 3 c_down, 4 its transform, in c_up
! All other harmonics are driven to zero.
subroutine nonreflecting_advance(dchic, prim, t1, t2, t3, t4, t5, target, weight, &
                                 hilbert, entering, c2p, inv_in, inv_out, coef, &
                                 inside, relative, sigma, ds, dp, line, work, &
                                 prim_new, n, ns, np, nh)
    ! dchic, prim    : (n,5)       characteristic deviation and primitives of the face
    ! t1 ... t5      : (n)         target-space quantities of the same state
    ! target         : (ns,5)      what is prescribed, or with relative > 0 how far
    !                              that is from the mean of t1 ... t5
    ! weight         : (ns,np)     pitchwise weights, which sum to one
    ! hilbert        : (nh,np,np)  pitchwise transform, to the second index from the
    !                              third; nh = 1 if all stations share one
    ! entering       : (ns)        1.0 where the mean flow comes into the domain, or 0.0
    ! c2p            : (ns,5,5)    primitives from characteristics
    ! inv_in         : (ns,4,4)    inverse of the mean-mode Jacobian where it enters
    ! inv_out        : (ns)        and where it leaves
    ! coef           : (ns,10)     see above
    ! line, work     : (ns,18), (ns,np,2)  scratch
    ! prim_new       : (n,5)       out: the state after the step
    !$ use omp_lib
    implicit none

    integer, intent(in) :: n, ns, np, nh, inside, relative, ds, dp
    real, intent(in) :: dchic(n,5), prim(n,5), t1(n), t2(n), t3(n), t4(n), t5(n)
    real, intent(in) :: target(ns,5), weight(ns,np), hilbert(nh,np,np)
    real, intent(in) :: entering(ns), c2p(ns,5,5), inv_in(ns,4,4), inv_out(ns)
    real, intent(in) :: coef(ns,10), sigma
    real, intent(inout) :: line(ns,18), work(ns,np,2), prim_new(n,5)

    integer :: s, p, q, m, at, it, nt
    logical :: any_live
    real :: w, dt, h

    ! Pitchwise means: 1-5 of the characteristics, 6-10 of what is off target,
    ! 11-12 of ho and s
    line(:,:) = 0.0
    do p = 1, np
        do s = 1, ns
            at = 1 + (s-1)*ds + (p-1)*dp
            w = weight(s,p)
            line(s,1) = line(s,1) + w*dchic(at,1)
            line(s,2) = line(s,2) + w*dchic(at,2)
            line(s,3) = line(s,3) + w*dchic(at,3)
            line(s,4) = line(s,4) + w*dchic(at,4)
            line(s,5) = line(s,5) + w*dchic(at,5)
            line(s,6) = line(s,6) + w*(t1(at) - target(s,1))
            line(s,7) = line(s,7) + w*(t2(at) - target(s,2))
            line(s,8) = line(s,8) + w*(t3(at) - target(s,3))
            line(s,9) = line(s,9) + w*(t4(at) - target(s,4))
            line(s,10) = line(s,10) + w*(t5(at) - target(s,5))
            line(s,11) = line(s,11) + w*t1(at)
            line(s,12) = line(s,12) + w*t2(at)
        end do
    end do
    if (relative > 0) line(:,6:10) = -target

    ! Mean mode, one modified Newton step: 13-16 where the flow enters, in the
    ! order acoustic, c_r, c_t, c_s, and 17 the acoustic where it leaves
    do m = 1, 4
        do q = 1, 4
            line(:,12+m) = line(:,12+m) - inv_in(:,m,q)*line(:,5+q)
        end do
    end do
    line(:,17) = -inv_out(:)*line(:,10)

    ! What the live relation transforms goes to work(:,:,1), and by itself, with
    ! the local terms, to work(:,:,2). A coefficient is the same all along the
    ! pitch, so two transforms are one of a sum.
    if (inside > 0) then
        any_live = any(entering > 0.5)
    else
        any_live = any(entering < 0.5)
    end if
    if (any_live) then
        do p = 1, np
            do s = 1, ns
                at = 1 + (s-1)*ds + (p-1)*dp
                if (inside > 0) then
                    h = dchic(at,1) - line(s,1)
                    work(s,p,1) = coef(s,10)*h
                    work(s,p,2) = coef(s,9)*h
                else
                    dt = dchic(at,4) - line(s,4)
                    h = dchic(at,2) - line(s,2)
                    work(s,p,1) = coef(s,2)*dt + coef(s,4)*h
                    work(s,p,2) = coef(s,1)*dt + coef(s,3)*h
                end if
            end do
        end do
    else
        work(:,:,2) = 0.0
    end if

    ! By pitch and not by span, as the loops along the span are what vectorises
    nt = 1
    !$ nt = omp_get_max_threads()
    !$omp parallel do schedule(static) default(shared) if(n >= 512)
    do it = 1, nt
        call nonreflecting_advance_pitch(dchic, prim, t1, t2, hilbert, entering, &
            c2p, coef, inside, sigma, ds, dp, line, work, prim_new, n, ns, np, nh, &
            any_live, 1 + (it-1)*np/nt, it*np/nt)
    end do
    !$omp end parallel do

end subroutine nonreflecting_advance


! The last part of nonreflecting_advance, for the pitch stations pa to pb: the
! transform, and from it and the means the change of the state
subroutine nonreflecting_advance_pitch(dchic, prim, t1, t2, hilbert, entering, &
                                       c2p, coef, inside, sigma, ds, dp, line, &
                                       work, prim_new, n, ns, np, nh, any_live, &
                                       pa, pb)
    implicit none
    !GCC$ ATTRIBUTES noinline :: nonreflecting_advance_pitch

    integer, intent(in) :: n, ns, np, nh, inside, ds, dp, pa, pb
    logical, intent(in) :: any_live
    real, intent(in) :: dchic(n,5), prim(n,5), t1(n), t2(n), hilbert(nh,np,np)
    real, intent(in) :: entering(ns), c2p(ns,5,5), coef(ns,10), sigma
    real, intent(in) :: line(ns,18)
    real, intent(inout) :: work(ns,np,2), prim_new(n,5)

    integer :: s, p, q, m, at, ia
    logical :: enters
    real :: r1, r2, dt, dr, d1, d2, d3, d4, d5, h

    if (any_live) then
        do p = pa, pb
            do q = 1, np
                if (nh == 1) then
                    h = hilbert(1,p,q)
                    do s = 1, ns
                        work(s,p,2) = work(s,p,2) + h*work(s,q,1)
                    end do
                else
                    do s = 1, ns
                        work(s,p,2) = work(s,p,2) + hilbert(s,p,q)*work(s,q,1)
                    end do
                end if
            end do
        end do
    end if

    ! The incoming acoustic is c_down with the interior on the +n side, else c_up
    ia = merge(2, 1, inside > 0)
    do p = pa, pb
        do s = 1, ns
            at = 1 + (s-1)*ds + (p-1)*dp
            ! By merge and not by weights: angles need not be numbers where it leaves
            enters = entering(s) > 0.5
            dr = -(dchic(at,3) - line(s,3))
            dt = -(dchic(at,4) - line(s,4))
            h = -(dchic(at,ia) - line(s,ia))
            if (inside > 0) then
                ! Uniform ho and s, given the change of the vorticity waves
                dt = dt + work(s,p,2)
                r1 = t1(at) - line(s,11) + coef(s,7)*dt + coef(s,5)*dr
                r2 = t2(at) - line(s,12) + coef(s,8)*dt + coef(s,6)*dr
                d1 = 0.0
                d2 = merge(line(s,13) - coef(s,1)*r1 - coef(s,3)*r2, line(s,17) + h, enters)
                d5 = line(s,16) - coef(s,2)*r1 - coef(s,4)*r2
            else
                d1 = merge(line(s,13), line(s,17) + work(s,p,2), enters) + h
                d2 = 0.0
                d5 = line(s,16) - (dchic(at,5) - line(s,5))
            end if
            d3 = merge(line(s,14) + dr, 0.0, enters)
            d4 = merge(line(s,15) + dt, 0.0, enters)
            d5 = merge(d5, 0.0, enters)
            do m = 1, 5
                prim_new(at,m) = prim(at,m) + sigma*(c2p(s,m,1)*d1 + c2p(s,m,2)*d2 &
                    + c2p(s,m,3)*d3 + c2p(s,m,4)*d4 + c2p(s,m,5)*d5)
            end do
        end do
    end do

end subroutine nonreflecting_advance_pitch
