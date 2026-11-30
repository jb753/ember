! Thin entry points of the passage mesher kernels, the only routines Python sees.

subroutine ohp_k1(n_node, n_inst, nb, shp, gid, shf, fixed, slide, pitch, &
        n_reg, sg, ss, n_irr, n_irr_nb, irr, irr_ptr, irr_col, irr_w, irr_c, m_irr, &
        n_sld, n_sld_nb, sld, sld_ptr, sld_col, sld_w, sld_c, m_sld, &
        n_cp, cp_node, cp_corner, cp_dy, cp_f, m_cp, &
        nnz_x, x_ptr, x_col, x_dg, x_sid, x_pr, x_pc, x_free, x_sreg, x_sirr, &
        nnz_y, y_ptr, y_col, y_dg, y_sid, y_pr, y_pc, y_free, y_sreg, y_sirr, y_ssld, &
        ns, xalg, nw, walls, niO, sloop, sigle, spf, n_ctrl, jctrl, k_mid, ends, &
        rt, it, xout, lrw, rw, liw, iw, lsw, sw, need, status)
    ! K1 of one row: see ohp_k1. Node numbers, offsets and slots are counted
    ! from one, but those the Winslow sweeps take, sg to cp_corner, from zero.
    use ohp_bind
    implicit none
    integer, intent(in) :: n_node, n_inst, nb, n_reg, n_irr, n_irr_nb, m_irr
    integer, intent(in) :: n_sld, n_sld_nb, m_sld, n_cp, m_cp, nnz_x, nnz_y
    integer, intent(in) :: ns, nw, niO, n_ctrl, k_mid, lrw, liw, lsw
    integer, intent(in) :: shp(2, nb), gid(n_inst), shf(n_inst), fixed(n_node)
    integer, intent(in) :: slide(n_node)
    real(8), intent(in) :: pitch
    integer, intent(in) :: sg(n_reg, 9), ss(n_reg, 9)
    integer, intent(in) :: irr(n_irr), irr_ptr(n_irr + 1), irr_col(n_irr_nb)
    real(4), intent(in) :: irr_w(n_irr_nb), irr_c(n_irr)
    integer, intent(in) :: sld(n_sld), sld_ptr(n_sld + 1), sld_col(n_sld_nb)
    real(4), intent(in) :: sld_w(n_sld_nb), sld_c(n_sld)
    integer, intent(in) :: cp_node(n_cp), cp_corner(n_cp)
    real(4), intent(in) :: cp_dy(n_cp), cp_f(n_cp)
    integer, intent(in) :: x_ptr(n_node + 1), x_col(nnz_x), x_dg(n_node), x_sid(n_node)
    integer, intent(in) :: x_pr(n_node), x_pc(n_node), x_free(n_node)
    integer, intent(in) :: x_sreg(8, n_reg), x_sirr(n_irr_nb)
    integer, intent(in) :: y_ptr(n_node + 1), y_col(nnz_y), y_dg(n_node), y_sid(n_node)
    integer, intent(in) :: y_pr(n_node), y_pc(n_node), y_free(n_node)
    integer, intent(in) :: y_sreg(8, n_reg), y_sirr(n_irr_nb), y_ssld(n_sld_nb)
    real(4), intent(in) :: xalg(2, n_node, ns)
    real(8), intent(in) :: walls(2, nw, ns), sloop(niO, ns), sigle(ns), spf(ns)
    integer, intent(in) :: jctrl(n_ctrl), ends(6)
    real(8), intent(in) :: rt(19)
    integer, intent(in) :: it(12)
    real(4), intent(out) :: xout(2, n_node, ns)
    real(8), intent(inout) :: rw(lrw)
    integer, intent(inout) :: iw(liw)
    real(4), intent(inout) :: sw(lsw)
    integer(8), intent(out) :: need(3)
    integer, intent(out) :: status
    call k1_bind(n_node, n_inst, nb, shp, gid, shf, fixed, slide, pitch, &
        n_reg, sg, ss, n_irr, n_irr_nb, irr, irr_ptr, irr_col, irr_w, irr_c, m_irr, &
        n_sld, n_sld_nb, sld, sld_ptr, sld_col, sld_w, sld_c, m_sld, &
        n_cp, cp_node, cp_corner, cp_dy, cp_f, m_cp, &
        nnz_x, x_ptr, x_col, x_dg, x_sid, x_pr, x_pc, x_free, x_sreg, x_sirr, &
        nnz_y, y_ptr, y_col, y_dg, y_sid, y_pr, y_pc, y_free, y_sreg, y_sirr, y_ssld, &
        ns, xalg, nw, walls, niO, sloop, sigle, spf, n_ctrl, jctrl, k_mid, ends, &
        rt, it, xout, lrw, rw, liw, iw, lsw, sw, need, status)
end subroutine

subroutine ohp_polish(n_node, n_inst, nb, shp, gid, shf, fixed, slide, pitch, X, centre, hold, &
        rings, max_iter, smooth, power, taper, gtol, lrw, rw, liw, iw, lsw, sw, n_it, f_ends)
    ! The polish of turbigen.elliptic.polish, alone, to test it.
    implicit none
    integer, intent(in) :: n_node, n_inst, nb, lrw, liw, lsw, rings, max_iter, smooth
    integer, intent(in) :: shp(2, nb), gid(n_inst), shf(n_inst), fixed(n_node), slide(n_node)
    real(8), intent(in) :: pitch, power, taper, gtol
    real(8), intent(inout) :: X(2, n_node)
    integer, intent(in) :: centre(n_node), hold(n_node)
    real(8), intent(inout) :: rw(lrw)
    integer, intent(inout) :: iw(liw)
    real(4), intent(inout) :: sw(lsw)
    integer, intent(out) :: n_it
    real(8), intent(out) :: f_ends(2)
    call polish_bind(n_node, n_inst, nb, shp, gid, shf, fixed, slide, pitch, X, centre, hold, &
        rings, max_iter, smooth, power, taper, gtol, lrw, rw, liw, iw, lsw, sw, n_it, f_ends)
end subroutine

subroutine ohp_k2(mode, jsel, match, nc_node, nc_inst, cshp, cgid, cshf, &
        nf_node, nf_inst, fshp, fgid, fshf, ffixed, fslide, pitch, &
        nmat_tot, mats, mtab, pa, pb, npc, upc, pof, nkap, kappa, nfi, f_in, nfo, f_out, &
        ns, xs, nw, walls, nsm, secs, nsec, nmm, cmmp, cmr, nm, wsym, spf, n_ctrl, jctrl, &
        qt, pt, nftot, nout, out, worst, lrw, rw, liw, iw, lsw, sw, need)
    ! K2 of one row: see ohp_fine. Node numbers counted from one; corner,
    ! piece and front indices from zero.
    use ohp_bind
    implicit none
    integer, intent(in) :: mode, jsel, match, nc_node, nc_inst, nf_node, nf_inst, nmat_tot
    integer, intent(in) :: npc, nkap, nfi, nfo, ns, nw, nsm, nmm, n_ctrl, nftot, nout
    integer, intent(in) :: lrw, liw, lsw
    integer, intent(in) :: cshp(2, 8), cgid(nc_inst), cshf(nc_inst)
    integer, intent(in) :: fshp(2, 8), fgid(nf_inst), fshf(nf_inst)
    integer, intent(in) :: ffixed(nf_node), fslide(nf_node)
    real(8), intent(in) :: pitch
    real(8), intent(in) :: mats(nmat_tot), upc(npc), kappa(nkap), f_in(nfi), f_out(nfo)
    integer, intent(in) :: mtab(3, 22), pa(5), pb(5), pof(6)
    real(4), intent(in) :: xs(2, nc_node, ns)
    real(8), intent(in) :: walls(2, nw, ns), secs(2, nsm, ns), cmmp(nmm, ns), cmr(nmm, ns)
    real(8), intent(in) :: wsym(ns), spf(ns)
    integer, intent(in) :: nsec(ns), nm(ns), jctrl(n_ctrl)
    real(8), intent(in) :: qt(17)
    integer, intent(in) :: pt(15)
    real(8), intent(out) :: out(nftot, nout)
    real(8), intent(out) :: worst(8, nout)
    real(8), intent(inout) :: rw(lrw)
    integer, intent(inout) :: iw(liw)
    real(4), intent(inout) :: sw(lsw)
    integer(8), intent(out) :: need(3)
    call k2_bind(mode, jsel, match, nc_node, nc_inst, cshp, cgid, cshf, &
        nf_node, nf_inst, fshp, fgid, fshf, ffixed, fslide, pitch, &
        nmat_tot, mats, mtab, pa, pb, npc, upc, pof, nkap, kappa, nfi, f_in, nfo, f_out, &
        ns, xs, nw, walls, nsm, secs, nsec, nmm, cmmp, cmr, nm, wsym, spf, n_ctrl, jctrl, &
        qt, pt, nftot, nout, out, worst, lrw, rw, liw, iw, lsw, sw, need)
end subroutine

subroutine ohp_timers_get(t)
    ! Seconds spent in parts of the last kernel run, for profiling.
    use ohp_base, only: ohp_timers
    implicit none
    real(8), intent(out) :: t(16)
    t = ohp_timers
end subroutine
