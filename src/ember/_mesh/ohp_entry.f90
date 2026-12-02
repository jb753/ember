! Entry points of the passage mesher kernels, as Python calls them.

module ohp_bind

    use ohp_base
    use ohp_polish
    use ohp_coarse
    use ohp_fine
    implicit none

contains

    subroutine k2_bind(mode, jsel, match, nc_node, nc_inst, cshp, cgid, cshf, &
            nf_node, nf_inst, fshp, fgid, fshf, ffixed, fslide, pitch, &
            nmat_tot, mats, mtab, pa, pb, npc, upc, pof, nkap, kappa, nfi, f_in, nfo, f_out, &
            ns, xs, nw, walls, nsm, secs, nsec, nmm, cmmp, cmr, nm, wsym, spf, n_ctrl, jctrl, &
            qt, pt, nftot, nout, out, worst, lrw, rw, liw, iw, lsw, sw, need)
        integer, intent(in) :: mode, jsel, match, nc_node, nc_inst, nf_node, nf_inst, nmat_tot
        integer, intent(in) :: npc, nkap, nfi, nfo, ns, nw, nsm, nmm, n_ctrl, nftot, nout
        integer, intent(in) :: lrw, liw, lsw
        integer, intent(in), target :: cshp(2, 8), cgid(nc_inst), cshf(nc_inst)
        integer, intent(in), target :: fshp(2, 8), fgid(nf_inst), fshf(nf_inst)
        integer, intent(in), target :: ffixed(nf_node), fslide(nf_node)
        real(dp), intent(in) :: pitch
        real(dp), intent(in), target :: mats(nmat_tot), upc(npc), kappa(nkap), f_in(nfi), f_out(nfo)
        integer, intent(in) :: mtab(3, 22), pa(5), pb(5), pof(6)
        real(sp), intent(in) :: xs(2, nc_node, ns)
        real(dp), intent(in) :: walls(2, nw, ns), secs(2, nsm, ns), cmmp(nmm, ns), cmr(nmm, ns)
        real(dp), intent(in) :: wsym(ns), spf(ns)
        integer, intent(in) :: nsec(ns), nm(ns), jctrl(n_ctrl)
        real(dp), intent(in) :: qt(n_qt)
        integer, intent(in) :: pt(n_pt)
        real(dp), intent(out), target :: out(nftot, nout)
        real(dp), intent(out) :: worst(8, nout)
        real(dp), intent(inout), target :: rw(lrw)
        integer, intent(inout), target :: iw(liw)
        real(sp), intent(inout), target :: sw(lsw)
        integer(8), intent(out) :: need(3)
        type(k2_row) :: r
        type(arena) :: ws
        integer :: b, o
        r%tc%nb = 8
        r%tc%n_node = nc_node
        r%tc%n_inst = nc_inst
        r%tf%nb = 8
        r%tf%n_node = nf_node
        r%tf%n_inst = nf_inst
        o = 0
        do b = 1, 8
            r%tc%ni(b) = cshp(1, b)
            r%tc%nk(b) = cshp(2, b)
            r%tc%off(b) = o
            o = o + cshp(1, b) * cshp(2, b)
        end do
        o = 0
        do b = 1, 8
            r%tf%ni(b) = fshp(1, b)
            r%tf%nk(b) = fshp(2, b)
            r%tf%off(b) = o
            o = o + fshp(1, b) * fshp(2, b)
        end do
        if (2 * o /= nftot) error stop "ohp k2: fine shapes and output out of step"
        r%tc%gid => cgid
        r%tc%shf => cshf
        r%tc%pitch = pitch
        r%tf%gid => fgid
        r%tf%shf => fshf
        r%tf%fixed => ffixed
        r%tf%slide => fslide
        r%tf%pitch = pitch
        r%mats => mats
        r%mtab = mtab
        r%fshp = fshp
        r%pa = pa
        r%pb = pb
        r%pof = pof
        r%upc => upc
        r%kappa => kappa
        r%f_in => f_in
        r%f_out => f_out
        r%nw = nw
        r%qt = qt
        r%pt = pt
        call arena_init(ws, rw, iw, sw)
        out = 0.0d0
        call k2_rowrun(r, mode, jsel, match /= 0, ns, xs, nw, walls, nsm, secs, nsec, nmm, cmmp, &
            cmr, nm, wsym, spf, n_ctrl, jctrl, nftot, nout, out, worst, ws)
        need = (/ ws%highr, ws%highi, ws%highs /)
        call arena_finish(ws)
    end subroutine

    subroutine k1_bind(n_node, n_inst, nb, shp, gid, shf, fixed, slide, pitch, &
            n_reg, sg, ss, n_irr, n_irr_nb, irr, irr_ptr, irr_col, irr_w, irr_c, m_irr, &
            n_sld, n_sld_nb, sld, sld_ptr, sld_col, sld_w, sld_c, m_sld, &
            n_cp, cp_node, cp_corner, cp_dy, cp_f, m_cp, &
            nnz_x, x_ptr, x_col, x_dg, x_sid, x_pr, x_pc, x_free, x_sreg, x_sirr, &
            nnz_y, y_ptr, y_col, y_dg, y_sid, y_pr, y_pc, y_free, y_sreg, y_sirr, y_ssld, &
            ns, xalg, nw, walls, niO, sloop, sigle, spf, n_ctrl, jctrl, k_mid, ends, &
            rt, it, xout, lrw, rw, liw, iw, lsw, sw, need, status)
        integer, intent(in) :: n_node, n_inst, nb, n_reg, n_irr, n_irr_nb, m_irr
        integer, intent(in) :: n_sld, n_sld_nb, m_sld, n_cp, m_cp, nnz_x, nnz_y
        integer, intent(in) :: ns, nw, niO, n_ctrl, k_mid, lrw, liw, lsw
        integer, intent(in), target :: shp(2, nb), gid(n_inst), shf(n_inst), fixed(n_node)
        integer, intent(in), target :: slide(n_node)
        real(dp), intent(in) :: pitch
        integer, intent(in), target :: sg(n_reg, 9), ss(n_reg, 9)
        integer, intent(in), target :: irr(n_irr), irr_ptr(n_irr + 1), irr_col(n_irr_nb)
        real(sp), intent(in), target :: irr_w(n_irr_nb), irr_c(n_irr)
        integer, intent(in), target :: sld(n_sld), sld_ptr(n_sld + 1), sld_col(n_sld_nb)
        real(sp), intent(in), target :: sld_w(n_sld_nb), sld_c(n_sld)
        integer, intent(in), target :: cp_node(n_cp), cp_corner(n_cp)
        real(sp), intent(in), target :: cp_dy(n_cp), cp_f(n_cp)
        integer, intent(in), target :: x_ptr(n_node + 1), x_col(nnz_x), x_dg(n_node), x_sid(n_node)
        integer, intent(in), target :: x_pr(n_node), x_pc(n_node), x_free(n_node)
        integer, intent(in), target :: x_sreg(8, n_reg), x_sirr(n_irr_nb)
        integer, intent(in), target :: y_ptr(n_node + 1), y_col(nnz_y), y_dg(n_node), y_sid(n_node)
        integer, intent(in), target :: y_pr(n_node), y_pc(n_node), y_free(n_node)
        integer, intent(in), target :: y_sreg(8, n_reg), y_sirr(n_irr_nb), y_ssld(n_sld_nb)
        real(sp), intent(in) :: xalg(2, n_node, ns)
        real(dp), intent(in) :: walls(2, nw, ns), sloop(niO, ns), sigle(ns), spf(ns)
        integer, intent(in) :: jctrl(n_ctrl), ends(6)
        real(dp), intent(in) :: rt(n_rtune)
        integer, intent(in) :: it(n_itune)
        real(sp), intent(out) :: xout(2, n_node, ns)
        real(dp), intent(inout), target :: rw(lrw)
        integer, intent(inout), target :: iw(liw)
        real(sp), intent(inout), target :: sw(lsw)
        integer(8), intent(out) :: need(3)
        integer, intent(out) :: status
        type(k1_row) :: r
        type(arena) :: ws
        integer :: b, o

        r%t%nb = nb
        r%t%n_node = n_node
        r%t%n_inst = n_inst
        o = 0
        do b = 1, nb
            r%t%ni(b) = shp(1, b)
            r%t%nk(b) = shp(2, b)
            r%t%off(b) = o
            o = o + shp(1, b) * shp(2, b)
        end do
        r%t%gid => gid
        r%t%shf => shf
        r%t%fixed => fixed
        r%t%slide => slide
        r%t%pitch = pitch
        r%n_reg = n_reg
        r%sg => sg
        r%ss => ss
        r%n_irr = n_irr
        r%n_irr_nb = n_irr_nb
        r%m_irr = m_irr
        r%irr => irr
        r%irr_ptr => irr_ptr
        r%irr_col => irr_col
        r%irr_w => irr_w
        r%irr_c => irr_c
        r%n_sld = n_sld
        r%n_sld_nb = n_sld_nb
        r%m_sld = m_sld
        r%sld => sld
        r%sld_ptr => sld_ptr
        r%sld_col => sld_col
        r%sld_w => sld_w
        r%sld_c => sld_c
        r%n_cp = n_cp
        r%m_cp = m_cp
        r%cp_node => cp_node
        r%cp_corner => cp_corner
        r%cp_dy => cp_dy
        r%cp_f => cp_f
        r%sx%n = n_node
        r%sx%nnz = nnz_x
        r%sx%ptr => x_ptr
        r%sx%col => x_col
        r%sx%dg => x_dg
        r%sx%sid => x_sid
        r%sx%pr => x_pr
        r%sx%pc => x_pc
        r%sx%free => x_free
        r%sx%s_reg => x_sreg
        r%sx%s_irr => x_sirr
        r%sy%n = n_node
        r%sy%nnz = nnz_y
        r%sy%ptr => y_ptr
        r%sy%col => y_col
        r%sy%dg => y_dg
        r%sy%sid => y_sid
        r%sy%pr => y_pr
        r%sy%pc => y_pc
        r%sy%free => y_free
        r%sy%s_reg => y_sreg
        r%sy%s_irr => y_sirr
        r%sy%s_sld => y_ssld
        r%niO = niO
        r%nkO = shp(2, 1)
        r%nw = nw
        r%ends = ends
        r%rt = rt
        r%it = it

        call arena_init(ws, rw, iw, sw)
        call k1_rowrun(r, ns, xalg, walls, sloop, sigle, spf, n_ctrl, jctrl, k_mid, xout, ws, status)
        need = (/ ws%highr, ws%highi, ws%highs /)
        call arena_finish(ws)
    end subroutine

end module ohp_bind


subroutine polish_bind(n_node, n_inst, nb, shp, gid, shf, fixed, slide, pitch, X, centre, hold, &
        rings, max_iter, smooth, power, taper, gtol, lrw, rw, liw, iw, lsw, sw, n_it, f_ends)
    use ohp_base
    use ohp_polish
    implicit none
    integer, intent(in) :: n_node, n_inst, nb, lrw, liw, lsw, rings, max_iter, smooth
    integer, intent(in), target :: shp(2, nb), gid(n_inst), shf(n_inst), fixed(n_node), slide(n_node)
    real(dp), intent(in) :: pitch, power, taper, gtol
    real(dp), intent(inout) :: X(2, n_node)
    integer, intent(in) :: centre(n_node), hold(n_node)
    real(dp), intent(inout), target :: rw(lrw)
    integer, intent(inout), target :: iw(liw)
    real(sp), intent(inout), target :: sw(lsw)
    integer, intent(out) :: n_it
    real(dp), intent(out) :: f_ends(2)
    type(ptopo) :: t
    type(arena) :: ws
    type(polish_opts) :: o
    integer :: b, off
    t%nb = nb
    t%n_node = n_node
    t%n_inst = n_inst
    off = 0
    do b = 1, nb
        t%ni(b) = shp(1, b)
        t%nk(b) = shp(2, b)
        t%off(b) = off
        off = off + shp(1, b) * shp(2, b)
    end do
    t%gid => gid
    t%shf => shf
    t%fixed => fixed
    t%slide => slide
    t%pitch = pitch
    o%rings = rings
    o%max_iter = max_iter
    o%smooth = smooth
    o%power = power
    o%taper = taper
    o%gtol = gtol
    call arena_init(ws, rw, iw, sw)
    call polish(t, X, centre, hold, o, ws, n_it, f_ends)
    call arena_finish(ws)
end subroutine
