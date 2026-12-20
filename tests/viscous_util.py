"""Drive the two viscous kernels the way :meth:`ember.grid.Grid.update_sources`
does, for tests that need the pair rather than the grid method.

Several test modules run the viscous pair on a hand-built block -- the cusp
seam, the periodic seam, the degenerate shapes, and the mu-limit -- and each needs it
slightly differently: one overrides ``i_cusp``, one toggles the seam exchange,
one only wants the composed force. The call itself is thirty-odd arguments, so
three copies of it would be three chances for a test to drift from production
and start gating something production does not do.

:mod:`test_viscous_phases_golden` deliberately does NOT use this: it feeds
phase 2 a synthetic boundary shell instead of phase 1's output, which is what
makes its two goldens fail independently.
"""

import numpy as np

import ember._buffers
import ember.block
import ember.fortran


def fill_faces(block, pr_turb):
    """Phase 1: boundary tau/q into ``block.tau_q_faces``. Returns the six."""
    faces = block.tau_q_faces
    ember.fortran.set_tau_q_faces(
        cons=block.conserved_nd,
        t=block.T_nd,
        mu=block.mu_nd,
        cp=block.cp_nd,
        kappa=block.kappa_nd,
        pr_turb=pr_turb,
        wdist=block.wdist_nd,
        fac_lam=block.fac_lam,
        vol=block.vol_nd,
        dai=block.dAi_nd,
        daj=block.dAj_nd,
        dak=block.dAk_nd,
        r=block.r_nd,
        omega_block=block.Omega_nd,
        f_i1=faces[0],
        f_ini=faces[1],
        f_j1=faces[2],
        f_jnj=faces[3],
        f_k1=faces[4],
        f_knk=faces[5],
        **block.ijk_wall_visc,
    )
    return faces


def run_visc_force(block, pr_turb, i_cusp=None, j_cusp=None, jbw=0):
    """Phase 2: interior tau/q and face fluxes into F_body.

    Zeroes ``F_body_nd`` first and hands it back locked, as update_sources
    leaves it. ``i_cusp`` and ``j_cusp`` default to the block's own; pass
    ``(0, 0)`` for ``i_cusp`` to run with the cusp seam correction switched
    off, which is how a test isolates it, or a narrower ``j_cusp`` to confine
    it to part of the span. ``jbw`` is the j-panel width, 0 meaning the
    kernel's own VISC_JAREA.

    Returns ``fvisc``, a float64 copy of ``F_body_nd[..., 1:]``.
    """
    fbody = block.F_body_nd
    fbody.flags.writeable = True
    fbody.fill(0.0)
    mu_turb = block._get_data_by_keys(("mu_turb",), raise_uninit=False, writeable=True)

    i_cusp_start, i_cusp_end = block.i_cusp if i_cusp is None else i_cusp
    j_cusp_start, j_cusp_end = block.j_cusp if j_cusp is None else j_cusp
    faces, tq, planes, rows, vel, transport = ember.block._carve_viscous(block)
    ember.fortran.set_visc_force(
        cons=block.conserved_nd,
        vol=block.vol_nd,
        dai=block.dAi_nd,
        daj=block.dAj_nd,
        dak=block.dAk_nd,
        omega_block=block.Omega_nd,
        r=block.r_nd,
        mu=block.mu_nd,
        fvisc=fbody[..., 1:],
        t=block.T_nd,
        cp=block.cp_nd,
        kappa=block.kappa_nd,
        pr_turb=pr_turb,
        wdist=block.wdist_nd,
        fac_lam=block.fac_lam,
        mu_turb=mu_turb,
        f_i1=faces[0],
        f_ini=faces[1],
        f_j1=faces[2],
        f_jnj=faces[3],
        f_k1=faces[4],
        f_knk=faces[5],
        tq=tq,
        planes=planes,
        rows=rows,
        vel=vel,
        tpool=ember._buffers.omp_pool(
            (block.ni + 1) * (block.nj + 1) * 18
            + block.ni * block.nj * 8
            + block.ni * 12
            + block.ni * vel.shape[1] * 9
        ),
        **block.ijk_wall_visc,
        **block.Omega_wall_nd,
        i_cusp_start=i_cusp_start,
        i_cusp_end=i_cusp_end,
        j_cusp_start=j_cusp_start,
        j_cusp_end=j_cusp_end,
        wall_law=0,
        jbw_in=jbw,
    )
    # The kernel is mu_turb's producer, so mark it initialised for any later
    # read through the public property.
    block._versions["mu_turb"] += 1
    fbody.flags.writeable = False
    return np.array(fbody[..., 1:], dtype=np.float64)


def run_pair(block, pr_turb, comm=None, i_cusp=None, j_cusp=None, jbw=0):
    """Both phases with the seam exchange between them, as update_sources runs.

    ``comm`` is a :class:`~ember.periodic_communicator.PeriodicCommunicator`,
    or None to skip the exchange -- which leaves every periodic face reading
    the ``(2*wall - 1)`` ghost its producer seeded instead of the neighbour's
    edge cell, and is how a test measures what the seam is worth.
    """
    fill_faces(block, pr_turb)
    if comm is not None:
        comm.exchange_faces()
    return run_visc_force(block, pr_turb, i_cusp=i_cusp, j_cusp=j_cusp, jbw=jbw)
