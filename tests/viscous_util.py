"""Drive the two viscous kernels the way :meth:`ember.grid.Grid.update_sources`
does, for tests that need the pair rather than the grid method.

Several test modules run the viscous pair on a hand-built block -- the cusp
seam, the periodic seam, the degenerate shapes, and the mu-limit -- and each needs it
slightly differently: one overrides ``i_cusp``, one toggles the seam exchange,
one only wants the composed force. Three copies of the call would be three
chances for a test to drift from production and start gating something
production does not do.

:mod:`test_viscous_phases_golden` deliberately does NOT use this: it feeds
the force a synthetic boundary shell instead of the real one, which is what
makes its two goldens fail independently.
"""

import numpy as np

import ember.block
from ember import _visc


def fill_faces(block, pr_turb):
    """Stress at all ends into ``block.tau_q_faces``. Returns the six."""
    faces, transport, _ = ember.block._carve_viscous(block)
    block._fill_transport_nd(*transport)
    _visc.shell(block, transport, pr_turb, faces)
    return faces


def run_visc_force(block, pr_turb, i_cusp=None, j_cusp=None, rows=0):
    """The force on the cells from the stress that is in ``block.tau_q_faces``.

    Hands ``F_body_nd`` back locked, as update_sources leaves it. ``i_cusp`` and
    ``j_cusp`` default to the block's own; pass ``(0, 0)`` for ``i_cusp`` to run
    with the cusp seam correction switched off, which is how a test isolates it,
    or a narrower ``j_cusp`` to confine it to part of the span. ``rows`` is the
    width of a panel, 0 for the kernel's own.

    Returns ``fvisc``, a float64 copy of ``F_body_nd[..., 1:]``.
    """
    fbody = block.F_body_nd
    fbody.flags.writeable = True
    fbody.fill(0.0)
    mu_turb = block._get_data_by_keys(("mu_turb",), raise_uninit=False, writeable=True)
    faces, transport, scratch = ember.block._carve_viscous(block)
    block._fill_transport_nd(*transport)
    _visc.force(
        block,
        transport,
        pr_turb,
        faces,
        fbody[..., 1:],
        mu_turb,
        cusp=(
            *(block.i_cusp if i_cusp is None else i_cusp),
            *(block.j_cusp if j_cusp is None else j_cusp),
        ),
        rows=rows,
        scratch=scratch,
    )
    # The kernel is mu_turb's producer, so mark it initialised for any later
    # read through the public property.
    block._versions["mu_turb"] += 1
    fbody.flags.writeable = False
    return np.array(fbody[..., 1:], dtype=np.float64)


def run_pair(block, pr_turb, comm=None):
    """Both, with the seam exchange between them, as update_sources runs.

    ``comm`` is a :class:`~ember.periodic_communicator.PeriodicCommunicator`,
    or None to skip the exchange -- which leaves every periodic face reading
    the ``(2*wall - 1)`` ghost its producer seeded instead of the neighbour's
    edge cell, and is how a test measures what the seam is worth.
    """
    fill_faces(block, pr_turb)
    if comm is not None:
        comm.exchange_faces()
    return run_visc_force(block, pr_turb)
