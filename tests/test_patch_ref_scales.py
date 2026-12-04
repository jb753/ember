"""A change of scales leaves every patch as if it had been configured under them.

Patches hold what they were given in nondimensional form, against the fluid
and length scale of the block they are attached to. When those change, through
:meth:`~ember.block.Block.set_fluid` or :meth:`~ember.block.Block.set_L_ref`,
each patch's ``update_ref_scales`` must re-derive or drop that state, or the
boundary silently imposes the wrong physics.

So a patch of every class, fully configured as in ``patch_configurations``
and with its pitchwise average taken, is moved onto new scales, and compared
with the same patch configured on a block that had those scales from the
start. The dimensional
geometry, flow and prescriptions are the same either way, so the two must hold
the same state, to float32 round-off.
"""

import pytest

from patch_configurations import (
    FLUID,
    assert_same,
    configured,
    passage_block,
    patch_classes,
    state,
)
from ember.fluid import PerfectFluid

_L_REF = 0.3

# Each way of moving a block onto new scales: the fluid it ends on, or None
# for the length scale
_ROUTES = {
    "change_ref": FLUID.change_ref(rho_ref=2.0, V_ref=150.0, Rgas_ref=300.0),
    "change_datum": FLUID.change_datum(P_dtm=2e5, T_dtm=350.0),
    "change_visc": FLUID.change_visc(2.0),
    "other_fluid": PerfectFluid(cp=1100.0, gamma=1.35, mu=2.0e-5, Pr=0.7),
    "L_ref": None,
}


def _averaged(patch):
    """``patch`` with its pitchwise average taken, as the solver does each step.

    That average is a block of its own, stored against the scales in force, so
    it is state a change of scales has to carry over as well.
    """
    if hasattr(patch, "set_block_avg"):
        patch.set_block_avg()
    return patch


@pytest.mark.parametrize("route", list(_ROUTES))
@pytest.mark.parametrize("name", patch_classes())
def test_rescaled_patch_matches_one_configured_on_the_scales(name, route):
    """Configure, then change scales; or change scales, then configure."""
    fluid = _ROUTES[route]

    patch = _averaged(configured(name))
    if fluid is None:
        patch.block.set_L_ref(_L_REF)
        direct = configured(name, passage_block(L_ref=_L_REF))
    else:
        patch.block.set_fluid(fluid)
        direct = configured(name, passage_block(fluid))
    _averaged(direct)

    assert_same(state(direct), state(patch), name, rtol=2e-5, shared_ok=True)
