"""What a non-reflecting patch keeps of its prescription, and what it does with it.

Module tested: ember.nonreflecting, ember.inlet, ember.outlet

The target is stored nondimensionally against the fluid's reference scales and
datum and the face's geometry, so the patch also keeps what the caller
prescribed in the caller's own units and converts it again whenever either
changes. A stagnation state is held as stagnation pressure and temperature
however it was given, so a change of fluid keeps the physical state rather
than the numbers.

Test cases:
- test_ho_s_holds_the_stagnation_state_across_a_datum_change
- test_the_later_stagnation_setter_wins: set_ho_s and set_Po_To in either order
- test_prescription_is_copied_when_set: a caller's array changed afterwards
  does not reach a later conversion
- test_resampled_profiles_are_interpolated_by_span_fraction
- test_a_patch_pickled_with_recorded_calls_keeps_its_prescription: EMB files
  written before the prescription was stored load with it intact
"""

import pickle

import numpy as np
import pytest

from ember import block_util
from ember.patch import InletPatch, OutletPatch
from nonreflecting_util import attached, make_block


def _rescaled(fluid):
    """The fluid with its datum and reference scales both moved."""
    return fluid.change_datum(2.0e5, 400.0).change_ref(
        rho_ref=0.7, V_ref=250.0, Rgas_ref=300.0
    )


def _stagnation_nd(fluid, Po, To):
    """Nondimensional (ho, s) of a stagnation state under ``fluid``."""
    rho, u = fluid.set_P_T(Po / fluid.P_ref, To / fluid.T_ref)
    return fluid.get_h(rho, u), fluid.get_s(rho, u)


@pytest.mark.parametrize("cls, face", [(InletPatch, 0), (OutletPatch, -1)])
def test_ho_s_holds_the_stagnation_state_across_a_datum_change(cls, face):
    block = make_block()
    patch = cls(i=face)
    block.patches.append(patch)
    setter = patch.set_ho_s if cls is InletPatch else patch.set_backflow_ho_s
    setter(3.05e5, 12.0)
    # The stagnation state those numbers meant under the original fluid
    fluid = block.fluid
    rho, u = fluid.set_h_s(3.05e5 / fluid.u_ref, 12.0 / fluid.Rgas_ref)
    Po, To = fluid.get_P(rho, u) * fluid.P_ref, fluid.get_T(rho, u) * fluid.T_ref

    block.set_fluid(_rescaled(fluid))

    ho_nd, s_nd = _stagnation_nd(block.fluid, Po, To)
    np.testing.assert_allclose(patch._target[..., 0], ho_nd, rtol=1e-5)
    np.testing.assert_allclose(patch._target[..., 1], s_nd, rtol=1e-5)


@pytest.mark.parametrize("last", ["ho_s", "Po_To"])
def test_the_later_stagnation_setter_wins(last):
    block, patch = attached("inlet")
    fluid = block.fluid
    rho, u = fluid.set_h_s(3.05e5 / fluid.u_ref, 12.0 / fluid.Rgas_ref)
    implied = (fluid.get_P(rho, u) * fluid.P_ref, fluid.get_T(rho, u) * fluid.T_ref)
    if last == "ho_s":
        patch.set_Po_To(2.4e5, 460.0)
        patch.set_ho_s(3.05e5, 12.0)
        Po, To = implied
    else:
        patch.set_ho_s(3.05e5, 12.0)
        patch.set_Po_To(2.4e5, 460.0)
        Po, To = 2.4e5, 460.0

    block.set_fluid(_rescaled(fluid))

    ho_nd, s_nd = _stagnation_nd(block.fluid, Po, To)
    np.testing.assert_allclose(patch.ho_nd, ho_nd, rtol=1e-5)
    np.testing.assert_allclose(patch.s_nd, s_nd, rtol=1e-5)


def test_prescription_is_copied_when_set():
    block, patch = attached("outlet")
    nspan = patch.shape[patch.span_dim]
    P = np.full(nspan, 1.0e5)
    patch.set_P(P)
    P[:] = 2.0e5  # the caller reuses its array

    block.set_fluid(block.fluid.change_ref(rho_ref=0.7, V_ref=250.0))

    np.testing.assert_allclose(patch.P, 1.0e5, rtol=1e-5)


@pytest.mark.parametrize("kind", ["inlet", "outlet"])
def test_resampled_profiles_are_interpolated_by_span_fraction(kind):
    """Profiles linear in span fraction come through a coarsening exactly."""

    def configure(patch):
        spf = patch.spf
        if kind == "inlet":
            patch.set_Po_To(1.6e5 + 2.0e4 * spf, 330.0)
            patch.set_Alpha(-5.0 + 10.0 * spf)
            patch.set_Beta(4.0 * spf)
        else:
            patch.set_P(1.0e5 + 3.0e3 * spf)
            patch.set_backflow_Vt(20.0 * spf)

    fine, patch = attached(kind, nspan=13)
    configure(patch)
    coarse = block_util.resample(fine, (1.0, 0.5, 1.0))
    (clone,) = coarse.patches
    assert clone.shape[clone.span_dim] < patch.shape[patch.span_dim]

    # The same profiles prescribed on the coarse block from the start
    fresh = type(clone)(**{"i": 0 if kind == "inlet" else -1})
    reference = coarse.copy(keep_patches=False)
    reference.patches.append(fresh)
    configure(fresh)

    rows = list(fresh._target_setters) + (
        [3] if kind == "outlet" else []
    )  # backflow Vt is optional, so not among the setters
    np.testing.assert_allclose(
        clone._target[..., rows], fresh._target[..., rows], rtol=1e-5, atol=1e-7
    )


def test_a_patch_pickled_with_recorded_calls_keeps_its_prescription():
    """A file from before the prescription was stored holds the setter calls."""
    block, patch = attached("inlet")
    patch.set_Po_To(2.4e5, 460.0)
    patch.set_Alpha(5.0)
    # The state as such a file holds it: the calls, and nothing else of them
    patch.__dict__.pop("_prescribed", None)
    patch.__dict__["_target_calls"] = {
        "set_Po_To": ((2.4e5, 460.0), {}),
        "set_Alpha": ((5.0,), {}),
        "set_Beta": ((0.0,), {}),
    }

    restored = pickle.loads(pickle.dumps(block))
    (patch,) = restored.patches
    restored.set_fluid(_rescaled(restored.fluid))

    ho_nd, s_nd = _stagnation_nd(restored.fluid, 2.4e5, 460.0)
    np.testing.assert_allclose(patch.ho_nd, ho_nd, rtol=1e-5)
    np.testing.assert_allclose(patch.s_nd, s_nd, rtol=1e-5)
    np.testing.assert_allclose(patch.tanAlpha, np.tan(np.radians(5.0)), rtol=1e-5)
