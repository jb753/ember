"""A fully configured patch of every class, for tests that compare patch state.

Used by test_patch_copy.py and test_patch_ref_scales.py. Not a test module
itself. See test_patch_copy.py for how the configurations are kept complete.
"""

import inspect
import numbers

import numpy as np

import ember.patch
from ember._struct import StructuredData
from ember.block import Block
from ember.fluid import PerfectFluid

FLUID = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72)

# Base-class setters, which the copy constructor carries as limits and label
BASE_SETTERS = {"set_i_lim", "set_j_lim", "set_k_lim", "set_label"}

# Setters the solver calls to record the flow, not configuration a copy carries
RUNTIME_SETTERS = {"set_block_avg", "set_flux_avg", "set_step", "set_target"}

# Not compared: the block a patch is attached through, rebuilt on every
# attach; a memo filled on first use; and scratch whose contents are never read
# before they are written
UNCOMPARED = {
    "_block_ref",
    "_block_view",
    "_block_view_offset_1",
    "_lim_abs_memo",
    "_rot_buf",
}

_N = 5
_SPAN = np.linspace(5.0, 10.0, _N)

# Per class: patch limits, then setter calls in order, then private attributes
# set directly, which introspection cannot find. Where two setters fill the
# same slot the later wins, and both are called so both are covered.
CONFIGURATIONS = {
    "CoolingPatch": (
        {"i": (0, 2), "j": -1, "k": (0, 2)},
        [
            (
                "set_cool",
                (),
                {
                    "type": 1,
                    "mass": 0.01,
                    "pstag": 1.2e5,
                    "tstag": 400.0,
                    "sangle": 10.0,
                    "xangle": 20.0,
                    "mach": 0.3,
                    "angle_def": 0,
                },
            )
        ],
        {},
    ),
    "CuspPatch": ({"i": (0, 2), "j": (0, 2), "k": 0}, [], {}),
    "InletPatch": (
        {"i": 0},
        [
            ("set_ho_s", (3.0e5, 10.0), {}),
            ("set_Po_To", (1.1e5, 310.0), {}),
            ("set_Alpha", (_SPAN,), {}),
            ("set_Beta", (3.0,), {}),
            ("set_backflow_P", (0.9e5,), {}),
            ("set_field", ("c", _SPAN), {}),
        ],
        {},
    ),
    "InviscidPatch": ({"i": (0, 2), "j": (0, 2), "k": 0}, [], {}),
    "MixingPatch": ({"i": -1}, [], {"rf_exchange": 0.3}),
    "NonMatchPatch": ({"i": 0, "j": (0, 2), "k": (0, 2)}, [], {}),
    "NotWallPatch": ({"i": (0, 2), "j": 0, "k": (0, 2)}, [], {}),
    "OutletPatch": (
        {"i": -1},
        [
            ("set_P", (0.95e5,), {}),
            ("set_adjustment", (), {"rf": 0.2}),
            ("set_backflow_ho_s", (3.0e5, 10.0), {}),
            ("set_backflow_Po_To", (1.05e5, 305.0), {}),
            ("set_backflow_Vt", (_SPAN,), {}),
            ("set_throttle", (1.5,), {"Kp": 0.4, "Ki": 0.003}),
        ],
        {},
    ),
    "PeriodicPatch": ({"i": (0, 2), "j": (0, 2), "k": 0}, [], {}),
    "ProbePatch": ({"i": (0, 2), "j": (0, 2), "k": -1}, [], {}),
    "RotatingPatch": (
        {"i": (0, -1), "j": 0, "k": (0, -1)},
        [("set_rpm", (3000.0,), {}), ("set_Omega", (123.0,), {})],
        {},
    ),
}


def patch_classes():
    """Every concrete patch class :mod:`ember.patch` exports by name."""
    abstract = {"Patch", "RevolutionPatch", "NonReflectingPatch"}
    return sorted(
        name
        for name in ember.patch.__all__
        if inspect.isclass(cls := getattr(ember.patch, name))
        and issubclass(cls, ember.patch.Patch)
        and name not in abstract
    )


def passage_block(fluid=FLUID, L_ref=None):
    """A blade passage with a uniform flow, rebuilt identically on each call.

    The dimensional geometry and flow are always the same; ``fluid`` and
    ``L_ref`` choose only the scales they are stored against.
    """
    block = Block(shape=(_N, _N, _N))
    if L_ref is not None:
        block.set_L_ref(L_ref)
    Nb = 63
    x = np.linspace(0.0, 1.0, _N)
    r = np.linspace(0.5, 1.5, _N)
    t = np.linspace(0.0, 2.0 * np.pi / Nb, _N)
    xrt = np.stack(np.meshgrid(x, r, t, indexing="ij"), axis=-1)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    block.set_Nb(Nb)
    block.set_fluid(fluid)
    block.set_P_T(1e5, 300.0)
    block.set_Vx(50.0)
    block.set_Vr(0.0)
    block.set_Vt(0.0)
    return block


def _public_data_attributes(patch):
    """Public plain-value attributes, set on the instance or a class default.

    Anything reached through a descriptor -- a method, a property, a view of a
    target row -- is computed rather than held, so it is skipped.
    """
    return sorted(
        name
        for name in dir(patch)
        if not name.startswith("_")
        and not hasattr(type(inspect.getattr_static(patch, name)), "__get__")
    )


def _changed(value):
    """A value of the same kind as ``value`` that differs from it."""
    if isinstance(value, (bool, np.bool_)):
        return not value
    if isinstance(value, numbers.Integral):
        return value + 3
    if isinstance(value, numbers.Real):
        return 0.123 if np.isnan(value) else 1.5 * value + 0.123
    raise TypeError(
        f"no way to change a {type(value).__name__}; teach _changed this type"
    )


def configured(name, block=None):
    """A patch of class ``name``, attached and with every setting changed.

    Attached to ``block``, or to a fresh :func:`passage_block` if none is given.
    """
    limits, calls, private = CONFIGURATIONS[name]
    patch = getattr(ember.patch, name)(**limits)
    block = passage_block() if block is None else block
    block.patches.append(patch)
    for setter, args, kwargs in calls:
        getattr(patch, setter)(*args, **kwargs)
    for attr, value in private.items():
        setattr(patch, attr, value)
    for attr in _public_data_attributes(patch):
        setattr(patch, attr, _changed(getattr(patch, attr)))
    return patch


def assert_same(a, b, path, rtol=0.0, shared_ok=False):
    """``a`` and ``b`` hold equal values, to ``rtol`` for floats.

    Unless ``shared_ok``, no array of ``b`` may share memory with ``a``'s.
    """
    assert type(a) is type(b), f"{path}: {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, np.ndarray):
        if not shared_ok:
            assert not np.shares_memory(a, b), (
                f"{path}: copy shares the original's array"
            )
        assert a.shape == b.shape and a.dtype == b.dtype, path
        if a.dtype.kind in "fc":
            np.testing.assert_allclose(
                b, a, rtol=rtol, atol=rtol, equal_nan=True, err_msg=path
            )
        else:
            assert np.array_equal(a, b), path
    elif isinstance(a, StructuredData):
        # A block the patch derived, such as its pitchwise average: by its data
        assert_same(a._data, b._data, f"{path}._data", rtol, shared_ok)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            assert_same(a[key], b[key], f"{path}[{key!r}]", rtol, shared_ok)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{path}[{i}]", rtol, shared_ok)
    elif isinstance(a, float):
        np.testing.assert_allclose(
            b, a, rtol=rtol, atol=rtol, equal_nan=True, err_msg=path
        )
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def state(patch):
    """The patch's own state: its ``__dict__`` bar :data:`UNCOMPARED`."""
    return {k: v for k, v in vars(patch).items() if k not in UNCOMPARED}
