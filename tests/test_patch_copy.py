"""Patch copies carry every setting, so a _copy hook cannot quietly miss one.

:meth:`~ember.patch.Patch.copy` builds a fresh patch and hands it to the
class's ``_copy`` hook, which must carry whatever that class holds beyond the
limits and label. A hook that forgets an attribute drops that setting
silently. These tests find the settings by introspection rather than by
listing them:

- every concrete class in :mod:`ember.patch` must have a configuration below,
  and that configuration must call every public ``set_*`` method the class
  has, bar those the solver calls to fill in the flow;
- every public data attribute, whether set on the instance or a class
  default that can be overridden per patch, is changed automatically.

A configured patch and its copy are then attached to identical blocks, where
everything derived from the geometry comes out the same, and their whole
state is compared. A new setter, attribute or patch class fails here until it
is configured, and then fails again until its ``_copy`` hook carries it.
"""

import inspect
import numbers

import numpy as np
import pytest

import ember.patch
from ember._struct import StructuredData
from ember.block import Block
from ember.fluid import PerfectFluid

# Base-class setters, which the copy constructor carries as limits and label
_BASE_SETTERS = {"set_i_lim", "set_j_lim", "set_k_lim", "set_label"}

# Setters the solver calls to record the flow, not configuration a copy carries
_RUNTIME_SETTERS = {"set_block_avg", "set_flux_avg", "set_target", "set_uniform"}

# Not compared: the block a patch is attached through, rebuilt on every
# attach; a memo filled on first use; and scratch whose contents are never read
# before they are written
_UNCOMPARED = {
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
_CONFIGURATIONS = {
    "CoolingPatch": (
        dict(i=(0, 2), j=-1, k=(0, 2)),
        [
            (
                "set_cool",
                (),
                dict(
                    type=1,
                    mass=0.01,
                    pstag=1.2e5,
                    tstag=400.0,
                    sangle=10.0,
                    xangle=20.0,
                    mach=0.3,
                    angle_def=0,
                ),
            )
        ],
        {},
    ),
    "CuspPatch": (dict(i=(0, 2), j=(0, 2), k=0), [], {}),
    "InletPatch": (
        dict(i=0),
        [
            ("set_ho_s", (3.0e5, 10.0), {}),
            ("set_Po_To", (1.1e5, 310.0), {}),
            ("set_Alpha", (_SPAN,), {}),
            ("set_Beta", (3.0,), {}),
            ("set_backflow_P", (0.9e5,), {}),
        ],
        {},
    ),
    "InviscidPatch": (dict(i=(0, 2), j=(0, 2), k=0), [], {}),
    "MixingPatch": (dict(i=-1), [], {"_reflective": True}),
    "NonMatchPatch": (dict(i=0, j=(0, 2), k=(0, 2)), [], {}),
    "NotWallPatch": (dict(i=(0, 2), j=0, k=(0, 2)), [], {}),
    "OutletPatch": (
        dict(i=-1),
        [
            ("set_P", (0.95e5,), {}),
            ("set_adjustment", (), dict(rf=0.2)),
            ("set_backflow_ho_s", (3.0e5, 10.0), {}),
            ("set_backflow_Po_To", (1.05e5, 305.0), {}),
            ("set_backflow_Vt", (_SPAN,), {}),
            ("set_throttle", (1.5,), dict(Kp=0.4, Ki=0.003)),
        ],
        {},
    ),
    "PeriodicPatch": (dict(i=(0, 2), j=(0, 2), k=0), [], {}),
    "ProbePatch": (dict(i=(0, 2), j=(0, 2), k=-1), [], {}),
    "RotatingPatch": (
        dict(i=(0, -1), j=0, k=(0, -1)),
        [("set_rpm", (3000.0,), {}), ("set_Omega", (123.0,), {})],
        {},
    ),
}


def _patch_classes():
    """Every concrete patch class :mod:`ember.patch` exports by name."""
    abstract = {"Patch", "RevolutionPatch", "NonReflectingPatch"}
    return sorted(
        name
        for name in ember.patch.__all__
        if inspect.isclass(cls := getattr(ember.patch, name))
        and issubclass(cls, ember.patch.Patch)
        and name not in abstract
    )


def _block():
    """A blade passage with a uniform flow, rebuilt identically on each call."""
    block = Block(shape=(_N, _N, _N))
    Nb = 63
    x = np.linspace(0.0, 1.0, _N)
    r = np.linspace(0.5, 1.5, _N)
    t = np.linspace(0.0, 2.0 * np.pi / Nb, _N)
    xrt = np.stack(np.meshgrid(x, r, t, indexing="ij"), axis=-1)
    block.set_x(xrt[..., 0])
    block.set_r(xrt[..., 1])
    block.set_t(xrt[..., 2])
    block.set_Nb(Nb)
    block.set_fluid(PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72))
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


def _configured(name):
    """A patch of class ``name``, attached and with every setting changed."""
    limits, calls, private = _CONFIGURATIONS[name]
    patch = getattr(ember.patch, name)(**limits)
    block = _block()
    block.patches.append(patch)
    for setter, args, kwargs in calls:
        getattr(patch, setter)(*args, **kwargs)
    for attr, value in private.items():
        setattr(patch, attr, value)
    for attr in _public_data_attributes(patch):
        setattr(patch, attr, _changed(getattr(patch, attr)))
    return patch


def _assert_same(a, b, path):
    """``a`` and ``b`` hold equal values and share no array memory."""
    assert type(a) is type(b), f"{path}: {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, np.ndarray):
        assert not np.shares_memory(a, b), f"{path}: copy shares the original's array"
        assert a.shape == b.shape and a.dtype == b.dtype, path
        assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), path
    elif isinstance(a, StructuredData):
        # A block the patch derived, such as its pitchwise average: by its data
        _assert_same(a._data, b._data, f"{path}._data")
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            _assert_same(a[key], b[key], f"{path}[{key!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and np.isnan(a):
        assert np.isnan(b), path
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def test_every_patch_class_is_configured():
    """A new patch class needs a configuration before its copy can be checked."""
    assert sorted(_CONFIGURATIONS) == _patch_classes()


@pytest.mark.parametrize("name", _patch_classes())
def test_configuration_calls_every_setter(name):
    """A new setter needs calling in the configuration, so its state is checked."""
    cls = getattr(ember.patch, name)
    setters = {
        attr
        for attr in dir(cls)
        if attr.startswith("set_") and callable(getattr(cls, attr))
    }
    called = {setter for setter, _, _ in _CONFIGURATIONS[name][1]}
    assert setters - _BASE_SETTERS - _RUNTIME_SETTERS == called


@pytest.mark.parametrize("route", ["patch", "block"])
@pytest.mark.parametrize("name", _patch_classes())
def test_copy_carries_every_setting(name, route):
    """A copy attached to an identical block holds the same state, unshared.

    Through :meth:`Patch.copy` attached by hand, and through
    :meth:`Block.copy`, which copies its patches.
    """
    patch = _configured(name)
    if route == "patch":
        copy = patch.copy()
        _block().patches.append(copy)
    else:
        copy = patch.block.copy().patches[0]
    assert copy is not patch
    assert copy.block is not patch.block

    state = {k: v for k, v in vars(patch).items() if k not in _UNCOMPARED}
    state_copy = {k: v for k, v in vars(copy).items() if k not in _UNCOMPARED}
    _assert_same(state, state_copy, name)
