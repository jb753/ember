"""Patch copies carry every setting, so a _copy hook cannot quietly miss one.

:meth:`~ember.patch.Patch.copy` builds a fresh patch and hands it to the
class's ``_copy`` hook, which must carry whatever that class holds beyond the
limits and label. A hook that forgets an attribute drops that setting
silently. These tests find the settings by introspection rather than by
listing them:

- every concrete class in :mod:`ember.patch` must have a configuration in
  ``patch_configurations``, and that configuration must call every public
  ``set_*`` method the class has, bar those the solver calls to fill in the
  flow;
- every public data attribute, whether set on the instance or a class
  default that can be overridden per patch, is changed automatically.

A configured patch and its copy are then attached to identical blocks, where
everything derived from the geometry comes out the same, and their whole
state is compared. A new setter, attribute or patch class fails here until it
is configured, and then fails again until its ``_copy`` hook carries it.
"""

import pytest

import ember.patch
from patch_configurations import (
    BASE_SETTERS,
    CONFIGURATIONS,
    RUNTIME_SETTERS,
    assert_same,
    configured,
    passage_block,
    patch_classes,
    state,
)


def test_every_patch_class_isconfigured():
    """A new patch class needs a configuration before its copy can be checked."""
    assert sorted(CONFIGURATIONS) == patch_classes()


@pytest.mark.parametrize("name", patch_classes())
def test_configuration_calls_every_setter(name):
    """A new setter needs calling in the configuration, so its state is checked."""
    cls = getattr(ember.patch, name)
    setters = {
        attr
        for attr in dir(cls)
        if attr.startswith("set_") and callable(getattr(cls, attr))
    }
    called = {setter for setter, _, _ in CONFIGURATIONS[name][1]}
    assert setters - BASE_SETTERS - RUNTIME_SETTERS == called


@pytest.mark.parametrize("route", ["patch", "block"])
@pytest.mark.parametrize("name", patch_classes())
def test_copy_carries_every_setting(name, route):
    """A copy attached to an identical block holds the same state, unshared.

    Through :meth:`Patch.copy` attached by hand, and through
    :meth:`Block.copy`, which copies its patches.
    """
    patch = configured(name)
    if route == "patch":
        copy = patch.copy()
        passage_block().patches.append(copy)
    else:
        copy = patch.block.copy().patches[0]
    assert copy is not patch
    assert copy.block is not patch.block

    assert_same(state(patch), state(copy), name)
