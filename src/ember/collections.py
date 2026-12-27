"""Labelled collections of blocks and patches.

These are lists whose items can also be reached by a unique string label, as
:class:`~ember.grid.Grid` reaches its blocks. The patch collections add views
of the patches by type, such as all the inlets:
:class:`BlockPatchCollection` holds one block's patches, and
:class:`GridPatchCollection` is a read-only view of every block's at once.
"""

import logging
import numbers

logger = logging.getLogger(__name__)

_IS_OF_TYPE = {}  # By the name of a type of patch, whether each type met is of it


def _is_index(key):
    """Whether ``key`` is an integer index, Python or numpy; a bool is refused.

    A bool is an int to Python, but nobody means ``True`` as item 1, and a list
    of them reads as a mask, so it raises rather than indexing quietly.
    """
    # Settle the usual case first: the test against numbers.Integral is slow
    if type(key) is int:
        return True
    if isinstance(key, bool):
        raise TypeError(f"{key!r} is a bool, not an index")
    return isinstance(key, numbers.Integral)


def _of_type(patches, name):
    """The patches that are instances of ``ember.patch.<name>``, in order."""
    # ember.patch imports this module back, through the patch modules and
    # ember.block, so the lookup is made at call time.
    import ember.patch  # noqa: PLC0415

    # Asked once of each type and not of each patch, as this is called often in a step
    # and the test is slow with an abstract base class. Some names are of a tuple.
    is_one = _IS_OF_TYPE.setdefault(name, {})
    for p in patches:
        if type(p) not in is_one:
            is_one[type(p)] = issubclass(type(p), getattr(ember.patch, name))
    return [p for p in patches if is_one[type(p)]]


class _LabelledList:
    """Base class for collections with label-based access.

    Provides a standard interface for collections that support both numeric
    indexing and string-based label access. Items in the collection can have
    optional labels that must be unique within the collection.

    Items must have a 'label' attribute and a 'set_label(label)' method.

    """

    def __init__(self, items=None):
        """Initialize with optional list of items.

        Parameters
        ----------
        items : list, optional
            Initial list of items to add to the collection.
        """
        self._items = items or []

        # If items were provided, validate labels for uniqueness
        if items:
            self._validate_initial_labels()

    def _validate_initial_labels(self):
        """Validate that all initial item labels are unique."""
        labels_seen = set()
        for item in self._items:
            label = item.label
            if label is not None:
                if label in labels_seen:
                    raise ValueError(
                        f"Duplicate label '{label}' found in initial items"
                    )
                labels_seen.add(label)

    def _validate_unique_label(self, label, exclude_index=None):
        """Validate that label is unique in collection."""
        if label is None:
            return  # None labels are allowed and don't need to be unique

        for i, item in enumerate(self._items):
            if exclude_index is not None and i == exclude_index:
                continue  # Skip the item being replaced
            if item.label == label:
                raise ValueError(
                    f"Item with label '{label}' already exists in collection"
                )

    def __len__(self):
        """Return number of items in collection."""
        return len(self._items)

    def __iter__(self):
        """Iterate over items in collection."""
        return iter(self._items)

    def __getitem__(self, key):
        """Get item by index, label, slice, or index tuple.

        Parameters
        ----------
        key : int, str, slice, list, or tuple
            Key to access items:
            - int: single item by index
            - str: single item by label
            - slice: new collection with sliced items
            - list/tuple of int: new collection with selected items

        Returns
        -------
        Any or _LabelledList
            Single item (for int/str key) or new collection instance (for slice/tuple).
        """
        if isinstance(key, slice):
            return self._with_items(self._items[key])

        elif isinstance(key, (list, tuple)) and all(_is_index(k) for k in key):
            return self._with_items([self._items[i] for i in key])

        elif _is_index(key):
            return self._items[key]

        elif isinstance(key, str):
            # Single item by label
            for item in self._items:
                if item.label == key:
                    return item
            raise KeyError(f"No item found with label '{key}'")

        else:
            raise TypeError(
                f"Invalid key type: {type(key)}. Expected int, str, slice, or sequence of int."
            )

    def _with_items(self, items):
        """A new collection of the same kind holding ``items``."""
        return self.__class__(items)

    def __setitem__(self, index, item):
        """Set item at index or by label, or insert new item if label doesn't exist.

        Parameters
        ----------
        index : int or str
            Index or label to set. For string labels, if no existing item has this
            label, the item will be appended to the collection.
        item : Any
            Item to set at the given index/label. For string indexing with new labels,
            the item's label must be None, empty, or match the key.

        Notes
        -----
        When using string indexing:
        - If an item with the given label exists, it will be replaced
        - If no item with the given label exists, the item will be appended
        - The item's label will be updated to match the key if it's None or empty
        - If the item has a different non-empty label, a ValueError is raised
        """
        if isinstance(index, str):
            # String indexing by label - find the item and replace it, or append if not found
            for i, existing_item in enumerate(self._items):
                if existing_item.label == index:
                    # Validate new item label compatibility
                    item_label = item.label
                    if item_label and item_label != index:
                        raise ValueError(
                            f"Cannot assign item with label '{item_label}' to key '{index}'. "
                            f"Item label must be None, empty, or match the key '{index}'."
                        )

                    # Set the item label to match the key if it was None or empty
                    if not item_label:
                        item.set_label(index)

                    self._validate_unique_label(item.label, exclude_index=i)
                    self._items[i] = item
                    return

            # No existing item found with this label - insert new item
            item_label = item.label
            if item_label and item_label != index:
                raise ValueError(
                    f"Cannot assign item with label '{item_label}' to key '{index}'. "
                    f"Item label must be None, empty, or match the key '{index}'."
                )

            # Set the item label to match the key if it was None or empty
            if not item_label:
                item.set_label(index)

            # Use append to leverage existing validation and overlap checking
            self.append(item)
        else:
            if not _is_index(index):
                raise TypeError("Index must be int or str")
            if not (-len(self._items) <= index < len(self._items)):
                raise IndexError("Collection index out of range")

            # Validate label uniqueness if item has a label
            if (item_label := item.label) is not None:
                self._validate_unique_label(item_label, exclude_index=index)

            self._items[index] = item

    def __delitem__(self, index):
        """Delete item at index or by label.

        Parameters
        ----------
        index : int or str
            Index or label of item to delete.
        """
        if isinstance(index, str):
            # String indexing by label
            for i, item in enumerate(self._items):
                if item.label == index:
                    del self._items[i]
                    return
            raise KeyError(f"No item found with label '{index}'")
        else:
            if not _is_index(index):
                raise TypeError("Index must be int or str")
            if not (-len(self._items) <= index < len(self._items)):
                raise IndexError("Collection index out of range")

            del self._items[index]

    def __contains__(self, item):
        """Check if item or label is in collection.

        Parameters
        ----------
        item : Any or str
            Item object or label string to check for.

        Returns
        -------
        bool
            True if item is in the collection.
        """
        if isinstance(item, str):
            # String check by label
            return any(existing_item.label == item for existing_item in self._items)
        else:
            # Object check
            return item in self._items

    def append(self, item):
        """Add item to collection.

        Parameters
        ----------
        item : Any
            Item to add to the collection. The item manages its own label.

        Raises
        ------
        ValueError
            If item's label already exists in the collection.
        """
        if (item_label := item.label) is not None:
            self._validate_unique_label(item_label)

        self._items.append(item)

    def clear(self):
        """Remove all items from collection."""
        self._items.clear()

    def extend(self, items):
        """Add multiple items to collection.

        Parameters
        ----------
        items : list
            List of items to add. Each item manages its own label.

        Raises
        ------
        ValueError
            If any item's label already exists in the collection.
        """
        # Validate all item labels first
        existing_labels = set(self.labels)
        new_labels = []

        for item in items:
            item_label = item.label
            if item_label is not None:
                if item_label in existing_labels:
                    raise ValueError(
                        f"Item with label '{item_label}' already exists in collection"
                    )
                if item_label in new_labels:
                    raise ValueError(
                        f"Duplicate label '{item_label}' found in new items"
                    )
                new_labels.append(item_label)

        # Added together, the batch being validated: not through append, which
        # a subclass may override to do per item what its own extend has
        # already done for the batch, such as attaching a patch to its block.
        self._items.extend(items)

    def index(self, item, start=0, stop=None):
        """Return index of first occurrence of item.

        Parameters
        ----------
        item : Any
            Item to find.
        start : int, optional
            Start index for search.
        stop : int, optional
            Stop index for search.

        Returns
        -------
        int
            Index of the item.
        """
        if stop is None:
            return self._items.index(item, start)
        return self._items.index(item, start, stop)

    def insert(self, index, item):
        """Insert item at specific index.

        Parameters
        ----------
        index : int
            Index at which to insert the item.
        item : Any
            Item to insert. The item manages its own label.
        """
        if (item_label := item.label) is not None:
            self._validate_unique_label(item_label)

        self._items.insert(index, item)

    def pop(self, index=-1):
        """Remove and return item at index (default last).

        Parameters
        ----------
        index : int, optional
            Index of item to remove and return. Default is -1 (last item).

        Returns
        -------
        Any
            The removed item.
        """
        if not self._items:
            raise IndexError("pop from empty collection")

        return self._items.pop(index)

    def remove(self, item):
        """Remove first occurrence of item.

        Parameters
        ----------
        item : Any
            Item to remove.
        """
        try:
            self._items.remove(item)
        except ValueError:
            raise ValueError("Item not in collection")

    @property
    def labels(self):
        """List of item labels, in order, including ``None`` for unlabelled items.

        Returns
        -------
        list
            The ``label`` of each item in the collection. Entries are ``None``
            where an item has no label.
        """
        return [item.label for item in self._items]


class _PatchTypeViews:
    """Lists of a collection's patches by type, as plain lists in order.

    A subclass supplies the patches by iteration.
    """

    @property
    def cooling(self):
        """All :py:class:`~ember.patch.CoolingPatch` objects."""
        return _of_type(self, "CoolingPatch")

    @property
    def cusp(self):
        """All :py:class:`~ember.patch.CuspPatch` objects."""
        return _of_type(self, "CuspPatch")

    @property
    def inlet(self):
        """All :py:class:`~ember.patch.InletPatch` objects.

        The inflow side of a mixing plane is not one of these: it shares the
        characteristic base class but is driven by a cross-plane exchange
        rather than a prescribed inflow state, and is a sibling type rather
        than a subclass; see :py:attr:`mixing`.
        """
        return _of_type(self, "InletPatch")

    @property
    def inviscid(self):
        """All :py:class:`~ember.patch.InviscidPatch` objects."""
        return _of_type(self, "InviscidPatch")

    @property
    def mixing(self):
        """All :py:class:`~ember.patch.MixingPatch` objects.

        Both sides of a mixing plane, inflow and outflow.
        """
        return _of_type(self, "MixingPatch")

    @property
    def notwall(self):
        """All :py:class:`~ember.patch.NotWallPatch` objects.

        The collapsed faces of a degenerate block, which are in
        :py:attr:`permeable` because that is where a face is told from a wall,
        and are listed separately here because they are the one member of that
        set nothing flows through.
        """
        return _of_type(self, "NotWallPatch")

    @property
    def outlet(self):
        """All :py:class:`~ember.patch.OutletPatch` objects.

        The outflow side of a mixing plane is not one of these: it shares the
        characteristic base class but is driven by a cross-plane exchange
        rather than a prescribed exit pressure, and is a sibling type rather
        than a subclass; see :py:attr:`mixing`.
        """
        return _of_type(self, "OutletPatch")

    @property
    def periodic(self):
        """All :py:class:`~ember.patch.PeriodicPatch` objects."""
        return _of_type(self, "PeriodicPatch")

    @property
    def permeable(self):
        """Patches through which flow passes (non-wall faces).

        Includes :py:class:`~ember.patch.InletPatch`,
        :py:class:`~ember.patch.OutletPatch`,
        :py:class:`~ember.patch.PeriodicPatch`,
        :py:class:`~ember.patch.MixingPatch`,
        :py:class:`~ember.patch.NonMatchPatch`, and
        :py:class:`~ember.patch.CuspPatch`.
        Used to identify which boundary faces are not solid walls when
        computing block boundary fluxes.
        """
        return _of_type(self, "PERMEABLE_TYPES")

    @property
    def probe(self):
        """All :py:class:`~ember.patch.ProbePatch` objects."""
        return _of_type(self, "ProbePatch")

    @property
    def rotating(self):
        """All :py:class:`~ember.patch.RotatingPatch` objects."""
        return _of_type(self, "RotatingPatch")

    @property
    def slip(self):
        """Patches that impose no friction (permeable faces and inviscid walls).

        Union of :py:attr:`permeable` and
        :py:class:`~ember.patch.InviscidPatch`.
        Used when applying viscous wall functions: faces in this set are
        treated as frictionless so no friction is applied at those boundaries.
        """
        return _of_type(self, "SLIP_TYPES")


class BlockPatchCollection(_PatchTypeViews, _LabelledList):
    """Stores the boundary condition patches for a single :py:class:`~ember.block.Block`.

    Holds a reference to the parent block and provides the standard collection
    interface (``append``, ``extend``, ``insert``, ``del``, integer and string
    indexing, iteration, ``len``) for managing :py:class:`~ember.patch.Patch`
    objects. Adding a patch automatically attaches it to the block, validates
    its limits against the block shape, and checks for spatial overlaps with
    existing patches of the same type. Type-grouped properties (``inlet``,
    ``outlet``, ``periodic``, etc.) return plain lists. Normally accessed via
    :py:attr:`Block.patches <ember.block.Block.patches>` rather than
    instantiated directly.
    """

    def __init__(self, block):
        """Initialise with a reference to the parent block.

        Parameters
        ----------
        block : :py:class:`~ember.block.Block`
            The block whose boundary conditions this collection manages.
        """
        super().__init__()
        self._block = block

    def __getstate__(self):
        """Pickle the patches without their block.

        The reference back would make a pickle of the collection carry the
        whole block, and a cycle that unpickling entered from the collection
        would leave half built. :meth:`ember.block.Block.__setstate__` points
        the collection back at the block that owns it, so a pickled block
        comes back whole while a pickled collection is only its patches.
        """
        state = self.__dict__.copy()
        state["_block"] = None
        return state

    def _with_items(self, items):
        """A collection of ``items`` on the same block, without re-attaching them."""
        result = BlockPatchCollection(self._block)
        result._items = items
        return result

    def _patches_overlap(self, patch1, patch2):
        """Check if two patches of the same type overlap in 3D space."""
        # Only check overlap for patches of the same type
        logger.debug(f"Checking overlap between {patch1} and {patch2}")
        if type(patch1) is not type(patch2):
            logger.debug("Different patch types, no overlap.")
            return False

        # Passive overlay patches (e.g. ProbePatch) may coincide with anything
        if patch1._allow_overlap or patch2._allow_overlap:
            logger.debug("Overlap-exempt patch, no overlap.")
            return False

        # Both patches must be attached to blocks for meaningful comparison
        if patch1._block_ref is None or patch2._block_ref is None:
            logger.debug(
                "One or both patches are not attached to blocks, cannot check overlap."
            )
            return False

        # Early return if either patch is a point (size == 1)
        if patch1.size == 1 or patch2.size == 1:
            logger.debug("One or both patches are points, no overlap.")
            return False

        if patch1.const_dim != patch2.const_dim:
            logger.debug("Different constant dimensions, no overlap.")
            return False

        # Get resolved absolute limits for both patches
        limits1 = patch1.ijk_lim_abs
        limits2 = patch2.ijk_lim_abs
        logger.debug(f"Patch 1 limits (abs): {patch1.ijk_lim_abs.flatten()}")
        logger.debug(f"Patch 2 limits (abs): {patch2.ijk_lim_abs.flatten()}")

        # Different const_dim means no overlap
        if limits1[patch1.const_dim, 0] != limits2[patch2.const_dim, 0]:
            logger.debug(
                f"Constant dimension {patch2.const_dim} values differ: {limits1[patch1.const_dim, 0]} vs {limits2[patch2.const_dim, 0]}, no overlap."
            )
            return False

        # Check overlap in each dimension using simple range overlap logic
        for dim in range(3):
            if dim == patch1.const_dim:
                continue

            start1, end1 = limits1[dim, 0], limits1[dim, 1]
            start2, end2 = limits2[dim, 0], limits2[dim, 1]

            # Two ranges overlap if: max(start1, start2) < min(end1, end2)
            # This excludes touching at boundaries (one-node contact)
            if max(start1, start2) >= min(end1, end2):
                # No overlap in this dimension, so patches don't overlap
                logger.debug(
                    f"No overlap in dimension {dim}: ranges ({start1}, {end1}) and ({start2}, {end2})"
                )
                return False

        logger.debug("Patches overlap.")
        return True

    def _attach_checked(self, patch, others):
        """Attach ``patch`` to the block and raise if it overlaps any of ``others``."""
        patch.attach_to_block(self._block)
        for existing in others:
            if self._patches_overlap(patch, existing):
                raise ValueError(
                    f"Patch of type {type(patch).__name__} overlaps with existing "
                    f"patch (new: {patch._ijk_lim.flatten()}, "
                    f"existing: {existing._ijk_lim.flatten()})"
                )

    def __setitem__(self, index, patch):
        """Attach patch to the block, validate limits and overlaps, then replace.

        The patch being replaced is not counted as an overlap. A label that no
        patch holds yet appends, through :meth:`append`.
        """
        if isinstance(index, str):
            pos = next((i for i, p in enumerate(self._items) if p.label == index), None)
        elif _is_index(index) and -len(self) <= index < len(self):
            pos = index % len(self)
        else:
            pos = None
        if pos is not None:
            self._attach_checked(
                patch, (p for i, p in enumerate(self._items) if i != pos)
            )
        super().__setitem__(index, patch)

    def append(self, patch):
        """Attach patch to the block, validate limits and overlaps, then add."""
        self._attach_checked(patch, self._items)
        super().append(patch)

    def extend(self, patches):
        """Attach each patch to the block, validate limits and overlaps, then add all."""
        for i, patch in enumerate(patches):
            self._attach_checked(patch, self._items)
            for j in range(i):
                if self._patches_overlap(patch, patches[j]):
                    raise ValueError(
                        f"Patch of type {type(patch).__name__} overlaps with another "
                        f"patch in the same batch (patch {i}: "
                        f"{patch._ijk_lim.flatten()}, patch {j}: "
                        f"{patches[j]._ijk_lim.flatten()})"
                    )
        super().extend(patches)

    def insert(self, index, patch):
        """Attach patch to the block, validate limits and overlaps, then insert at index."""
        self._attach_checked(patch, self._items)
        super().insert(index, patch)


class GridPatchCollection(_PatchTypeViews):
    """Read-only aggregate view of all patches across every block in a :py:class:`~ember.grid.Grid`.

    Holds a reference to the parent grid and presents all per-block patches as
    a single flat sequence. Supports integer indexing, slicing, iteration, and
    ``len``, as well as the same type-grouped properties as
    :py:class:`BlockPatchCollection` (``inlet``, ``outlet``, ``periodic``,
    etc.). String-key access and mutation methods (``append``, ``extend``,
    ``insert``, ``del``) are not available. Normally accessed via
    :py:attr:`Grid.patches <ember.grid.Grid.patches>` rather than instantiated
    directly.
    """

    def __init__(self, grid):
        """Initialise with a reference to the parent grid.

        Parameters
        ----------
        grid : :py:class:`~ember.grid.Grid`
            The grid whose block patch collections this view aggregates.
        """
        self._grid = grid

    def __len__(self):
        """Return total number of patches across all blocks."""
        return sum(len(block.patches) for block in self._grid)

    def __iter__(self):
        """Iterate over all patches from all blocks."""
        for block in self._grid:
            yield from block.patches

    def __getitem__(self, index):
        """Get patch by numeric index or slice (no string access)."""
        if isinstance(index, slice):
            return list(self)[index]
        if _is_index(index):
            try:
                return list(self)[index]
            except IndexError:
                raise IndexError("patch index out of range") from None
        raise TypeError("Index must be int or slice (string access not supported)")

    def __contains__(self, patch):
        """Check if patch object is in any block."""
        return any(patch in block.patches for block in self._grid)

    def __repr__(self):
        """String representation of grid patch collection."""
        total = len(self)
        periodic_count = len(self.periodic)
        inlet_count = len(self.inlet)
        outlet_count = len(self.outlet)

        return (
            f"GridPatchCollection(total={total}, "
            f"periodic={periodic_count}, inlet={inlet_count}, "
            f"outlet={outlet_count})"
        )
