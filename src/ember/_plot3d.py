"""Plot3D multi-block grid format I/O utilities.

This is a private implementation module backing :meth:`~ember.grid.Grid.read_plot3d`
and :meth:`~ember.grid.Grid.write_plot3d`, which are the public entry points; it is
not meant to be imported directly outside of :mod:`ember.grid`.

It provides read and write functionality for the Plot3D multi-block structured
grid format, a widely-used NASA standard for storing grid coordinates in CFD applications.
The module handles conversion between Ember's Grid objects and Plot3D files, as text or as
Fortran unformatted binary,
with automatic handling of coordinate ordering transformations between Plot3D's (k,j,i)
convention and Ember's (i,j,k) convention. It also includes support for FVBND boundary
condition files which specify patch types and locations on each block. The implementation
includes optional k-axis flipping for proper volume orientation in external tools like
Pointwise, and supports reading and writing multiple blocks with arbitrary grid dimensions.
"""

import numpy as np
from collections import defaultdict
from ember.patch import InletPatch, OutletPatch, MixingPatch, PeriodicPatch


def _parse_boundary_line(label, line, nk=None):
    """Parse a single boundary line into a Patch object and grid number, counting
    back along `k` in blocks of `nk` nodes if given."""
    parts = line.split()
    if len(parts) != 10:
        raise ValueError(f"Invalid boundary line format: {line}")

    # Parse line: type grid-number I-min I-max J-min J-max K-min K-max results_flag norm_dir
    grid_number = int(parts[1]) - 1  # Convert to 0-based
    i_min, i_max = int(parts[2]) - 1, int(parts[3]) - 1  # Convert to 0-based
    j_min, j_max = int(parts[4]) - 1, int(parts[5]) - 1
    k_min, k_max = int(parts[6]) - 1, int(parts[7]) - 1
    if nk is not None:
        k_min, k_max = nk[grid_number] - 1 - k_max, nk[grid_number] - 1 - k_min

    # Determine patch class from label
    if "inlet" in label:
        patch_class = InletPatch
    elif "outlet" in label:
        patch_class = OutletPatch
    elif "mixing" in label:
        patch_class = MixingPatch
    elif "periodic" in label or "interface" in label:
        patch_class = PeriodicPatch
    else:
        raise ValueError(f"Cannot determine patch type from label: {label}")

    patch = patch_class(
        i=(i_min, i_max), j=(j_min, j_max), k=(k_min, k_max), label=label
    )
    return grid_number, patch


def read_fvbnd(fname, nk=None):
    """Load patches from an FVBND file.

    Parameters
    ----------
    fname : str
        Path to the FVBND file
    nk : list of int, optional
        Nodes along k of each block, for a file that goes with coordinates
        whose k-axis is flipped as they are read

    Returns
    -------
    Dict[int, List[Patch]]
        Mapping of block id to list of patches for that block
    """

    with open(fname, "r") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    # Validate header
    if not lines[0].startswith("FVBND"):
        raise ValueError(f"Unexpected header line: {lines[0]}")

    # Find BOUNDARIES section
    try:
        boundaries_idx = lines.index("BOUNDARIES") + 1
    except ValueError:
        raise ValueError("BOUNDARIES section not found")

    # Extract labels and boundaries
    labels = lines[1 : boundaries_idx - 1]
    boundaries = lines[boundaries_idx:]

    # Validate matching counts
    if len(labels) != len(boundaries):
        raise ValueError(
            f"Mismatch: {len(labels)} labels but {len(boundaries)} boundaries"
        )

    # Parse patches and build mapping
    grid_patches = defaultdict(list)
    for label, line in zip(labels, boundaries):
        bid, patch = _parse_boundary_line(label, line, nk)
        grid_patches[bid].append(patch)

    return dict(grid_patches)


def _read_text(filename):
    """Return the coordinates (3, ni, nj, nk) of each block of a text file."""
    with open(filename, "r") as f:
        content = f.read()

    lines = content.strip().split("\n")
    if len(lines) < 1:
        raise ValueError("Plot3D file is empty")

    # Read number of blocks
    try:
        nb = int(lines[0])
    except ValueError:
        raise ValueError("Cannot read number of blocks from Plot3D file")

    if nb <= 0:
        raise ValueError(f"Invalid number of blocks: {nb}")

    if len(lines) < nb + 1:
        raise ValueError("File too short for specified number of blocks")

    # Read block dimensions using numpy
    block_shapes = []
    for i in range(1, nb + 1):
        try:
            dims = np.fromstring(lines[i], sep=" ", dtype=int)
            if len(dims) != 3:
                raise ValueError(
                    f"Block {i} dimensions must have 3 values, got {len(dims)}"
                )
            block_shapes.append(tuple(dims))
        except ValueError as e:
            raise ValueError(f"Cannot read dimensions for block {i}: {e}")

    # Parse coordinate data using numpy
    coord_text = " ".join(lines[nb + 1 :])
    coord_data = np.fromstring(coord_text, sep=" ", dtype=np.float64)

    # Verify coordinate count
    expected_count = sum(ni * nj * nk * 3 for ni, nj, nk in block_shapes)
    if len(coord_data) != expected_count:
        raise ValueError(
            f"Expected {expected_count} coordinates, got {len(coord_data)}"
        )

    # Plot3D holds all X, then all Y, then all Z, with the first index fastest
    ends = np.cumsum([0] + [3 * int(np.prod(shape)) for shape in block_shapes])
    return [
        np.stack([c.reshape(s, order="F") for c in coord_data[a:b].reshape(3, -1)])
        for s, a, b in zip(block_shapes, ends, ends[1:])
    ]


def _read_record(f, order):
    """Return the next record of a Fortran unformatted file, None at its end."""
    head = f.read(4)
    if not head:
        return None
    size = int(np.frombuffer(head, order + "i4")[0])
    data = f.read(size)
    if len(data) != size or f.read(4) != head:
        raise ValueError("Broken record: the file is cut short or not Plot3D.")
    return data


def _read_binary(filename, order):
    """Return the coordinates (3, ni, nj, nk) of each block of a Fortran unformatted
    file of byte order ``order``.

    The records are the number of blocks, the shapes of them all, then the coordinates
    of each block, whose length gives their precision and whether an integer flag for
    each node, which is dropped, follows them. The first is missing from a file of the
    single-block form.
    """
    with open(filename, "rb") as f:
        shapes = _read_record(f, order)
        n_block = 1
        if len(shapes) == 4:
            n_block = int(np.frombuffer(shapes, order + "i4")[0])
            shapes = _read_record(f, order)
        if shapes is None or len(shapes) != 12 * n_block:
            raise ValueError(f"Expected the shapes of {n_block} 3D blocks.")
        coords = []
        for shape in np.frombuffer(shapes, order + "i4").reshape(-1, 3).tolist():
            n_node = int(np.prod(shape))
            data = _read_record(f, order)
            width = None if data is None else len(data) / n_node
            if width not in (12, 16, 24, 28):
                raise ValueError(f"Expected the coordinates of a block of {shape}.")
            dtype = order + ("f4" if width < 24 else "f8")
            xyz = np.frombuffer(data, dtype, count=3 * n_node)
            coords.append(
                np.stack([c.reshape(shape, order="F") for c in xyz.reshape(3, -1)])
            )
    return coords


def _byte_order(filename):
    """Return the byte order of a Fortran unformatted Plot3D file, ``"<"`` or
    ``">"``, or None for a text one."""
    with open(filename, "rb") as f:
        head = f.read(16)
    for order in "<>":
        # The first record is the number of blocks, or the shape of the only one
        size = int(np.frombuffer(head[:4].ljust(4), order + "i4")[0])
        if size in (4, 12):
            return order
    if b"\0" in head:
        raise ValueError(
            "Plot3D file is binary without Fortran record markers, which is not "
            "supported: write it as Fortran unformatted or text."
        )
    return None


def read_plot3d(filename, flip_k=True):
    """Read grid from Plot3D format file.

    Parameters
    ----------
    filename : str
        Input Plot3D grid file to read
    flip_k : bool, optional
        Whether to flip the k-axis to match write_plot3d behavior (default True)

    Returns
    -------
    Grid
        New grid containing blocks with coordinates from Plot3D file

    Raises
    ------
    FileNotFoundError
        If input file does not exist
    ValueError
        If file format is invalid
    """
    # grid.py imports this module back, so this import must stay lazy to
    # avoid a circular import.
    from ember.grid import Grid  # noqa: PLC0415
    from ember.block import Block  # noqa: PLC0415

    order = _byte_order(filename)
    coords = _read_text(filename) if order is None else _read_binary(filename, order)
    blocks = []
    for c in coords:
        xyz = np.moveaxis(c, 0, -1)
        # Apply k-flip to match write_plot3d behavior
        if flip_k:
            xyz = np.flip(xyz, axis=2)
        block = Block(shape=xyz.shape[:3])
        block.set_xyz(xyz)
        blocks.append(block)

    return Grid(blocks)


def infer_Nb(block, rtol=1e-4):
    r"""Recover a block's blade count from its own circumferential extent.

    Plot3D stores coordinates and nothing else, so a block read from one keeps
    the default :math:`N_\mathrm{b} = 1` and hence a pitch of :math:`2\pi`.
    That is fatal for the inlet and outlet, which are characteristic conditions
    and refuse a face spanning less than a whole pitch.

    A turbomachinery block carrying one of those conditions is a single blade
    passage, so its circumferential extent *is* the pitch and the blade count
    follows:

    .. math::

        N_\mathrm{b} = \frac{2\pi}{\theta_\mathrm{max} - \theta_\mathrm{min}}

    This is inference, not data recovery, so it is deliberately narrow: the
    quotient is returned only when it lands on an integer to within ``rtol``,
    and ``None`` otherwise, leaving the block at its default so the patch
    raises its own error rather than the march running against a silently
    invented pitch.

    The one case it gets wrong is a block spanning an exact sub-multiple of a
    passage -- half a passage of a 20-blade row reads as a whole passage of a
    40-blade one -- which is indistinguishable from the coordinates alone. Such
    a block is not periodic and has no business carrying an inlet, but nothing
    here can tell. Set the blade count explicitly with
    :meth:`~ember.block.Block.set_Nb` before attaching the patches if in doubt.

    Parameters
    ----------
    block : ember.block.Block
        Block to measure. Coordinates must already be set.
    rtol : float, optional
        Relative tolerance on the quotient landing an integer. Default 1e-4.

    Returns
    -------
    int or None
        The inferred blade count, or None if the extent does not divide
        :math:`2\pi` a whole number of times.
    """
    extent = float(np.ptp(block.t))
    if extent <= 0.0:
        return None
    quotient = 2.0 * np.pi / extent
    Nb = round(quotient)
    if Nb < 1 or abs(quotient - Nb) > rtol * quotient:
        return None
    return Nb


def write_plot3d(grid, filename, flip_k=True, binary=False):
    """Write grid in Plot3D format.

    Parameters
    ----------
    grid : Grid
        Grid object to write
    filename : str
        Output filename for Plot3D grid file
    flip_k : bool, optional
        Whether to flip the k-axis for proper volume orientation in Pointwise (default True)
    binary : bool, optional
        Whether to write single precision, little endian Fortran unformatted binary
        rather than text (default False)

    Raises
    ------
    ValueError
        If grid is empty (contains no blocks)
    """
    if len(grid) == 0:
        raise ValueError("Cannot write Plot3D file: grid contains no blocks")

    if binary:
        records = [np.array([len(grid)]), np.array([b.shape for b in grid])]
        records = [r.astype("<i4").tobytes() for r in records]
        for block in grid:
            xyz = np.stack([block.x, block.y, block.z])
            xyz = np.flip(xyz, axis=3) if flip_k else xyz
            records.append(b"".join(c.astype("<f4").tobytes(order="F") for c in xyz))
        with open(filename, "wb") as f:
            for record in records:
                size = np.array(len(record), "<i4").tobytes()
                f.write(size + record + size)
        return

    with open(filename, "w") as f:
        # Number of blocks
        nb = len(grid)
        f.write(f"{nb}\n")

        # Size of all blocks
        for block in grid:
            ni, nj, nk = block.shape
            f.write(f"{ni} {nj} {nk}\n")

        # Write block coordinates
        for block in grid:
            xyz = np.stack([block.x, block.y, block.z], axis=-1)

            # Flip k-axis if requested for proper volume orientation
            if flip_k:
                xyz = np.flip(xyz, axis=2)

            # Reshape to Plot3D format following NASA specification:
            # Plot3D expects ALL x-coords, then ALL y-coords, then ALL z-coords
            # with loop order: for k (for j (for i))
            xyz_transposed = xyz.transpose(2, 1, 0, 3)  # (nk, nj, ni, 3)

            # Flatten each coordinate component separately
            x_flat = xyz_transposed[..., 0].flatten()
            y_flat = xyz_transposed[..., 1].flatten()
            z_flat = xyz_transposed[..., 2].flatten()

            # Write coordinates in Plot3D order: all X, then all Y, then all Z
            for coords in [x_flat, y_flat, z_flat]:
                np.savetxt(f, coords, newline=" ", fmt="%.12f")


def _patch_to_line(patch, block_id, patch_index, flip_k):
    """Convert a patch to FVBND boundary line format."""
    # Get patch limits (ember uses 0-based, FVBND uses 1-based)
    i_min, i_max = patch.ist + 1, patch.ien + 1
    j_min, j_max = patch.jst + 1, patch.jen + 1
    k_min, k_max = patch.kst + 1, patch.ken + 1
    if flip_k:
        nk = patch.block.shape[2]
        k_min, k_max = nk + 1 - k_max, nk + 1 - k_min

    results_flag = "F"

    # Determine normal direction based on constant dimension
    const_dim = patch.const_dim
    if const_dim == 0:  # i-constant
        norm_dir = 0 if patch.ist == 0 else -1
    elif const_dim == 1:  # j-constant
        norm_dir = 0 if patch.jst == 0 else -1
    else:  # k-constant
        norm_dir = 0 if k_min == 1 else -1

    return f"{patch_index + 1} {block_id + 1} {i_min} {i_max} {j_min} {j_max} {k_min} {k_max} {results_flag} {norm_dir}"


def write_fvbnd(grid, filename, iregion=0, flip_k=True):
    """Write patches to FVBND format file.

    Parameters
    ----------
    grid : Grid
        Grid object containing blocks with patches
    filename : str
        Output filename for FVBND file
    iregion : int, optional
        Region number for labeling (default 0)
    flip_k : bool, optional
        Whether to flip the k-axis, to go with coordinates that are (default True)
    """
    patches = {}

    # Counters for different patch types
    inlet_count = 0
    outlet_count = 0
    mixing_count = 0
    periodic_count = 0

    # Loop over blocks to get block indexes
    for block_id, block in enumerate(grid):
        # Loop over patches on each block
        for patch in block.patches:
            # Determine patch type and create label
            if isinstance(patch, InletPatch):
                label = f"region_{iregion}_inlet_{inlet_count}"
                inlet_count += 1
            elif isinstance(patch, OutletPatch):
                label = f"region_{iregion}_outlet_{outlet_count}"
                outlet_count += 1
            elif isinstance(patch, MixingPatch):
                label = f"region_{iregion}_mixing_{mixing_count}"
                mixing_count += 1
            elif isinstance(patch, PeriodicPatch):
                label = f"region_{iregion}_periodic_{periodic_count}"
                periodic_count += 1
            else:
                continue  # Skip unknown patch types

            patches[label] = (patch, block_id)

    # Write file
    with open(filename, "w") as f:
        # Header
        f.write("FVBND 1 4\n")

        # Labels
        for label in patches.keys():
            f.write(f"{label}\n")

        # BOUNDARIES section
        f.write("BOUNDARIES\n")

        # Write patch lines
        for patch_index, (label, (patch, block_id)) in enumerate(patches.items()):
            f.write(_patch_to_line(patch, block_id, patch_index, flip_k) + "\n")
