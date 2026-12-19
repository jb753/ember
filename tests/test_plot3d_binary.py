"""Tests for binary Plot3D files and blade counts given to the reader.

Modules tested: ember._plot3d, ember.grid (read_plot3d, write_plot3d)
"""

import numpy as np
import pytest

from ember.block import Block
from ember.grid import Grid
from ember.patch import InletPatch, PeriodicPatch


def make_grid():
    """Two blocks of different shapes, one with an inlet, a 20th of an annulus each."""
    blocks = []
    for n, shape in enumerate(((5, 4, 7), (3, 5, 6))):
        x, r, t = np.meshgrid(
            np.linspace(n, n + 1, shape[0]),
            np.linspace(1.0, 1.2, shape[1]),
            # Slanted, so a block spans more than its pitch round the annulus
            np.linspace(0.0, 2.0 * np.pi / 20, shape[2]),
            indexing="ij",
        )
        block = Block(shape=shape)
        block.set_xrt(np.stack((x, r, t + 0.1 * x), axis=-1).astype(np.float32))
        block.set_Nb(20)
        blocks.append(block)
    blocks[0].patches.append(InletPatch(i=0))
    return Grid(blocks)


def write_records(path, grid, dtype, count=True, flag=False):
    """Write `grid` as Fortran unformatted Plot3D of any precision and byte order."""
    order = np.dtype(dtype).str[0]
    records = [np.array([b.shape for b in grid]).astype(order + "i4").tobytes()]
    if count:
        records.insert(0, np.array([len(grid)]).astype(order + "i4").tobytes())
    for b in grid:
        data = [c.astype(dtype).tobytes(order="F") for c in (b.x, b.y, b.z)]
        if flag:
            data.append(np.ones(b.size, order + "i4").tobytes())
        records.append(b"".join(data))
    with open(path, "wb") as f:
        for record in records:
            size = np.array(len(record), order + "i4").tobytes()
            f.write(size + record + size)


def assert_same(a, b):
    assert [x.shape for x in a] == [x.shape for x in b]
    for x, y in zip(a, b):
        np.testing.assert_allclose(x.xrt, y.xrt, atol=1e-6)


def test_binary_round_trip(tmp_path):
    """Coordinates and patches come back, from a smaller file than text."""
    grid = make_grid()
    text, binary, patches = (tmp_path / n for n in ("a.p3d", "b.p3d", "b.fvbnd"))
    grid.write_plot3d(text)
    grid.write_plot3d(binary, patches, binary=True)
    back = Grid.read_plot3d(binary, patches, Nb=[20, 20])
    assert_same(back, grid)
    assert len(back.patches.inlet) == 1
    assert binary.stat().st_size < 0.5 * text.stat().st_size


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("dtype", ["<f4", "<f8", ">f4", ">f8"])
def test_reads_every_variant(tmp_path, dtype, flag):
    """Precision, byte order and a flag for each node are found from the file."""
    grid = make_grid()
    write_records(tmp_path / "a.p3d", grid, dtype, flag=flag)
    assert_same(Grid.read_plot3d(tmp_path / "a.p3d", flip_k=False), grid)


def test_reads_single_block_form(tmp_path):
    """A file of one block may leave out how many there are."""
    grid = Grid([make_grid()[1]])
    write_records(tmp_path / "a.p3d", grid, "<f4", count=False)
    assert_same(Grid.read_plot3d(tmp_path / "a.p3d", flip_k=False), grid)


def test_refuses_binary_without_records(tmp_path):
    path = tmp_path / "a.p3d"
    path.write_bytes(np.array([2, 5, 4, 7, 3, 5, 6], "<i4").tobytes())
    with pytest.raises(ValueError, match="without Fortran record markers"):
        Grid.read_plot3d(path)


def test_refuses_truncated_file(tmp_path):
    path = tmp_path / "a.p3d"
    make_grid().write_plot3d(path, binary=True)
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError, match="cut short"):
        Grid.read_plot3d(path)


def test_blade_counts_are_needed_by_a_slanted_inlet_block(tmp_path):
    """The pitch cannot be told from the extent of a block with slanted lines."""
    grid = make_grid()
    files = tmp_path / "a.p3d", tmp_path / "a.fvbnd"
    grid.write_plot3d(*files, binary=True)
    with pytest.raises(ValueError, match="whole pitch"):
        Grid.read_plot3d(*files)
    assert [b.Nb for b in Grid.read_plot3d(*files, Nb=[20, 20])] == [20, 20]
    with pytest.raises(ValueError, match="3 values for 2 blocks"):
        Grid.read_plot3d(*files, Nb=[20, 20, 20])


@pytest.mark.parametrize("flip_k", [False, True])
def test_patches_are_where_the_coordinates_are(tmp_path, flip_k):
    """The nodes a patch covers are the same ones in both files, however they are
    flipped, as another program that reads the two would have it."""
    grid = Grid([make_grid()[1]])
    grid[0].patches.append(PeriodicPatch(k=0, i=(0, 1)))
    files = tmp_path / "a.p3d", tmp_path / "a.fvbnd"
    grid.write_plot3d(*files, flip_k=flip_k)

    line = files[1].read_text().splitlines()[-1].split()
    i1, _, j1, _, k1, k2 = (int(n) - 1 for n in line[2:8])
    assert k1 == k2
    in_file = Grid.read_plot3d(files[0], flip_k=False)[0]
    np.testing.assert_allclose(in_file.xrt[i1, j1, k1], grid[0].xrt[0, 0, 0], atol=1e-6)

    (patch,) = Grid.read_plot3d(*files, flip_k=flip_k)[0].patches
    assert (patch.kst, patch.ken) == (0, 0)
