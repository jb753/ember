"""Tests for throttle state recording in ConvergenceHistory."""

import contextlib
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from ember.convergence_history import ConvergenceHistory
from ember.fluid import PerfectFluid
from ember.grid import ConvergenceStep

_DATA = Path(__file__).parent / "data"


@contextlib.contextmanager
def _tmp_path(suffix):
    """A temp file path that isn't held open, unlike tempfile.NamedTemporaryFile.

    write_cnv/read_cnv each open the path themselves; NamedTemporaryFile's
    own open handle blocks that second open on Windows (PermissionError),
    even though the same pattern is harmless on POSIX.
    """
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        yield path
    finally:
        os.unlink(path)


P0 = 101325.0
_FLUID = PerfectFluid(cp=1005.0, gamma=1.4, mu=1.8e-5, Pr=0.72)


def _throttle_conv(mdot_target, mdot_throttle, dP_throttle):
    """A ConvergenceStep carrying only throttle state (flow monitors left NaN)."""
    return ConvergenceStep(
        residual=np.full(5, np.nan, np.float32),
        mdot=np.full(2, np.nan, np.float32),
        ho=np.full(2, np.nan, np.float32),
        s=np.full(2, np.nan, np.float32),
        mdot_target=mdot_target,
        mdot_throttle=mdot_throttle,
        dP_throttle=dP_throttle,
    )


@pytest.fixture
def hist_with_throttle():
    """Create a minimal ConvergenceHistory for testing throttle recording."""
    # Create a small history directly (not from_grid, to avoid grid setup complications)
    hist = ConvergenceHistory(shape=(10,))
    hist._set_metadata_by_key("n_node", 100)
    hist._set_metadata_by_key("fluid", _FLUID)
    hist._set_metadata_by_key("_time_start", 0.0)
    hist._set_metadata_by_key("i_log", -1)
    # Mark all data keys as initialized
    for k in hist._data_keys:
        hist._versions[k] += 1
    return hist


def test_throttle_shape(hist_with_throttle):
    """Test throttle compound property shape."""
    hist = hist_with_throttle
    for i in range(3):
        hist.record_convergence(i, _throttle_conv(1.0, 0.95, 101325.0))
    # throttle shape should be (n_steps_allocated, 3)
    throttle = hist.throttle
    assert throttle.shape[1] == 3, f"Expected second dimension 3, got {throttle.shape}"
    assert throttle.shape[0] == 10, (
        f"Expected first dimension 10 (allocated), got {throttle.shape[0]}"
    )


def test_record_throttle_inactive(hist_with_throttle):
    """Test that Throt line is absent when mdot_target=0."""
    hist = hist_with_throttle
    hist.record_convergence(0, _throttle_conv(0.0, 0.5, 101325.0))
    msg = hist.format_message()
    assert "Throt" not in msg, "Throt line should not appear when mdot_target=0"


def test_record_throttle_active(hist_with_throttle):
    """Test that Throt line appears when mdot_target > 0."""
    hist = hist_with_throttle
    hist.record_convergence(0, _throttle_conv(1.0, 0.95, 101325.0))
    msg = hist.format_message()
    assert "Throt" in msg, "Throt line should appear when mdot_target > 0"
    assert "mdot=0.9500/1.0000 kg/s" in msg


def test_record_throttle_err_sign(hist_with_throttle):
    """Test that error sign is correct when mdot_throttle < mdot_target."""
    hist = hist_with_throttle
    mdot_target = 1.0
    mdot_throttle = 0.9  # 10% below target
    hist.record_convergence(0, _throttle_conv(mdot_target, mdot_throttle, 101325.0))
    msg = hist.format_message()
    expected_err = (mdot_throttle - mdot_target) / mdot_target  # -0.1
    assert f"err={expected_err:+.3f}" in msg, f"Error sign incorrect in message: {msg}"
    assert "err=-0.100" in msg


def test_record_throttle_nan_passthrough(hist_with_throttle):
    """Test that NaN values are stored and don't crash format_message."""
    hist = hist_with_throttle
    hist.record_convergence(0, _throttle_conv(1.0, np.nan, np.nan))
    msg = hist.format_message()
    # Should not crash and should still contain Thr line
    assert "Thr" in msg


def test_record_convergence_explicit_time(hist_with_throttle):
    """An explicit time (seconds) is stored verbatim, bypassing the wall clock."""
    hist = hist_with_throttle
    # 2.5 s at _TIME_SCALE = 1e-3 s/unit -> 2500 stored units.
    hist.record_convergence(0, _throttle_conv(1.0, 0.95, P0), time=2.5)
    assert hist.time[0] == pytest.approx(2.5 / ConvergenceHistory._TIME_SCALE)


# ---------------------------------------------------------------------------
# read_cnv / write_cnv round-trip
# ---------------------------------------------------------------------------


def test_read_cnv_returns_instance():
    """read_cnv returns a ConvergenceHistory instance."""
    hist = ConvergenceHistory.read_cnv(_DATA / "duct.cnv")
    assert isinstance(hist, ConvergenceHistory)


def test_read_cnv_roundtrip_steps():
    """Round-trip write_cnv/read_cnv preserves step count and values."""
    orig = ConvergenceHistory.read_cnv(_DATA / "duct.cnv")
    with _tmp_path(".cnv") as path:
        orig.write_cnv(path)
        reloaded = ConvergenceHistory.read_cnv(path)
    n = orig.i_log + 1
    assert reloaded.i_log + 1 == n
    assert np.array_equal(reloaded.i_step[:n], orig.i_step[:n])


def test_read_cnv_roundtrip_mdot():
    """Round-trip preserves mdot arrays."""
    orig = ConvergenceHistory.read_cnv(_DATA / "duct.cnv")
    with _tmp_path(".cnv") as path:
        orig.write_cnv(path)
        reloaded = ConvergenceHistory.read_cnv(path)
    n = orig.i_log + 1
    assert np.array_equal(reloaded.mdot_nd[:n, 0], orig.mdot_nd[:n, 0])
    assert np.array_equal(reloaded.mdot_nd[:n, -1], orig.mdot_nd[:n, -1])


def test_read_cnv_roundtrip_residual():
    """Round-trip preserves drho residual."""
    orig = ConvergenceHistory.read_cnv(_DATA / "duct.cnv")
    with _tmp_path(".cnv") as path:
        orig.write_cnv(path)
        reloaded = ConvergenceHistory.read_cnv(path)
    n = orig.i_log + 1
    assert np.array_equal(reloaded.residual[:n, 0], orig.residual[:n, 0])


def test_read_cnv_roundtrip_metadata():
    """Round-trip preserves grid metadata (node count)."""
    orig = ConvergenceHistory.read_cnv(_DATA / "duct.cnv")
    with _tmp_path(".cnv") as path:
        orig.write_cnv(path)
        reloaded = ConvergenceHistory.read_cnv(path)
    assert reloaded._get_metadata_by_key("n_node") == orig._get_metadata_by_key(
        "n_node"
    )


def test_read_cnv_compressed_roundtrip():
    """Compressed write_cnv round-trip is readable by read_cnv."""
    orig = ConvergenceHistory.read_cnv(_DATA / "duct.cnv")
    with _tmp_path(".cnv.gz") as path:
        orig.write_cnv(path, compress=True)
        reloaded = ConvergenceHistory.read_cnv(path)
    assert reloaded.i_log == orig.i_log


# ---------------------------------------------------------------------------
# to_json
# ---------------------------------------------------------------------------


def test_to_json_creates_files(hist_with_throttle, tmp_path):
    """to_json writes the three expected JSON files."""

    hist = hist_with_throttle
    hist.record_convergence(
        0,
        ConvergenceStep(
            residual=np.full(5, 1e-3, dtype=np.float32),
            mdot=np.array([1.0, 1.0], dtype=np.float32),
            ho=np.array([300000.0, 300000.0], dtype=np.float32),
            s=np.array([1000.0, 1010.0], dtype=np.float32),
        ),
    )
    hist.to_json(str(tmp_path))
    for name in ("convergence_err_mdot", "convergence_work", "convergence_loss"):
        assert (tmp_path / f"{name}.json").exists(), f"{name}.json not created"


def test_to_json_format(hist_with_throttle, tmp_path):
    """Each JSON file contains a list of {'x': ..., 'y': ...} dicts."""
    import json

    hist = hist_with_throttle
    hist.record_convergence(
        0,
        ConvergenceStep(
            residual=np.full(5, 1e-3, dtype=np.float32),
            mdot=np.array([1.0, 1.0], dtype=np.float32),
            ho=np.array([300000.0, 300000.0], dtype=np.float32),
            s=np.array([1000.0, 1010.0], dtype=np.float32),
        ),
    )
    hist.to_json(str(tmp_path))
    n = hist.i_log + 1
    for name in ("convergence_err_mdot", "convergence_work", "convergence_loss"):
        rows = json.loads((tmp_path / f"{name}.json").read_text())
        assert isinstance(rows, list)
        assert len(rows) == n
        assert all("x" in r and "y" in r for r in rows)


def test_to_json_x_matches_steps(hist_with_throttle, tmp_path):
    """x values in convergence_err_mdot.json match recorded i_step values."""
    import json

    hist = hist_with_throttle
    for i in range(4):
        hist.record_convergence(
            i * 10,
            ConvergenceStep(
                residual=np.full(5, 1e-3, dtype=np.float32),
                mdot=np.array([1.0, 1.0], dtype=np.float32),
                ho=np.array([300000.0, 300000.0], dtype=np.float32),
                s=np.array([1000.0, 1010.0], dtype=np.float32),
            ),
        )
    hist.to_json(str(tmp_path))
    n = hist.i_log + 1
    rows = json.loads((tmp_path / "convergence_err_mdot.json").read_text())
    x_vals = [r["x"] for r in rows]
    expected = [float(hist.i_step[i]) for i in range(n)]
    assert x_vals == expected


def _conv():
    """A ConvergenceStep with every flow monitor finite."""
    return ConvergenceStep(
        residual=np.full(5, 1e-3, dtype=np.float32),
        mdot=np.array([1.0, 1.0], dtype=np.float32),
        ho=np.array([300000.0, 300000.0], dtype=np.float32),
        s=np.array([1000.0, 1010.0], dtype=np.float32),
    )


def _record(hist, i_step):
    """Log one step carrying a full set of finite flow monitors."""
    hist.record_convergence(i_step, _conv())


def test_trim_drops_unfilled_records(hist_with_throttle):
    """A part-filled history trims to the steps actually logged."""
    hist = hist_with_throttle
    for i in range(4):
        _record(hist, i * 10)

    assert hist.shape == (10,)
    assert np.isnan(hist.i_step[4:]).all()  # tail never written

    trimmed = hist.trim()

    assert trimmed.shape == (4,)
    assert trimmed.i_log == 3
    assert trimmed.i_log + 1 == trimmed.shape[0]  # the invariant trim preserves
    np.testing.assert_array_equal(trimmed.i_step, [0.0, 10.0, 20.0, 30.0])
    assert np.isfinite(trimmed.i_step).all()
    assert np.isfinite(trimmed.err_mdot).all()
    assert np.isfinite(trimmed.zeta).all()


def test_trim_of_full_history_preserves_every_record(hist_with_throttle):
    """A march that ran to completion loses no data, and keeps its shape."""
    hist = hist_with_throttle
    for i in range(10):
        _record(hist, i * 10)
    assert hist.i_log == 9  # every allocated row filled

    trimmed = hist.trim()

    assert trimmed.shape == hist.shape
    assert trimmed.i_log == hist.i_log
    np.testing.assert_array_equal(trimmed.i_step, hist.i_step)
    np.testing.assert_array_equal(trimmed.residual, hist.residual)
    np.testing.assert_array_equal(trimmed.err_mdot, hist.err_mdot)
    np.testing.assert_array_equal(trimmed.zeta, hist.zeta)


def test_trim_returns_independent_copy(hist_with_throttle):
    """trim never aliases the original, so the full allocation can be dropped."""
    hist = hist_with_throttle
    for i in range(10):
        _record(hist, i * 10)  # fill it, the case where a view is most tempting

    trimmed = hist.trim()

    assert trimmed is not hist
    assert not np.shares_memory(trimmed._data, hist._data)
    assert trimmed._metadata is not hist._metadata

    trimmed._set_metadata_by_key("i_log", 0)
    assert hist.i_log == 9


def test_trim_preserves_diverged_flag(hist_with_throttle):
    """The diverged flag survives the trim it exists to justify."""
    hist = hist_with_throttle
    hist.diverged = True
    assert hist.trim().diverged is True


def _hist_with_zeta(zeta_series, n_step_log=100):
    """A fully-logged history whose entropy rise follows ``zeta_series``.

    zeta = s_out - s_in, so hold the inlet entropy at 0 and drive the outlet
    with the requested series. i_step advances by ``n_step_log`` per record.
    """
    n = len(zeta_series)
    hist = ConvergenceHistory(shape=(n,))
    hist._set_metadata_by_key("n_node", 100)
    hist._set_metadata_by_key("fluid", _FLUID)
    hist._set_metadata_by_key("_time_start", 0.0)
    hist._set_metadata_by_key("i_log", -1)
    for k in hist._data_keys:
        hist._versions[k] += 1
    for i, z in enumerate(zeta_series):
        hist.record_convergence(
            i * n_step_log,
            ConvergenceStep(
                residual=np.full(5, 1.0, dtype=np.float32),
                mdot=np.array([1.0, 1.0], dtype=np.float32),
                ho=np.zeros(2, dtype=np.float32),
                s=np.array([0.0, z], dtype=np.float32),
            ),
        )
    return hist


def test_find_settling_record_ramp_then_plateau():
    """Settling record is the first plateau step once zeta stops climbing."""
    # Rise 0..5 then flat: tail-mean target = 5, band = 0.01*5. The last record
    # outside the band is the last "4" at index 4, so settling lands at index 5.
    hist = _hist_with_zeta([0, 1, 2, 3, 4, 5, 5, 5, 5, 5])
    idx = hist.find_settling_record()
    assert idx == 5
    assert int(hist.i_step[idx]) == 500


def test_find_settling_record_flat_returns_zero():
    """A flat zeta has zero swing (degenerate band) and settles from the start."""
    hist = _hist_with_zeta([3, 3, 3, 3, 3])
    assert hist.find_settling_record() == 0


def test_find_settling_record_overshoot_uses_last_exit():
    """An overshoot that dips into the band and back out settles at the last exit."""
    # zeta touches the target (5) at index 1, overshoots to 10 at index 2, then
    # settles. First-entry would wrongly report index 1; last-exit reports 3.
    hist = _hist_with_zeta([0, 5, 10, 5, 5, 5])
    assert hist.find_settling_record() == 3


# ---------------------------------------------------------------------------
# check_convergence
# ---------------------------------------------------------------------------


def _make_hist_with_energy_residual(res_energy, di_step=10):
    """History whose energy residual (column 4) follows ``res_energy``.

    The other four residual columns are held at a constant 1.0, so a check that
    read the wrong column would see no decay and no slope.
    """
    res_energy = np.asarray(res_energy, dtype=np.float32)
    n = len(res_energy)
    hist = ConvergenceHistory(shape=(n,))
    hist._set_metadata_by_key("n_node", 100)
    hist._set_metadata_by_key("fluid", _FLUID)
    hist._set_metadata_by_key("_time_start", 0.0)
    hist._set_metadata_by_key("i_log", -1)
    for k in hist._data_keys:
        hist._versions[k] += 1
    for i in range(n):
        hist.record_convergence(
            i * di_step,
            ConvergenceStep(
                residual=np.array(
                    [1.0, 1.0, 1.0, 1.0, res_energy[i]], dtype=np.float32
                ),
                mdot=np.array([1.0, 1.0], dtype=np.float32),
                ho=np.array([300000.0, 300000.0], dtype=np.float32),
                s=np.array([1000.0, 1010.0], dtype=np.float32),
            ),
        )
    return hist


def test_check_convergence_no_args_reports_only_divergence():
    """A bare check_convergence() is True unless the march diverged."""
    hist = _make_hist_with_energy_residual(np.logspace(-2, -6, 20))
    assert hist.check_convergence() is True
    hist.diverged = True
    assert hist.check_convergence() is False


def test_check_convergence_diverged_ignores_residual():
    """A diverged flag wins even when the residual would satisfy every check."""
    hist = _make_hist_with_energy_residual(np.logspace(-2, -8, 20))
    hist.diverged = True
    # Thresholds the finite residual would easily pass, yet still False.
    assert hist.check_convergence(decay=1.0, slope=1.0) is False


def test_check_convergence_decay_decades():
    """decay counts decades fallen from the peak energy residual."""
    hist = _make_hist_with_energy_residual(np.logspace(-2, -6, 20))  # 4 decades
    assert hist.check_convergence(decay=3.0) is True
    assert hist.check_convergence(decay=5.0) is False


def test_check_convergence_decay_reads_energy_column():
    """decay looks at drhoe (column 4), not another residual."""
    # Energy residual is flat; a wrong-column read would also see the flat 1.0
    # columns and still report no decay, so instead give energy the only decay.
    hist = _make_hist_with_energy_residual(np.logspace(-1, -7, 20))  # 6 decades
    assert hist.check_convergence(decay=5.0) is True


def _make_hist_with_one_residual(column, values):
    """History from a solver that reports one residual and leaves the rest NaN."""
    hist = _make_hist_with_energy_residual(np.ones(len(values)))
    residual = np.full((len(values), 5), np.nan, dtype=np.float32)
    residual[:, column] = values
    hist._set_data_by_keys(hist._RESIDUAL_KEYS, residual)
    return hist


@pytest.mark.parametrize(
    "column, equation",
    list(enumerate(["drho", "drhoVx", "drhoVr", "drhorVt", "drhoe"])),
)
def test_check_convergence_equation_selects_residual(column, equation):
    """decay and slope judge the residual that is named."""
    hist = _make_hist_with_one_residual(column, np.logspace(-2, -6, 20))
    assert hist.check_convergence(decay=3.0, equation=equation) is True
    assert hist.check_convergence(decay=5.0, equation=equation) is False
    assert hist.check_convergence(slope=1e-3, equation=equation) is False


@pytest.mark.parametrize("criterion", [{"decay": 3.0}, {"slope": 1e-3}])
def test_check_convergence_missing_residual_raises(criterion):
    """A residual that was not reported is an error, naming those that were."""
    hist = _make_hist_with_one_residual(1, np.logspace(-2, -6, 20))
    with pytest.raises(ValueError, match=r"no drhoe residual; it holds \['drhoVx'\]"):
        hist.check_convergence(**criterion)
    # Divergence alone reads no residual
    assert hist.check_convergence() is True


def test_check_convergence_gap_in_residual_fails():
    """A NaN record is not mistaken for convergence."""
    res = np.logspace(-2, -6, 20)
    res[10] = np.nan
    hist = _make_hist_with_energy_residual(res)
    assert hist.check_convergence(decay=1.0) is False
    assert hist.check_convergence(slope=10.0) is False


def test_check_convergence_unknown_equation_raises():
    """A misspelt equation is refused, even with no criterion to read it."""
    hist = _make_hist_with_energy_residual(np.logspace(-2, -6, 20))
    with pytest.raises(ValueError, match="equation must be one of"):
        hist.check_convergence(equation="energy")


def test_check_convergence_slope_flat_tail_passes():
    """A residual whose last fifth is flat has ~zero slope there."""
    res = np.concatenate(
        [np.logspace(-2, -6, 16), np.full(4, 1e-6)]
    )  # falls, then flat
    hist = _make_hist_with_energy_residual(res)
    assert hist.check_convergence(slope=1e-3) is True


def test_check_convergence_slope_falling_tail_fails():
    """A residual still falling over its tail exceeds a small slope tolerance."""
    hist = _make_hist_with_energy_residual(np.logspace(-2, -6, 20))
    assert hist.check_convergence(slope=1e-3) is False


def test_check_convergence_cfl_scales_slope():
    """A larger cfl stretches pseudo-time, shrinking the slope magnitude."""
    res = np.logspace(-2, -6, 20).astype(np.float32)
    hist = _make_hist_with_energy_residual(res)
    n = 20
    n_fit = max(2, -(-n // 5))
    i_tail = hist.i_step[n - n_fit : n]
    m1 = abs(np.polyfit(i_tail, np.log10(res[n - n_fit :]), 1)[0])
    # cfl=2 halves the slope; pick a threshold between m1/2 and m1.
    thr = 0.75 * m1
    assert hist.check_convergence(slope=thr, cfl=1.0) is False
    assert hist.check_convergence(slope=thr, cfl=2.0) is True


def test_throttle_round_trips_through_cnv():
    """The throttle columns survive a write and a read."""
    hist = ConvergenceHistory(shape=(4,))
    hist._set_metadata_by_key("n_node", 100)
    hist._set_metadata_by_key("fluid", _FLUID)
    hist._set_metadata_by_key("_time_start", 0.0)
    hist._set_metadata_by_key("i_log", -1)
    for k in hist._data_keys:
        hist._versions[k] += 1
    hist.record_convergence(0, _throttle_conv(1.0, 0.9, -50.0))

    with _tmp_path(".cnv") as path:
        hist.write_cnv(path)
        back = ConvergenceHistory.read_cnv(path)

    assert back.throttle[0] == pytest.approx(np.array([1.0, 0.9, -50.0]), rel=1e-5)


def _hist_with_mdot(mdot_in, mdot_out, n_step_log=100):
    """A fully-logged history whose inlet and outlet mass flows follow the
    given series, one record every ``n_step_log`` steps."""
    n = len(mdot_in)
    hist = ConvergenceHistory(shape=(n,))
    hist._set_metadata_by_key("n_node", 100)
    hist._set_metadata_by_key("fluid", _FLUID)
    hist._set_metadata_by_key("_time_start", 0.0)
    hist._set_metadata_by_key("i_log", -1)
    for k in hist._data_keys:
        hist._versions[k] += 1
    for i, (a, b) in enumerate(zip(mdot_in, mdot_out)):
        hist.record_convergence(
            i * n_step_log,
            ConvergenceStep(
                residual=np.full(5, 1.0, dtype=np.float32),
                mdot=np.array([a, b], dtype=np.float32),
                ho=np.zeros(2, dtype=np.float32),
                s=np.zeros(2, dtype=np.float32),
            ),
        )
    return hist


def test_fluc_mdot_steady_flow_is_zero():
    """A mass flow that does not move has no fluctuation, and is steady."""
    hist = _hist_with_mdot([2.0] * 20, [2.0] * 20)
    assert hist.fluc_mdot(1000) == 0.0
    assert hist.check_steady(1e-6, 1000)


def test_fluc_mdot_of_an_oscillation_is_its_rms_over_the_mean():
    """An oscillation of amplitude a about a mean m reads a / sqrt(2) / m."""
    i = np.arange(400)
    mdot = 2.0 + 0.02 * np.sin(2.0 * np.pi * i / 20.0)
    hist = _hist_with_mdot(mdot, mdot)
    assert hist.fluc_mdot(400 * 100) == pytest.approx(0.01 / np.sqrt(2.0), rel=1e-3)


def test_fluc_mdot_of_a_drift_is_its_range_over_root_twelve():
    """A linear drift reads its range over sqrt(12), relative to its mean."""
    mdot = np.linspace(0.99, 1.01, 1001)
    hist = _hist_with_mdot(mdot, mdot)
    assert hist.fluc_mdot(1001 * 100) == pytest.approx(0.02 / np.sqrt(12.0), rel=1e-2)


def test_fluc_mdot_looks_only_at_the_window():
    """A start-up transient before the window does not count against it."""
    mdot = np.concatenate((np.linspace(0.5, 1.0, 50), np.ones(50)))
    hist = _hist_with_mdot(mdot, mdot)
    assert hist.fluc_mdot(40 * 100) == 0.0
    assert hist.fluc_mdot(100 * 100) > 0.05


def test_fluc_mdot_takes_the_whole_march_when_the_window_is_too_short():
    """Fewer than two records in the window, and the whole march is judged."""
    mdot = np.concatenate((np.linspace(0.5, 1.0, 10), np.ones(10)))
    hist = _hist_with_mdot(mdot, mdot)
    assert hist.fluc_mdot(1) == pytest.approx(hist.fluc_mdot(20 * 100))


def test_fluc_mdot_is_the_worse_of_inlet_and_outlet():
    """The larger relative fluctuation of the two stations is reported."""
    i = np.arange(200)
    steady = np.ones(200)
    wobble = 1.0 + 0.04 * np.sin(2.0 * np.pi * i / 10.0)
    for mdot_in, mdot_out in ((steady, wobble), (wobble, steady)):
        hist = _hist_with_mdot(mdot_in, mdot_out)
        assert hist.fluc_mdot(200 * 100) == pytest.approx(0.04 / np.sqrt(2.0), rel=1e-3)


def test_check_steady_against_the_threshold_and_divergence():
    """Steady at or under the threshold, unsteady over it, never if diverged."""
    i = np.arange(200)
    mdot = 1.0 + 0.01 * np.sin(2.0 * np.pi * i / 10.0)
    hist = _hist_with_mdot(mdot, mdot)
    fluc = hist.fluc_mdot(200 * 100)
    assert hist.check_steady(1.01 * fluc, 200 * 100)
    assert not hist.check_steady(0.99 * fluc, 200 * 100)
    hist.diverged = True
    assert not hist.check_steady(1.0, 200 * 100)
