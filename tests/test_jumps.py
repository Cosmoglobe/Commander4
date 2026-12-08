"""Jump detection from the flag stream and by search, the jump offset model, and its use in
TODView."""
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI

from commander4.data_models.detector_group_tod import DetectorGroupTOD
from commander4.data_models.detector_tod import DetectorTOD
from commander4.data_models.pixel_domain import PixelDomain
from commander4.data_models.pointing import PixelPointing
from commander4.data_models.scan_tod import ScanTOD
from commander4.tod.data_selection import DataSelection
from commander4.tod.glitches.sampling import Glitches
from commander4.tod.hfi_demodulation import HFIModulation
from commander4.tod.jumps.events import JumpEvents
from commander4.tod.jumps.sampling import Jumps, _detect_jumps, _find_steps
from commander4.tod.sidelobe_deconvolve import FarSidelobes
from commander4.tod.view import TODView
from tod_step_fakes import make_step

_NTOD = 40
_JUMP_BIT = 2


def _step_case() -> tuple[np.ndarray, np.ndarray]:
    """A flat TOD that steps up by 5 at sample 12, with samples 10-11 flagged as the jump."""
    tod = np.zeros(_NTOD, dtype=np.float32)
    tod[12:] += 5.0
    flag = np.zeros(_NTOD, dtype=np.int64)
    flag[10:12] = _JUMP_BIT
    return tod, flag


def test_detect_jumps_measures_the_step_across_the_flagged_region() -> None:
    tod, flag = _step_case()
    flag[30] = 1  # Other flag bits are not jumps.

    jumps, num_skipped = _detect_jumps(tod, flag, np.ones(_NTOD, dtype=bool), 5, _JUMP_BIT)

    assert num_skipped == 0
    np.testing.assert_array_equal(jumps.locations, [12])
    np.testing.assert_allclose(jumps.offsets, [-5.0])


def test_detect_jumps_skips_a_jump_without_enough_valid_samples_before_it() -> None:
    tod, flag = _step_case()
    valid = np.ones(_NTOD, dtype=bool)
    valid[:8] = False  # Only samples 8-9 are valid before the jump, fewer than the window of 5.

    jumps, num_skipped = _detect_jumps(tod, flag, valid, 5, _JUMP_BIT)

    assert num_skipped == 1
    assert jumps.num_events == 0


def test_offset_tod_adds_each_offset_from_its_location_on() -> None:
    jumps = JumpEvents([3, 6], [1.0, 2.0])
    np.testing.assert_array_equal(jumps.offset_tod(8), [0, 0, 0, 1, 1, 1, 3, 3])


def _band_and_samples(tod: np.ndarray, flag: np.ndarray, pix: np.ndarray, gain: float,
                      jump_settings: dict | None = None):
    """A one-scan, one-detector intensity band at nside 1, and samples with only a gain.

    `jump_settings` are the `jump_detection` settings; by default flag-based detection, window 5.
    """
    ntod = tod.size
    pointing = PixelPointing(pix, np.zeros(ntod), 1, 1, ntod, ntod)
    detector = DetectorTOD(
        name="det", det_idx_fullband=0, tod=tod, pointing=pointing, sampling_rate_hz=10.0,
        orbital_velocity_m_per_s=np.zeros(3, dtype=np.float32),
        default_proc_mask=np.ones(12, dtype=bool), specific_proc_masks={}, flag=flag,
        bad_data_bitmask=1,
    )
    band = DetectorGroupTOD([ScanTOD([detector], 0.0, 1)], "EXP", "BAND", 1, 100.0, 10.0, 10.0, 1,
                            "I", SimpleNamespace(npar=1, params=np.array([1.0])))
    jumps = make_step(Jumps, 1, 1,
                      settings={"jump_detection": jump_settings or {"enabled": True, "window": 5}},
                      experiment={"jump_bitmask": _JUMP_BIT})
    samples = SimpleNamespace(band_comm=MPI.COMM_SELF, experiment_data=band, chain=1,
                              jumps=jumps, glitches=make_step(Glitches, 1, 1),
                              hfi=make_step(HFIModulation, 1, 1),
                              far_sidelobes=make_step(FarSidelobes, 1, 1),
                              selection=make_step(DataSelection, 1, 1),
                              gain=SimpleNamespace(abs_gain=gain, rel_gain=np.zeros(1),
                                                   temporal_gain=np.zeros((1, 1))))
    band.pixel_domain = PixelDomain(MPI.COMM_SELF, 1, "full")
    return band, samples, detector


def test_sampled_jumps_are_removed_from_the_corrected_tod(monkeypatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    tod, flag = _step_case()
    band, samples, detector = _band_and_samples(tod, flag, np.zeros(_NTOD, dtype=np.int64), 1.0)

    samples.jumps.sample(samples, np.zeros((1, 12)), iteration=1)

    np.testing.assert_array_equal(samples.jumps.events[0, 0].locations, [12])
    # The view has no sky model, so the sky and dipole are kept in.
    signals = ("sky", "orbital_dipole")
    view = TODView(band, samples).focus(0, detector)
    np.testing.assert_allclose(view.get_tod(keep=signals), np.zeros(_NTOD))
    np.testing.assert_array_equal(view.get_tod(keep=signals + ("jumps",)), tod)
    np.testing.assert_array_equal(view.raw_tod, tod)  # The stored data are never modified.


def test_a_sky_change_across_the_jump_is_not_taken_as_part_of_it(monkeypatch) -> None:
    """The scan moves from a pixel with sky 0 to one with sky 10 exactly where the jump is."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    gain = 2.0
    tod, flag = _step_case()
    pix = np.zeros(_NTOD, dtype=np.int64)
    pix[12:] = 1
    sky_map = np.zeros((1, 12))
    sky_map[0, 1] = 10.0
    tod = tod + gain * sky_map[0, pix].astype(np.float32)  # The raw step is 5 + 2*10 = 25.
    band, samples, _ = _band_and_samples(tod, flag, pix, gain)

    samples.jumps.sample(samples, sky_map, iteration=1)

    np.testing.assert_allclose(samples.jumps.events[0, 0].offsets, [-5.0])


def test_flagged_jumps_cut_no_samples() -> None:
    """With flag-based detection, the flag cut alone decides which samples are bad data."""
    tod, flag = _step_case()

    jumps, _ = _detect_jumps(tod, flag, np.ones(_NTOD, dtype=bool), 5, _JUMP_BIT)

    np.testing.assert_array_equal(jumps.cut_starts, jumps.locations)
    assert jumps.good_sample_mask(_NTOD).all()


# ------------------------------------------------------------------------- the jump search
_SEARCH_NTOD = 2000
_SEARCH_STEP_AT = 1000  # First sample after the step.


def _noisy_step(step: float, seed: int = 0) -> np.ndarray:
    """White noise of standard deviation 1, which steps by `step` at `_SEARCH_STEP_AT`."""
    tod = np.random.default_rng(seed).normal(size=_SEARCH_NTOD).astype(np.float32)
    tod[_SEARCH_STEP_AT:] += step
    return tod


def test_find_steps_finds_a_step_in_white_noise() -> None:
    # With 20 samples a side, the filter output scatters by sqrt(2/20) = 0.32, so a step of 4 is
    # about 12 times that.
    found = _find_steps(_noisy_step(4.0), np.ones(_SEARCH_NTOD, dtype=bool), 20, 5.0)

    assert found.size == 1
    assert abs(found[0] - _SEARCH_STEP_AT) <= 1


def test_find_steps_finds_nothing_in_white_noise() -> None:
    tod = np.random.default_rng(1).normal(size=20000)

    assert _find_steps(tod, np.ones(tod.size, dtype=bool), 20, 5.0).size == 0


def test_find_steps_finds_a_step_in_a_flagged_stretch_at_the_first_valid_sample_after_it() -> None:
    valid = np.ones(_SEARCH_NTOD, dtype=bool)
    valid[990:1010] = False  # The step at sample 1000 falls inside the flagged stretch.

    found = _find_steps(_noisy_step(10.0), valid, 20, 5.0)

    assert found.size == 1
    assert found[0] in (1010, 1011)


def _search_settings(**settings) -> dict:
    return {"enabled": True, "method": "search", "window": 20, "search_window": 20, **settings}


def test_a_searched_jump_is_cut_and_removed(monkeypatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    tod = _noisy_step(8.0)
    band, samples, detector = _band_and_samples(
        tod, np.zeros(_SEARCH_NTOD, dtype=np.int64), np.zeros(_SEARCH_NTOD, dtype=np.int64), 1.0,
        _search_settings(search_cut=1))

    samples.jumps.sample(samples, np.zeros((1, 12)), iteration=1)

    position = samples.jumps.positions[0, 0]
    assert position.size == 1 and abs(position[0] - _SEARCH_STEP_AT) <= 1
    events = samples.jumps.events[0, 0]
    np.testing.assert_array_equal(events.cut_starts, position - 1)
    np.testing.assert_array_equal(events.locations, position + 1)
    # The offset error is about sqrt(2/20) = 0.32 for this white noise.
    np.testing.assert_allclose(events.offsets, [-8.0], atol=1.5)
    view = TODView(band, samples).focus(0, detector)
    mask = view.get_mask()
    assert not mask[position[0] - 1:position[0] + 1].any()
    assert mask.sum() == _SEARCH_NTOD - 2
    corrected = view.get_tod(keep=("sky", "orbital_dipole"))
    level_change = corrected[position[0] + 1:].mean() - corrected[:position[0] - 1].mean()
    assert abs(level_change) < 1.0


def test_the_search_stops_after_search_until_iter_but_runs_once_after_a_restart(
        monkeypatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    import commander4.tod.jumps.sampling as jump_sampling
    calls = []
    find_steps = jump_sampling._find_steps
    monkeypatch.setattr(jump_sampling, "_find_steps",
                        lambda *args: calls.append(1) or find_steps(*args))
    tod = _noisy_step(8.0)
    zeros = np.zeros(_SEARCH_NTOD, dtype=np.int64)
    settings = _search_settings(search_until_iter=1)
    _, samples, _ = _band_and_samples(tod, zeros, zeros, 1.0, settings)

    for iteration in (1, 2, 3):
        samples.jumps.sample(samples, np.zeros((1, 12)), iteration=iteration)

    assert len(calls) == 1  # Only iteration 1 searched.
    assert samples.jumps.events[0, 0].num_events == 1  # The jump found is kept, and measured.
    # A restart at iteration 3 starts with no jumps, so its first pass searches again.
    _, restarted, _ = _band_and_samples(tod, zeros, zeros, 1.0, settings)
    restarted.jumps.sample(restarted, np.zeros((1, 12)), iteration=3)
    assert len(calls) == 2
    assert restarted.jumps.events[0, 0].num_events == 1


def test_an_unknown_jump_method_fails_at_startup() -> None:
    with pytest.raises(ValueError, match="method"):
        make_step(Jumps, 1, 1, settings={"jump_detection": {"enabled": True, "method": "guess"}})
