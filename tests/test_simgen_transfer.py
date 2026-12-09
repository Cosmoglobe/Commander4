"""Tests for the simgen bolometer transfer functions (simgen/transfer.py).

Pure-numpy: no ducc0/pysm3/camb, so these run even where the heavier simgen sky/reader path can't.
"""
import numpy as np
import pytest

from simgen.config import as_bunch_recursive
from commander4.math_utils.transfer_func import (AsymmetricTransferFunction, MultiPole, SinglePole,
                                                 make_transfer_function)
from commander4.parameters.resolve import check_written, fill_defaults
from commander4.parameters.spec.experiments import TRANSFER_FUNCTION


def _rms(x):
    return np.sqrt(np.mean(x**2))


def test_single_pole_response_matches_analytic():
    tau, f = 0.012, np.array([0.0, 1.0, 5.0, 20.0])
    expected = 1.0 / (1.0 + 2j * np.pi * f * tau)
    np.testing.assert_allclose(SinglePole(tau).response(f), expected)
    assert SinglePole(tau).response(np.array([0.0]))[0] == 1.0  # unit DC gain


def test_apply_uses_mirrored_reflection_convention():
    """``apply`` must equal reflect-extend ([x, x[::-1]]) -> filter on rfftfreq(2n) -> first n samples.

    This is C4's forward_rfft_mirrored/backward_rfft_mirrored convention; locking it here keeps the
    baked-in convolution identical to the operator the mapmaker's ``apply_T`` will deconvolve.
    """
    x = np.random.default_rng(2).normal(size=200)
    fsamp, tau = 25.0, 0.04
    freqs = np.fft.rfftfreq(2 * x.size, d=1.0 / fsamp)
    ref = np.fft.irfft(np.fft.rfft(np.concatenate([x, x[::-1]]))
                       / (1.0 + 2j * np.pi * freqs * tau), n=2 * x.size)[:x.size]
    np.testing.assert_allclose(SinglePole(tau).apply(x.astype(np.float32), fsamp), ref,
                               rtol=1e-5, atol=1e-6)


def test_single_pole_preserves_dc_level():
    """H(0)=1: a constant TOD is returned exactly unchanged (calibration/mean preserved)."""
    const = np.full(1024, 4.2, dtype=np.float32)
    np.testing.assert_allclose(SinglePole(0.02).apply(const, fsamp=50.0), const, rtol=1e-6, atol=1e-6)
    # For a structured signal the mean is preserved up to the small mirrored-boundary effect.
    signal = np.random.default_rng(0).normal(size=4096).astype(np.float32) + 5.0
    out = SinglePole(0.02).apply(signal, fsamp=50.0)
    assert out.dtype == signal.dtype
    assert np.isclose(out.mean(), signal.mean(), rtol=1e-3)


def test_single_pole_is_causal_lag():
    """A single pole is a one-sided decaying kernel: an impulse smears to *later* samples."""
    n = 2048
    impulse = np.zeros(n, dtype=np.float64)
    impulse[500] = 1.0
    out = SinglePole(0.03).apply(impulse, fsamp=100.0)
    idx = np.arange(n)
    center_of_mass = (idx * out).sum() / out.sum()
    assert center_of_mass > 500                        # response lags the impulse
    assert out[501:511].sum() > out[490:500].sum()     # mass sits on the trailing (later) side
    assert out.max() < 1.0                             # peak is smeared down
    assert np.isclose(out.sum(), 1.0, atol=1e-3)       # area ~conserved (H(0)=1), boundary-limited


def test_single_pole_lowpass_attenuation():
    """A sinusoid's RMS is scaled by ~|H(f0)|: low freq passes, high freq is strongly suppressed.

    The mirrored reflection leaks a little power across frequencies, so the ratio tracks the analytic
    |H(f0)| only to ~1%, not exactly (a plain circular convolution would be exact).
    """
    n, fsamp, tau = 4096, 100.0, 0.05
    t = np.arange(n) / fsamp
    for k in (2, 400):                                 # a low and a high grid frequency
        f0 = k * fsamp / n
        sig = np.cos(2 * np.pi * f0 * t)
        ratio = _rms(SinglePole(tau).apply(sig, fsamp)) / _rms(sig)
        assert np.isclose(ratio, 1.0 / np.sqrt(1.0 + (2 * np.pi * f0 * tau) ** 2), rtol=1e-2)


def test_multipole_is_dc_normalized_by_its_last_weight():
    """The last pole's weight is 1 - sum(amps), so H(0) = 1 whatever the given amplitudes."""
    tf = MultiPole(amps=[0.39, 0.53], taus_sec_s=[0.0105, 0.050, 0.001])
    assert np.isclose(tf.response(np.array([0.0]))[0], 1.0)
    const = np.full(1000, 3.0, dtype=np.float32)       # H(0)=1 -> constant passes through exactly
    np.testing.assert_allclose(tf.apply(const, fsamp=30.0), const, rtol=1e-6, atol=1e-6)
    # It is the weighted sum of single poles, with the weights 0.39, 0.53 and 0.08.
    f = np.array([0.0, 3.0, 17.0])
    expected = sum(weight*SinglePole(tau).response(f)
                   for weight, tau in zip([0.39, 0.53, 0.08], [0.0105, 0.050, 0.001]))
    np.testing.assert_allclose(tf.response(f), expected)


def test_multipole_with_one_pole_equals_single_pole():
    f = np.array([0.0, 3.0, 17.0])
    np.testing.assert_allclose(MultiPole([], [0.02]).response(f), SinglePole(0.02).response(f))


def test_multipole_rejects_bad_input():
    with pytest.raises(ValueError, match="N time constants and N-1 amplitudes"):
        MultiPole([0.5, 0.5], [0.01, 0.02])    # two poles take one amplitude
    with pytest.raises(ValueError, match="N time constants and N-1 amplitudes"):
        MultiPole([], [])


def _transfer(**block):
    """The transfer function of a `transfer_function` block, checked and completed as a run does."""
    check_written(block, TRANSFER_FUNCTION, ("transfer_function",))
    return make_transfer_function(fill_defaults(block, TRANSFER_FUNCTION, ("transfer_function",)))


def test_make_transfer_function_builds_every_model():
    assert _transfer() is None and _transfer(model="none") is None
    tf = _transfer(model="SinglePole", tau_ms=10.0)
    assert isinstance(tf, SinglePole) and np.isclose(tf.tau, 0.010)
    tf = _transfer(model="MultiPole", tau_ms=[10.0, 50.0], amps=[0.6])
    assert isinstance(tf, MultiPole) and np.allclose(tf.taus, [0.010, 0.050])
    tf = _transfer(model="Asymmetric", up={"model": "SinglePole", "tau_ms": 200.0},
                   down={"model": "MultiPole", "tau_ms": [10.0, 50.0], "amps": [0.6]})
    assert isinstance(tf, AsymmetricTransferFunction)
    assert isinstance(tf.tf_up, SinglePole) and isinstance(tf.tf_down, MultiPole)
    assert (tf.mask_method, tf.epsilon) == ("bin", 0.05)  # The registry's defaults.


@pytest.mark.parametrize("block, message", [
    ({"tau_ms": 10.0}, "'transfer_function.model' is required"),     # keys, but no model
    ({"model": "SinglePole", "tau_sec": 0.01}, "Unknown parameter.*tau_sec"),
    ({"model": "SinglePole", "tau_ms": 10.0, "epsilon": 0.1}, "Unknown parameter.*epsilon"),
    ({"model": "Asymmetric", "up": {"model": "SinglePole", "tau_ms": 1.0}},
     "'transfer_function.down.model' is required"),
    ({"model": "Asymmetric", "up": {"model": "Asymmetric"}, "down": {}}, "not one of"),
])
def test_a_wrong_transfer_function_block_is_refused(block, message):
    with pytest.raises(ValueError, match=message):
        _transfer(**block)


def test_simgen_detector_block_replaces_the_run_wide_one(tmp_path):
    """A detector's own block wins; a detector without one gets `simulation.transfer_function`."""
    from simgen.instrument import build_bands
    params = as_bunch_recursive({
        "general": {}, "simulation": {"transfer_function": {"model": "SinglePole", "tau_ms": 8.0}},
        "experiments": {"E": {"bands": {"B": {
            "freq": 100.0, "fwhm": 10.0, "fsamp": 10.0, "eval_nside": 4,
            "detectors": {"plain": {}, "own": {"transfer_function": {"model": "none"}}}}}}}})
    detectors = build_bands(params)[0].detectors
    assert np.isclose(detectors[0].transfer.tau, 0.008)
    assert detectors[1].transfer is None


def test_pipeline_applies_transfer_to_clean_signal_before_noise():
    """End-to-end wiring: a scan's per-detector TOD is T(gain*signal), with noise added after T.

    Two shared-pointing detectors (identical psi/gain, one with a single-pole TF, one without) are
    simulated with sigma0=0, so the plain detector's TOD is the clean signal and the filtered
    detector's TOD must equal that signal passed through ``SinglePole.apply``. Uses the light raster
    strategy + a synthetic sky map (only healpy needed).
    """
    pytest.importorskip("healpy")
    from simgen.instrument import Band, Detector
    from simgen.pointing import make_pointing
    from simgen.noise import WhiteNoise
    from simgen import pipeline

    tau, fsamp, nside = 0.02, 19.0, 16
    dets = [Detector(name="d_tf", idx=0, sigma0=0.0, gain=1.0, transfer=SinglePole(tau)),
            Detector(name="d_id", idx=1, sigma0=0.0, gain=1.0, transfer=None)]
    band = Band(name="B", exp_name="E", freq=100.0, fwhm_arcmin=0.0, fsamp=fsamp, eval_nside=nside,
                data_nside=nside, units="uK_RJ", polarization="I", detectors=dets, sigma0=0.0,
                noise=None, crosstalk=None)
    strat = make_pointing(as_bunch_recursive({"strategy": "raster", "n_rows": 8,
                                              "samples_per_row": 32}), fsamp)
    ntod = strat.samples_per_scan(0.0, fsamp)
    skymap = np.random.default_rng(1).normal(size=(1, 12 * nside**2)).astype(np.float32)
    _, _, det_tod, _, _ = pipeline._simulate_scan(band, strat, 0, skymap, ntod, 0, 0,
                                                  WhiteNoise(), [], seed=7, include_orbdip=False)

    clean = det_tod["d_id"]                             # no TF, sigma0=0 -> the clean signal
    np.testing.assert_allclose(det_tod["d_tf"], SinglePole(tau).apply(clean, fsamp),
                               rtol=1e-5, atol=1e-6)
    assert not np.allclose(det_tod["d_tf"], clean)      # TF actually altered the TOD
