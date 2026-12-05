"""The binned mapmaker's residual and hit maps, Commander3's `tod_<freq>_res` and its companion.

`maps/res` is the noise residual `TODDiagnostics.record_scan` already builds per detector-scan (data
minus sky model, orbital dipole and correlated noise), binned with the same inverse-variance
weights as the signal map. So a TOD that is exactly `gain * sky` must bin to a residual of zero
while still producing the right signal map -- that is the property these tests pin.

`maps/nhit` counts unflagged samples per pixel, which no other output records: `maps/rms` counts
them weighted by `(gain/sigma0)^2`, so it cannot be inverted back into a sample count in general.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI
from pixell.bunch import Bunch

from commander4.data_models.detector_tod import DetectorTOD
import commander4.tod.noise.sampling as noise_sampling
from commander4.data_models.scan_tod import ScanTOD
from commander4.data_models.detector_group_tod import DetectorGroupTOD
from commander4.data_models.pixel_domain import PixelDomain
from commander4.data_models.pointing import PixelPointing
from commander4.tod.samples import TODSamples
import commander4.tod.processing as tod_processing
import commander4.tod.mapmaking.tod2map as tod2map_module
from commander4.tod.sky_projection import get_s_orb_tod
from commander4.tod.view import TODView
from commander4.parameters.resolve import params_from_dict
from param_fakes import BAND, BASE
from tod_step_fakes import fake_tod_samples, mapmaking_params

_BITMASK = 1
_NSIDE = 1
_NPIX = 12*_NSIDE**2
_GAIN = 1.5   # abs_gain below; rel and temporal gain are zero, so this is the whole gain.


def _build_band(pix, psi, tod, flag=None,
                response_I_P: tuple[float, float] | None = None) -> DetectorGroupTOD:
    """One IQU detector-scan with uncompressed pointing and no orbital motion.

    The zero orbital velocity is what makes the expected residual exactly the noise: with no
    spacecraft velocity the orbital-dipole TOD the mapmaker subtracts is identically zero, so the
    only model term left is the sky projection.
    """
    ntod = pix.size
    pointing = PixelPointing(pix.astype(np.int64), psi.astype(np.float64), _NSIDE, _NSIDE, ntod,
                             ntod)
    det = DetectorTOD(
        name="d0", det_idx_fullband=0, tod=tod.astype(np.float32), pointing=pointing,
        sampling_rate_hz=1.0, orbital_velocity_m_per_s=np.zeros(3, dtype=np.float32),
        default_proc_mask=np.ones(_NPIX, bool), specific_proc_masks={},
        flag=(np.zeros(ntod) if flag is None else flag).astype(np.int64),
        bad_data_bitmask=_BITMASK,
        response_I_P=response_I_P,
    )
    noise_model = SimpleNamespace(npar=1, params=np.array([np.nan]))
    return DetectorGroupTOD([ScanTOD([det], 0.0, 0)], "EXP", "B", nside=_NSIDE, nu=30.0,
                            fwhm_arcmin=0.0, fsamp=1.0, ndet=1, pols="IQU", noise_model=noise_model)


def _run(band: DetectorGroupTOD, sky_model: np.ndarray, sparse_maps: bool = False,
         tod_samples: SimpleNamespace | None = None) -> dict[str, np.ndarray]:
    params = mapmaking_params(band, "bin", residual_maps=True, hit_maps=True)
    if tod_samples is None:
        tod_samples = fake_tod_samples(band, sigma0=2.0, abs_gain=_GAIN)
    # As in a real run, the domain is built first and the sky model is handed over at its pixels.
    band.pixel_domain = PixelDomain.from_view(TODView(band, tod_samples), MPI.COMM_SELF,
                                              "sparse" if sparse_maps else "full", _NSIDE)
    sky_local = band.pixel_domain.scatter_from_full(sky_model, npol=3)
    _, maps = tod_processing.tod2map(band, tod_samples, sky_local, 1, params,
                                     np.random.default_rng(0))
    return maps


def _project(sky: np.ndarray, pix: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """The IQU sky along a pointing: I + Q cos(2 psi) + U sin(2 psi)."""
    return sky[0, pix] + sky[1, pix]*np.cos(2*psi) + sky[2, pix]*np.sin(2*psi)


@pytest.mark.parametrize("enabled", [None, False, True])
def test_residual_tod_parameter_controls_collection(enabled: bool | None) -> None:
    """Omitting the new flag keeps full residual storage disabled."""
    band = _build_band(np.zeros(128, dtype=np.int64), np.zeros(128), np.zeros(128))
    include = {} if enabled is None else {"residual_tods": enabled}
    params = params_from_dict({
        **BASE, "output": {**BASE["output"], "chains": {"include": include}},
        "experiments": {"EXP": {**BAND, "bands": {"B": {"band_unit": "uK_RJ",
                                                        "detectors": {"d0": {"gain": _GAIN}}}}}}})
    my_band = params.experiments.EXP.bands.B

    samples = TODSamples(band, params, my_band, MPI.COMM_SELF, chain=1)

    assert samples.diagnostics.ncorr_tods is None
    if enabled:
        assert samples.diagnostics.residual_tods == [[None]]
    else:
        assert samples.diagnostics.residual_tods is None


def test_residual_map_is_zero_for_a_perfect_noiseless_model(monkeypatch):
    """A TOD that is exactly gain*sky leaves nothing behind, so maps/res must vanish."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(4)
    n = 256   # Long enough for the log-binned diagnostic PSD and the per-pixel IQU (3x3) solve.
    pix = rng.integers(0, _NPIX, n).astype(np.int64)
    psi = rng.uniform(0.0, np.pi, n)
    sky = rng.normal(scale=50.0, size=(3, _NPIX))

    maps = _run(_build_band(pix, psi, _GAIN*_project(sky, pix, psi)), sky)

    # float32 TODs at this signal amplitude, so compare at single precision.
    np.testing.assert_allclose(maps["res"], 0.0, atol=1e-3)
    np.testing.assert_allclose(maps["observed_sky"], sky, rtol=0, atol=1e-3)


def test_mapmaking_loop_records_each_scans_wall_time(monkeypatch):
    """The scan's time in the loop is recorded afresh every iteration, not added to the last one:
    `start_iteration`, which `process_tod` calls before the loop, forgets the old one."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(6)
    n = 256
    band = _build_band(rng.integers(0, _NPIX, n), rng.uniform(0.0, np.pi, n), rng.normal(size=n))
    tod_samples = fake_tod_samples(band, sigma0=2.0, abs_gain=_GAIN)
    tod_samples.diagnostics.scan_runtime[:] = 1e6  # A stale value from an earlier iteration.

    tod_samples.diagnostics.start_iteration()
    _run(band, np.zeros((3, _NPIX)), tod_samples=tod_samples)

    assert 0.0 < tod_samples.diagnostics.scan_runtime[0] < 1e6


def test_response_split_detectors_recover_sky_and_zero_residual(monkeypatch):
    """Separate intensity and polarization streams use their own sky-model response."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(17)
    n = 4096
    pix = rng.integers(0, _NPIX, n).astype(np.int64)
    psi = rng.uniform(0.0, np.pi, n)
    sky = rng.normal(size=(3, _NPIX))
    sky[0] *= 500.0
    sky[1:3] *= 5.0

    intensity_tod = _GAIN * sky[0, pix]
    polarization_tod = _GAIN * (
        sky[1, pix] * np.cos(2 * psi) + sky[2, pix] * np.sin(2 * psi)
    )
    intensity = _build_band(
        pix, psi, intensity_tod, response_I_P=(1.0, 0.0),
    ).scans[0].detectors[0]
    polarization = _build_band(
        pix, psi, polarization_tod, response_I_P=(0.0, 1.0),
    ).scans[0].detectors[0]
    intensity.name = "intensity"
    polarization.name = "polarization"
    polarization.det_idx_fullband = 1
    band = DetectorGroupTOD(
        [ScanTOD([intensity, polarization], 0.0, 0)], "EXP", "B", nside=_NSIDE,
        nu=30.0, fwhm_arcmin=0.0, fsamp=1.0, ndet=2, pols="IQU",
        noise_model=SimpleNamespace(npar=1, params=np.array([np.nan])),
    )

    maps = _run(band, sky)

    np.testing.assert_allclose(maps["res"], 0.0, atol=1e-3)
    np.testing.assert_allclose(maps["observed_sky"], sky, rtol=0, atol=1e-3)

    # Hits count both streams independently, regardless of their intensity/polarization response.
    expected_hits = np.zeros(_NPIX, dtype=np.int64)
    np.add.at(expected_hits, pix, 2)
    np.testing.assert_array_equal(maps["nhit"], expected_hits)


def test_a_detector_scan_with_infinite_sigma0_is_rejected(monkeypatch):
    """sigma0 = inf rejects the detector-scan, and the other detector alone makes the map."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(18)
    n = 256
    pix = rng.integers(0, _NPIX, n).astype(np.int64)
    psi = rng.uniform(0.0, np.pi, n)
    sky = rng.normal(scale=50.0, size=(3, _NPIX))
    good = _build_band(pix, psi, _GAIN*_project(sky, pix, psi)).scans[0].detectors[0]
    bad = _build_band(pix, psi, np.full(n, 1e3)).scans[0].detectors[0]
    bad.name, bad.det_idx_fullband = "bad", 1
    band = DetectorGroupTOD([ScanTOD([good, bad], 0.0, 0)], "EXP", "B", nside=_NSIDE, nu=30.0,
                            fwhm_arcmin=0.0, fsamp=1.0, ndet=2, pols="IQU",
                            noise_model=SimpleNamespace(npar=1, params=np.array([np.nan])))
    tod_samples = fake_tod_samples(band, sigma0=2.0, abs_gain=_GAIN)
    tod_samples.noise.noise_params[0, 1, 0] = np.inf

    maps = _run(band, sky, tod_samples=tod_samples)

    np.testing.assert_array_equal(tod_samples.selection.accept, [[True, False]])
    np.testing.assert_allclose(maps["observed_sky"], sky, rtol=0, atol=1e-3)


def test_residual_map_recovers_an_injected_offset(monkeypatch):
    """Adding a constant to the intensity TOD must show up in maps/res, not just in the signal."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(5)
    n = 256
    pix = rng.integers(0, _NPIX, n).astype(np.int64)
    psi = rng.uniform(0.0, np.pi, n)
    sky = rng.normal(scale=50.0, size=(3, _NPIX))
    offset = 7.0   # In sky units, so the TOD gets gain*offset.

    maps = _run(_build_band(pix, psi, _GAIN*(_project(sky, pix, psi) + offset)), sky)

    # An unpolarized offset lands entirely in I; Q and U see it as a cos/sin average over psi.
    np.testing.assert_allclose(maps["res"][0], offset, rtol=1e-3)
    np.testing.assert_allclose(maps["observed_sky"][0], sky[0] + offset, rtol=1e-3)


@pytest.mark.parametrize("sparse_maps", [False, True])
@pytest.mark.parametrize("n_good", [0, 256])
def test_hit_map_counts_unflagged_samples_only(
    monkeypatch: pytest.MonkeyPatch, sparse_maps: bool, n_good: int,
) -> None:
    """Accumulate repeated hits without a dense per-scan temporary, even for empty masks."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    rng = np.random.default_rng(6)
    n, n_flagged = n_good, 40
    pix = rng.choice(np.array([2, 5, 11], dtype=np.int64), n + n_flagged)
    psi = rng.uniform(0.0, np.pi, n + n_flagged)
    flag = np.concatenate([np.zeros(n, np.int64), np.full(n_flagged, _BITMASK, np.int64)])
    sky = np.zeros((3, _NPIX))

    def unexpected_bincount(*args, **kwargs) -> np.ndarray:
        pytest.fail("Hit accumulation must not allocate a dense bincount array for each scan.")

    monkeypatch.setattr(np, "bincount", unexpected_bincount)
    maps = _run(_build_band(pix, psi, np.zeros(n + n_flagged), flag=flag), sky, sparse_maps)

    expected = np.zeros(_NPIX, dtype=np.int64)
    np.add.at(expected, pix[:n], 1)
    np.testing.assert_array_equal(maps["nhit"], expected)
    assert maps["nhit"].dtype == np.int64
    assert maps["nhit"].sum() == n


@pytest.mark.parametrize("sparse_maps", [False, True])
@pytest.mark.parametrize("response_I", [1.0, 0.5])
@pytest.mark.parametrize("all_flagged", [False, True])
def test_intensity_mapmaker_recovers_signal_rms_and_aux_maps(
    monkeypatch: pytest.MonkeyPatch, sparse_maps: bool, response_I: float, all_flagged: bool,
) -> None:
    """I-only maps ignore polarization response and retain the chain's IQU output layout.

    Under mpirun, the last rank has no scans and the others contribute overlapping pixels.
    The noise draw is fixed so signal subtraction and all auxiliary maps have analytic answers.
    """
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    comm = MPI.COMM_WORLD
    pix = np.tile(np.array([1, 5, 11], dtype=np.int64), 128)
    flag = np.zeros(pix.size, dtype=np.int64)
    flag[::7] = _BITMASK
    if all_flagged:
        flag[:] = _BITMASK
    sky = (10.0 + np.arange(_NPIX))[None, :]
    offset, corr_amplitude, sidelobe = 0.25, 2.0, 0.125
    band = _build_band(pix, np.zeros(pix.size), np.zeros(pix.size), flag,
                       response_I_P=(response_I, 0.05))
    band.pols = "I"
    det = band.scans[0].detectors[0]
    det.orbital_velocity_m_per_s[:] = [10000.0, 20000.0, 30000.0]
    orbital = get_s_orb_tod(det, band, pix, nthreads=1)
    n_corr = np.full(pix.size, _GAIN * response_I * corr_amplitude, dtype=np.float32)
    det._tod = (_GAIN * (response_I * (sky[0, pix] + offset + sidelobe) + orbital)
                + n_corr).astype(np.float32)
    counts = np.zeros(_NPIX, dtype=np.int64)
    np.add.at(counts, pix[flag == 0], 1)
    if comm.size > 1 and comm.rank == comm.size - 1:
        band.scans = []
        band.nscans = 0
        counts[:] = 0
    counts = comm.allreduce(counts)
    samples = fake_tod_samples(band, sigma0=2.0, abs_gain=_GAIN, corr_noise={"enabled": True})
    samples.band_comm = comm
    samples.diagnostics.residual_tods = [[None]]
    samples.noise.noise_model = band.noise_model
    # A far-sidelobe model that is switched on and already built, of constant pickup.
    samples.far_sidelobes = SimpleNamespace(cfg=Bunch(enabled=True, from_iter=1), cubes=[None],
                                            get_projection=lambda pix, psi, idet:
                                            np.full(pix.size, response_I * sidelobe))

    def fixed_noise(tod, *args, **kwargs) -> SimpleNamespace:
        # The correlated noise is drawn from a TOD with the far sidelobes removed, like the sky.
        np.testing.assert_allclose(tod, _GAIN * response_I * offset + n_corr, rtol=1e-5)
        return SimpleNamespace(n_corr=n_corr, noise_params=np.array([2.0]), residual=0.0,
                               niter=0, converged=True, high_var=False)

    monkeypatch.setattr(noise_sampling, "sample_correlated_noise", fixed_noise)
    params = mapmaking_params(band, "bin", orbital_dipole_maps=True, corr_noise_maps=True,
                              sky_model_maps=True, residual_maps=True, sidelobe_maps=True,
                              hit_maps=True, cov_maps=True)
    band.pixel_domain = PixelDomain.from_view(TODView(band, samples), comm,
                                              "sparse" if sparse_maps else "full", _NSIDE)
    band_maps, maps = tod2map_module.tod2map(
        band, samples, band.pixel_domain.scatter_from_full(sky, npol=1), 1, params,
        np.random.default_rng(0))
    if band.nscans:
        np.testing.assert_allclose(samples.diagnostics.residual_tods[0][0],
                                   _GAIN * response_I * offset, atol=2e-4)
    if comm.rank != 0:
        assert band_maps == maps == {}
        return

    observed = counts > 0
    assert set(band_maps) == {"I"}
    for name in ("observed_sky", "res", "corrnoise", "orbdipole", "sidelobe"):
        assert maps[name].shape == (3, _NPIX)
        np.testing.assert_array_equal(maps[name][1:], 0.0)
        np.testing.assert_array_equal(maps[name][0, ~observed], 0.0)
    np.testing.assert_allclose(maps["observed_sky"][0, observed], sky[0, observed] + offset,
                               rtol=1e-5, atol=1e-4)
    # The saved TOD and residual map both remove sky, orbit, n_corr and sidelobes.
    np.testing.assert_allclose(maps["res"][0, observed], offset, atol=1e-4)
    np.testing.assert_allclose(maps["corrnoise"][0, observed], corr_amplitude, atol=1e-6)
    np.testing.assert_allclose(maps["sidelobe"][0, observed], sidelobe, atol=1e-6)
    orbital_map = np.zeros(_NPIX)
    orbital_map[pix] = orbital / response_I
    np.testing.assert_allclose(maps["orbdipole"][0, observed], orbital_map[observed], rtol=1e-6)
    expected_rms = 2.0 / (_GAIN * response_I * np.sqrt(counts[observed]))
    np.testing.assert_allclose(maps["rms"][0, observed], expected_rms, rtol=1e-6)
    assert np.isinf(maps["rms"][0, ~observed]).all()
    assert np.isinf(maps["rms"][1:]).all()
    assert maps["cov"].shape == (6, _NPIX)
    np.testing.assert_allclose(maps["cov"][0], counts * (_GAIN * response_I / 2.0)**2)
    np.testing.assert_array_equal(maps["cov"][1:], 0.0)
    np.testing.assert_array_equal(maps["nhit"], counts)
