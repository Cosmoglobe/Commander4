"""Reading the sky model along the pointing: at the nearest pixel, or interpolated between the four
nearest pixel centres (the band's `sky_interpolation`)."""
from types import SimpleNamespace

import healpy as hp
import numpy as np
import pytest
from mpi4py import MPI

from commander4.data_models.detector_group_tod import DetectorGroupTOD
from commander4.data_models.detector_tod import DetectorTOD
from commander4.data_models.pixel_domain import PixelDomain
from commander4.data_models.pointing import PixelPointing
from commander4.data_models.scan_tod import ScanTOD
from commander4.tod.sky_projection import project_sky_to_tod
from commander4.tod.view import TODView
from tod_step_fakes import fake_tod_samples


def test_interpolated_projection_combines_the_interpolated_stokes_maps() -> None:
    """With weights, each Stokes map is interpolated to the sample before the detector's
    response and angle combine them."""
    rng = np.random.default_rng(1)
    sky = rng.normal(size=(3, hp.nside2npix(4)))
    theta, phi = np.arccos(rng.uniform(-1, 1, 200)), rng.uniform(0, 2*np.pi, 200)
    psi = rng.uniform(0, np.pi, 200)
    pix, weights = hp.get_interp_weights(4, theta, phi)

    tod = project_sky_to_tod(sky, pix, psi, response_I_P=(0.9, 0.7), interp_weights=weights)

    stokes = [hp.get_interp_val(sky[i], theta, phi) for i in range(3)]
    expected = 0.9*stokes[0] + 0.7*(np.cos(2*psi)*stokes[1] + np.sin(2*psi)*stokes[2])
    np.testing.assert_allclose(tod, expected, rtol=1e-5, atol=1e-6)


def test_interpolation_follows_a_smooth_sky_far_more_closely() -> None:
    """A smooth sky (a dipole) read at random directions: the nearest pixel is off by about the
    sky's slope times the distance to the pixel centre, the interpolation by much less."""
    rng = np.random.default_rng(2)
    nside = 16
    theta, phi = np.arccos(rng.uniform(-1, 1, 5000)), rng.uniform(0, 2*np.pi, 5000)
    sky = np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside)))[:1])  # x, a dipole
    exact = np.sin(theta) * np.cos(phi)

    nearest = project_sky_to_tod(sky, hp.ang2pix(nside, theta, phi))
    pix, weights = hp.get_interp_weights(nside, theta, phi)
    interpolated = project_sky_to_tod(sky, pix, interp_weights=weights)

    assert np.std(interpolated - exact) < 0.1 * np.std(nearest - exact)


def _band(sky_interpolation: str) -> DetectorGroupTOD:
    """An intensity band at nside 8 with one detector-scan, whose stored pixels are at nside 64,
    so each sample's direction is finer than the band's pixels."""
    ntod = 500
    pix = np.random.default_rng(3).integers(0, hp.nside2npix(64), ntod)
    detector = DetectorTOD(
        name="det", det_idx_fullband=0, tod=np.zeros(ntod, dtype=np.float32),
        pointing=PixelPointing(pix, np.zeros(ntod), 8, 64, ntod, ntod), sampling_rate_hz=10.0,
        orbital_velocity_m_per_s=np.zeros(3, dtype=np.float32), proc_masks={},
        flag=np.zeros(ntod, dtype=np.int64), bad_data_bitmask=1)
    return DetectorGroupTOD([ScanTOD([detector], 0.0, 1)], "EXP", "BAND", 8, 100.0, 10.0, 10.0,
                            1, "I", SimpleNamespace(npar=1, params=np.array([1.0])),
                            sky_interpolation=sky_interpolation)


@pytest.mark.parametrize("sky_interpolation", ["nearest", "bilinear"])
def test_view_reads_the_sky_where_each_sample_points(monkeypatch, sky_interpolation: str) -> None:
    """Over a sparse pixel domain, which with interpolation also holds the pixels around the
    samples. The pixel each sample falls in, used by the mapmakers and masks, is the same in both
    modes."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    band = _band(sky_interpolation)
    samples = fake_tod_samples(band, sigma0=1.0)
    band.pixel_domain = PixelDomain.from_view(TODView(band, samples), MPI.COMM_SELF, "sparse", 8)
    sky = np.random.default_rng(4).normal(size=(1, hp.nside2npix(8)))
    view = TODView(band, samples, compsep_output=band.pixel_domain.scatter_from_full(sky, 1))
    view.focus(0, band.scans[0].detectors[0])

    theta, phi = hp.pix2ang(64, band.scans[0].detectors[0].pointing.pix)
    np.testing.assert_array_equal(view.pix, hp.ang2pix(8, theta, phi))
    expected = (hp.get_interp_val(sky[0], theta, phi) if sky_interpolation == "bilinear"
                else sky[0, view.pix])
    np.testing.assert_allclose(view.get_sky_tod(), expected, rtol=1e-5, atol=1e-6)
