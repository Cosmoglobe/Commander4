"""The CG mapmaker's operator: flagged samples, the transfer function, and the pointing kernels.

``apply_LHS`` applies ``P^T T^T N^-1 T P`` and must weight the samples exactly as
``accum_to_RHS`` does; otherwise the CG solves an inconsistent ``(A, b)`` and the map is biased.
The transfer function ``T`` is a Fourier filter that needs the whole, continuous time axis, so the
CG cannot remove flagged samples the way the binned mapmaker does. Instead ``N^-1`` gives them zero
weight: ``T`` still runs over every sample, but flagged data never enters the map. These tests build
a real single-detector band and check that operator, the transfer function, and the C++
``map2tod``/``tod2map`` pair on full-length pointing.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI
from pixell.bunch import Bunch

from commander4.data_models.detector_tod import DetectorTOD
from commander4.data_models.scan_tod import ScanTOD
from commander4.data_models.detector_group_tod import DetectorGroupTOD
from commander4.data_models.pointing import PixelPointing
from commander4.math_utils.transfer_func import AsymmetricTransferFunction, SinglePole
from commander4.tod.samples import TODSamples
from commander4.data_models.pixel_domain import PixelDomain
from commander4.tod.data_selection import DataSelection
from commander4.tod.glitches.sampling import Glitches
from commander4.tod.mapmaking.cg import CGMapmaker
from tod_step_fakes import make_step

_BITMASK = 1  # one bad-data bit; a flagged sample has (flag & _BITMASK) != 0
# What the CG mapmaker reads of the parameter file, for band B of experiment EXP.
_PARAMS = Bunch(resources=Bunch(tod=Bunch(num_threads=1)),
                experiments=Bunch(EXP=Bunch(bands=Bunch(B=Bunch(tod_processing=Bunch(
                    cg_mapmaker=Bunch(max_iter=0, err_tol=1.0e-4)))))))


def _build_band(pix: np.ndarray, bad_idx, nside: int, sigma0: float, pols: str,
                psi: np.ndarray | None = None, fsamp: float = 1.0, tf_tau_sec: float | None = None):
    """Real one-detector, one-scan band with `bad_idx` samples flagged bad (uncompressed pointing),
    and a bolometer time constant `tf_tau_sec` in seconds (None for no transfer function)."""
    ntod = pix.size
    npix = 12 * nside**2
    if psi is None:
        psi = np.zeros(ntod, dtype=np.float64)
    flag = np.zeros(ntod, dtype=np.int64)
    flag[list(bad_idx)] = _BITMASK
    pointing = PixelPointing(pix.astype(np.int64), psi.astype(np.float64), nside, nside, ntod, ntod)
    proc_mask = np.ones(npix, dtype=bool)  # all-sky processing mask -> full_mask == good_data_mask
    det = DetectorTOD(
        name="d0", det_idx_fullband=0, tod=np.zeros(ntod, dtype=np.float32), pointing=pointing,
        sampling_rate_hz=1.0, orbital_velocity_m_per_s=None, default_proc_mask=proc_mask,
        specific_proc_masks={}, flag=flag, bad_data_bitmask=_BITMASK,
    )
    noise_model = SimpleNamespace(npar=1, params=np.array([np.nan]))
    band = DetectorGroupTOD([ScanTOD([det], 0.0, 0)], "EXP", "B", nside=nside, nu=0.0,
                            fwhm_arcmin=0.0, fsamp=fsamp, ndet=1, pols=pols,
                            noise_model=noise_model,
                            tf=SinglePole(tf_tau_sec) if tf_tau_sec is not None else None)
    ts = TODSamples.__new__(TODSamples)
    ts.experiment_data, ts.band_comm = band, MPI.COMM_SELF
    ts.selection = make_step(DataSelection, 1, 1)
    ts.noise = SimpleNamespace(noise_params=np.full((1, 1, 1), sigma0))
    ts.gain = SimpleNamespace(abs_gain=1.0, rel_gain=np.zeros(1), temporal_gain=np.zeros((1, 1)))
    ts.glitches = make_step(Glitches, 1, 1)
    band.pixel_domain = PixelDomain(MPI.COMM_SELF, nside, "full")
    return band, ts


def test_apply_LHS_I_counts_only_good_samples():
    """I-only LHS equals the good-sample inverse-variance hit count: A_pp = n_good(p)/sigma0^2.

    With the identity transfer function ``apply_T`` reduces to the identity, so the operator is just
    ``P^T N^-1 P``, and N^-1 is zero at flagged samples."""
    nside, sigma0 = 2, 2.0
    # All-distinct pixels; samples 3 and 7 (pixels 5 and 9) are flagged bad.
    pix = np.array([0, 1, 2, 5, 4, 6, 7, 9, 8, 10], dtype=np.int64)
    bad_idx = [3, 7]
    band, ts = _build_band(pix, bad_idx, nside, sigma0, "I")
    cg = CGMapmaker(band, ts, _PARAMS)

    npix = 12 * nside**2
    m = np.random.default_rng(0).normal(size=(1, npix))
    out = cg.apply_LHS(m.copy())

    n_good = np.bincount(np.delete(pix, bad_idx), minlength=npix)
    expected = (n_good / sigma0**2)[None, :] * m
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-12)
    assert out[0, 5] == 0.0 and out[0, 9] == 0.0  # pixels seen only by flagged samples


def test_finalize_RHS_without_accumulation_contributes_zeros():
    """A rank that accumulated no detector-scans (all its scans rejected during read-in) never
    allocates a local RHS map. ``finalize_RHS`` must still take part in the collective reduce,
    contributing zeros, instead of crashing on the un-allocated (None) buffer."""
    nside = 2
    pix = np.array([0, 1, 2, 3], dtype=np.int64)
    band, ts = _build_band(pix, [], nside, 1.0, "I")
    cg = CGMapmaker(band, ts, _PARAMS)

    # Deliberately skip accum_to_RHS, mimicking a rank with no accepted detector-scans.
    rhs = cg.finalize_RHS()

    assert rhs.shape == (1, 12 * nside**2)
    np.testing.assert_array_equal(rhs, 0.0)


def _dense_operator(op, n):
    """Materialize a length-preserving linear TOD operator ``op`` as its (n, n) matrix."""
    M = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        M[:, j] = op(e)
    return M


def test_apply_T_identity_is_a_noop():
    """The default identity ``T_omega`` must leave the TOD unchanged despite the mirrored round-trip."""
    nside = 2
    pix = np.arange(12, dtype=np.int64) % (12 * nside**2)
    band, ts = _build_band(pix, [], nside, 1.0, "I")
    cg = CGMapmaker(band, ts, _PARAMS)
    x = np.random.default_rng(0).normal(size=pix.size)
    np.testing.assert_allclose(cg.apply_T(x.copy()), x, atol=1e-12)
    np.testing.assert_allclose(cg.apply_T_adjoint(x.copy()), x, atol=1e-12)


def test_apply_T_adjoint_is_true_transpose():
    """``apply_T_adjoint`` must be the exact transpose of ``apply_T`` for a non-trivial ``T_omega``.

    This is the core-logic fix: the transpose conjugates the filter (``H*``) and pairs reflect-extend
    with zero-pad/fold-back. The previous "flip the frequency array" adjoint is *not* the transpose
    for any non-identity filter, so this test fails against it.
    """
    nside = 2
    pix = np.arange(16, dtype=np.int64) % (12 * nside**2)
    band, ts = _build_band(pix, [], nside, 1.0, "I", tf_tau_sec=0.9)
    cg = CGMapmaker(band, ts, _PARAMS)
    n = pix.size
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=n), rng.normal(size=n)
    # Inner-product identity <T x, y> == <x, T^T y>.
    assert np.isclose(np.dot(cg.apply_T(x.copy()), y), np.dot(x, cg.apply_T_adjoint(y.copy())),
                      rtol=1e-10, atol=1e-12)
    # Full dense check: matrix of the adjoint equals the transpose of the forward's matrix.
    T = _dense_operator(cg.apply_T, n)
    Tt = _dense_operator(cg.apply_T_adjoint, n)
    np.testing.assert_allclose(Tt, T.T, atol=1e-10)
    assert not np.allclose(T, np.eye(n))     # the filter genuinely alters the TOD (guards no-op)


def test_apply_T_uses_physical_sampling_rate():
    """apply_T must evaluate T_omega on a physical-Hz grid (rfftfreq(2N, d=1/fsamp)), not assume 1 Hz.

    The filter is written with tau in *seconds*; the result must match the mirrored physical-frequency
    convolution (the same convention the simulator bakes in), and must change when fsamp changes.
    """
    nside, tau = 2, 0.05
    pix = np.arange(24, dtype=np.int64) % (12 * nside**2)
    x = np.random.default_rng(7).normal(size=pix.size)
    n = pix.size

    def apply_at(fsamp):
        band, ts = _build_band(pix, [], nside, 1.0, "I", fsamp=fsamp, tf_tau_sec=tau)
        return CGMapmaker(band, ts, _PARAMS).apply_T(x.copy())

    fsamp = 8.0
    ext = np.concatenate([x, x[::-1]])
    H = 1.0 / (1.0 + 2j * np.pi * np.fft.rfftfreq(2 * n, d=1.0 / fsamp) * tau)
    ref = np.fft.irfft(np.fft.rfft(ext) * H, n=2 * n)[:n]   # simulator's mirrored physical convention
    np.testing.assert_allclose(apply_at(fsamp), ref, rtol=1e-10, atol=1e-12)
    # The filtering genuinely depends on fsamp -> the old implicit-1 Hz behavior is gone.
    assert not np.allclose(apply_at(8.0), apply_at(20.0))


def test_apply_LHS_symmetric_with_nontrivial_transfer_function():
    """``P^T T^T N^-1 T P`` stays symmetric when ``T_omega != 1`` -- the point of the exact adjoint.

    At the identity transfer function symmetry is trivial (T = T^T = I), so it cannot detect a wrong
    adjoint; a genuine filter can, and the CG needs a symmetric operator to be well-posed.
    """
    nside, sigma0 = 2, 1.3
    pix = np.array([0, 1, 2, 5, 4, 6, 7, 9, 8, 10], dtype=np.int64)
    band, ts = _build_band(pix, [], nside, sigma0, "I", tf_tau_sec=0.7)
    cg = CGMapmaker(band, ts, _PARAMS)
    npix = 12 * nside**2
    rng = np.random.default_rng(5)
    m1, m2 = rng.normal(size=(1, npix)), rng.normal(size=(1, npix))
    Am2, Am1 = cg.apply_LHS(m2.copy()), cg.apply_LHS(m1.copy())
    np.testing.assert_allclose(np.vdot(m1, Am2), np.vdot(m2, Am1), rtol=1e-9, atol=1e-10)


def test_apply_LHS_symmetric_with_asymmetric_transfer_function():
    """An asymmetric T applies its rising or falling filter where the sky model rises or falls.

    The sky model is fixed during the solve, so T is a fixed operator and ``P^T T^T N^-1 T P``
    must be symmetric. Choosing the filters from the CG iterate ``P m`` instead (as when the
    mapmaker gets no sky model) makes the operator depend on m, and this check fails.
    """
    nside, sigma0 = 2, 1.3
    npix = 12 * nside**2
    pix = np.array([0, 1, 2, 5, 4, 6, 7, 9, 8, 10, 3, 11], dtype=np.int64)
    band, ts = _build_band(pix, [], nside, sigma0, "I", fsamp=8.0)
    band.tf = AsymmetricTransferFunction(tf_up=SinglePole(0.3), tf_down=SinglePole(0.05),
                                         mask_method="bin", epsilon=0.05)
    rng = np.random.default_rng(6)
    sky = rng.normal(size=(1, npix))  # random, so it rises and falls along the scan
    cg = CGMapmaker(band, ts, _PARAMS, compsep_output=sky)
    m1, m2 = rng.normal(size=(1, npix)), rng.normal(size=(1, npix))
    Am2, Am1 = cg.apply_LHS(m2.copy()), cg.apply_LHS(m1.copy())
    np.testing.assert_allclose(np.vdot(m1, Am2), np.vdot(m2, Am1), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("tf_tau_sec", [None, 0.7])
def test_apply_LHS_IQU_with_flags_is_symmetric(tf_tau_sec):
    """IQU LHS with flagged samples stays symmetric (A = A^T), with and without a transfer
    function: the zero weights sit between T and T^T. Without T, a pixel seen only by flagged
    samples gets no weight at all."""
    nside, sigma0 = 2, 1.5
    pix = np.array([0, 1, 2, 5, 4, 6, 7, 9, 8, 10], dtype=np.int64)
    bad_idx = [3, 7]
    rng = np.random.default_rng(1)
    psi = rng.uniform(0, np.pi, pix.size)
    band, ts = _build_band(pix, bad_idx, nside, sigma0, "IQU", psi=psi, tf_tau_sec=tf_tau_sec)
    cg = CGMapmaker(band, ts, _PARAMS)

    npix = 12 * nside**2
    m1 = rng.normal(size=(3, npix))
    m2 = rng.normal(size=(3, npix))
    Am2 = cg.apply_LHS(m2.copy())
    Am1 = cg.apply_LHS(m1.copy())
    # Symmetry of A = P^T T^T N^-1 T P: <m1, A m2> == <m2, A m1>.
    np.testing.assert_allclose(np.vdot(m1, Am2), np.vdot(m2, Am1), rtol=1e-9, atol=1e-10)
    if tf_tau_sec is None:
        np.testing.assert_array_equal(Am1[:, [5, 9]], 0.0)


@pytest.mark.parametrize("pols", ["I", "IQU"])
def test_apply_P_adjoint_float32_tod_matches_float64(pols):
    """A float32 TOD must accumulate into the (float64) map exactly as the same TOD in float64.

    The kernels use each sample as a double, so the two maps agree to rounding; a broken float32
    path would instead show up as a different (e.g. all-zero) map.
    """
    nside = 2
    rng = np.random.default_rng(2)
    pix = np.array([0, 1, 2, 5, 4, 6, 7, 9, 8, 10, 0, 1], dtype=np.int64)
    psi = rng.uniform(0, np.pi, pix.size)
    tod = rng.normal(size=pix.size).astype(np.float32)
    band, ts = _build_band(pix, [], nside, 1.0, pols, psi=psi)
    cg = CGMapmaker(band, ts, _PARAMS)
    maps = []
    for scan_tod_arr in [tod.astype(np.float64), tod]:
        out_map = np.zeros((len(pols), 12 * nside**2))
        cg.apply_P_adjoint(scan_tod_arr, out_map, pix, psi)
        maps.append(out_map)
    assert np.any(maps[0] != 0.0)
    np.testing.assert_allclose(maps[1], maps[0], rtol=1e-12, atol=1e-12)
