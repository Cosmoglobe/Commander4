"""`DetectorGroupTOD`: the static TOD data one band holds on one rank.

Owns the scan list, the per-detector metadata, and the noise model. "Static" means it holds the
data as read from disk; everything the Gibbs chain samples lives in `TODSamples` instead.
"""
import numpy as np
from numpy.typing import NDArray

from commander4.data_models.pixel_domain import PixelDomain
from commander4.data_models.scan_tod import ScanTOD
from commander4.tod.noise.psd import NoisePSD
from commander4.math_utils.transfer_func import TransferFunction
from commander4.units import rj_to_band_unit_factor

import logging
logger = logging.getLogger(__name__)


class DetectorGroupTOD:
    """Container for all scan TODs belonging to one detector group (experiment + band).

    Groups together the list of `ScanTOD` objects with common metadata such as
    nside, frequency, beam, and polarisation configuration.

    Attributes:
        scans (list[ScanTOD]): Scans assigned to this MPI rank.
        nscans (int): Number of scans in `scans`.
        experiment_name (str): Experiment identifier (e.g. `'PlanckLFI'`).
        band_name (str): Band identifier (e.g. `'30GHz'`).
        nside (int): HEALPix nside for map evaluation.
        sky_interpolation (str): How the sky model is read along the pointing: "nearest" (the
            pixel each sample falls in) or "bilinear" (between the four nearest pixel centres).
        lmax (int|None): The band lmax (`band_lmax`), up to which the sky model is
            realized for this band. None means `3*nside - 1`.
        nu (float): Band centre frequency in GHz.
        fwhm_arcmin (float): Beam FWHM in arcminutes.
        ndet (int): Number of detectors per scan.
        gain_group (NDArray): (ndet,) The gain group of each detector, numbered 0, 1, .... The
            detectors of one group share their relative and temporal gain, such as the three
            HWP-demodulated streams of one SO SAT detector. Usually every detector is its own group.
        pols (str): Polarisation configuration string (`'I'`, `'QU'`, or `'IQU'`).
        noise_model (NoisePSD): Noise model for this detector group.
        tf (TransferFunction|None): The bolometer transfer function, or None if no TF.
        hfi_demodulation (bool): Whether this band contains alternating Planck HFI half-cycles.
        band_unit (str): The unit the band quotes its gains and maps in, outside C4 (in the
            parameter file and the chain files). C4 works internally in uK_RJ.
        band_unit_factor (float): D, the value of 1 uK_RJ in `band_unit`. It converts at the
            file boundary: brightness maps multiply by D, and the gain, with brightness in its
            denominator, divides by D on writing and multiplies on reading. 1 for uK_RJ. See
            [[unit_conversions]].
    """
    def __init__(self, scans: list[ScanTOD], experiment_name: str, band_name: str, nside: int,
                 nu: float, fwhm_arcmin: float, fsamp: float, ndet: int, pols: str,
                 noise_model: NoisePSD,
                 tf: TransferFunction|None = None, instrument_filepath: str|None = None,
                 hfi_demodulation: bool = False, band_unit: str = "uK_RJ", lmax: int | None = None,
                 gain_group: NDArray | None = None, sky_interpolation: str = "nearest"):
        self.scans = scans
        self.nscans = len(scans)
        self.experiment_name = experiment_name
        self.band_name = band_name
        self.nside = nside
        self.sky_interpolation = sky_interpolation
        self.lmax = lmax
        self.nu = nu
        self.band_unit = band_unit
        self.band_unit_factor = rj_to_band_unit_factor(nu, band_unit)
        self.fwhm_arcmin = fwhm_arcmin
        self.fsamp = fsamp
        self.ndet = ndet
        self.gain_group = np.arange(ndet) if gain_group is None else np.asarray(gain_group)
        self.pols = pols
        self.tf = tf
        # Whether the TOD needs demodulation to be read (Planck HFI stores alternating
        # positive/negative modulation half-cycles.)
        self.hfi_demodulation = hfi_demodulation
        self.noise_model = noise_model
        # The band's PixelDomain: which pixels this rank's map buffers hold. It depends only on the
        # static pointing, so it is built once at startup (tod/processing.py) and kept for the run.
        self.pixel_domain: PixelDomain | None = None
        self.instrument_filepath = instrument_filepath

    def iter_detector_scans(self, accept: NDArray | None = None):
        """Iterate over present detector-scans, yielding `(iscan, det)` pairs.

        `ScanTOD.detectors` is sparse (each scan lists only the detectors actually present in it),
        so this nested walk is the canonical way to traverse detector-scans. The detector's
        full-band column `det.det_idx_fullband` is the index into the dense `(nscans, ndet)`
        per-detector sample arrays (gain, noise params, accept, ...); the per-scan enumerate position
        must never be used for that, and this iterator deliberately never exposes one.

        Args:
            accept: Optional `(nscans, ndet)` boolean mask. When given, detector-scans whose entry
                is False are skipped, so callers process only accepted (good-quality) data.

        Yields:
            tuple[int, DetectorTOD]: the local scan index `iscan` and the present detector `det`.
        """
        for iscan, scan in enumerate(self.scans):
            for det in scan.detectors:
                if accept is not None and not accept[iscan, det.det_idx_fullband]:
                    continue
                yield iscan, det
