"""TOD reader for SPIDER flight data (``experiment_id: spider``)."""
import logging

import h5py
import numpy as np
from mpi4py import MPI
from pixell.bunch import Bunch

from commander4.data_models.detector_tod import DetectorTOD
from commander4.file_io.experiments.base_reader import TODReader
from commander4.tod.noise.psd import NoisePSDOof

logger = logging.getLogger(__name__)

# Commander3's fknee bounds [Hz] for each SPIDER band (comm_tod_spider_smod.f90).
FKNEE_BOUNDS = {"SPIDER_90": [0.002, 0.40], "SPIDER_150": [0.001, 0.45]}
# The SPIDER files store the gain per K_CMB. Value of 1 K_CMB in each band_unit the reader takes;
# the gain per band_unit is the gain per K_CMB divided by it.
K_CMB_IN_BAND_UNIT = {"K_CMB": 1.0, "mK_CMB": 1e3, "uK_CMB": 1e6}


class SPIDERReader(TODReader):
    """SPIDER: the standard format, with SPIDER's noise priors and A/B detector pairs.

    The band must be named SPIDER_90 or SPIDER_150, which selects its noise priors, and its
    ``band_unit`` must be K_CMB, mK_CMB or uK_CMB, since the files store the gain per K_CMB. A
    detector is used only together with its A/B partner: the detector in the same column and in
    the other row of its row pair (r01/r02, r03/r04, ...). A detector whose partner is not in the
    band's ``detectors`` is dropped.
    """
    def __init__(self, band_comm: MPI.Comm, params: Bunch, experiment: Bunch, band: Bunch):
        band_unit = band.band_unit if "band_unit" in band else None
        if band_unit not in K_CMB_IN_BAND_UNIT:
            raise ValueError(f"SPIDER band {band._name} needs band_unit K_CMB, mK_CMB or uK_CMB, "
                             f"not {band_unit!r}: the files store the gain per K_CMB.")
        super().__init__(band_comm, params, experiment, band,
                         # Commander3's SPIDER priors. Its Gaussian prior is off, so the rms is
                         # infinite and the mean only sets the starting values.
                         noise_model=NoisePSDOof(
                             P_active_mean=[np.nan, 0.1, -1.0],
                             P_active_rms=[np.nan, np.inf, np.inf],
                             P_uni=[[np.nan, np.nan], FKNEE_BOUNDS[band._name], [-2.8, -0.4]],
                             nu_fit=[[np.nan, np.nan], [0, 1.0], [0, 1.0]]))

        # The A/B pair rule copies Commander3, so that we can compare with its SPIDER runs.
        # Commander4's mapmaker does not need detector pairs, and we want to remove this rule
        # going forward.
        # Names look like x1r01c09 (focal plane x1, row 01, column 09). Odd row r pairs with r+1,
        # even row r with r-1.
        names = set(self.det_names)
        self.has_partner = np.zeros(len(self.det_names), dtype=bool)
        for idet, name in enumerate(self.det_names):
            row = int(name[3:5])
            partner_row = row + 1 if row % 2 == 1 else row - 1
            self.has_partner[idet] = f"{name[:3]}{partner_row:02d}{name[5:]}" in names
        if band_comm.Get_rank() == 0 and not self.has_partner.all():
            lonely = ", ".join(np.array(self.det_names)[~self.has_partner])
            logger.info(f"Band {band._name}: {lonely} have no A/B partner and are dropped.")


    def read_scan_header(self, f: h5py.File, scan_id: int) -> Bunch | None:
        """Read the scan's shared values, with the start time converted to MJD.

        The SPIDER files store the scan's start time as a single number in Unix seconds.
        """
        header = super().read_scan_header(f, scan_id)
        if header is not None:
            # Unix time 0 (1970-01-01) is MJD 40587.
            header.start_time = header.start_time/86400 + 40587
        return header


    def read_detector(self, f: h5py.File, header: Bunch, idet: int,
                      det_name: str) -> DetectorTOD | None:
        """Read one detector-scan, with its starting gain converted from per K_CMB to per
        band_unit.

        The base reader already gives sigma0 in TOD units (file sigma0 in K times the file gain in
        TOD units per K), so only the gain is converted.
        """
        det = super().read_detector(f, header, idet, det_name)
        if det is not None and det.init_scalars is not None:
            det.init_scalars[0] /= K_CMB_IN_BAND_UNIT[self.band_unit]
        return det


    def keep_detector(self, det: DetectorTOD) -> bool:
        """Drop detectors without an A/B partner, then apply the base reader's cuts."""
        return bool(self.has_partner[det.det_idx_fullband]) and super().keep_detector(det)
