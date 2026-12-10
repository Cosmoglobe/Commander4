"""TOD reader for the Simons Observatory Small Aperture Telescopes (`experiment_id: SO_SAT`)."""
import numpy as np
from mpi4py import MPI
from pixell.bunch import Bunch

from commander4.file_io.experiments.base_reader import TODReader


class SOSATReader(TODReader):
    """SO SAT: one boresight path per scan, plus each detector's focal-plane offset.

    `ScanBoresightPointing` rebuilds each detector's pixels and angles from these. The LAT files
    instead carry each detector's pointing directly.

    The files hold the HWP-demodulated data: each detector appears as three streams, `<name>_0`
    (intensity) and `<name>_1`, `<name>_2` (polarization, 45 degrees apart). The three streams of
    one detector share its relative and temporal gain.

    The instrument's values (flag bits, noise priors, bands, detectors) are in
    `params/instruments/so_sat.yml`, which a run file includes.
    """
    def __init__(self, band_comm: MPI.Comm, experiment_name: str, band: Bunch):
        super().__init__(band_comm, experiment_name, band, boresight_pointing=True)
        # The base reader creates gain groups of 1 detector each. The de-modulated SO-SAT data
        # instead want groups of the I+Q+U pairs of detectors, so we overwrite it.
        self.gain_group = np.unique([name.rsplit("_", 1)[0] for name in self.det_names],
                                    return_inverse=True)[1]
