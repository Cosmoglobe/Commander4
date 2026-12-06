"""TOD reader for the Simons Observatory Small Aperture Telescopes (``experiment_id: SO_SAT``)."""
from mpi4py import MPI
from pixell.bunch import Bunch

from commander4.file_io.experiments.base_reader import TODReader


class SOSATReader(TODReader):
    """SO SAT: one boresight path per scan, plus each detector's focal-plane offset.

    `ScanBoresightPointing` rebuilds each detector's pixels and angles from these. The LAT files
    instead carry each detector's pointing directly.

    The instrument's values (flag bits, noise priors, bands, detectors) are in
    ``params/instruments/so_sat.yml``, which a run file includes.
    """
    def __init__(self, band_comm: MPI.Comm, params: Bunch, experiment: Bunch, band: Bunch):
        super().__init__(band_comm, params, experiment, band, boresight_pointing=True)
