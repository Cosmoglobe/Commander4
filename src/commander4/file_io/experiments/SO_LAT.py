"""TOD reader for the Simons Observatory Large Aperture Telescope (``experiment_id: SO_LAT``)."""
from mpi4py import MPI
from pixell.bunch import Bunch

from commander4.file_io.experiments.base_reader import TODReader


class SOLATReader(TODReader):
    """SO LAT: the standard format, with each detector's pointing Huffman-compressed.

    The instrument's values (flag bits, noise priors, bands, detectors) are in
    ``params/instruments/so_lat.yml``, which a run file includes.
    """
    def __init__(self, band_comm: MPI.Comm, params: Bunch, experiment: Bunch, band: Bunch):
        super().__init__(band_comm, params, experiment, band)
