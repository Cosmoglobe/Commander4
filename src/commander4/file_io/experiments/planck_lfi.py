"""TOD reader for Planck LFI flight data (``experiment_id: planck_lfi``)."""
from mpi4py import MPI
from pixell.bunch import Bunch

from commander4.file_io.experiments.base_reader import TODReader


class PlanckLFIReader(TODReader):
    """Planck LFI: the standard format.

    The instrument's values (flag bits, noise priors, bands, detectors) are in
    ``params/instruments/planck_lfi.yml``, which a run file includes.
    """
    # TODO: Re-implement the per-detector bandpass shift (C3's `bandpass_shift`).
    def __init__(self, band_comm: MPI.Comm, params: Bunch, experiment: Bunch, band: Bunch):
        super().__init__(band_comm, params, experiment, band)
