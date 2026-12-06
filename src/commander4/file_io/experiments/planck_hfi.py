"""TOD reader for modulated Planck HFI flight data (``experiment_id: planck_hfi``)."""
from mpi4py import MPI
from pixell.bunch import Bunch

from commander4.file_io.experiments.base_reader import TODReader


class PlanckHFIReader(TODReader):
    """Planck HFI: Huffman-compressed, modulated TODs, with responses from the instrument file.

    The band's ``instrument_file`` is required. Each detector's ``polEff`` (in percent) sets
    its polarization response, and unpolarized bolometers get exactly zero (see
    `UNPOLARIZED_POLEFF_CUTOFF` in ``base_reader.py``).

    The instrument's values (flag bits, noise priors, bands, detectors) are in
    ``params/instruments/planck_hfi.yml``, which a run file includes.
    """
    def __init__(self, band_comm: MPI.Comm, params: Bunch, experiment: Bunch, band: Bunch):
        super().__init__(band_comm, params, experiment, band,
                         pol_eff_from_instrument_file=True, hfi_demodulation=True)
