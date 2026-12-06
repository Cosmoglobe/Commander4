"""TOD reader for AKARI far-infrared survey data (``experiment_id: akari``)."""
from commander4.file_io.experiments.base_reader import TODReader


class AkariReader(TODReader):
    """AKARI: the standard format, intensity-only.

    The files carry no orbital velocity, so it is zero.
    """
