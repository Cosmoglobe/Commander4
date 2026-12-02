"""`ScanTOD`: one scan (a contiguous stretch of time), holding the detectors present in it."""
from commander4.data_models.detector_tod import DetectorTOD

class ScanTOD:
    """Groups the DetectorTOD objects that belong to a single scan (pointing period).

    Attributes:
        detectors (list[DetectorTOD]): Per-detector TOD data for this scan.
        start_time (float): Start time of the scan (MJD).
        stop_time (float): End time of the scan (MJD).
        scanID (int): Unique integer identifier for this scan.
    """
    def __init__ (self, detlist: list[DetectorTOD], start_time: float, stop_time: float, scan_id: int):
        self.detectors = detlist
        self.start_time = start_time
        self.stop_time = stop_time
        self.scan_id = scan_id