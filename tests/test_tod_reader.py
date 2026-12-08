"""The shared TOD reader: what it reads from a standard scan file, and which detector-scans it drops
(the cuts). Also how a band's scans are split between its ranks.

The scan files are written by simgen's `write_scan_file`, with plain (uncompressed) pointing so the
expected pixels and angles are exact. Tests that need flags re-encode them with their own tree.
"""
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
import pytest
from mpi4py import MPI
from pixell.bunch import Bunch

import commander4.file_io.tod_reader as tod_reader
from commander4.compression.huffman_encoding import (build_huffman_tree, huffman_compress_array,
                                                     preproc_diff)
from commander4.data_models.detector_group_tod import DetectorGroupTOD
from commander4.file_io.experiments.base_reader import find_good_fourier_size
from commander4.parameters.parse import params_from_dict
from commander4.parameters.schema import enabled_tod_bands
from simgen.writers import write_filelist, write_scan_file

NTOD = 67  # Not a fast FFT size, so the reader trims every scan.
NTOD_FFT = find_good_fourier_size(NTOD)
BAD_FLAG = 2**14  # One of the bits in the standard bad-data bitmask.


def write_scan(directory: Path, scan_id: int, tods: dict[str, np.ndarray],
               flags: dict[str, np.ndarray] | None = None, gain: float = 2.0) -> str:
    """Write one standard-format scan holding the detectors in ``tods``, in that order."""
    names = list(tods)
    pix = {name: np.arange(NTOD) % 12 for name in names}
    psi = {name: np.linspace(0.0, np.pi, NTOD) for name in names}
    scalars = {name: np.array([gain, 1.5, 0.1, -1.0]) for name in names}
    path = str(directory / f"scan_{scan_id:06d}.h5")
    write_scan_file(path, scan_id, 1, 10.0, 4096, NTOD, np.array([1.0, 2.0, 3.0]), names, pix, psi,
                    tods, scalars, compress=False)
    if flags is not None:
        pid = f"{scan_id:06d}"
        diffs = {name: preproc_diff(flags.get(name, np.zeros(NTOD, dtype=np.int64)))
                 for name in names}
        tree, symbols, codes, lengths = build_huffman_tree(list(diffs.values()))
        with h5py.File(path, "a") as f:
            del f[f"{pid}/common/hufftree"], f[f"{pid}/common/huffsymb"]
            f[f"{pid}/common/hufftree"] = tree.astype(np.int64)
            f[f"{pid}/common/huffsymb"] = symbols
            for name in names:
                del f[f"{pid}/{name}/flag"]
                f[f"{pid}/{name}/flag"] = np.void(huffman_compress_array(diffs[name], codes,
                                                                         lengths))
    return path


def make_params(directory: Path, paths: list[str], det_names: list[str],
                **experiment_keys) -> Bunch:
    """Parameter file with one `general` band reading ``paths`` (scan IDs 1, 2, ...)."""
    write_filelist(str(directory / "filelist.txt"), list(enumerate(paths, start=1)))
    return params_from_dict({"experiments": {"Exp": {
        "experiment_id": "general", "bad_data_bitmask": 6111232, **experiment_keys,
        "bands": {"Band": {"filelist": str(directory / "filelist.txt"), "eval_nside": 1,
                           "freq": 100.0, "fwhm": 10.0, "polarization": "IQU",
                           "detectors": {name: {} for name in det_names}}}}},
        "tod_processing": {}})


def read(params: Bunch, comm: MPI.Comm = MPI.COMM_SELF) -> DetectorGroupTOD:
    band = params.experiments.Exp.bands.Band
    return tod_reader.read_tods_from_file(comm, params, params.experiments.Exp, band)


def tod(value: float = 1.0) -> np.ndarray:
    return np.full(NTOD, value, dtype=np.float32) + np.arange(NTOD, dtype=np.float32)*1e-3


def test_standard_scan_is_read_by_detector_name(tmp_path: Path) -> None:
    """The file lists detectors in its own order and lacks one; the band's order decides."""
    path = write_scan(tmp_path, 1, {"b": tod(2.0), "a": tod(1.0)})
    with h5py.File(path, "a") as f:
        del f["common/polang"]
        f["common/polang"] = np.array([0.2, 0.1])  # b, a in file order
    result = read(make_params(tmp_path, [path], ["a", "b", "c"]))

    assert result.nscans == 1 and result.ndet == 3 and result.fsamp == 10.0
    scan = result.scans[0]
    assert scan.scan_id == 1 and scan.start_time == 0.0
    assert [(det.name, det.det_idx_fullband) for det in scan.detectors] == [("a", 0), ("b", 1)]
    for det, value, polang in zip(scan.detectors, [1.0, 2.0], [0.1, 0.2]):
        assert det.ntod == NTOD_FFT and det.ntod_original == NTOD
        np.testing.assert_array_equal(det.tod, tod(value)[:NTOD_FFT])
        np.testing.assert_array_equal(det.pointing.get_pix(), (np.arange(NTOD) % 12)[:NTOD_FFT])
        np.testing.assert_allclose(det.pointing.get_psi(), np.linspace(0.0, np.pi, NTOD)[:NTOD_FFT],
                                   rtol=1e-6)
        # The gain as stored; sigma0 1.5 in sky units, times the gain.
        assert det.init_scalars[:2] == pytest.approx([2.0, 3.0])
        assert det.polang == polang
        np.testing.assert_array_equal(det.orbital_velocity_m_per_s, [1.0, 2.0, 3.0])
        assert det.good_data_mask.all()


def test_compressed_pointing_is_decoded_with_one_shared_tree(tmp_path: Path) -> None:
    """All detectors of a scan share one int64 tree, also when the file stores it as int32 (as the
    SO LAT files do), and the compressed psi decodes to the centers of its 4096 bins."""
    names = ["a", "b"]
    pix = np.arange(NTOD) % 12
    psi = np.linspace(0.0, np.pi, NTOD)
    path = str(tmp_path / "scan_000001.h5")
    write_scan_file(path, 1, 1, 10.0, 4096, NTOD, np.zeros(3), names,
                    {name: pix for name in names}, {name: psi for name in names},
                    {name: tod() for name in names},
                    {name: np.array([1e6, 1.0, 0.1, -1.0]) for name in names})
    with h5py.File(path, "a") as f:
        tree = f["000001/common/hufftree"][()]
        del f["000001/common/hufftree"]
        f["000001/common/hufftree"] = tree.astype(np.int32)
    a, b = read(make_params(tmp_path, [path], names)).scans[0].detectors

    # The bins as the writer computes them (`preproc_digitize_and_diff`), then their centers.
    bins = np.floor((psi % (2.0*np.pi))*(4096/(2.0*np.pi))) + 1
    for det in (a, b):
        np.testing.assert_array_equal(det.pointing.get_pix(), pix[:NTOD_FFT])
        np.testing.assert_allclose(det.pointing.get_psi(), ((bins - 0.5)*2*np.pi/4096)[:NTOD_FFT],
                                   rtol=1e-6)
    assert a.pointing.pix.tree.dtype == np.int64
    assert a.pointing.pix.tree is a.pointing.psi.tree is b.pointing.pix.tree


def test_bad_detector_scans_and_empty_scans_are_dropped(tmp_path: Path) -> None:
    nan_tod = tod()
    nan_tod[5] = np.nan
    all_flagged = {"flagged": np.full(NTOD, BAD_FLAG, dtype=np.int64)}
    paths = [write_scan(tmp_path, 1, {"good": tod(), "zero": np.zeros(NTOD, np.float32),
                                      "nan": nan_tod, "flagged": tod()}, flags=all_flagged),
             write_scan(tmp_path, 2, {"zero": np.zeros(NTOD, np.float32)}),
             write_scan(tmp_path, 3, {"good": tod()})]
    with h5py.File(paths[2], "a") as f:
        del f["000003/common/ntod"]  # A placeholder scan without data, as in some HFI files.
    result = read(make_params(tmp_path, paths, ["good", "zero", "nan", "flagged"]))

    assert [scan.scan_id for scan in result.scans] == [1]
    assert [det.name for det in result.scans[0].detectors] == ["good"]


def test_parameter_file_overrides_the_flag_cuts(tmp_path: Path) -> None:
    """``min_unmasked_fraction`` drops a partly flagged detector; a zero bitmask keeps it."""
    half = np.zeros(NTOD, dtype=np.int64)
    half[:NTOD//2] = BAD_FLAG
    path = write_scan(tmp_path, 1, {"good": tod(), "half": tod()}, flags={"half": half})

    kept = read(make_params(tmp_path, [path], ["good", "half"]))
    stricter = read(make_params(tmp_path, [path], ["good", "half"], min_unmasked_fraction=0.9))
    unmasked = read(make_params(tmp_path, [path], ["good", "half"], min_unmasked_fraction=0.9,
                                bad_data_bitmask=0))

    assert [det.name for det in kept.scans[0].detectors] == ["good", "half"]
    assert kept.scans[0].detectors[1].good_data_mask.mean() == pytest.approx(
        1 - (NTOD//2)/NTOD_FFT)
    assert [det.name for det in stricter.scans[0].detectors] == ["good"]
    assert [det.name for det in unmasked.scans[0].detectors] == ["good", "half"]


def test_float_huffman_symbols_decode_like_integer_ones(tmp_path: Path) -> None:
    """Some files (SPIDER v5 scan 314) store the whole-number symbols as floats."""
    flags = np.zeros(NTOD, dtype=np.int64)
    flags[10:30] = BAD_FLAG
    path = write_scan(tmp_path, 1, {"a": tod()}, flags={"a": flags})
    as_ints = read(make_params(tmp_path, [path], ["a"])).scans[0].detectors[0].good_data_mask
    with h5py.File(path, "a") as f:
        symbols = f["000001/common/huffsymb"][()]
        del f["000001/common/huffsymb"]
        f["000001/common/huffsymb"] = symbols.astype(np.float64)

    as_floats = read(make_params(tmp_path, [path], ["a"])).scans[0].detectors[0].good_data_mask

    assert np.array_equal(as_floats, as_ints)
    assert not as_ints[10:30].any() and as_ints[30:].all()


def test_level_outliers_are_judged_against_their_own_detector(tmp_path: Path) -> None:
    """Scan 3 of detector a has a large offset; b is 1000x louder throughout, but never odd."""
    rng = np.random.default_rng(1)
    paths = []
    for scan_id in range(1, 6):
        a = rng.normal(size=NTOD).astype(np.float32)
        if scan_id == 3:
            a += 100.0
        b = 1000*rng.normal(size=NTOD).astype(np.float32)
        paths.append(write_scan(tmp_path, scan_id, {"a": a, "b": b}))

    result = read(make_params(tmp_path, paths, ["a", "b"], max_rms_ratio=10.0))

    kept = {(scan.scan_id, det.name) for scan in result.scans for det in scan.detectors}
    assert kept == {(scan_id, name) for scan_id in range(1, 6) for name in "ab"} - {(3, "a")}


def test_a_scan_emptied_by_the_level_cut_is_removed(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    paths = []
    for scan_id in range(1, 6):
        a = rng.normal(size=NTOD).astype(np.float32)
        if scan_id == 3:
            a += 100.0
        paths.append(write_scan(tmp_path, scan_id, {"a": a}))

    result = read(make_params(tmp_path, paths, ["a"], max_rms_ratio=10.0))

    assert [scan.scan_id for scan in result.scans] == [1, 2, 4, 5]

# This can be omitted soon once spider stops mapping only detector pairs!
def test_spider_drops_detectors_without_an_ab_partner(tmp_path: Path) -> None:
    """r01/r02 of column 09 are a pair; x1r01c10 has no partner. The band name sets the priors.

    The start time is a single number in Unix seconds, as in the SPIDER files; it is read as MJD.
    The gain is stored per K_CMB, as in the SPIDER files; it is read per band_unit (uK_CMB).
    """
    names = ["x1r01c09", "x1r02c09", "x1r01c10"]
    path = write_scan(tmp_path, 1, {name: tod() for name in names})
    with h5py.File(path, "a") as f:
        f["000001/common/time"] = 1420070400.0  # 2015-01-01 00:00 UTC
    write_filelist(str(tmp_path / "filelist.txt"), [(1, path)])
    params = params_from_dict({"experiments": {"SPIDER": {
        "experiment_id": "spider", "bad_data_bitmask": 6111232,
        "bands": {"SPIDER_90": {"filelist": str(tmp_path / "filelist.txt"), "eval_nside": 1,
                                "freq": 90.0, "fwhm": 41.38, "polarization": "IQU",
                                "band_unit": "uK_CMB",
                                "detectors": {name: {} for name in names}}}}},
        "tod_processing": {}})

    result = tod_reader.read_tods_from_file(MPI.COMM_SELF, params, params.experiments.SPIDER,
                                            params.experiments.SPIDER.bands.SPIDER_90)

    assert [det.name for det in result.scans[0].detectors] == ["x1r01c09", "x1r02c09"]
    assert result.noise_model.P_uni[1] == pytest.approx([0.002, 0.40])
    assert result.scans[0].start_time == pytest.approx(57023.0)  # MJD of 2015-01-01
    # Stored: gain 2 per K_CMB, sigma0 1.5 K. Read: gain 2e-6 per uK_CMB, sigma0 3 in TOD units.
    assert result.scans[0].detectors[0].init_scalars[:2] == pytest.approx([2e-6, 3.0])


def test_scan_id_range_and_bad_scan_ids_select_the_scans(tmp_path: Path) -> None:
    """The filelist rows are not in time order; the scans come out in scan-ID order."""
    paths = [write_scan(tmp_path, scan_id, {"a": tod()}) for scan_id in range(1, 6)]
    np.save(tmp_path / "bad.npy", np.array([3]))
    params = make_params(tmp_path, paths, ["a"], scan_id_start=2, scan_id_stop=5,
                         bad_PIDs_path=str(tmp_path / "bad.npy"))
    lines = (tmp_path / "filelist.txt").read_text().splitlines()
    shuffled = [lines[0]] + [lines[1:][i] for i in (3, 0, 4, 1, 2)]  # scan IDs 4, 1, 5, 2, 3
    (tmp_path / "filelist.txt").write_text("\n".join(shuffled) + "\n")

    result = read(params)

    assert [scan.scan_id for scan in result.scans] == [2, 4]


def test_split_keeps_sky_regions_together_and_balances_weight() -> None:
    """40 scans alternate in time between two opposite sky regions, and are split over 4 ranks."""
    rng = np.random.default_rng(3)
    centres = np.array([hp.ang2vec(0.5, 1.0), hp.ang2vec(2.5, 4.0)])
    region = np.arange(40) % 2
    vectors = centres[region] + 0.01*rng.normal(size=(40, 3))
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    weights = np.where(np.arange(40) < 20, 1.0, 3.0)

    rank = tod_reader.split_by_sky_position(vectors, weights, 4)

    assert all(len(set(region[rank == r])) == 1 for r in range(4))
    load = np.bincount(rank, weights, minlength=4)
    assert load.max()/load.mean() < 1.1


def test_split_without_normals_gives_blocks_in_time() -> None:
    """Scans without known pointing-plane normals all get the same one."""
    rank = tod_reader.split_by_sky_position(np.tile([0.0, 0.0, 1.0], (7, 1)), np.ones(7), 3)

    np.testing.assert_array_equal(rank, [0, 0, 1, 1, 2, 2, 2])


def test_split_takes_ntod_and_normals_from_the_filelist(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows with ntod (column 6) give the split their ntod and pointing-plane normals, and a row
    with ntod 0 (no data in the file) is skipped. The split uses only what every scan has: without
    normals every scan gets the same one, and without ntod every scan gets weight 1."""
    calls = []

    def split(vectors: np.ndarray, weights: np.ndarray, nparts: int) -> np.ndarray:
        calls.append((vectors, weights))
        return np.zeros(len(weights), dtype=np.int64)

    monkeypatch.setattr(tod_reader, "split_by_sky_position", split)
    paths = [write_scan(tmp_path, scan_id, {"a": tod()}) for scan_id in range(1, 4)]
    with h5py.File(paths[2], "a") as f:
        del f["000003/common/ntod"]  # A placeholder scan without data, as in some HFI files.
    params = make_params(tmp_path, paths, ["a"])
    filelist = tmp_path / "filelist.txt"
    filelist.write_text(f'3\n1 "{paths[0]}" 1 0.5 1.0 100\n2 "{paths[1]}" 1 2.5 4.0 300\n'
                        f'3 "{paths[2]}" 1 0.0 0.0 0\n')
    read(params)
    # ntod, but no normals (a converter that passes no position).
    filelist.write_text(f'2\n1 "{paths[0]}" 1 0.0 0.0 100\n2 "{paths[1]}" 1 0.0 0.0 300\n')
    read(params)
    # Commander3's older 5-column rows: their theta and phi are not used.
    filelist.write_text(f'3\n1 "{paths[0]}" 1 0.5 1.0\n2 "{paths[1]}" 1 2.5 4.0\n'
                        f'3 "{paths[2]}" 1 1.0 2.0\n')
    read(params)

    (vectors, weights), (no_normals, ntod_weights), (same_vectors, equal_weights) = calls
    np.testing.assert_allclose(vectors, hp.ang2vec([0.5, 2.5], [1.0, 4.0]))
    np.testing.assert_array_equal(weights, [100, 300])  # Scan 3, with ntod 0, is left out.
    assert (no_normals == no_normals[0]).all()
    np.testing.assert_array_equal(ntod_weights, [100, 300])
    np.testing.assert_array_equal(equal_weights, [1, 1, 1])
    assert (same_vectors == same_vectors[0]).all()


def test_auto_band_weights_count_detector_samples(tmp_path: Path) -> None:
    """Band A has 2 detectors and scans of 100 and 300 samples; band B has 1 detector and one
    50-sample scan."""
    (tmp_path / "a.txt").write_text('2\n1 "a1.h5" 1 0 0 100\n2 "a2.h5" 1 0 0 300\n')
    (tmp_path / "b.txt").write_text('1\n7 "b7.h5" 1 0 0 50\n')
    params = params_from_dict({"experiments": {"Exp": {"enabled": True, "bands": {
        "A": {"enabled": True, "filelist": str(tmp_path / "a.txt"),
              "detectors": {"a": {}, "b": {}}},
        "B": {"enabled": True, "filelist": str(tmp_path / "b.txt"), "detectors": {"c": {}}},
    }}}})
    bands = enabled_tod_bands(params)

    assert tod_reader.tod_band_weights(params, bands) == [800.0, 50.0]
    # Without ntod for every scan (here a 5-column row), every band counts scans times detectors.
    (tmp_path / "b.txt").write_text('1\n7 "b7.h5" 1 0.0 0.0\n')
    assert tod_reader.tod_band_weights(params, bands) == [4, 1]


@pytest.mark.skipif(MPI.COMM_WORLD.Get_size() != 2, reason="requires exactly two MPI ranks")
def test_each_rank_reads_the_scans_of_one_sky_region(tmp_path: Path) -> None:
    """The filelist gives scans 1 and 3 one pointing-plane normal and 2 and 4 the opposite one."""
    comm = MPI.COMM_WORLD
    paths = [write_scan(tmp_path, scan_id, {"a": tod()}) for scan_id in range(1, 5)]
    params = make_params(tmp_path, paths, ["a"])
    lines = (tmp_path / "filelist.txt").read_text().splitlines()
    normal = {1: "0.5 1.0", 2: "2.5 4.0", 3: "0.5 1.0", 4: "2.5 4.0"}
    rows = [f"{line.split()[0]} {line.split()[1]} 1 {normal[int(line.split()[0])]} {NTOD}"
            for line in lines[1:]]
    (tmp_path / "filelist.txt").write_text("\n".join([lines[0], *rows]) + "\n")

    result = read(params, comm)

    scan_ids = sorted(scan.scan_id for scan in result.scans)
    assert sorted(comm.allgather(scan_ids)) == [[1, 3], [2, 4]]


def test_simulated_tod_skips_the_tod_value_cuts(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """A TOD that is zero on disk survives when the dispatcher replaces it with a simulation."""
    calls = []
    monkeypatch.setattr(tod_reader, "replace_tod_with_sim",
                        lambda comm, band_tod, *args: calls.append(band_tod.nscans))
    path = write_scan(tmp_path, 1, {"a": np.zeros(NTOD, np.float32)})
    params = make_params(tmp_path, [path], ["a"], replace_tod_with_sim=True, sim_params={})

    result = read(params)

    assert result.nscans == 1 and calls == [1]


@pytest.mark.skipif(MPI.COMM_WORLD.Get_size() != 2, reason="requires exactly two MPI ranks")
def test_rank_without_scans_still_gets_the_sample_rate(tmp_path: Path) -> None:
    # Each rank writes its own copy; only rank 0's filelist is read. The one scan goes to rank 0.
    # The level cut is on, so its band-wide gather also runs with an empty rank.
    comm = MPI.COMM_WORLD
    params = make_params(tmp_path, [write_scan(tmp_path, 1, {"a": tod()})], ["a"],
                         max_rms_ratio=10.0)

    result = read(params, comm)

    assert result.nscans == 1 - comm.rank
    assert result.fsamp == 10.0
