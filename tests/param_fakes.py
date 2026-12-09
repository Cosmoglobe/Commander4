"""The required keys of a parameter file, for tests that build their parameters in Python.

    params_from_dict({**BASE, "experiments": {"Exp": {**BAND, "bands": {"A": {}, "B": {}}}}})

BASE holds the required keys outside the experiments and components. BAND holds a band's
required keys; written on the experiment, they hold for all its bands, and a test overrides any
of them on the band or after `**BAND`. FILE_BAND holds the required keys of a `compsep.bands`
entry that reads its map from a file, which no test here reads.
"""

BASE = {
    "gibbs": {"num_iterations": 1},
    "resources": {"tod": {"num_threads": 1}, "compsep": {"num_threads": 1}},
    "output": {"dir": "output"},
}

BAND = {
    "experiment_id": "general",
    "filelist": "filelist.txt",
    "bad_data_bitmask": 1,
    "freq": 30.0,
    "fwhm": 30.0,
    "polarization": "I",
    "eval_nside": 16,
    "band_unit": "uK_RJ",
    # The values of the default `NoisePSDOof`.
    "noise_prior_bounds": {"fknee": [0.01, 100.0], "alpha": [-4.5, -0.5]},
    "noise_prior": {"fknee": [10.0, float("inf")], "alpha": [-2.7, float("inf")]},
    "psd_fit_nu_min": 0.0,
    "psd_fit_nu_max": 10.0,
}

FILE_BAND = {
    "get_from": "file",
    "polarization": "I",
    "freq": 30.0,
    "fwhm": 30.0,
    "signal_map": {"path": "map.fits", "dataset_names": ["I_STOKES", None, None]},
}
