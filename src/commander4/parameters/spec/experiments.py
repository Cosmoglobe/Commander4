"""Registry of the `experiments` block: the instruments and their data.

An experiment is a group of bands. One rule shapes this block: any key of a band may be written
on its experiment instead, and then holds for all bands of the experiment; a band's own value
wins, key by key through nested blocks such as `tod_processing`. An experiment has no keys of
its own besides `bands`. To leave out an experiment or a band, delete it, or write
`<name>: !disable`.

After `resolve.apply_levels`, a band block holds everything written for it, on the band or on its
experiment. The code reads a band's settings from its band block only.

Values that differ between instruments (the unit, the flag bits, the noise priors and fit range)
have no default. They are facts about the instrument, and belong in the instrument's own file
(`params/instruments/`), which a run file includes.
"""
from commander4.parameters.spec_types import P, REQUIRED
from commander4.parameters.spec.compsep import POLARIZATIONS
from commander4.parameters.spec.tod_processing import TOD_PROCESSING

# The modules of `file_io/experiments/`. Listed here, not imported, so that checking a parameter
# file does not load the numerical code.
EXPERIMENT_IDS = ("general", "planck_lfi", "planck_hfi", "akari", "SO_LAT", "SO_SAT",
                  "litebird_sim_spawndetectors")
BAND_UNITS = ("uK_RJ", "mK_RJ", "K_RJ", "uK_CMB", "mK_CMB", "K_CMB", "MJy/sr")

BAND = dict(
    _doc="One band of TOD. Any of these keys may be written on the experiment instead.",
    band_weight=P("auto", "The band's share of the TOD ranks. auto: its number of "
                  "detector-samples. Set a number on every band, or on none.",
                  type=(str, int, float)),

    # --- The band itself ---
    freq=P(REQUIRED, "Effective band centre [GHz]. SEDs are evaluated at this one frequency.",
           type=float),
    fwhm=P(REQUIRED, "Gaussian beam [arcmin].", type=float),
    polarization=P(REQUIRED, "The Stokes parameters the band map holds.", choices=POLARIZATIONS),
    eval_nside=P(REQUIRED, "Resolution of the band map.", type=int),
    lmax=P(None, "The highest multipole at which components are compared with this band. Not "
           "set: 3*eval_nside - 1.", type=int),
    band_unit=P(REQUIRED, "The unit of the gains (the detector `gain` entries and the scan files' "
                "`scalars`), and of the maps in the chain. Internally everything is uK_RJ.",
                choices=BAND_UNITS),

    # --- The file format and the instrument ---
    experiment_id=P(REQUIRED, "The file format, which selects the TOD reader: a module of "
                    "file_io/experiments/.", choices=EXPERIMENT_IDS),
    instrument_file=P(None, "HDF5 file with per-detector instrument data (polarization "
                      "efficiency, sidelobe beams). Required for planck_hfi.", type=str,
                      path=True),

    # --- The data ---
    filelist=P(REQUIRED, "Text file listing the band's scan files, as C3 writes it: scan_id "
               "\"path\" weight theta phi [ntod].", type=str, path=True),
    scan_id_start=P(None, "First scan ID to read. Not set: from the first.", type=int),
    scan_id_stop=P(None, "Scan ID to stop before. Not set: to the last.", type=int),
    bad_PIDs_path=P(None, "NumPy file with scan IDs to skip.", type=str, path=True),
    bad_data_bitmask=P(REQUIRED, "Flag bits that mark a sample as unusable: a sample is used "
                       "where (flag & bad_data_bitmask) == 0.", type=int),
    jump_bitmask=P(None, "Flag bits that mark a jump. Required when jump_detection is enabled.",
                   type=int),
    min_unmasked_fraction=P(0.0, "Read-time cut: drop a detector-scan with less than this "
                            "fraction of unflagged samples."),
    max_rms_ratio=P(None, "Read-time cut: drop a detector-scan whose TOD rms is above this many "
                    "times the median of its detector. Not set: no cut.", type=float),
    sparse_maps=P(True, "Each rank holds only the map pixels its own scans observe."),

    # --- Masks ---
    processing_mask=P(None, "HEALPix mask for the sampling steps (gain, correlated noise). "
                      "Mapmaking uses the flags alone.", type=str, path=True),
    processing_masks=dict(
        _doc="A different mask per step. A step without one uses `processing_mask`.",
        gain=P(None, "Mask for the gain steps.", type=str, path=True),
        ncorr=P(None, "Mask for correlated noise, sigma0 and the HFI baselines.", type=str,
                path=True),
        jump=P(None, "Mask for the samples a jump's size is measured from.", type=str, path=True),
    ),

    # --- The noise model: instrument facts, hence no defaults ---
    noise_prior_bounds=dict(
        _doc="Hard [min, max] limits of the sampled 1/f parameters. They are the ends of the "
             "sampler's grid, so a true value outside cannot be recovered.",
        fknee=P(REQUIRED, "Limits of the knee frequency [Hz].", type=list),
        alpha=P(REQUIRED, "Limits of the slope.", type=list),
    ),
    noise_prior=dict(
        _doc="[mean, rms] of the prior on the 1/f parameters. The mean is also the start value. "
             "An rms of .inf gives a flat prior; an rms <= 0 holds the parameter fixed.",
        fknee=P(REQUIRED, "Prior on the knee frequency [Hz]. Its rms is in decades.", type=list),
        alpha=P(REQUIRED, "Prior on the slope.", type=list),
    ),
    psd_fit_nu_min=P(REQUIRED, "Lower end of the frequency range [Hz] the 1/f parameters are "
                     "fitted over.", type=float),
    psd_fit_nu_max=P(REQUIRED, "Upper end of that range [Hz]. .inf: all frequencies.",
                     type=float),
    initial_noise_params=P(None, "[sigma0, fknee, alpha] to start from, in detector units. Not "
                           "set: from the data files, else from the prior means.", type=list),
    transfer_function=P(None, "The bolometer time response T, deconvolved by the CG mapmaker "
                        "only. `{tau_ms: 10.0}` (or `tau_sec`) gives a single pole; "
                        "`{poles: [{amp, tau_ms}, ...]}` several; `{up: {...}, down: {...}}` an "
                        "asymmetric T, with optional `epsilon` and `mask_method`; "
                        "`enabled: false` switches it off. Its shape is checked by "
                        "`math_utils/transfer_func.py`. Not set: no T.", type=dict),

    # --- Detectors ---
    detectors=dict(
        _doc="The detectors, by their names in the data files. Their order here is the column "
             "order of every per-detector array in the chain.",
        _any_name=dict(
            gain=P(None, "Initial gain, in detector units per band_unit. Not set: from the data "
                   "files.", type=float),
            bandpass_shift=P(None, "Measured bandpass shift [GHz]. Not used yet.", type=float),
        ),
    ),

    # --- Simulation in place of the data ---
    replace_tod_with_sim=P(False, "Replace the TOD read from disk with a simulation that keeps "
                           "the real pointing and flags."),
    sigma0_rts=P(None, "White-noise level of that simulation [uK_CMB sqrt(s)].", type=float),
    sim_params=dict(
        _doc="What the simulation of replace_tod_with_sim contains.",
        include_CMB=P(True, "Include the CMB."),
        include_ThermalDust=P(True, "Include thermal dust."),
        include_Synchrotron=P(True, "Include synchrotron."),
        include_FreeFree=P(False, "Include free-free."),
        include_SpinningDust=P(False, "Include spinning dust."),
        include_OrbitalDipole=P(True, "Include the orbital dipole."),
        include_corr_noise=P(True, "Include 1/f noise."),
        corr_noise_fknee=P(0.1, "Knee frequency of the simulated noise [Hz]."),
        corr_noise_alpha=P(-1.0, "Slope of the simulated noise."),
    ),

    # --- What the TOD side does with this band (see tod_processing.py) ---
    tod_processing=TOD_PROCESSING,
)

EXPERIMENT = dict(
    _doc="One experiment: a group of bands. Any band key may be written here as well, and then "
         "holds for all bands of the experiment.",
    bands=dict(_any_name=BAND),
)

EXPERIMENTS = dict(
    _doc="The instruments and their data: what is on disk and how to read it.",
    _any_name=EXPERIMENT,
)
