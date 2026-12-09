"""Registry of the `tod_processing` block of a band: what the TOD side does to its data.

Like any band key, it may be written on the experiment (`experiments.<exp>.tod_processing`), and
then holds for all its bands; a band's own block wins, key by key. Every step but the sigma0
estimate is off unless its `enabled` is true, so deleting a step's block switches the step off. The
sigma0 estimate is part of the basic noise weighting, and is on unless switched off. The order in
which the steps run is fixed in the code (`tod/processing.py`), not by the parameter file.
"""
from commander4.parameters.spec_types import P

CALIBRATORS = ("orbital_dipole", "sky", "sky_no_dipole")


def gain_term(what: str, default_calibrator: str) -> dict:
    """The settings of one gain term. The three terms take the same settings."""
    return dict(
        _doc=what,
        enabled=P(False, "Sample this gain term."),
        from_iter=P(1, "First Gibbs iteration it is sampled in."),
        calibrate_against=P(
            default_calibrator,
            "The signal the gain is fitted to. orbital_dipole: the dipole from the spacecraft "
            "velocity, which does not depend on the sky model. sky: the current sky model plus "
            "the orbital dipole. sky_no_dipole: the sky model alone.",
            choices=CALIBRATORS),
        downsample_time=P(1.0, "The calibration TODs are averaged in chunks of this length [s]. "
                          "0 switches the averaging off."),
        mask_threshold=P(0.5, "A chunk is used when more than this fraction of its samples is "
                         "unmasked. Between 0 and 1. The gain fit uses only the chunks that "
                         "pass."),
        white_noise_weights=P(False, "Weight the gain fit by the white-noise level sigma0 alone, "
                              "as C3's HFI runs do. Still unbiased, but noisier, and the gain is "
                              "drawn too narrow where the 1/f noise is strong. false: the full "
                              "noise PSD."),
    )


TOD_PROCESSING = dict(
    _doc="What the TOD side does to the data of this band. Mapmaking always runs, and sigma0 is "
         "estimated unless switched off; every other step is off unless its `enabled` is true. "
         "May be written on the experiment, for all its bands.",

    mapmaker=P("bin", "bin: the binned mapmaker. CG: the iterative mapmaker, which can "
               "deconvolve a bolometer transfer function.", choices=("bin", "CG")),
    cg_mapmaker=dict(
        _doc="Read only when the mapmaker is CG.",
        max_iter=P(60, "Largest number of CG iterations per map."),
        err_tol=P(1.0e-8, "The CG stops when the squared relative preconditioned residual is "
                  "below this."),
    ),

    jump_detection=dict(
        _doc="Find sudden steps in the TOD and remove them. A jump is a stretch of samples marked "
             "with the band's `jump_bitmask`, which is then required.",
        enabled=P(False, "Find and remove jumps."),
        from_iter=P(1, "First Gibbs iteration it runs in."),
        window=P(10, "Valid samples averaged on each side of a jump to measure its size."),
    ),

    glitches=dict(
        _doc="Cosmic-ray glitch sampling. PLACEHOLDER: the step runs but finds nothing yet.",
        enabled=P(False, "Run the glitch step."),
        from_iter=P(1, "First Gibbs iteration it runs in."),
    ),

    abs_gain=gain_term("The absolute gain: one number per band.", "orbital_dipole"),
    rel_gain=gain_term("The relative gain: one number per detector, summing to zero over the band "
                       "(BP7, section 3.4).", "sky"),
    temporal_gain=dict(
        **gain_term("The gain variation of each detector-scan, drawn through a Wiener filter in "
                    "time (BP7, section 3.5). The prior on its power spectrum is C3's: "
                    "1/P(f) = min((1 + f/1e-6 Hz)^5 / (sigma0^2 (1 + (f/fknee)^alpha)), 1e12), "
                    "with sigma0 estimated from the data.", "sky"),
        prior_alpha=P(-1.0, "Slope of the prior (C3's gain_alpha)."),
        prior_fknee=P(None, "Knee of the prior [Hz] (C3's gain_fknee). Not set: one cycle per "
                      "scan, i.e. 1/(mean scan length), as C3.", type=float),
    ),

    sigma0=dict(
        _doc="Estimate the white-noise level sigma0 of every detector-scan from the residual, in "
             "every iteration: inside the correlated-noise draw when that runs, alone otherwise. "
             "For HFI also once more after the demodulation.",
        enabled=P(True, "Estimate sigma0. Off: sigma0 keeps its start value (C3's "
                  "TOD_FIX_SIGMA0)."),
        method=P("pairwise", "pairwise: from differences of neighbouring samples. binned_psd: the "
                 "bottom of the binned power spectrum.", choices=("pairwise", "binned_psd")),
        decimation=P(1, "Average the TOD in blocks of this many samples before the pairwise "
                     "estimate, which then measures the noise near fsamp/(2*factor) instead of "
                     "fsamp/2. C3 uses 2 for HFI."),
    ),

    corr_noise=dict(
        _doc="Runs inside the mapmaker's scan loop: draws a correlated-noise realization per "
             "detector-scan (arXiv:2011.06024), and samples the 1/f parameters. Their priors and "
             "fit range are instrument facts and live in the band block.",
        enabled=P(False, "Draw correlated-noise realizations."),
        from_iter=P(1, "First Gibbs iteration it runs in."),
        sample_psd_params=P(False, "Sample fknee and alpha, in the correlated-noise draw. Has no "
                            "effect when `enabled` is false."),
        monopole=P("keep", "What happens to the mean of each scan. keep: it stays in n_corr. "
                   "remove: it is projected out. only: n_corr is modelled as the mean alone, one "
                   "offset per scan (C3's onlymono, used for HFI 353-857 GHz).",
                   choices=("keep", "remove", "only")),
        psd_bin=P(False, "Fit a binned power spectrum instead of every Fourier mode. Much faster "
                  "on long scans."),
        use_dct=P(False, "Evaluate the Fourier filters with a DCT. The same operator at about "
                  "half the cost."),
        cg=dict(
            max_iter=P(0, "Largest number of CG iterations for one draw. 0 skips the CG and uses "
                       "a stationary draw, which is cheaper and worse near gaps."),
            err_tol=P(1.0e-4, "The CG stops when the residual norm is below this times the "
                      "scatter of the right-hand side times the number of masked samples (C3's "
                      "criterion)."),
        ),
    ),

    far_beam_deconvolution=dict(
        _doc="Convolve the sky model with each detector's far-sidelobe beam and subtract the "
             "result from the TOD. Needs sl/T, sl/E, sl/B in the band's instrument_file, and the "
             "binned mapmaker. The beams are scaled by the band's sidelobe_beam_norm.",
        enabled=P(False, "Subtract the far-sidelobe pickup."),
        from_iter=P(1, "First Gibbs iteration it runs in."),
        lmax=P(100, "Sky and beam are cut at this multipole before the convolution."),
        mmax=P(100, "Azimuthal limit of the beam. Drives the memory use hardest."),
        epsilon=P(1.0e-4, "Accuracy of the ducc0 interpolation."),
    ),

    data_selection=dict(
        _doc="Reject bad detector-scans from this iteration's diagnostics. A rejection is kept "
             "for the rest of the chain.",
        enabled=P(False, "Apply the cuts."),
        from_iter=P(1, "First Gibbs iteration the cuts are applied in."),
        until_iter=P(None, "Last iteration they are applied in. Not set: no end. C3 selects once, "
                     "which is until_iter = 1.", type=int),
        chisq_abs_threshold=P(1.0e4, "Reject a detector-scan whose chi-squared z-score is above "
                              "this."),
        min_good_fraction=P(0.1, "Reject a detector-scan with less than this fraction of "
                            "unflagged samples."),
    ),
)
