# Output files

Which chain and iterations are written is set by `output.chains.write` and `output.chains.interval`, one entry per output: `bands` and `compsep` thin a whole file, while `maps` thins only the `maps/` group inside the band file, since those maps are far larger than anything beside them. Datasets marked *(opt)* below appear only when the matching `output.chains.include` flag is set.

## `chains_bands/<experiment>_<band>_chain<CC>_iter<NNNN>.h5`
Per-scan sampled quantities at the top level, output maps under `maps/`. `NSC` is the band's total scan count, `ND` its detector count, `NPAR` its noise-model parameter count. Gains are written in the band's `band_unit`; maps are brightnesses in the same unit.
```YAML
metadata/band_unit             # thermodynamic unit of the gains and maps below
metadata/map_fwhm_arcmin       # beam of maps/observed_sky and maps/rms
scan_ids           (NSC,)      # int64 scan IDs in time order; the row order of every per-scan array
det_names          (ND,)       # detector names; the column order of every per-detector array
scan_start_time    (NSC,)      # scan start time (C3 'MJD'); 0.0 if the reader supplies no time
orbital_velocity   (NSC,ND,3)  # spacecraft velocity [m/s], what anchors the absolute calibration
abs_gain           scalar      # absolute gain, one per band
detrel_gain        (ND,)       # relative gain offset, one per detector (zero-sum)
temporal_gain      (NSC,ND)    # per-scan gain variation about abs+rel
gain_prior         (ND,3)      # (sigma0, fknee [Hz], alpha) of the temporal-gain Wiener prior
noise_params       (NSC,ND,NPAR)  # noise PSD parameters, sigma0 first (sigma0,fknee,alpha for normal oof model).
modulation_phase   (NSC,ND)    # (HFI only) +1/-1 sign of the first stored sample parity
baselines          (NSC,ND,2)  # (HFI only) sampled first/second-parity modulation baselines
present            (NSC,ND)    # int8: this detector has data in this scan
accept             (NSC,ND)    # int8: data-quality flag (present data that is not rejected)
good_fraction      (NSC,ND)    # unflagged fraction of samples
chisq_z            (NSC,ND)    # white-noise chi^2 z-score; ~N(0,1) for clean data, NaN if unevaluated
ncorr_cg_residual  (NSC,ND)    # final relative CG residual of the correlated-noise draw
ncorr_cg_niter     (NSC,ND)    # int32 CG iterations; 0 when the stationary fallback was used
ncorr_converged    (NSC,ND)    # int8: 1 CG converged, 0 not, -1 no n_corr drawn this iteration
ncorr_high_var     (NSC,ND)    # int8: 1 variance check failed, 0 passed, -1 no n_corr drawn
scan_runtime       (NSC,)      # wall time [s] the mapmaking loop spent on the scan this iteration
tod_ps_freqs       (NSC,ND,100)   # log-binned frequency axis shared by the four spectra below
tod_ps_raw         (NSC,ND,100)   # binned PSD of the raw TOD
tod_ps_ncorr       (NSC,ND,100)   # ... of the correlated-noise realization
tod_ps_ncorrsub    (NSC,ND,100)   # ... of the TOD with only the correlated noise removed
tod_ps_residual    (NSC,ND,100)   # ... of the residual (sky, dipole and n_corr all removed)
jump_counts        (NSC,ND)    # jumps found per detector-scan
jumps/<scan_id>/<detector>/locations  (NJ,)  # (opt, DEBUG) first sample after each jump; left out if none
jumps/<scan_id>/<detector>/offsets    (NJ,)  # (opt, DEBUG) offset in detector units that undoes each jump
glitches/template_amps  (ND,3,8)  # (opt, DEBUG) per-detector short/long/slow pulse shapes: 8 exponential amplitudes
glitches/template_taus  (ND,3,8)  # (opt, DEBUG) ... and their time constants [s]
glitches/<scan_id>/<detector>/    # (opt, DEBUG) the glitch events of one detector-scan; left out if it has none:
  start            (NEV,)         #   first sample of each event
  length           (NEV,)         #   samples each event's model spans
  type             (NEV,)         #   int8: -1 bright, 0 short, 1 long, 2 slow
  amplitude        (NEV,)         #   pulse amplitude in detector units (1 for bright events)
  cut_start        (NEV,)         #   samples cut from the data are [cut_start, cut_stop); equal = none
  cut_stop         (NEV,)
  shape_param_counts (NEV,)       #   shape parameters per event (0 for faint events)
  shape_params     (K,)           #   bright-event shapes: a1, a2, tau1, tau2, t_dep, spline node values
tods/<scan_id>/<detector>/ncorr     (ntod,)  # (opt, DEBUG) full n_corr TOD in detector units
tods/<scan_id>/<detector>/residual  (ntod,)  # (opt, DEBUG) full residual TOD in detector units

maps/observed_sky  (3,npix)    # the solved sky map (I, Q, U)
maps/rms           (3,npix)    # per-pixel white-noise rms; inf where unobserved
maps/skymodel      (3,npix)    # (opt) sky model this iteration was processed against
maps/res           (3,npix)    # (opt) binned residual: corrected data minus sky, dipole, n_corr, sidelobes
maps/orbdipole     (3,npix)    # (opt) binned orbital dipole
maps/corrnoise     (3,npix)    # (opt) binned correlated noise
maps/sidelobe      (3,npix)    # (opt) binned far-sidelobe pickup, removed from the TOD
maps/nhit          (npix,)     # (opt) int64 count of unflagged samples per pixel
maps/cov           (6,npix)    # (opt) the 6 unique elements of P^T N^-1 P (II,IQ,IU,QQ,QU,UU)
```

## `chains_compsep/chain<CC>_iter<NNNN>.h5`
One file per iteration holding every component, plus how well they fit the band maps. `<name>` is a component's key under `components` in the parameter file, `<polband>` a `<band>_<I|QU>` pair.
```YAML
comps/<name>/alms          (npol,nalm)  # complex amplitudes in uK_RJ at nu_ref (T/E/B rows)
comps/<name>/source_amps   (1,nsrc)     # point-source components carry this instead of alms
comps/<name>/sigma_l       (npol,lmax+1)  # realized power spectrum of those alms
comps/<name>/lmax          scalar       # band limit of the alms
comps/<name>/comp_name     str          # the <name> used above
comps/<name>/defined_pol   str          # polarization the component is defined in
comps/<name>/eval_pol      str          # polarization it was evaluated in
comps/<name>/amp_fwhm_arcmin  scalar    # beam already in the amplitudes; 0 for the CG solver
comps/<name>/sed/<param>                # each SED parameter, including sampled ones (beta)
comps/<name>/Cl_prior/<param>           # the C(l) prior's model parameters; absent if the prior is off
comps/<name>/mixing/<band> scalar       # this component's SED evaluated at that band

chisq/total              scalar       # all-band sum of the whitened residual squared
chisq/ndof               scalar       # observed pixels summed over all polbands
chisq/reduced            scalar       # total / ndof
chisq/z                  scalar       # (total - ndof) / sqrt(2 ndof); ~N(0,1) for a good fit
chisq/bands/<polband>/{chisq,ndof,reduced,nu}   # the same, per polband
chisq/map                (3,npix)     # (opt) chi^2 summed into output.chains.nside_chisq pixels
residuals/<polband>      (npol,npix)  # (opt) full-resolution data minus model
amplitude_groups/<group>/<I|QU>/{n_iter,cg_residuals}   # CG convergence, per polarization
mcmc/<group>/{numstep,n_accept,accept_rate}             # Metropolis-Hastings acceptance
mcmc/<group>/betas/<comp>             # the final beta of each sampled component
```

The chain files are also what a run restarts from. `gibbs.chain_status: append` continues the chains in `output.dir` after their newest complete iteration, and `gibbs.init_chain: "<dir>[:<iteration>]"` starts new chains from another run (Commander3's `CHAIN_STATUS` and `INIT_CHAIN`). Each class reads back its own sampled state: each TOD sampling step (`Gain`, `Noise`, `DataSelection`, `HFIModulation`) its part of a `chains_bands/` file, and each component's `read_chain` its amplitudes and sampled spectral parameters from a `chains_compsep/` file. Files are written under a `.tmp` name and renamed when complete, so a crash never leaves a half-written file under its final name. See [chain_initialization.md](chain_initialization.md).
