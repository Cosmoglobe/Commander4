# 0. Setup if you are at the ITA/Oslo/owl cluster
If you are at the ITA cluster (the "owls") load the following modules before installing or running Commander4 (adding these lines to your ´~/.bashrc´ or ´~/.profile´ is a good idea.):
```bash
module load intel/oneapi
module load mpi/latest
module load compiler/latest  # Only necessary for developers.
export CXX=icpx  # This will make ALL C++ code compile with Intel. If you don't want that,
                 # just do `CXX=icpx pip install` when installing Commander4. 
```
Then, make sure you have a sensible Python setup. **The default Python 3.9 installation is not sufficient.**

I recommend using the interpreter located at `/astro/local/mamba/envs/py313/bin/python`. You can hijack the interpreter without tying yourself to the Mamba ecosystem by simply calling it directly. I recommend putting the following line in your ´~/.bashrc´ or `~/.profile`:
```bash
alias python3="/astro/local/mamba/envs/py313/bin/python"
```
Now calling `python3` will point to this binary instead of the default 3.9 installation.

# 1. Installation
### 1.1 Pre-installation
It is now assumed that you have a functionaly Python >= 3.11 installation. Set up a Python virtual environment (if you prefer anaconda or similar this should work, but hasn't been tested).
```bash
python3 -m venv .venv_c4  # .venv_c4 is the name of the venv and can be changed.
source .venv_c4/bin/activate
```

**Optional:** Commander4 heavily utilizes `ducc0`, which will be installed automatically, but if you want maximum performance from `ducc0` install `ducc0` from source yourself, e.g.:
```bash
pip install --no-binary ducc0 ducc0
```

### 1.2 Clone and build
Clone the repository and pip install it.
```bash
git clone --recurse-submodules git@github.com:Cosmoglobe/Commander4.git
cd Commander4
pip install -v -e .  # -v for verbose, -e for editable install
```
The editable install (`-e`) will make the installation point back to the source location, meaning that **you can edit Python files and run Commander4 without re-installing**. Changes to C/C++ files must be re-built. If you are not indending to edit Commander4, the `-e` can be skipped (but it also does no harm).

If you have already cloned the repo and forgot to add the `--recursive-submodules`, you can run `git submodule init && git submodule update`.

You are now ready to run Commander4 (see further down).

# 2. Running Commander4
Commander4 has to be run with MPI, and a parameter file has to be indicated using the `-p` argument. Example usage:
```
mpirun -n 28 commander4 -p params/Planck_mapsonly/param_LFI+HFI+WMAP.yml
```
The number of MPI ranks **must match the parameter file**. To quickly check how many MPI ranks you must use for any given parameter file, you can run `c4-check-params path/to/params.yml`. The number of ranks needed is split among component separation (which always requires 1 rank per I- and QU-band specified in the `compsep` section of the parameter file) and TOD processing (where any number of ranks can be allocated in the `experiments` section of the parameter file).

Note that Commander4 cannot be run as a standalone script (e.g. python src/commander4/cli.py). It must be installed, and is then run as a binary. Note also that the binary should be called directly, and running `python commander4` will not work.

There exist several standalone helper modules in Commander4 that can be useful for simulations, plotting, parameter file parsing. See [4. Standalone tools](#4-standalone-tools).

### 2.1 Parameter file
See [params/param_reference.yml](params/param_reference.yml) for every parameter, with its default and its explanation. `c4-explain-param <path>` prints one of them, e.g. `c4-explain-param experiments.<name>.tod_processing.mapmaker`.

At start, a run writes `<output_dir>/params_resolved.yml`: every parameter with the value in force, marked `# default` where it equals its default. A value that follows from others when it is not set, such as a band's `lmax`, stays `null` there: the code computes it where it is used. It is itself a complete parameter file. `c4-resolve-params path/to/params.yml` prints it without starting a run. A value given on the command line wins over the file: `commander4 -p params.yml --set gibbs.num_iterations=2`.

A parameter file is six top-level blocks, each named after the part of the program that reads them: `gibbs`, `resources`, `output`, `components`, `experiments` and `compsep`. What the TOD side does with a band is its `tod_processing` block. Any key of a band, `tod_processing` included, may be written on its experiment instead, and then holds for all bands of the experiment; a band's own value wins, key by key through nested blocks. Every parameter is listed in the registry under `src/commander4/parameters/spec/`, and a run stops at start on a key the registry does not know.

The MPI task counts are **derived**, not stated: component separation takes one task per `compsep.bands` view (one for I, one for QU), and every other task goes to TOD processing, with at least one per band. Without any sampling group under `compsep`, the run is TOD-only and takes no CompSep tasks. The TOD tasks are split between the bands in proportion to each band's `band_weight`: by default (`"auto"`) its number of detector-samples (ntod × detectors, from the filelists), or a number set on every band. Any `mpirun -n` that leaves each band at least one task works.

Parameter files can include other parameter files with a line `? !include 'path/to/file.yml'`. The include works as if the file were pasted at the line: its keys join the block the line stands in, at the place of the line. The `? ` makes the line valid YAML, so editors and YAML tools can read the file. The path is relative to the file that holds the line, unless it is absolute. `~` and environment variables such as `$HOME` are expanded, as in a shell. A key may be written more than once, in one file or through includes: two blocks merge key by key, and the later value replaces the earlier one. So to replace an included value, write the key below the `? !include` line. A block whose lines are all commented out keeps the block it would replace. At start, a warning lists every value that a later one replaced, and the file of the later value. `--set` values come last. `<key>: !disable` deletes that key and everything below it, as if it had never been written; it also deletes a value that came from an included file above it. This is how to leave out an experiment, a band, a component, a sampling group or a CompSep band, which have no `enabled` key. Written after a key whose block is still below it, `!disable` keeps the block in the file but out of the run, and deleting the tag brings it back. A band may also `!disable` a key written on its experiment. Mapmaking always runs and sigma0 is estimated unless switched off; every other TOD step is off unless its `enabled` is true. YAML tags other than `!include` and `!disable` are an error.

What is the same in every run of an instrument is in its own file under `params/instruments/`: the reader, the flag bits, the noise priors and fit range, the bands and the detectors. A run file includes it in the experiment block, and adds or replaces what belongs to the run. A file included in an experiment may not set `tod_processing`: what the TOD side does is a choice of the run, so it is always written in a run file. A run file may include a shared base run file at its top, and replace some of its values. A band's own value wins over its experiment's, wherever each is written, also when the band's value comes from the instrument file. A value on an experiment that every band replaces therefore has no effect, and gives a warning at start. To avoid the trap, an instrument file sets a key either on the experiment or on every band, never both.

A CompSep band (`compsep.bands.<name>`) either takes the map TOD processing makes of the experiment band of the same name (`get_from: tod`), with that band's polarization unless `polarization` is set; or reads a map from disk (`get_from: file`), and then describes it: `polarization`, `freq`, `fwhm` and `signal_map`.

### 2.2 Output
A run writes everything below the single directory named by `output.dir`, which it creates:
```YAML
<output_dir>/logs/              # run and fatal logs, named by run ID, and cProfile dumps
<output_dir>/chains_bands/      # per-band TOD samples and output maps
<output_dir>/chains_compsep/    # sky components and the fit against the band maps
<output_dir>/plots/             # figures
<output_dir>/params_resolved.yml  # every parameter value in force, defaults marked
```

A log with the name `logs/run-<run-id>.log` is placed in the logs directory each run, where `<rund-id>` is a unique string starting with the current date-time. A similar failure log is also written if the program crashes.

Which chain and iterations are written is set by `output.chains.write` and `output.chains.interval`, one entry per output: `bands` and `compsep` thin a whole file, while `maps` thins only the `maps/` group inside the band file, since those maps are far larger than anything beside them. Datasets marked *(opt)* below appear only when the matching `output.chains.include` flag is set.

#### `chains_bands/<experiment>_<band>_chain<CC>_iter<NNNN>.h5`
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

#### `chains_compsep/chain<CC>_iter<NNNN>.h5`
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

The chain files are also what a run restarts from. `gibbs.chain_status: append` continues the chains in `output.dir` after their newest complete iteration, and `gibbs.init_chain: "<dir>[:<iteration>]"` starts new chains from another run (Commander3's `CHAIN_STATUS` and `INIT_CHAIN`). Each class reads back its own sampled state: each TOD sampling step (`Gain`, `Noise`, `DataSelection`, `HFIModulation`) its part of a `chains_bands/` file, and each component's `read_chain` its amplitudes and sampled spectral parameters from a `chains_compsep/` file. Files are written under a `.tmp` name and renamed when complete, so a crash never leaves a half-written file under its final name. See [docs/chain_initialization.md](docs/chain_initialization.md).


# 3. Development / Contributing
### 3.1 Code layout
An overview the most important directories and files. This is not exhaustive.

```
src/commander4/
  cli.py               # Entry point. Splits MPI into a TOD side and a compsep side, runs the Gibbs loop.
  units.py             # Brightness-unit conversions (uK_RJ / uK_CMB / MJy/sr).

  tod/                 # === TOD SIDE: one Gibbs iteration over time-ordered data ===
    processing.py      #   Drives the iteration: gain, jumps, correlated noise, mapmaking, data selection.
    step.py            #   TODStep, the base class of the sampling steps, and their chain I/O objects.
    view.py            #   TODView: the read interface to one detector-scan and every TOD derived from it.
    gain.py            #   Gain sampling (absolute, relative, temporal).
    noise/             #   Correlated-noise realizations, sigma0 estimation, PSD models and their priors.
    jumps/             #   Jump detection from the flag stream, and the found jumps.
    glitches/          #   Glitch (cosmic-ray) events and their sampler; placeholders for now.
    mapmaking/         #   binned.py (per-pixel inversion) and cg.py (iterative, deconvolves a transfer function).

  compsep/             # === COMPSEP SIDE: solving for component amplitudes and spectral parameters ===
    processing.py      #   Reads the sampling groups, and drives the iteration in Gibbs order.
    amplitude_sampling.py  # Samples the amplitudes of one sampling group, with one of the two solvers below.
    cg_solver.py       #   The global CG amplitude solve; perpix_solver.py is the common-resolution alternative.
    spectral_sampling.py   # Metropolis sampling of the spectral indices of one sampling group.
    preconditioners.py #   Preconditioners for the compsep CG (the mapmaker's live in tod/mapmaking/).

  sky/                 # The sky model that compsep solves for and the TOD side subtracts.
    component.py       #   Component base class; diffuse_components.py and point_sources.py are the families.
    comp_list.py       #   CompList: a list of components usable as a single vector by the CG driver.

  data_models/         # The containers the two sides pass around (band TOD, band maps, pointing).
  file_io/             # Everything that touches disk: chain writing, map reading, and:
    experiments/       #   TOD readers: base_reader.py reads the standard scan files. Each other
                       #   module is named after an `experiment_id` and subclasses it.
  parameters/          # Parameter files: the registry of all parameters (spec/), reading the files
                       #   (parse.py), checks and defaults (resolve.py), which bands run (bands.py),
                       #   and the text made from the registry (document.py).
  mpi/                 # Communicator setup, and the transfer of maps and sky models between the two sides.
  math_utils/          # SHTs, alm helpers, FFTs, in-place array arithmetic, the CG iteration.
  diagnostics/         # Logging, performance profiling, and the plots written alongside a chain.
  standalone_tools/    # Command-line tools installed alongside commander4 (e.g. c4-plot-chain).
  backend/             # Loader for the compiled C/C++ backend built from src/lib_cpp/.

simgen/                # Standalone TOD simulator installed as c4-simgen; kept outside standalone_tools/.
params/                # Parameter files, grouped by instrument.
tests/                 # pytest suite; run with `pytest` from the repository root.
docs/                  # Documentation of how the code works.
```

Each TOD sampling step is one class (a `TODStep`, see `tod/step.py`) that holds its settings, its
sampled state, the methods that sample it, and its share of the chain file. The steps are created
and stored in `TODSamples`.

### 3.2 Output, logs and error handling

Commander4 uses Python's logging system instead of `print`. A record has the form `time - rank - module - level - message`. Note that the `module` tells you what file the message came from. For example, the following message comes from `src/commander4/tod/samples.py` (the `src/commander4/` is implicit):
```bash
16:32:06 - rank   1 - tod.samples - INFO - Band Band44GHz, chain 2: continuing from run/chains_bands/LFI_Band44GHz_chain02_iter0010.h5.
```

The console handler writes to `stderr`, while the file handler writes to `<output_dir>/logs/run-<run-id>.log`. Console and file levels are configured independently under `output.logging`, and `off` switches one off. Each level also includes every level below it in this table:
| Level | Contents |
|---|---|
| `DEBUG` | Developer and per-rank diagnostics. |
| `VERBOSE` | Solver progress, per-band details and performance reports. |
| `INFO` | Scientific results from individual sampling steps. |
| `SUMMARY` | Startup information and one compact result per Gibbs iteration. |
| `WARNING` | Suspicious conditions that should be checked. |
| `ERROR` | An operation failed, but an explicit fallback lets the run continue. |
| `CRITICAL` | The run cannot continue and will abort. |

Commander4 raises explicit exceptions such as `ValueError` or `RuntimeError`, and never uses `assert` outside of tests. The errors are caught and hanled by the logging system: The top-level MPI boundary catches an unhandled exception and atomically selects one rank to report it. That rank prints one `CRITICAL` record with the full Python traceback, writes the same traceback to `logs/fatal-<run-id>.log`, flushes the handlers, and calls `MPI_Abort`. Other failing ranks stay silent, preventing thousands of duplicate messages and files. If the output directory is unavailable, the traceback falls back to `stderr`.

Python's `faulthandler` is also enabled. It can print minimal thread stacks for native faults such as segmentation faults that cannot become Python exceptions. Forced termination such as `SIGKILL`, out-of-memory killing, or node loss cannot be reported reliably by the application; use the Slurm job state and launcher output for those failures.

### 3.3 Git workflow
1. Make sure you are on main (`git checkout main`) and up to date (`git pull`).
2. Create a new local branch (`git checkout -b dev-compsep`).
3. Make commits from small self-contained changes to the code. The individual commits should not break the code, but should otherwise be as limited in scope as possible.
4. After each commit, push to remote. First such commit must specify upstream (`git push --set-upstream origin dev-compsep`).
5. Create a pull request from your branch to main whenever you have made a meaningful self-contained change to the code. This could be as small as a single bug fix, or a larger new feature, but it should ideally not be so large that it contains several completely unrelated updates to the code.
6. If the pull request is small and unlikely to break anything or affect others, simply merge it yourself.
7. If you are not immediately planning to keep developing the same features on the same branch, it is best to check out to main (`git checkout main`) and delete your local branch (`git branch -d dev-compsep`) (you can always re-branch with the exact same name later). The exception is if you intend to keep working on the same features in the code, that depends on the new changes you made.
8. If you are the reviewer of a pull request, always delete the merged branch immediately after merging. There will be a prompt for this on GitHub.

### 3.4 Python style guidelines
Commander 4 does not strictly adhere to a specific style guideline, and you are encouraged to use common sense. You are generally recommended to follow PEP8 (https://peps.python.org/pep-0008/) style guidelines, with the following clarifications and exceptions:

#### Line length
Commander 4 uses a maximum line length of 100 characters.

#### Line breaks
You are generally encouraged to avoid unnecessary line breaks, unless you feel it strongly adds to the readability of the code.
```Python
my_sum = the_first_value + some_other_value + a_third_value  # Better
my_sum = the_first_value\  # Worse
       + some_other_value\
       + a_third_value

result = some_func(arg1, arg2)  # Better
result = some_func(arg1,  # Worse
                   arg2)
```

#### Function arguments
You are generally encouraged not to line-break between every function argument, unless you feel it is necessary.
```Python
def my_very_long_function_name(argument1: NDArray, argument2: NDArray, argument3: NDArray,
                               argument4: float = 10.0, argument5: int = 1):
    return argument1 + argument2
```

#### Name capitalization
Classes should use PascalCase capitalization, while functions and files should be lower-case.
```Python
class MyClass:
    ...
def my_func():
    ...
```
All filenames should be lowercase, e.g. `tod_processing.py` not `TOD_processing.py`.
#### Internal class methods
Class methods that are only used by other class methods, and never by any external actor, should start with an underscore (_)
```Python
class MyClass:
    def _calculate_something_internal(self):
        ...
    def solve(self):
        self._calculate_something_internal()
```

#### Type hints and docstrings.
Functions should have type hints for all their function arguments and return type.

All functions should have at least a one-line docstring. The Google docstring convension is used:
- Argument types as type hints instead of in the docstring.
- A one-line summary directly after the `"""` of the function as a command ("Do that"), not descriptive ("Does this").
- Un-indented by 4 compared to the above, an optional extended explanation of the function in descriptive present tense ("This happens").
- Use `Args:` and `Returns:` to describe arguments and return types.
- Specify Numpy array dimensions as e.g. `(nsamp, nfreq)` when a specific array shape is expected.
Example:
```Python
from numpy.typing import NDArray

def project_to_plane(points: NDArray, normal: NDArray, offset: float = 0.0,
                     normalize_input: bool = True, ) -> tuple[NDarray, NDArray]:
    """Project 3-D points onto a plane.

    The plane is defined by a normal vector and a scalar offset. Each point is moved along
    the normal until it lies on the plane. The signed distance travelled is returned
    alongside projected points, so the operation can be undone.

    Points already on the plane are returned unchanged, with a distance of exactly zero.

    Args:
        points: (n_points, 3) Cartesian coordinates to project.
        normal: (3,) Vector perpendicular to the plane. Need not be a unit vector unless
            normalize_input is False.
        offset: Signed distance from the origin to the plane, measured along the unit normal.
        normalize_input: If True, scale normal to unit length first. Set to False only when
            the caller has already done this, to avoid the redundant square root.

    Returns:
        A tuple of two arrays. The first is (n_points, 3), the projected points. The second
        is (n_points,), the signed distance each point moved, positive along the normal.
    """
```

# 4. Standalone tools
### 4.1 List of standalone tools
Commander4 comes with some tools that all follow the `c4-[tool-name]` pattern. They are explained in more detail below, and summarized here (in order of usefulness):
```bash
mpirun -n 4 c4-simgen -p simgen/params/param_default.yml  # Generate simulated TOD scan files.

c4-check-params path/to/param.yml  # Checks a parameter file as a run would at start, and prints how many MPI ranks it needs.

c4-explain-param gibbs.seed  # Prints the default and explanation of one parameter. Without a path: of all of them.

c4-resolve-params path/to/param.yml  # Prints every value the run would use, defaults marked.

c4-suggest-threads path/to/param.yml  # Suggests a thread count for each CompSep rank.

c4-plot-chain path/to/output-dir/  # Produces a ton of plots from a given chain.

c4-diff-params path/to/param1.yml path/to/param2.yml  # Prints the differences between the parameters of two runs (parameter or chain files).

c4-cmb-realizations path/to/output-dir/  # Generate constrained CMB realizations from saved band maps and components.

c4-generate-stubs  # Manually re-generate the stubs that are automatically during a build (very niche).
```

### 4.2 Simulations

See [`simgen/README.md`](simgen/README.md) for the simulator's parameter format and output layout.

### 4.3 Parameter file validation
Run `c4-check-params path/to/param.yml` to check a file without starting a run. It prints the smallest number of MPI ranks the file can run with (`mpirun -n ...`): one per TOD band, plus the CompSep ranks. With `--check-paths` it also checks that the input files exist; a relative path is taken from the current directory, as in a run.

Run `c4-suggest-threads path/to/param.yml` for a distribution of threads over the CompSep ranks, in proportion to their work. If you know how many nodes and cores per node you plan to dedicate to component separation, `c4-suggest-threads params.yml --compsep-threads-per-node 384 --compsep-nodes 2` gives a distribution for them, which can be pasted directly into the parameter file.

### 4.4 Chain plotting
`c4-plot-chain` creates a whole bunch of plots, both sky maps and various TOD plots, and places them in the chains folder.
- For experimenst like SO, where per-detector plots are unfeasible, you should add the flag `--detector-plots summary`.
- The amount of plots can get excessive, so it's recommended to use the flags to plot only specific subsets, such as `--chain`, `--iter`, `--band`.

### 4.5 Constrained CMB realizations

Draw masked CMB realizations from a completed run's saved band maps and components:

```bash
c4-cmb-realizations path/to/output-dir/ --burn-in 100 --n-realizations 10 --mask mask.fits
```

See `c4-cmb-realizations --help` and the
[module documentation](src/commander4/standalone_tools/constrained_cmb_realizations.py) for details.

### 4.6 Scan distribution
Commander4 reads Commander3's filelists, `scan_id "path" weight theta phi`, optionally with each scan's `ntod` as a 6th column, which Commander3 ignores. theta and phi are the scan's pointing-plane normal: the normal of the plane that best fits a detector's pointing over the scan, which is the spin axis for a spinning satellite and the patch centre for a ground-based scan of a small patch. Commander4 splits each band's scans between the band's ranks by this normal, so that each rank's scans overlap on the sky, and by ntod, so that each rank gets about the same amount of data (`split_by_sky_position` in `file_io/tod_reader.py`).
- The split uses only what every selected row has: without ntod, every scan gets weight 1; without a normal (theta and phi both 0), every scan gets the same one. Without both, the scans are split into equal blocks in time. The theta and phi of 5-column filelists are not used: the older converters' method can put them far off.
- Rows with ntod 0 mark scans without data in their file, and are skipped.
- The split of the ranks between bands (`band_weight: "auto"`) uses the filelists' ntod if every band's filelist has it, and otherwise the number of scans times detectors.


# 5. Benchmarking and optimization
### 5.1 cProfile
Setting `output.profiling: true` in the parameter file will place a `cProfile` wrapper around the main Commander4 call.
This will dump one stats file per rank to `<output_dir>/logs/stats-<rank>` at the end of the entire run.

### 5.2 The internal benchmarking tool
The script `src/commander4/diagnostics/performance.py` exposes a couple of benchmarking functions the code uses internally.
Its usage is explained in the file itself. It prints an averaged runtime-summary across MPI-ranks, including minimum and maximum time per rank.

### 5.3 Py-spy
There exists a lot of profiling tools for Python, but a lot of them break down when combined with MPI.
I find that `py-spy` works well. You install it with pip, and then just attach it to a single rank while you code is running:
```bash
py-spy record -f speedscope --rate 1 --nonblocking --pid 911510 -o my_run.json 
```
When you abort it, it will produce a nice file that can either be uploaded to [https://www.speedscope.app/](https://www.speedscope.app/) to show what this rank was doing at all times. Running it on the master rank of some process is typically most informative.
**Flag explaination:** `--rate` is number of samples per second. `-f speedscope` is the output format. `--nonblocking` means the monitored process will not be briefly stopped during the sampling (without this flag I actually frequently got a mysterious Bus Error).
