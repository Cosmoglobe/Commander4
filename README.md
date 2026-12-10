# 0. Setup if you are at the ITA/Oslo/owl cluster
If you are at the ITA cluster (the "owls") load the following modules before installing or running Commander4 (adding these lines to your `~/.bashrc` or `~/.profile` is a good idea.):
```bash
module load intel/oneapi
module load mpi/latest
module load compiler/latest  # Only necessary for developers.
export CXX=icpx  # This will make ALL C++ code compile with Intel. If you don't want that,
                 # just do `CXX=icpx pip install` when installing Commander4. 
```
Then, make sure you have a sensible Python setup. **The default Python 3.9 installation is not sufficient.**

I recommend using the interpreter located at `/astro/local/mamba/envs/py313/bin/python`. You can hijack the interpreter without tying yourself to the Mamba ecosystem by simply calling it directly. I recommend putting the following line in your `~/.bashrc` or `~/.profile`:
```bash
alias python3="/astro/local/mamba/envs/py313/bin/python"
```
Now calling `python3` will point to this binary instead of the default 3.9 installation.

# 1. Installation
### 1.1 Pre-installation
It is now assumed that you have a functional Python >= 3.11 installation. Set up a Python virtual environment (if you prefer anaconda or similar this should work, but hasn't been tested).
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
The editable install (`-e`) will make the installation point back to the source location, meaning that **you can edit Python files and run Commander4 without re-installing**. Changes to C/C++ files must be re-built. If you are not intending to edit Commander4, the `-e` can be skipped (but it also does no harm).

If you have already cloned the repo and forgot to add the `--recurse-submodules`, you can run `git submodule init && git submodule update`.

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
See [params/param_reference.yml](params/param_reference.yml) for every parameter, with its default and its explanation. `c4-explain-param <path>` prints one of them, e.g. `c4-explain-param experiments.<name>.tod_processing.mapmaker`. How to write a parameter file (blocks, includes, `!disable`, instrument files), and how to add a parameter: see [docs/parameter_files.md](docs/parameter_files.md).

At start, a run writes `<output_dir>/params_resolved.yml`: every parameter with the value in force, marked `# default` where it equals its default. A value that follows from others when it is not set, such as a band's `lmax`, stays `null` there: the code computes it where it is used. It is itself a complete parameter file. Its first lines repeat the warnings the parameters gave at start, which are also in the log. `c4-resolve-params path/to/params.yml` prints it without starting a run. A value given on the command line wins over the file: `commander4 -p params.yml --set gibbs.num_iterations=2`.

The MPI task counts are **derived**, not stated: component separation takes one task per `compsep.bands` view (one for I, one for QU), and every other task goes to TOD processing, with at least one per band. Without any sampling group under `compsep`, the run is TOD-only and takes no CompSep tasks. The TOD tasks are split between the bands in proportion to each band's `band_weight`: by default (`"auto"`) its number of detector-samples (ntod × detectors, from the filelists), or a number set on every band. Any `mpirun -n` that leaves each band at least one task works. How a band's scans are split between its tasks: see [docs/scan_distribution.md](docs/scan_distribution.md).

### 2.2 Output
A run writes everything below the single directory named by `output.dir`, which it creates:
```YAML
<output_dir>/logs/              # run and fatal logs, named by run ID, and cProfile dumps
<output_dir>/chains_bands/      # per-band TOD samples and output maps
<output_dir>/chains_compsep/    # sky components and the fit against the band maps
<output_dir>/plots/             # figures
<output_dir>/params_resolved.yml  # every parameter value in force, defaults marked
```

A log with the name `logs/run-<run-id>.log` is placed in the logs directory each run, where `<run-id>` is a unique string starting with the current date-time. A similar failure log is also written if the program crashes.

The content of the chain files, and how a run restarts from them: see [docs/output_files.md](docs/output_files.md).

# 3. Development / Contributing
### 3.1 Code layout
An overview of the most important directories and files. This is not exhaustive.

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
tests/                 # pytest suite; run with `pytest -n 16` from the repository root.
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

Commander4 raises explicit exceptions such as `ValueError` or `RuntimeError`, and never uses `assert` outside of tests. The errors are caught and handled by the logging system: The top-level MPI boundary catches an unhandled exception and atomically selects one rank to report it. That rank prints one `CRITICAL` record with the full Python traceback, writes the same traceback to `logs/fatal-<run-id>.log`, flushes the handlers, and calls `MPI_Abort`. Other failing ranks stay silent, preventing thousands of duplicate messages and files. If the output directory is unavailable, the traceback falls back to `stderr`.

Python's `faulthandler` is also enabled. It can print minimal thread stacks for native faults such as segmentation faults that cannot become Python exceptions. Forced termination such as `SIGKILL`, out-of-memory killing, or node loss cannot be reported reliably by the application; use the Slurm job state and launcher output for those failures.

### 3.3 Git workflow and style guidelines
See [docs/contributing.md](docs/contributing.md): the git workflow, the Python style guidelines, and the rules for type hints, docstrings and comments.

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

c4-generate-stubs  # Manually re-generate the stubs that are generated automatically during a build (very niche).
```

### 4.2 Simulations

See [`simgen/README.md`](simgen/README.md) for the simulator's parameter format and output layout.

### 4.3 Parameter file validation
Run `c4-check-params path/to/param.yml` to check a file without starting a run. It prints the smallest number of MPI ranks the file can run with (`mpirun -n ...`): one per TOD band, plus the CompSep ranks. With `--check-paths` it also checks that the input files exist; a relative path is taken from the current directory, as in a run.

Run `c4-suggest-threads path/to/param.yml` for a distribution of threads over the CompSep ranks, in proportion to their work. If you know how many nodes and cores per node you plan to dedicate to component separation, `c4-suggest-threads params.yml --compsep-threads-per-node 384 --compsep-nodes 2` gives a distribution for them, which can be pasted directly into the parameter file.

### 4.4 Chain plotting
`c4-plot-chain` creates a whole bunch of plots, both sky maps and various TOD plots, and places them in the chains folder.
- For experiments like SO, where per-detector plots are unfeasible, you should add the flag `--detector-plots summary`.
- The amount of plots can get excessive, so it's recommended to use the flags to plot only specific subsets, such as `--chain`, `--iter`, `--band`.

### 4.5 Constrained CMB realizations

Draw masked CMB realizations from a completed run's saved band maps and components:

```bash
c4-cmb-realizations path/to/output-dir/ --burn-in 100 --n-realizations 10 --mask mask.fits
```

See `c4-cmb-realizations --help` and the
[module documentation](src/commander4/standalone_tools/constrained_cmb_realizations.py) for details.

# 5. Further documentation
- [docs/parameter_files.md](docs/parameter_files.md): how to write a parameter file, and how to add a parameter.
- [docs/output_files.md](docs/output_files.md): the content of the chain files.
- [docs/chain_initialization.md](docs/chain_initialization.md): starting and continuing chains.
- [docs/scan_distribution.md](docs/scan_distribution.md): how a band's scans are split between its MPI tasks.
- [docs/contributing.md](docs/contributing.md): git workflow, style guidelines and code documentation.
- [docs/profiling.md](docs/profiling.md): benchmarking and optimization.
- [simgen/README.md](simgen/README.md): the TOD simulator.
- [params/sims/README.md](params/sims/README.md): the runs on simulations, and what to check in them.
