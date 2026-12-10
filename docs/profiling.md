# Benchmarking and optimization
## cProfile
Setting `output.profiling: true` in the parameter file will place a `cProfile` wrapper around the main Commander4 call.
This will dump one stats file per rank to `<output_dir>/logs/stats-<rank>` at the end of the entire run.

## The internal benchmarking tool
The script `src/commander4/diagnostics/performance.py` exposes a couple of benchmarking functions the code uses internally.
Its usage is explained in the file itself. It prints an averaged runtime-summary across MPI-ranks, including minimum and maximum time per rank.

## Py-spy
There exists a lot of profiling tools for Python, but a lot of them break down when combined with MPI.
I find that `py-spy` works well. You install it with pip, and then just attach it to a single rank while your code is running:
```bash
py-spy record -f speedscope --rate 1 --nonblocking --pid 911510 -o my_run.json 
```
When you abort it, it will produce a nice file that can either be uploaded to [https://www.speedscope.app/](https://www.speedscope.app/) to show what this rank was doing at all times. Running it on the master rank of some process is typically most informative.
**Flag explanation:** `--rate` is number of samples per second. `-f speedscope` is the output format. `--nonblocking` means the monitored process will not be briefly stopped during the sampling (without this flag I actually frequently got a mysterious Bus Error).
