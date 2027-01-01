"""
Generate the OAR submission scripts of the COALA dusty settling runs
(``examples/sph/run_dustysettle_coala.py``), one per (LZ, NDUST, DLNP_DLNR), and
print the table of the runs and the command that submits them.

Run it from the build directory (the one holding ``shamrock`` and
``activate``), the scripts are written there:

```bash
cd build
python3 ../examples/paper_scripts/shamrock_coala_coag/gen_settle_oar_jobs.py
```
"""

import os
import stat

# runs: (LZ, NDUST, DLNP_DLNR), DLNP_DLNR = 0 for no artificial radial drift
# resolution and number of bins, with the pressure gradient of run_dustydisc.py at 20 au (t = 0)
runs = [(lz, ndust, -2.3) for lz in [32, 64, 128] for ndust in [10, 20, 30, 40, 50]]
# effect of the drift
runs += [(128, 50, dlnP_dlnR) for dlnP_dlnR in [-3.5, -1.27, 0]]

# run duration after injection and time between two analysis, in t_orb
t_end_orb = 1000
dt_analysis_orb = 2

# OAR resources
walltime = "48:00:00"
project = "dust2planets"


def drift_tag(dlnP_dlnR):
    """Part of the run name giving the artificial radial drift: -2.3 -> dlnPm2p3, 0 -> nodrift"""
    if dlnP_dlnR == 0:
        return "nodrift"
    return "dlnP" + f"{dlnP_dlnR:g}".replace("-", "m").replace(".", "p")


workdir = os.getcwd()
rscript = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../sph/run_dustysettle_coala.py")
)

for f in ["shamrock", "activate"]:
    if not os.path.exists(os.path.join(workdir, f)):
        print(f"warning: {f} not found in {workdir}, run this script from the build directory")

if not os.path.exists(rscript):
    raise FileNotFoundError(rscript)

template = """#!/bin/bash
#OAR -n settle_{tag}
#OAR -l /nodes=1/gpu=1,walltime={walltime}
#OAR -O run_settle_{tag}.%jobid%.stdout
#OAR -E run_settle_{tag}.%jobid%.stderr
#OAR --project {project}
WORKDIR={workdir}
RSCRIPT={rscript}
# each run gets its own cwd
RUNDIR=$WORKDIR/runs_settle/{tag}
mkdir -p $RUNDIR
cd $RUNDIR
source $WORKDIR/activate
echo "venv loaded PATH=$PATH"
python --version
export LZ={lz}
export NDUST={ndust}
export DLNP_DLNR={dlnP_dlnR}
export T_END_ORB={t_end_orb}
export DT_ANALYSIS_ORB={dt_analysis_orb}
mpirun --hostfile $OAR_NODEFILE -npernode 1 --mca plm_rsh_agent "oarsh" \\
    -wdir $RUNDIR \\
    -x LD_LIBRARY_PATH  -x VIRTUAL_ENV  -x PATH -x LZ -x NDUST -x DLNP_DLNR -x T_END_ORB -x DT_ANALYSIS_ORB \\
  $WORKDIR/shamrock \\
    --smi \\
    --sycl-cfg auto:CUDA \\
    --benchmark-mpi \\
    --force-dgpu-off \\
    --rscript $RSCRIPT \\
    --loglevel 1 \\
    --pypath-from-bin python
"""

scripts = []
print(f"{'':>2} {'LZ':>4} {'NDUST':>5} {'DLNP_DLNR':>9}  script")
for lz, ndust, dlnP_dlnR in runs:
    tag = f"lz{lz}_nd{ndust}_{drift_tag(dlnP_dlnR)}"
    fname = f"run_settle_{tag}.sh"
    if fname in scripts:
        raise ValueError(f"two runs have the same name: {tag}")

    with open(fname, "w") as fp:
        fp.write(
            template.format(
                tag=tag,
                walltime=walltime,
                project=project,
                workdir=workdir,
                rscript=rscript,
                lz=lz,
                ndust=ndust,
                dlnP_dlnR=dlnP_dlnR,
                t_end_orb=t_end_orb,
                dt_analysis_orb=dt_analysis_orb,
            )
        )

    # oarsub -S needs an executable script
    os.chmod(fname, os.stat(fname).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    scripts.append(fname)
    print(f"{len(scripts):>2} {lz:>4} {ndust:>5} {dlnP_dlnR:>9}  {fname}")

print()
print("submit with:")
print(f"for f in {' '.join(scripts)}; do oarsub -S ./$f; done")
