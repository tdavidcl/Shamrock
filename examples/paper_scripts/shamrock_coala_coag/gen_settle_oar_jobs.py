"""
Generate the OAR submission scripts of the COALA dusty settling runs
(``examples/sph/run_dustysettle_coala.py``), one per (LZ, NDUST), and print
the command that submits them.

Run it from the build directory (the one holding ``shamrock`` and
``activate``), the scripts are written there:

```bash
cd build
python3 ../examples/paper_scripts/shamrock_coala_coag/gen_settle_oar_jobs.py
```
"""

import os
import stat

# grid of runs
lz_list = [32, 64, 128]
ndust_list = [10, 20, 30, 40, 50]

# run duration after injection and time between two analysis, in t_orb
t_end_orb = 1000
dt_analysis_orb = 2

# OAR resources
walltime = "48:00:00"
project = "dust2planets"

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
# the script output folder only depends on LZ, so each run gets its own cwd
RUNDIR=$WORKDIR/runs_settle/{tag}
mkdir -p $RUNDIR
cd $RUNDIR
source $WORKDIR/activate
echo "venv loaded PATH=$PATH"
python --version
export LZ={lz}
export NDUST={ndust}
export T_END_ORB={t_end_orb}
export DT_ANALYSIS_ORB={dt_analysis_orb}
mpirun --hostfile $OAR_NODEFILE -npernode 1 --mca plm_rsh_agent "oarsh" \\
    -wdir $RUNDIR \\
    -x LD_LIBRARY_PATH  -x VIRTUAL_ENV  -x PATH -x LZ -x NDUST -x T_END_ORB -x DT_ANALYSIS_ORB \\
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
for lz in lz_list:
    for ndust in ndust_list:
        tag = f"lz{lz}_nd{ndust}"
        fname = f"run_settle_{tag}.sh"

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
                    t_end_orb=t_end_orb,
                    dt_analysis_orb=dt_analysis_orb,
                )
            )

        # oarsub -S needs an executable script
        os.chmod(fname, os.stat(fname).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        scripts.append(fname)
        print(f"wrote {fname}")

print()
print("submit with:")
print(f"for f in {' '.join(scripts)}; do oarsub -S ./$f; done")
