"""
Generate the OAR submission scripts of the COALA dusty disc runs
(``dustydisc_coala.py``, in this folder), one per (NPART, NDUST), and print
the command that submits them.

Run it from the build directory (the one holding ``shamrock`` and
``activate``), the scripts are written there:

```bash
cd build
python3 ../examples/paper_scripts/shamrock_coala_coag/gen_dustydisc_oar_jobs.py
```
"""

import os
import stat

# grid of runs, as {tag: NPART}
npart_list = {"np1e6": 1000000, "np1e7": 10000000}
ndust_list = [10, 20, 30, 40]
coala = True

# OAR resources
walltime = "48:00:00"
project = "dust2planets"

workdir = os.getcwd()
rscript = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dustydisc_coala.py")

for f in ["shamrock", "activate"]:
    if not os.path.exists(os.path.join(workdir, f)):
        print(f"warning: {f} not found in {workdir}, run this script from the build directory")

if not os.path.exists(rscript):
    raise FileNotFoundError(rscript)

# the runs share WORKDIR as cwd: the script output folder depends on NDUST, NPART and COALA
template = """#!/bin/bash
#OAR -n disc_{tag}
#OAR -l /nodes=1/gpu=1,walltime={walltime}
#OAR -O run_disc_{tag}.%jobid%.stdout
#OAR -E run_disc_{tag}.%jobid%.stderr
#OAR --project {project}
WORKDIR={workdir}
RSCRIPT={rscript}
cd $WORKDIR
source $WORKDIR/activate
echo "venv loaded PATH=$PATH"
python --version
export NPART={npart}
export NDUST={ndust}
export COALA={coala}
mpirun --hostfile $OAR_NODEFILE -npernode 1 --mca plm_rsh_agent "oarsh" \\
    -x LD_LIBRARY_PATH  -x VIRTUAL_ENV  -x PATH -x NPART -x NDUST -x COALA \\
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
for np_tag, npart in npart_list.items():
    for ndust in ndust_list:
        tag = f"{np_tag}_nd{ndust}"
        fname = f"run_disc_{tag}.sh"

        with open(fname, "w") as fp:
            fp.write(
                template.format(
                    tag=tag,
                    walltime=walltime,
                    project=project,
                    workdir=workdir,
                    rscript=rscript,
                    npart=npart,
                    ndust=ndust,
                    coala=coala,
                )
            )

        # oarsub -S needs an executable script
        os.chmod(fname, os.stat(fname).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        scripts.append(fname)
        print(f"wrote {fname}")

print()
print("submit with:")
print(f"for f in {' '.join(scripts)}; do oarsub -S ./$f; done")
