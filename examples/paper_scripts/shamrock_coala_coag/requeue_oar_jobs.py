"""
Resubmit the OAR jobs that are neither running nor in the queue.

Each submission script matching the pattern (default ``run_disc_*.sh``, as
written by ``gen_dustydisc_oar_jobs.py``) holds a unique job name in its
``#OAR -n`` line. The script is resubmitted with ``oarsub -S`` if no job of
the user with that name is currently active (waiting, running, ...).

Run it from the build directory, where the submission scripts are:

```bash
cd build
python3 ../examples/paper_scripts/shamrock_coala_coag/requeue_oar_jobs.py --dry-run
python3 ../examples/paper_scripts/shamrock_coala_coag/requeue_oar_jobs.py
python3 ../examples/paper_scripts/shamrock_coala_coag/requeue_oar_jobs.py --pattern 'run_settle_*.sh'
```
"""

import argparse
import getpass
import glob
import json
import re
import subprocess

# OAR states of a job that is over: anything else counts as running or queued
finished_states = {"Terminated", "Error"}

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
parser.add_argument("--pattern", default="run_disc_*.sh", help="submission scripts to check")
parser.add_argument("--dry-run", action="store_true", help="only print what would be submitted")
args = parser.parse_args()

# job name of each submission script, from its "#OAR -n <name>" line
scripts = {}
for fname in sorted(glob.glob(args.pattern)):
    with open(fname) as fp:
        m = re.search(r"^#OAR\s+-n\s+(\S+)", fp.read(), re.MULTILINE)
    if m is None:
        print(f"warning: no '#OAR -n' line in {fname}, skipped")
        continue
    scripts[fname] = m.group(1)

if not scripts:
    raise SystemExit(f"no submission script matching '{args.pattern}' in the current directory")

# names of the active jobs of the user
user = getpass.getuser()
oarstat = subprocess.run(
    ["oarstat", "-u", user, "-J"], capture_output=True, text=True, check=True
).stdout
jobs = json.loads(oarstat) if oarstat.strip() else {}

active = {}
for job in jobs.values():
    if job["state"] not in finished_states:
        active[job["name"]] = (job["id"], job["state"])

to_submit = []
for fname, name in scripts.items():
    if name in active:
        job_id, state = active[name]
        print(f"{name:<24} {state:<10} (job {job_id})")
    else:
        print(f"{name:<24} {'absent':<10} -> resubmit {fname}")
        to_submit.append(fname)

print()
if not to_submit:
    print("every job is running or queued, nothing to submit")
elif args.dry_run:
    print("dry run, would submit:")
    for fname in to_submit:
        print(f"  oarsub -S ./{fname}")
else:
    for fname in to_submit:
        print(f"oarsub -S ./{fname}")
        subprocess.run(["oarsub", "-S", f"./{fname}"], check=True)
