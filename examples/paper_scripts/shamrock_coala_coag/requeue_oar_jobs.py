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
# check again every hour
python3 ../examples/paper_scripts/shamrock_coala_coag/requeue_oar_jobs.py -w 3600
```
"""

import argparse
import datetime
import getpass
import glob
import json
import re
import subprocess
import sys
import time

# OAR states of a job that is over: anything else counts as running or queued
finished_states = {"Terminated", "Error"}

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
parser.add_argument("--pattern", default="run_disc_*.sh", help="submission scripts to check")
parser.add_argument("--dry-run", action="store_true", help="only print what would be submitted")
parser.add_argument(
    "-w",
    "--watch",
    type=float,
    default=None,
    metavar="SECONDS",
    help="rerun the check every SECONDS seconds (until Ctrl+C)",
)
args = parser.parse_args()


def get_scripts():
    """Job name of each submission script, from its "#OAR -n <name>" line"""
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
    return scripts


def get_active_jobs():
    """{name: (id, state)} of the active jobs of the user"""
    user = getpass.getuser()
    oarstat = subprocess.run(
        ["oarstat", "-u", user, "-J"], capture_output=True, text=True, check=True
    ).stdout
    jobs = json.loads(oarstat) if oarstat.strip() else {}

    active = {}
    for job in jobs.values():
        if job["state"] not in finished_states:
            active[job["name"]] = (job["id"], job["state"])
    return active


def check_once():
    # the scripts are listed again at each check, so regenerated ones are picked up
    scripts = get_scripts()
    active = get_active_jobs()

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


def fmt_duration(seconds):
    seconds = round(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def wait(seconds):
    """Sleep, logging the time left before the next check

    In a terminal, a progress bar is redrawn in place every second. Otherwise (output
    redirected to a log file), a plain line is printed every max(60 s, seconds / 10).
    """
    tty = sys.stdout.isatty()
    step = 1.0 if tty else max(60.0, seconds / 10)
    bar_width = 30

    t_start = time.monotonic()
    t_end = t_start + seconds
    while True:
        now = time.monotonic()
        remaining = t_end - now
        if remaining <= 0:
            break

        frac = (now - t_start) / seconds
        t_next = datetime.datetime.now() + datetime.timedelta(seconds=remaining)
        msg = f"next check in {fmt_duration(remaining)} (at {t_next:%H:%M:%S})"
        if tty:
            filled = int(frac * bar_width)
            bar = "#" * filled + "-" * (bar_width - filled)
            print(f"\r[{bar}] {frac * 100:5.1f}% {msg}", end="", flush=True)
        else:
            print(msg, flush=True)

        time.sleep(min(step, remaining))

    if tty:
        print(f"\r[{'#' * bar_width}] 100.0% checking now{' ' * 30}", flush=True)
    print()


if args.watch is None:
    check_once()
else:
    try:
        while True:
            print(f"==== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} ====")
            # a failing oarstat/oarsub (e.g. server hiccup) should not stop the watch
            try:
                check_once()
            except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
                print(f"error: {e}, retrying at the next check")
            wait(args.watch)
    except KeyboardInterrupt:
        print("\nstopped")
