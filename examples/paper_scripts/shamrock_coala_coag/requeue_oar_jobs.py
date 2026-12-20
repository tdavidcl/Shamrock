"""
Keep the OAR jobs of a set of submission scripts running, chaining each job to the next.

Each submission script matching the pattern (default ``run_disc_*.sh``, as
written by ``gen_dustydisc_oar_jobs.py``) holds a unique job name in its
``#OAR -n`` line. For each of them:

* no active job (waiting, running, ...) with that name: the script is
  resubmitted with ``oarsub -S``;
* a running job that ends (start + walltime) in less than ``--chain-before``
  seconds (default 20 min) and no job queued after it: the script is submitted
  with ``oarsub -S <script> -a <running job id>``, so that the next job is
  already in the queue and starts as soon as the running one ends;
* a job queued with ``-a`` whose dependency ended in Error or with a non-zero
  exit code (e.g. killed at the walltime or crashed): OAR never starts it, so
  it is deleted (``oardel``) and the script resubmitted without dependency.

Run it from the build directory, where the submission scripts are:

```bash
cd build
python3 ../examples/paper_scripts/shamrock_coala_coag/requeue_oar_jobs.py --dry-run
python3 ../examples/paper_scripts/shamrock_coala_coag/requeue_oar_jobs.py
python3 ../examples/paper_scripts/shamrock_coala_coag/requeue_oar_jobs.py --pattern 'run_settle_*.sh'
# check again every hour (and earlier when a job enters its chaining window)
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

# OAR states of a job that is over, and of a job that has started
finished_states = {"Terminated", "Error", "toError"}
running_states = {"Running", "Finishing", "Suspended", "Resuming"}
# anything else (Waiting, Hold, toLaunch, Launching, ...) is a job that has not started yet

# a job blocked by a failed dependency is replaced only this long after the dependency ended,
# so that OAR gets the time to process the end of the dependency first
blocked_grace = 300

# shortest sleep between two checks in watch mode
min_wait = 10

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
parser.add_argument("--pattern", default="run_disc_*.sh", help="submission scripts to check")
parser.add_argument("--dry-run", action="store_true", help="only print what would be done")
parser.add_argument(
    "-w",
    "--watch",
    type=float,
    default=None,
    metavar="SECONDS",
    help="rerun the check every SECONDS seconds (until Ctrl+C)",
)
parser.add_argument(
    "--chain-before",
    type=float,
    default=1200,
    metavar="SECONDS",
    help="queue the next job when the running one ends in less than SECONDS "
    "(default 1200 s = 20 min, 0 disables the chaining)",
)
args = parser.parse_args()


def parse_walltime(text):
    """Walltime in seconds from a "walltime=h[:m[:s]]" in text, None if absent"""
    m = re.search(r"walltime=(\d+(?::\d+){0,2})", text)
    if m is None:
        return None
    parts = [int(x) for x in m.group(1).split(":")] + [0, 0]
    return 3600 * parts[0] + 60 * parts[1] + parts[2]


def get_scripts():
    """{script: (job name, walltime in s)} from the "#OAR -n" and "#OAR -l" lines"""
    scripts = {}
    for fname in sorted(glob.glob(args.pattern)):
        with open(fname) as fp:
            content = fp.read()
        m = re.search(r"^#OAR\s+-n\s+(\S+)", content, re.MULTILINE)
        if m is None:
            print(f"warning: no '#OAR -n' line in {fname}, skipped")
            continue
        m_l = re.search(r"^#OAR\s+-l\s+(\S+)", content, re.MULTILINE)
        walltime = parse_walltime(m_l.group(1)) if m_l else None
        scripts[fname] = (m.group(1), walltime)

    if not scripts:
        raise SystemExit(f"no submission script matching '{args.pattern}' in the current directory")
    return scripts


def oarstat_json(*oarstat_args):
    out = subprocess.run(
        ["oarstat", "-f", "-J", *oarstat_args], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(out) if out.strip() else {}


def get_active_jobs():
    """{name: [job, ...]} of the active jobs of the user (oarstat full JSON entries)"""
    active = {}
    for job in oarstat_json("-u", getpass.getuser()).values():
        if job["state"] not in finished_states:
            active.setdefault(job["name"], []).append(job)
    return active


def get_dependency(job):
    """Id of the job that this job was queued after (oarsub -a), None if none"""
    m = re.search(r"(?:^|\s)(?:-a|--after)[\s=](\d+)", job.get("initial_request") or "")
    return int(m.group(1)) if m else None


def run_cmd(cmd):
    print(f"    {' '.join(cmd)}" + ("  (dry run)" if args.dry_run else ""))
    if args.dry_run:
        return
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in res.stdout.splitlines():
        if "OAR_JOB_ID" in line or "error" in line.lower():
            print(f"      {line}")


def check_once():
    """Check every script once, return the delay before the next event (s) or None"""
    # the scripts are listed again at each check, so regenerated ones are picked up
    scripts = get_scripts()
    active = get_active_jobs()
    now = time.time()
    next_event = None

    def add_event(delay):
        nonlocal next_event
        next_event = delay if next_event is None else min(next_event, delay)

    for fname, (name, script_walltime) in scripts.items():
        jobs = active.get(name, [])
        running = [j for j in jobs if j["state"] in running_states]
        pending = [j for j in jobs if j["state"] not in running_states]

        if not jobs:
            print(f"{name:<24} {'absent':<10} -> resubmit")
            run_cmd(["oarsub", "-S", f"./{fname}"])
            continue

        for j in running:
            walltime = parse_walltime(j.get("initial_request") or "") or script_walltime
            msg = f"{name:<24} {j['state']:<10} (job {j['id']}"
            if walltime is not None and j.get("start_time"):
                remaining = j["start_time"] + walltime - now
                msg += f", walltime ends in {fmt_duration(max(remaining, 0))}"
            else:
                remaining = None
                msg += ", unknown walltime"
            print(msg + ")")

        # a pending job never started by OAR because its dependency failed is replaced
        blocked = []
        for j in pending:
            dep = get_dependency(j)
            info = f"(job {j['id']}" + (f", after {dep})" if dep is not None else ")")
            print(f"{name if not running else '':<24} {j['state']:<10} {info}")

            if dep is None or j["state"] != "Waiting" or any(r["id"] == dep for r in running):
                continue
            dep_job = oarstat_json("-j", str(dep)).get(str(dep))
            if dep_job is None or dep_job["state"] not in finished_states:
                continue
            if dep_job["state"] == "Terminated" and dep_job.get("exit_code") == 0:
                continue  # dependency ended well, the job only waits for resources

            elapsed = now - (dep_job.get("stop_time") or now)
            if elapsed < blocked_grace:
                add_event(blocked_grace - elapsed)
                continue
            print(
                f"{'':<24} {'':<10} -> blocked: job {dep} ended as {dep_job['state']} "
                f"(exit code {dep_job.get('exit_code')}), replace it"
            )
            run_cmd(["oardel", str(j["id"])])
            blocked.append(j)

        pending = [j for j in pending if j not in blocked]
        if blocked and not pending and not running:
            run_cmd(["oarsub", "-S", f"./{fname}"])
            continue

        # chain the next job to the running one when it enters the chaining window
        if args.chain_before > 0 and running and not pending:
            last = max(running, key=lambda j: j.get("start_time") or 0)
            walltime = parse_walltime(last.get("initial_request") or "") or script_walltime
            if walltime is None or not last.get("start_time"):
                continue
            remaining = last["start_time"] + walltime - now
            if remaining <= args.chain_before:
                print(f"{'':<24} {'':<10} -> ends soon, queue the next job after {last['id']}")
                run_cmd(["oarsub", "-S", f"./{fname}", "-a", str(last["id"])])
            else:
                add_event(remaining - args.chain_before)

    print()
    return next_event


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
            next_event = None
            # a failing oarstat/oarsub (e.g. server hiccup) should not stop the watch
            try:
                next_event = check_once()
            except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
                print(f"error: {e}, retrying at the next check")

            # wake up earlier if a job enters its chaining window before the next check
            delay = args.watch
            if next_event is not None and next_event < delay:
                delay = max(next_event, min_wait)
                print(f"a job needs attention in {fmt_duration(next_event)}, checking earlier")
            wait(delay)
    except KeyboardInterrupt:
        print("\nstopped")
