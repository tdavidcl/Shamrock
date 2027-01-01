"""
Local box (dusty settling with COALA): dust mass conservation of all the runs
=============================================================================

Delta M_d / M_d(t0) for each N_dust (colour) and L_z (linestyle), with t0 the first output after
the injection one (the step between the two carries a spike up to 1e-2 for ndust >= 20).

This script only reads the ``dust_mass.json`` of each run, written by
``run_dustysettle_coala.py``, in the run folders created by ``gen_settle_oar_jobs.py``.
The runs are those of LZ_LIST and NDUST_LIST in ``plot_local_box_common.py``.
The missing runs are skipped with a warning, the unfinished ones are plotted up to their last
output.
Run it from the folder holding ``runs_settle``, e.g. from the build directory:
```bash
cd build
python3 ../examples/paper_scripts/shamrock_coala_coag/plot_local_box_dust_mass.py
```
The figure is written in ``_to_trash/local_box_all_runs_{drift}/``.
"""

import os
import sys

import matplotlib.pyplot as plt
from plot_local_box_common import (
    DPI,
    LZ_LINESTYLES,
    LZ_LIST,
    NDUST_COLORS,
    NDUST_LIST,
    OUT_FOLDER_ALL_RUNS,
    SINGLE_COLUMN_WIDTH,
    TMAX_ORB,
    add_runs_legend,
    load_dust_mass,
    run_name,
)


def main():
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.9), layout="constrained", dpi=DPI)
    n_runs = 0
    for lz in LZ_LIST:
        for nd in NDUST_LIST:
            dust_mass = load_dust_mass(lz, nd)
            if dust_mass is None:
                continue
            torb, m = dust_mass
            # from the first output after the injection one
            torb, mtot = torb[1:], m[1:].sum(axis=1)
            if len(torb) == 0:
                print(f"warning: {run_name(lz, nd)} skipped, a single output with dust")
                continue
            keep = torb <= TMAX_ORB
            dm = mtot / mtot[0] - 1
            ax.plot(torb[keep], dm[keep], color=NDUST_COLORS[nd], ls=LZ_LINESTYLES[lz])
            n_runs += 1
    if n_runs == 0:
        sys.exit(f"no run to plot, cwd = {os.getcwd()}")

    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_xlabel(r"$(t - t_{\rm inj})/T_{\rm orb}$")
    ax.set_ylabel(r"$\Delta M_{\rm d}/M_{\rm d}$")
    # scientific notation, the power of ten in the axis offset text
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax.set_xlim(0, TMAX_ORB)
    add_runs_legend(fig)

    os.makedirs(OUT_FOLDER_ALL_RUNS, exist_ok=True)
    name = os.path.join(OUT_FOLDER_ALL_RUNS, "settle_dust_mass")
    for ext in ("pdf", "png"):
        fig.savefig(f"{name}.{ext}")
    print(f"wrote {name}.pdf/.png")


if __name__ == "__main__":
    main()
