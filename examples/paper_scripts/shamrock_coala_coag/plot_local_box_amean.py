"""
Local box (dusty settling with COALA): mean grain size vs time of all the runs
==============================================================================

Mass weighted mean grain size, box integrated, for each N_dust (colour) and L_z (linestyle):

    <a>(t) = sum_j a_j M_j / sum_j M_j

with the last edge of the size grid (a_{N_dust + 1/2} = 1 cm) as a dashed line.

This script only reads ``dust_mass.json`` and the grain size grid of a snapshot of each run,
written by ``run_dustysettle_coala.py``, in the run folders created by ``gen_settle_oar_jobs.py``.
The runs are those of LZ_LIST and NDUST_LIST in ``plot_local_box_common.py``.
The missing runs are skipped with a warning, the unfinished ones are plotted up to their last
output.
Run it from the folder holding ``runs_settle``, e.g. from the build directory:
```bash
cd build
python3 ../examples/paper_scripts/shamrock_coala_coag/plot_local_box_amean.py
```
The figure is written in ``_to_trash/local_box_all_runs_{drift}/``.
"""

import glob
import os
import sys
import zipfile

import matplotlib.pyplot as plt
import numpy as np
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
    run_dump_folder,
    run_name,
)


def load_grid(lz, nd):
    """Bin centres a_j and edges a_{j+-1/2}, the same in every snapshot of a run. None (with a
    warning) if the run has no snapshot"""
    for fn in sorted(
        glob.glob(os.path.join(run_dump_folder(lz, nd), "analysis", "analysis_*.npz"))
    ):
        try:
            with np.load(fn) as f:
                return f["grain_size_si"], f["grain_size_si_edges"]
        except (EOFError, zipfile.BadZipFile):
            pass  # being written by the run
    print(f"warning: {run_name(lz, nd)} skipped, no snapshot to read the grain sizes from")
    return None


def main():
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.9), layout="constrained", dpi=DPI)
    n_runs = 0
    for lz in LZ_LIST:
        for nd in NDUST_LIST:
            dust_mass = load_dust_mass(lz, nd)
            grid = load_grid(lz, nd) if dust_mass is not None else None
            if grid is None:
                continue
            torb, m = dust_mass
            a, a_edges = grid
            a_mean = m @ a / m.sum(axis=1)
            keep = torb <= TMAX_ORB
            ax.plot(torb[keep], a_mean[keep], color=NDUST_COLORS[nd], ls=LZ_LINESTYLES[lz])
            print(f"lz{lz}_nd{nd}: <a>({torb[keep][-1]:.0f} T_orb) = {a_mean[keep][-1]:.3e} m")
            n_runs += 1
    if n_runs == 0:
        sys.exit(f"no run to plot, cwd = {os.getcwd()}")

    # last edge of the size grid, a_{N_dust + 1/2} = 1 cm
    ax.axhline(a_edges[-1], color="0.2", ls="--", lw=1.0)
    ax.text(
        0.02,
        a_edges[-1] * 1.2,
        "dust bin edge",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="bottom",
        color="0.2",
        fontsize=7,
    )

    ax.set_yscale("log")
    ax.set_ylabel(r"$\langle a \rangle$ [m]")
    ax.set_xlabel(r"$(t - t_{\rm inj})/T_{\rm orb}$")
    ax.grid(False, which="minor")
    ax.grid(True, which="major")
    ax.set_xlim(0, TMAX_ORB)
    ax.set_ylim(top=a_edges[-1] * 4)
    add_runs_legend(fig)

    os.makedirs(OUT_FOLDER_ALL_RUNS, exist_ok=True)
    name = os.path.join(OUT_FOLDER_ALL_RUNS, "settle_amean")
    for ext in ("pdf", "png"):
        fig.savefig(f"{name}.{ext}")
    print(f"wrote {name}.pdf/.png")


if __name__ == "__main__":
    main()
