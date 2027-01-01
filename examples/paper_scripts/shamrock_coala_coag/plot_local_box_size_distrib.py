"""
Local box (dusty settling with COALA): dust size distribution of all the runs
=============================================================================

Convergence of the size distribution with N_dust (colour) and L_z (linestyle), at
t = t_inj + T_ORB orbits: in the midplane (|z| < 0.2 H, the first |z|/H bin of
``plot_local_box_eps_z_bins_times.py``) and around |z| = H (0.9 < |z|/H < 1.1, same width).

<rho_d_j>(z) and <rho_g>(z) in the lz slices over |z| < 2.5H are averaged over the slices whose
centre is in the |z|/H range, eps_j = <rho_d_j> / <rho_g>. The runs have different size grids, so
the distribution is plotted per unit log size, d eps / d log10 a = eps_j / Delta log10 a_j
(otherwise eps_j scales with the bin width, ~ 1 / N_dust).

This script only reads the snapshot of each run at that time, written by
``run_dustysettle_coala.py``, in the run folders created by ``gen_settle_oar_jobs.py``.
The runs are those of LZ_LIST and NDUST_LIST in ``plot_local_box_common.py``.
The runs without
this snapshot (missing, or not that far yet) are skipped with a warning.
Run it from the folder holding ``runs_settle``, e.g. from the build directory:
```bash
cd build
python3 ../examples/paper_scripts/shamrock_coala_coag/plot_local_box_size_distrib.py
```
The figure is written in ``_to_trash/local_box_all_runs_{drift}/``, and the z slice averages are
cached in ``_to_trash/local_box_lz{LZ}_nd{NDUST}_{drift}/binned_mean_grain_size/``, shared with the
single run figures.
"""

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
    add_runs_legend,
    check_snapshot_time,
    load_slice_averages,
    run_dump_folder,
    run_name,
    slice_data,
    snapshot_filename,
)

T_ORB = 300  # orbits after injection
ZH_RANGES = [(0.0, 0.2), (0.9, 1.1)]
# PER_LOG_A: plot d eps / d log10 a = eps_j / Delta log10 a_j (True) or eps_j, which depends on
# the bin width, ~ 1 / N_dust (False). STAIRS: steps on the bin edges (True) or lines through
# the bin centres (False)
PER_LOG_A = True
STAIRS = False
YLIM = (1e-10, 1.0) if PER_LOG_A else (1e-12, 1e-1)  # as plot_local_box_eps_z_bins_times.py
ZH_LABELS = [r"midplane, $|z| < 0.2\,H$", r"$0.9 < |z|/H < 1.1$"]


def eps_in_ranges(avg):
    """eps_j (len(ZH_RANGES), ndust) averaged over the slices with centre in each range"""
    p = slice_data(avg)
    zh = np.abs(p["z_centers"]) / avg["H"]
    eps = []
    for lo, hi in ZH_RANGES:
        sel = (zh >= lo) & (zh < hi) & (p["count_z"] > 0)
        eps.append(p["rho_d_j_z"][:, sel].mean(axis=1) / p["rho_g_z"][sel].mean())
    return np.array(eps), int(sel.sum())


def main():
    fig, axes = plt.subplots(
        2, 1, figsize=(SINGLE_COLUMN_WIDTH, 4.4), sharex=True, layout="constrained", dpi=DPI
    )
    a_lo, a_hi = np.inf, 0
    n_runs = 0
    for lz in LZ_LIST:
        for nd in NDUST_LIST:
            fn = snapshot_filename(run_dump_folder(lz, nd), T_ORB)
            try:
                avg = load_slice_averages(fn, lz, nd)
            except (FileNotFoundError, EOFError, zipfile.BadZipFile) as e:
                print(f"warning: {run_name(lz, nd)} skipped, cannot read {fn} ({type(e).__name__})")
                continue
            check_snapshot_time(avg, fn, T_ORB)
            t_rel = (avg["t"] - avg["tinject"]) / (2 * np.pi / avg["omega_k"])
            eps, nsl = eps_in_ranges(avg)
            a_edges = avg["grain_size_si_edges"]
            dlog = np.diff(np.log10(a_edges))
            a_lo, a_hi = min(a_lo, a_edges[0]), max(a_hi, a_edges[-1])
            for ax, e in zip(axes, eps):
                kw = dict(color=NDUST_COLORS[nd], ls=LZ_LINESTYLES[lz], lw=1.0)
                y = e / dlog if PER_LOG_A else e
                if STAIRS:
                    ax.stairs(y, a_edges, baseline=None, **kw)
                else:
                    ax.plot(avg["grain_size_si"], y, **kw)
            print(
                f"lz{lz}_nd{nd}: t - t_inj = {t_rel:.1f} T_orb, sum eps = "
                + ", ".join(f"{e.sum():.4f}" for e in eps)
                + f" ({nsl} slices at |z|~H)"
            )
            n_runs += 1
    if n_runs == 0:
        sys.exit(f"no run to plot, cwd = {os.getcwd()}")

    for ax, lab in zip(axes, ZH_LABELS):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel(
            r"${\rm d}\epsilon_{\rm d} / {\rm d}\log_{10} a$"
            if PER_LOG_A
            else r"$\epsilon_{\rm d}(a)$"
        )
        ax.text(
            0.03,
            0.05,
            lab,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.6", linewidth=0.5),
        )
        ax.grid(False, which="minor")
        ax.grid(True, which="major")
    axes[0].set_title(rf"$t = t_{{\rm inj}} + {T_ORB}\,T_{{\rm orb}}$", fontsize=8, pad=3)
    for ax in axes:
        ax.set_ylim(*YLIM)
    axes[-1].set_xlim(a_lo, a_hi)
    axes[-1].set_xlabel(r"$a$ [m]")
    fig.align_ylabels()
    add_runs_legend(fig)

    os.makedirs(OUT_FOLDER_ALL_RUNS, exist_ok=True)
    name = os.path.join(OUT_FOLDER_ALL_RUNS, "settle_size_distrib")
    for ext in ("pdf", "png"):
        fig.savefig(f"{name}.{ext}")
    print(f"wrote {name}.pdf/.png")


if __name__ == "__main__":
    main()
