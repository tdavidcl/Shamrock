"""
Local box (dusty settling with COALA): mean grain size vs time and height
=========================================================================

Mass weighted mean grain size in |z|/H bins, as a function of time:

    <a>(t, |z|/H bin) = sum_j a_j eps_j / sum_j eps_j

with eps_j the dust-to-gas ratio of grain size bin j in the |z|/H bin, as in
``plot_local_box_eps_z_bins_times.py``. A curve is dashed from the first time where any of the
validity masks (St > St_tva_max, last bin, Delta v_eff) covers more than FLAG_FRAC of the
slices of its |z|/H bin.

This script only reads the per-snapshot analysis files written by
``run_dustysettle_coala.py``, in the run folders created by ``gen_settle_oar_jobs.py``. Every
snapshot found after the dust injection is used, so it also works on a run in progress. Run it
from the folder holding ``runs_settle``, e.g. from the build directory. LZ and NDUST select the
run, they default to 128 and 50:
```bash
cd build
LZ=128 NDUST=50 python3 ../examples/paper_scripts/shamrock_coala_coag/plot_local_box_amean_z_bins.py
```
The figure is written in ``_to_trash/local_box_lz{LZ}_nd{NDUST}/``.
The z slice averages of each snapshot are cached in the ``binned_mean_grain_size`` folder there,
shared with ``plot_local_box_eps_z_bins_times.py`` (delete it to redo them).
"""

import glob
import os
import sys
import zipfile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.lines import Line2D
from plot_local_box_common import (
    DPI,
    DUMP_FOLDER,
    FLAG_FRAC,
    N_ZBINS,
    OUT_FOLDER,
    RUN,
    SINGLE_COLUMN_WIDTH,
    ZBIN_CMAP,
    ZBIN_NORM,
    ZH_EDGES,
    eps_z_bins,
    load_slice_averages,
)

TMAX_ORB = 1000  # end of the time axis, (t - t_inj) / T_orb


def load_series():
    """t (nt,), <a> (nt, N_ZBINS) and invalid flag (nt, N_ZBINS), from every snapshot with dust"""
    pattern = os.path.join(DUMP_FOLDER, "analysis", "analysis_*.npz")
    t, a_mean, flag = [], [], []
    for fn in sorted(glob.glob(pattern)):
        try:
            avg = load_slice_averages(fn)
        except (EOFError, zipfile.BadZipFile):
            print(f"  {os.path.basename(fn)}: skipped, incomplete file")  # being written by the run
            continue
        if not np.any(avg["rho_d_j_z"] > 0):
            continue  # before the dust injection
        eps, _, _, mask_frac = eps_z_bins(avg)
        eps = np.nan_to_num(eps)
        t.append((avg["t"] - avg["tinject"]) / (2 * np.pi / avg["omega_k"]))
        a_mean.append(eps @ avg["grain_size_si"] / eps.sum(axis=1))
        # invalid: any of the validity masks on more than FLAG_FRAC of the slices of the bin
        frac = np.max([mask_frac[k] for k in ("tva", "last_bin", "frag")], axis=0)
        flag.append(frac > FLAG_FRAC)
        print(f"  {os.path.basename(fn)}: t - t_inj = {t[-1]:.0f} T_orb", flush=True)
    if not t:
        sys.exit(f"no snapshot with dust in {pattern} (run {RUN}), cwd = {os.getcwd()}")
    order = np.argsort(t)
    return np.array(t)[order], np.array(a_mean)[order], np.array(flag)[order]


def main():
    t, a_mean, flag = load_series()
    print(f"{len(t)} snapshots, t = {t[0]:.0f} .. {t[-1]:.0f} T_orb after injection")

    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.6), layout="constrained", dpi=DPI)
    zh_c = 0.5 * (ZH_EDGES[1:] + ZH_EDGES[:-1])
    for b in range(N_ZBINS):
        kw = dict(color=ZBIN_CMAP(ZBIN_NORM(zh_c[b])), lw=1.0, zorder=2 + N_ZBINS - b)
        # solid until the bin is flagged invalid, dashed after
        ok = ~flag[:, b]
        i_flag = np.argmax(~ok) if (~ok).any() else len(t)
        ax.plot(t[: i_flag + 1], a_mean[: i_flag + 1, b], **kw)
        if i_flag < len(t):
            ax.plot(t[i_flag:], a_mean[i_flag:, b], ls="--", **kw)
            print(f"bin {b}: flagged from t = {t[i_flag]:.0f} T_orb")
    ax.set_yscale("log")
    ax.set_xlim(0, TMAX_ORB)
    ax.set_xlabel(r"$(t - t_{\rm inj})/T_{\rm orb}$")
    ax.set_ylabel(r"$\langle a \rangle$ [m]")
    ax.grid(False, which="minor")
    ax.grid(True, which="major")
    ax.legend(
        handles=[Line2D([0], [0], color="0.0", ls="--", lw=1.0, label="invalid region")],
        loc="upper left",
        handlelength=2.0,
        handletextpad=0.4,
    )

    sm = cm.ScalarMappable(cmap=ZBIN_CMAP, norm=ZBIN_NORM)
    fig.colorbar(sm, ax=ax, pad=0.01, ticks=ZH_EDGES[::2]).set_label(r"$|z|/H$")

    os.makedirs(OUT_FOLDER, exist_ok=True)
    name = os.path.join(OUT_FOLDER, f"amean_z_bins_{RUN}")
    for ext in ("pdf", "png"):
        fig.savefig(f"{name}.{ext}")
    print(f"wrote {name}.pdf/.png")


if __name__ == "__main__":
    main()
