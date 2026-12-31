"""
Local box (dusty settling with COALA): dust-to-gas ratio per grain size and height
==================================================================================

Same run and times as ``plot_local_box_vert_slice_dens_times.py`` (one column per time).

From the slice averaged map of the bottom row of vert_slice_dens (<rho_d,j>(z) and
<rho_g>(z) in the lz slices over |z| < 2.5H), the slices are grouped in N_ZBINS bins of
|z|/H between 0 and ZH_MAX (symmetric box: z and -z slices go in the same bin, a slice goes
in the bin of its centre), and

    eps_j(|z|/H bin) = mean_slices <rho_d,j> / mean_slices <rho_g>

is plotted against the grain size a_j (bin centres), one line per |z|/H bin.

This script only reads the per-snapshot analysis files written by
``run_dustysettle_coala.py``, in the run folders created by ``gen_settle_oar_jobs.py``. Run it
like ``plot_local_box_vert_slice_dens_times.py`` (same folder, same environment variables),
which it imports:
```bash
cd build
LZ=128 NDUST=50 python3 ../examples/paper_scripts/shamrock_coala_coag/plot_local_box_eps_z_bins_times.py
```
The figure is written in ``_to_trash/local_box_lz{LZ}_nd{NDUST}/``.
"""

import os
import sys

# the import of plot_local_box_vert_slice_dens_times also sets the paper rcParams
# (explicit path, so that it also works with python -I)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.lines import Line2D
from plot_local_box_vert_slice_dens_times import (
    DOUBLE_COLUMN_WIDTH,
    DPI,
    MASK_STYLES,
    OUT_FOLDER,
    RUN,
    HandlerHatch,
    load_snapshots,
    panel_data,
)

N_ZBINS = 10
ZH_MAX = 2.0
ZH_EDGES = np.linspace(0, ZH_MAX, N_ZBINS + 1)
OPAQUE_EVERY = 2  # |z|/H bins 0, 2, 4, 6, 8 opaque
FADED_ALPHA = 0.2
# a |z|/H bin curve is dashed when more than this fraction of its slices has the last bin
# or the Delta v_eff mask active (both are per z slice, they affect the whole distribution)
FLAG_FRAC = 0.5

# |z|/H bins: plasma truncated so that the last bin is orange, not pale yellow
ZBIN_CMAP = mcolors.ListedColormap(plt.colormaps["plasma"](np.linspace(0, 0.92, 256)))
ZBIN_NORM = mcolors.BoundaryNorm(ZH_EDGES, ZBIN_CMAP.N)


def eps_z_bins(dic):
    """From the slice averaged map, for each |z|/H bin:
    eps (N_ZBINS, ndust), a_crit (N_ZBINS,) the grain size where St = St_tva_max (geometric
    mean over the slices), flag_frac (N_ZBINS,) fraction of the slices with the last bin or
    the Delta v_eff mask active, mask_frac {mask: (N_ZBINS,)} fraction of the slices with each
    mask active"""
    p = panel_data(dic)
    filled = p["count_z"] > 0
    with np.errstate(invalid="ignore"):
        rho_g_z = np.histogram(p["z"], bins=p["z_edges"], weights=p["rho_g"])[0] / p["count_z"]
    zh = np.abs(p["z_centers"]) / dic["H"]
    ib = np.digitize(zh, ZH_EDGES) - 1  # bin of each slice centre
    eps = np.full((N_ZBINS, p["rho_d_j_z"].shape[0]), np.nan)
    a_crit = np.full(N_ZBINS, np.nan)
    flag_frac = np.zeros(N_ZBINS)
    flagged = p["masks"]["last_bin"] | p["masks"]["frag"]
    mask_frac = {k: np.zeros(N_ZBINS) for k in p["masks"]}
    log_St0 = np.log10(dic["St_tva_max"])
    for b in range(N_ZBINS):
        sel = (ib == b) & filled
        if sel.any():
            eps[b] = p["rho_d_j_z"][:, sel].mean(axis=1) / rho_g_z[sel].mean()
            log_a = [
                np.interp(log_St0, np.log10(p["St_z_a"][:, i]), np.log10(p["a_St"]))
                for i in np.flatnonzero(sel)
            ]
            a_crit[b] = 10 ** np.mean(log_a)
            flag_frac[b] = flagged[sel].mean()
            for k, msk in p["masks"].items():
                mask_frac[k][b] = msk[sel].mean()
    return eps, a_crit, flag_frac, mask_frac


def main():
    dics = load_snapshots()
    a = dics[0]["grain_size_si"]
    a_edges = dics[0]["grain_size_si_edges"]

    ncol = len(dics)
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, 2.9), layout="constrained", dpi=DPI)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.0, hspace=0.0)
    axs = fig.subplots(1, ncol, sharex=True, sharey=True)
    for c, dic in enumerate(dics):
        ax = axs[c]
        eps, a_crit, flag_frac, _ = eps_z_bins(dic)
        zh_c = 0.5 * (ZH_EDGES[1:] + ZH_EDGES[:-1])
        for b in range(N_ZBINS):
            # low |z|/H drawn on top, one bin in OPAQUE_EVERY opaque, the others faded
            ax.plot(
                a,
                eps[b],
                color=ZBIN_CMAP(ZBIN_NORM(zh_c[b])),
                lw=1.0,
                zorder=2 + N_ZBINS - b,
                alpha=1.0 if b % OPAQUE_EVERY == 0 else FADED_ALPHA,
                ls="--" if flag_frac[b] > FLAG_FRAC else "-",
            )
        # TVA invalid at all heights: a above the St = St_tva_max size of the midplane bin
        # (the largest one, it decreases with |z|)
        tva = MASK_STYLES["tva"]
        ax.axvspan(
            a_crit[0],
            a_edges[-1],
            facecolor=mcolors.to_rgba(tva["color"], 0.12),
            edgecolor=tva["color"],
            hatch=tva["hatch"],
            linewidth=0,
            zorder=1.5,
            rasterized=True,
        )  # hatch patterns are not drawn by pdf.js (Firefox)
        ax.axvline(a_crit[0], color=tva["color"], lw=1.0, zorder=1.6)
        t_orb = 2 * np.pi / dic["omega_k"]
        tt = (dic["t"] - dic["tinject"]) / t_orb
        t_label = (
            r"$t = t_{\rm inj}$"
            if round(tt) == 0
            else rf"$t = t_{{\rm inj}} + {tt:.0f}\,T_{{\rm orb}}$"
        )
        ax.text(
            0.04,
            0.96,
            t_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.6", linewidth=0.5),
            zorder=20,
        )  # above the curves
        ax.set_xlabel(r"$a$ [m]")
        print(
            f"column {c}: j={dic['j']}, (t - t_inj)/T_orb = {tt:.1f}, "
            f"eps_j in [{np.nanmin(eps[eps > 0]):.1e}, {np.nanmax(eps):.1e}], "
            f"sum_j eps_j per bin: {np.array2string(np.nansum(eps, axis=1), precision=4)}"
        )
        a_crit_str = np.array2string(a_crit, formatter={"float_kind": lambda x: f"{x:.1e}"})
        print(
            f"  a(St={dic['St_tva_max']:g}) per bin: {a_crit_str}, "
            f"dashed bins: {np.flatnonzero(flag_frac > FLAG_FRAC)}"
        )

    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_xlim(a_edges[0], a_edges[-1])
    axs[0].set_xticks([1e-8, 1e-6, 1e-4])  # 4 labels collide between columns
    axs[0].set_ylim(1e-12, 1e-1)
    axs[0].set_ylabel(r"$\epsilon_{\rm d}(a)$")
    for ax in axs:
        ax.grid(False, which="minor")
        ax.grid(True, which="major")

    sm = cm.ScalarMappable(cmap=ZBIN_CMAP, norm=ZBIN_NORM)
    cb = fig.colorbar(sm, ax=axs, pad=0.01, ticks=ZH_EDGES[::2])
    cb.set_label(r"$|z|/H$")

    d0 = dics[0]
    h_tva = mpatches.Patch(
        facecolor=mcolors.to_rgba(MASK_STYLES["tva"]["color"], 0.12),
        edgecolor=MASK_STYLES["tva"]["color"],
        hatch=MASK_STYLES["tva"]["hatch"],
        label=rf"TVA invalid (${{\rm St}} > {d0['St_tva_max']:g}$)",
    )
    h_flag = Line2D(
        [0],
        [0],
        color="0.0",
        ls="--",
        lw=1.0,
        label=rf"Last bin reached, $\Delta v_{{\rm eff}} > {d0['dv_frag_si']:g}\,{{\rm m\,s^{{-1}}}}$",
    )
    fig.legend(
        handles=[h_tva, h_flag],
        loc="outside lower center",
        ncols=2,
        handler_map={h_tva: HandlerHatch()},
        handlelength=1.5,
        handletextpad=0.4,
        borderaxespad=0.2,
        columnspacing=1.5,
    )

    os.makedirs(OUT_FOLDER, exist_ok=True)
    name = os.path.join(OUT_FOLDER, f"eps_z_bins_{RUN}_times")
    for ext in ("pdf", "png"):
        # rasterized hatches at 600 dpi in the pdf
        fig.savefig(f"{name}.{ext}", dpi=600 if ext == "pdf" else DPI)
    print(f"wrote {name}.pdf/.png")


if __name__ == "__main__":
    main()
