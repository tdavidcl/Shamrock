"""
Local box (dusty settling with COALA): vertical slices at several times
=======================================================================

Same content as the per-snapshot ``vert_slice_dens_XXXX`` plots of
``examples/sph/run_dustysettle_coala.py`` (``analyse_and_plot``), one column per time:

* top row: rho(z) of each SPH particle, gas (black), dust sum (grey) and each dust bin
  (coloured by grain size a), validity masks hatched per z slice
* bottom row: <rho_d(z, a)>, dust density of each bin averaged in z slices, St(z, a) contours,
  TVA invalid region (St > St_tva_max) hatched, last bin and Delta v_eff masks per z slice

Grain size is noted a (s_j is the TVA dust variable, s_j^2 = rho_d_j).

This script only reads the per-snapshot analysis files written by
``run_dustysettle_coala.py``, in the run folders created by ``gen_settle_oar_jobs.py``:
``runs_settle/lz{LZ}_nd{NDUST}_{drift}/_to_trash/dusty_settle_*/dump/analysis/analysis_XXXX.npz``

It only needs numpy, matplotlib and ``plot_local_box_common.py`` (same folder). Run it from the
folder holding ``runs_settle``, e.g. from the build directory. LZ, NDUST and DT_ANALYSIS_ORB
select the run, they default to 128, 50 and 2 (the cadence set in ``gen_settle_oar_jobs.py``):
```bash
cd build
LZ=128 NDUST=50 python3 ../examples/paper_scripts/shamrock_coala_coag/plot_local_box_vert_slice_dens_times.py
```
The figure is written in ``_to_trash/local_box_lz{LZ}_nd{NDUST}_{drift}/``.
"""

import os

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from plot_local_box_common import (
    DOUBLE_COLUMN_WIDTH,
    DPI,
    MASK_STYLES,
    OUT_FOLDER,
    RUN,
    HandlerHatch,
    load_snapshots,
    panel_data,
)

# plasma truncated so that the largest grains are orange, not pale yellow (white background)
DUST_CMAP = mcolors.ListedColormap(plt.colormaps["plasma"](np.linspace(0, 0.92, 256)))
RHO_CMAP = plt.colormaps["plasma"]  # <rho_d(z, a)> map


# ----------------------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------------------
class HandlerColormap(HandlerBase):
    """Legend entry drawn as a strip of the colormap"""

    def __init__(self, cmap, n=8, **kw):
        super().__init__(**kw)
        self.cmap, self.n = cmap, n

    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        w = width / self.n
        return [
            mpatches.Rectangle(
                (xdescent + i * w, ydescent),
                w,
                height,
                facecolor=self.cmap(i / (self.n - 1)),
                edgecolor="none",
                transform=trans,
            )
            for i in range(self.n)
        ]


def shade_invalid_z(ax, z_edges, masks):
    for key, mask in masks.items():
        style = MASK_STYLES[key]
        padded = np.concatenate([[False], mask, [False]]).astype(int)
        starts = np.flatnonzero(np.diff(padded) == 1)
        stops = np.flatnonzero(np.diff(padded) == -1)
        for i0, i1 in zip(starts, stops):
            ax.axvspan(
                z_edges[i0],
                z_edges[i1],
                facecolor=mcolors.to_rgba(style["color"], 0.12),
                edgecolor=style["color"],
                hatch=style["hatch"],
                linewidth=0,
                zorder=2.5,
                rasterized=True,
            )  # hatch patterns are not drawn by pdf.js (Firefox)


def plot_rho(ax, dic, p, dust_norm):
    a = dic["grain_size_si"]
    for i in range(p["rho_d_j"].shape[1]):
        ax.scatter(
            p["z"],
            p["rho_d_j"][:, i],
            s=1,
            color=DUST_CMAP(dust_norm(a[i])),
            edgecolors="none",
            rasterized=True,
        )
    ax.scatter(p["z"], p["rho_g"], s=1, color="0.0", edgecolors="none", rasterized=True)
    ax.scatter(p["z"], p["rho_d"], s=1, color="0.5", edgecolors="none", rasterized=True)
    shade_invalid_z(ax, p["z_edges"], p["masks"])


def plot_rho_map(ax, dic, p, rho_norm):
    a_edges = dic["grain_size_si_edges"]
    St_levels = list(dic["St_levels"])
    im = ax.pcolormesh(
        p["z_edges"],
        a_edges,
        np.where(p["rho_d_j_z"] <= 0, 1e-30, p["rho_d_j_z"]),
        cmap=RHO_CMAP,
        norm=rho_norm,
        shading="auto",
        # rasterized: as vector cells, PDF viewers antialias each quad separately
        # and show hairline white seams between them
        rasterized=True,
    )
    cs = ax.contour(
        p["z_centers"], p["a_St"], p["St_z_a"], levels=St_levels, colors="white", linewidths=0.6
    )
    # St labels at the same z, left of the midplane, on the closest non empty slice
    z_label = -0.5 * p["range_plot"]
    filled = p["count_z"] > 0
    iz = np.flatnonzero(filled)[np.argmin(np.abs(p["z_centers"][filled] - z_label))]
    log_St = np.log10(p["St_z_a"][:, iz])
    pos = [
        (p["z_centers"][iz], 10 ** np.interp(np.log10(St), log_St, np.log10(p["a_St"])))
        for St in St_levels
        if log_St[0] <= np.log10(St) <= log_St[-1]
    ]
    labels = ax.clabel(
        cs,
        fmt=lambda St: r"${\rm St}=1$" if St == 1 else rf"${{\rm St}}=10^{{{np.log10(St):.0f}}}$",
        fontsize=6,
        manual=pos,
    )
    for lab in labels:
        lab.set_rotation(0)
    # TVA invalid region per grain size (St(z, a) > St_tva_max), the other masks per z slice
    z_pad = np.concatenate([[p["z_edges"][0]], p["z_centers"], [p["z_edges"][-1]]])
    St_pad = np.pad(p["St_z_a"], ((0, 0), (1, 1)), mode="edge")
    ax.contourf(
        z_pad,
        p["a_St"],
        np.nan_to_num(St_pad, nan=0.0),
        levels=[dic["St_tva_max"], np.inf],
        colors=[mcolors.to_rgba(MASK_STYLES["tva"]["color"], 0.12)],
        hatches=[MASK_STYLES["tva"]["hatch"]],
        zorder=2.6,
        rasterized=True,
    ).set_edgecolor(MASK_STYLES["tva"]["color"])
    ax.contour(
        z_pad,
        p["a_St"],
        St_pad,
        levels=[dic["St_tva_max"]],
        colors="white",
        linewidths=0.6,
        linestyles="--",
    )
    shade_invalid_z(ax, p["z_edges"], {k: p["masks"][k] for k in ("last_bin", "frag")})
    ax.grid(False, which="both")
    return im


def main():
    dics = load_snapshots()
    d0 = dics[0]
    a_edges = d0["grain_size_si_edges"]
    dust_norm = mcolors.LogNorm(vmin=a_edges[0], vmax=a_edges[-1])
    rho_min = 10 ** np.floor(np.log10(1e-20 * d0["rho_plot_scale"]))
    rho_max = 10 ** np.ceil(np.log10(1e-8 * d0["rho_plot_scale"]))
    rho_norm = mcolors.LogNorm(vmin=rho_min, vmax=rho_max)

    ncol = len(dics)
    fig = plt.figure(figsize=(DOUBLE_COLUMN_WIDTH, 4.6), layout="constrained", dpi=DPI)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.0, hspace=0.0)
    axs = fig.subplots(2, ncol, sharex=True, sharey="row")
    # scales and limits first: clabel cuts the contour gaps for its labels in screen
    # coordinates when it is called, with a linear axis the gaps end up far too long
    range_plot = 2.5 * d0["H"]
    axs[0, 0].set_yscale("log")
    axs[0, 0].set_ylim(1.1 * rho_min, rho_max)
    axs[1, 0].set_yscale("log")
    axs[1, 0].set_ylim(a_edges[0], a_edges[-1])
    axs[1, 0].set_xlim(-range_plot, range_plot)
    axs[1, 0].set_xticks([-4, -2, 0, 2, 4])

    for c, dic in enumerate(dics):
        p = panel_data(dic)
        t_orb = 2 * np.pi / dic["omega_k"]
        tt = (dic["t"] - dic["tinject"]) / t_orb
        plot_rho(axs[0, c], dic, p, dust_norm)
        im = plot_rho_map(axs[1, c], dic, p, rho_norm)
        t_label = (
            r"$t = t_{\rm inj}$"
            if round(tt) == 0
            else rf"$t = t_{{\rm inj}} + {tt:.0f}\,T_{{\rm orb}}$"
        )
        axs[0, c].text(
            0.04,
            0.96,
            t_label,
            transform=axs[0, c].transAxes,
            ha="left",
            va="top",
            fontsize=7,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.6", linewidth=0.5),
            zorder=5,
        )
        axs[1, c].set_xlabel(r"$z$ [au]")
        print(f"column {c}: j={dic['j']}, (t - t_inj)/T_orb = {tt:.1f}")

    axs[0, 0].set_ylabel(r"$\rho$ [kg/m$^3$]")
    axs[1, 0].set_ylabel(r"grain size $a$ [m]")

    dust_sm = cm.ScalarMappable(cmap=DUST_CMAP, norm=dust_norm)
    fig.colorbar(dust_sm, ax=axs[0, :], pad=0.01).set_label(r"grain size $a$ [m]")
    fig.colorbar(im, ax=axs[1, :], pad=0.01).set_label(
        r"$\langle \rho_{\rm d}(z, a) \rangle$ [kg/m$^3$]"
    )
    fig.align_ylabels()

    # validity masks, boxed legend below the figure
    labels = {
        "tva": rf"TVA invalid (${{\rm St}} > {d0['St_tva_max']:g}$)",
        "last_bin": "Last bin reached",
        "frag": rf"$\Delta v_{{\rm eff}} > {d0['dv_frag_si']:g}\,{{\rm m\,s^{{-1}}}}$",
    }
    mask_handles = [
        mpatches.Patch(
            facecolor=mcolors.to_rgba(MASK_STYLES[k]["color"], 0.12),
            edgecolor=MASK_STYLES[k]["color"],
            hatch=MASK_STYLES[k]["hatch"],
            linewidth=0.5,
            label=labels[k],
        )
        for k in ("tva", "last_bin", "frag")
    ]
    # single boxed legend below the figure: gas / dust sum / dust bins on the first row, the
    # validity masks on the second (matplotlib fills the columns first, hence the interleaving)
    h_gas, h_dsum = (
        Line2D([0], [0], ls="none", marker="o", ms=3, color=c, markeredgecolor="none", label=lab)
        for c, lab in (("0.0", "gas"), ("0.5", "dust sum"))
    )
    h_bins = Line2D([0], [0], label="dust bins (colour: grain size $a$)")
    handles = [h_gas, mask_handles[0], h_dsum, mask_handles[1], h_bins, mask_handles[2]]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=3,
        handler_map={
            h_bins: HandlerColormap(DUST_CMAP),
            **{h: HandlerHatch() for h in mask_handles},
        },
        handlelength=1.5,
        handletextpad=0.4,
        borderaxespad=0.2,
        columnspacing=1.0,
    )

    os.makedirs(OUT_FOLDER, exist_ok=True)
    name = os.path.join(OUT_FOLDER, f"vert_slice_dens_{RUN}_times")
    for ext in ("pdf", "png"):
        # rasterized parts (scatters, map, hatches) at 600 dpi in the pdf, sharp hatch lines
        fig.savefig(f"{name}.{ext}", dpi=600 if ext == "pdf" else DPI)
    print(f"wrote {name}.pdf/.png")


if __name__ == "__main__":
    main()
