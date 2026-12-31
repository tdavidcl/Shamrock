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
``runs_settle/lz{LZ}_nd{NDUST}/_to_trash/dusty_settle_{LZ}_coala_True/dump/analysis/analysis_XXXX.npz``

It only needs numpy and matplotlib. Run it from the folder holding ``runs_settle``, e.g. from
the build directory. LZ, NDUST and DT_ANALYSIS_ORB select the run, they default to 128, 50 and
2 (the cadence set in ``gen_settle_oar_jobs.py``):
```bash
cd build
LZ=128 NDUST=50 python3 ../examples/paper_scripts/shamrock_coala_coag/plot_local_box_vert_slice_dens_times.py
```
The figure is written in ``_to_trash/local_box_lz{LZ}_nd{NDUST}/``.
"""

import os
import sys

import matplotlib as mpl

mpl.rcdefaults()
mpl.rcParams.update(
    {
        "font.family": "serif",  # DejaVu Serif, no usetex
        "mathtext.fontset": "cm",
        "font.size": 9,
        "legend.fontsize": 7,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 1.2,
        # gray dashed grid and boxed legends (rule for ALL paper figures)
        "axes.grid": True,
        "axes.grid.which": "both",
        "grid.color": "0.6",
        "grid.linestyle": "--",
        "grid.linewidth": 0.4,
        "grid.alpha": 0.5,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "hatch.linewidth": 0.5,
    }
)
SINGLE_COLUMN_WIDTH = 3.4  # inches (A&A column); double column: 7.0
DOUBLE_COLUMN_WIDTH = 7.0
DPI = 250

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D

# run to plot, same environment variables as run_dustysettle_coala.py
LZ = int(os.environ.get("LZ", "128"))
NDUST = int(os.environ.get("NDUST", "50"))
DT_ANALYSIS_ORB = float(os.environ.get("DT_ANALYSIS_ORB", "2"))
TINJECT_ORB = 2.0  # t_inj / T_orb in run_dustysettle_coala.py

# run folder of gen_settle_oar_jobs.py, then dump folder of run_dustysettle_coala.py
RUN = f"lz{LZ}_nd{NDUST}"
DUMP_FOLDER = f"runs_settle/{RUN}/_to_trash/dusty_settle_{LZ}_coala_True/dump/"
OUT_FOLDER = f"_to_trash/local_box_{RUN}/"

# times of the columns, (t - t_inj) / T_orb; snapshot j is at t = j DT_ANALYSIS_ORB T_orb
TIMES_ORB = [0, 50, 150, 300, 1000]

# plasma truncated so that the largest grains are orange, not pale yellow (white background)
DUST_CMAP = mcolors.ListedColormap(plt.colormaps["plasma"](np.linspace(0, 0.92, 256)))
RHO_CMAP = plt.colormaps["plasma"]  # <rho_d(z, a)> map

MASK_STYLES = {
    "tva": dict(color="darkgreen", hatch="////"),
    "last_bin": dict(color="tab:red", hatch=r"\\\\"),
    "frag": dict(color="tab:blue", hatch="...."),
}


# ----------------------------------------------------------------------------------------
# Same physics as run_dustysettle_coala.py (copied, to run without shamrock)
# ----------------------------------------------------------------------------------------
def epstein_stopping_time(rho_grain, s_grain, rho, cs, gamma, f=1.0):
    return (rho_grain * s_grain / (rho * cs * f)) * np.sqrt(np.pi * gamma / 8)


def compute_delta_v_eff(s_j, delta_v):
    rho_d = s_j**2
    denom = np.sum(rho_d, axis=1) ** 2
    numer = np.zeros(rho_d.shape[0])
    for i in range(rho_d.shape[1]):
        for j in range(i + 1, rho_d.shape[1]):
            dv_ij = np.linalg.norm(delta_v[:, i, :] - delta_v[:, j, :], axis=-1)
            numer += 2 * rho_d[:, i] * rho_d[:, j] * dv_ij
    with np.errstate(invalid="ignore", divide="ignore"):
        return numer / denom


def compute_validity_masks_z(dic, z_edges, z, rho, rho_d_j, cs, delta_v_eff):
    """Per z slice mask (copy of the run script, without the empty slice filling,
    which does not matter for mass weighted fractions)"""
    ndust = rho_d_j.shape[1]
    rho_d = np.sum(rho_d_j, axis=1)

    def slice_sum(w):
        return np.histogram(z, bins=z_edges, weights=w)[0]

    count_z = np.histogram(z, bins=z_edges)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        rho_d_z = slice_sum(rho_d)
        rho_d_j_z = np.stack([slice_sum(rho_d_j[:, i]) for i in range(ndust)], axis=1)
        rho_d_j_z /= count_z[:, None]
        last_bin_frac_z = slice_sum(rho_d_j[:, -1]) / rho_d_z
        dv_eff_z = slice_sum(rho_d * np.nan_to_num(delta_v_eff)) / rho_d_z * dic["to_speed"]
        rho_g_z = slice_sum(rho - rho_d) / count_z
        cs_z = slice_sum(cs) / count_z

    St_j_z = np.full((len(count_z), ndust), np.nan)
    for iz in np.flatnonzero(count_z > 0):
        for i in np.flatnonzero(rho_d_j_z[iz] > dic["rhodust_eps"]):
            ts = epstein_stopping_time(
                dic["rho_grains"][i], dic["grain_size"][i], rho_g_z[iz], cs_z[iz], dic["gamma"]
            )
            St_j_z[iz, i] = ts * dic["omega_k"]

    with np.errstate(invalid="ignore"):
        return {
            "tva": np.any(St_j_z > dic["St_tva_max"], axis=1),
            "last_bin": last_bin_frac_z > dic["last_bin_frac_max"],
            "frag": dv_eff_z > dic["dv_frag_si"],
        }


# ----------------------------------------------------------------------------------------
# Same quantities as analyse_and_plot in run_dustysettle_coala.py
# ----------------------------------------------------------------------------------------
def load_analysis_dic(filename):
    with np.load(filename) as f:
        return {k: (f[k].item() if f[k].ndim == 0 else f[k]) for k in f.files}


def load_snapshots():
    """Analysis dict of the snapshot at each time of TIMES_ORB"""
    dics = []
    for t_orb in TIMES_ORB:
        j = round((TINJECT_ORB + t_orb) / DT_ANALYSIS_ORB)
        fn = os.path.join(DUMP_FOLDER, "analysis", f"analysis_{j:04d}.npz")
        if not os.path.exists(fn):
            sys.exit(f"missing {fn} (run {RUN}, t - t_inj = {t_orb} T_orb), cwd = {os.getcwd()}")
        dic = load_analysis_dic(fn)
        # a wrong DT_ANALYSIS_ORB would silently pick snapshots at other times
        tt = (dic["t"] - dic["tinject"]) * dic["omega_k"] / (2 * np.pi)
        if abs(tt - t_orb) > 0.5 * DT_ANALYSIS_ORB:
            sys.exit(f"{fn} is at t - t_inj = {tt:.1f} T_orb, not {t_orb}: check DT_ANALYSIS_ORB")
        dics.append(dic)
    return dics


def nearest_filled(count_z):
    """Index of the closest non empty slice of each slice (itself if not empty)"""
    filled = np.flatnonzero(count_z > 0)
    if len(filled) == 0:
        return np.arange(len(count_z))
    return filled[np.argmin(np.abs(np.arange(len(count_z))[:, None] - filled), axis=1)]


def stokes_number(dic, rho_grain, a_grain, rho_g, cs):
    """Epstein St = t_s Omega_K, all in code units"""
    return epstein_stopping_time(rho_grain, a_grain, rho_g, cs, dic["gamma"]) * dic["omega_k"]


def panel_data(dic):
    lz, H = dic["lz"], dic["H"]
    to_dens = dic["to_dens"]
    z, s_j, cs = dic["z"], dic["s_j"], dic["soundspeed"]
    rho = dic["pmass"] * (dic["hfact"] / dic["hpart"]) ** 3
    rho_d_j = s_j**2
    rho_d = rho_d_j.sum(axis=1)
    ndust = s_j.shape[1]

    range_plot = 2.5 * H
    z_edges = np.linspace(-range_plot, range_plot, lz + 1)
    z_centers = 0.5 * (z_edges[1:] + z_edges[:-1])
    count_z = np.histogram(z, bins=z_edges)[0]

    rho_d_j_z = np.zeros((ndust, lz))
    for i in range(ndust):
        sum_z = np.histogram(z, bins=z_edges, weights=rho_d_j[:, i] * to_dens)[0]
        with np.errstate(invalid="ignore"):
            rho_d_j_z[i] = sum_z / count_z

    with np.errstate(invalid="ignore"):
        rho_g_z = np.histogram(z, bins=z_edges, weights=rho - rho_d)[0] / count_z
        cs_z = np.histogram(z, bins=z_edges, weights=cs)[0] / count_z
    a_edges = dic["grain_size_si_edges"]
    a_St = np.logspace(np.log10(a_edges[0]), np.log10(a_edges[-1]), 200)
    St_z_a = np.full((len(a_St), lz), np.nan)
    for iz in np.flatnonzero(count_z > 0):
        St_z_a[:, iz] = stokes_number(
            dic, dic["rho_grains"][0], a_St * dic["m_to_code"], rho_g_z[iz], cs_z[iz]
        )
    St_z_a = St_z_a[:, nearest_filled(count_z)]

    masks = compute_validity_masks_z(
        dic, z_edges, z, rho, rho_d_j, cs, compute_delta_v_eff(s_j, dic["delta_v"])
    )
    nearest = nearest_filled(count_z)
    masks = {k: m[nearest] for k, m in masks.items()}

    return dict(
        z=z,
        rho_g=(rho - rho_d) * to_dens,
        rho_d=rho_d * to_dens,
        rho_d_j=rho_d_j * to_dens,
        z_edges=z_edges,
        z_centers=z_centers,
        count_z=count_z,
        rho_d_j_z=rho_d_j_z,
        a_St=a_St,
        St_z_a=St_z_a,
        masks=masks,
        range_plot=range_plot,
    )


# ----------------------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------------------
class HandlerHatch(HandlerBase):
    """Legend swatch of a hatched mask drawn with vector lines / dots: hatch patterns are not
    drawn by pdf.js (Firefox), and rasterized legend patches end up misplaced"""

    def create_artists(self, legend, orig, xdescent, ydescent, width, height, fontsize, trans):
        x0, y0 = -xdescent, -ydescent
        color, hatch = orig.get_edgecolor(), orig.get_hatch()
        rect = mpatches.Rectangle(
            (x0, y0),
            width,
            height,
            facecolor=orig.get_facecolor(),
            edgecolor=color,
            linewidth=0.5,
            transform=trans,
        )
        arts = [rect]
        if hatch[0] == ".":
            xs, ys = np.meshgrid(
                x0 + width * (np.arange(5) + 0.5) / 5, y0 + height * (np.arange(2) + 0.5) / 2
            )
            arts.append(
                Line2D(
                    xs.ravel(),
                    ys.ravel(),
                    ls="none",
                    marker="o",
                    ms=0.8,
                    mec="none",
                    mfc=color,
                    transform=trans,
                )
            )
        else:
            sign = 1 if hatch[0] == "/" else -1
            for xc in np.linspace(x0 - height, x0 + width + height, 8):
                arts.append(
                    Line2D(
                        [xc - height / 2, xc + height / 2],
                        [y0 + height / 2 - sign * height / 2, y0 + height / 2 + sign * height / 2],
                        color=color,
                        lw=0.5,
                        transform=trans,
                    )
                )
        for a in arts[1:]:
            a.set_clip_path(rect)
        return arts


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
