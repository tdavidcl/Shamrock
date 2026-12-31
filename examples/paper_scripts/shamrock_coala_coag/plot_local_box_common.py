"""
Local box (dusty settling with COALA): code shared by the plot_local_box_*.py scripts
=====================================================================================

Paper style, choice of the run (LZ, NDUST and DT_ANALYSIS_ORB environment variables), loading
of the analysis snapshots and quantities computed from them. Importing it sets the matplotlib
rcParams of the paper.

The snapshots are the per-snapshot analysis files written by
``run_dustysettle_coala.py``, in the run folders created by ``gen_settle_oar_jobs.py``:
``runs_settle/lz{LZ}_nd{NDUST}/_to_trash/dusty_settle_{LZ}_coala_True/dump/analysis/analysis_XXXX.npz``
relative to the current directory.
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

# |z|/H bins
N_ZBINS = 10
ZH_MAX = 2.0
ZH_EDGES = np.linspace(0, ZH_MAX, N_ZBINS + 1)
# a |z|/H bin curve is dashed when more than this fraction of its slices is in an invalid
# region (which of the validity masks count depends on the figure)
FLAG_FRAC = 0.5


# |z|/H bins: plasma truncated so that the last bin is orange, not pale yellow
ZBIN_CMAP = mcolors.ListedColormap(plt.colormaps["plasma"](np.linspace(0, 0.92, 256)))
ZBIN_NORM = mcolors.BoundaryNorm(ZH_EDGES, ZBIN_CMAP.N)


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
