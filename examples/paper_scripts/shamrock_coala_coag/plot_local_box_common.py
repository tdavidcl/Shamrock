"""
Local box (dusty settling with COALA): code shared by the plot_local_box_*.py scripts
=====================================================================================

Paper style, location of the runs, loading of the analysis snapshots and quantities computed from
them. The figures of a single run choose it with the LZ and NDUST environment variables, the
figures comparing the runs use all those of LZ_LIST and NDUST_LIST. In both cases DLNP_DLNR selects
the artificial radial drift of the runs (default -2.3, 0 for the run without drift). Importing it
sets the matplotlib rcParams of the paper.

The snapshots are the per-snapshot analysis files written by
``run_dustysettle_coala.py``, in the run folders created by ``gen_settle_oar_jobs.py``:
``runs_settle/lz{LZ}_nd{NDUST}_{drift}/_to_trash/dusty_settle_*/dump/analysis/analysis_XXXX.npz``
with drift = dlnPm2p3 for -2.3, or nodrift, relative to the current directory.
"""

import glob
import json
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

# time between two snapshots, same environment variable as run_dustysettle_coala.py
DT_ANALYSIS_ORB = float(os.environ.get("DT_ANALYSIS_ORB", "2"))
TINJECT_ORB = 2.0  # t_inj / T_orb in run_dustysettle_coala.py

# artificial radial drift of the runs, same environment variable as run_dustysettle_coala.py
DLNP_DLNR = float(os.environ.get("DLNP_DLNR", "-2.3"))


def drift_tag(dlnP_dlnR):
    """Part of the run name giving the artificial radial drift: -2.3 -> dlnPm2p3, 0 -> nodrift

    Same as in gen_settle_oar_jobs.py"""
    if dlnP_dlnR == 0:
        return "nodrift"
    return "dlnP" + f"{dlnP_dlnR:g}".replace("-", "m").replace(".", "p")


def run_name(lz, ndust):
    return f"lz{lz}_nd{ndust}_{drift_tag(DLNP_DLNR)}"


def run_dump_folder(lz, ndust):
    """Run folder of gen_settle_oar_jobs.py, then dump folder of run_dustysettle_coala.py"""
    pattern = f"runs_settle/{run_name(lz, ndust)}/_to_trash/dusty_settle_{lz}_coala_True*/dump/"
    folders = sorted(glob.glob(pattern))
    if len(folders) > 1:
        sys.exit(f"several outputs in the folder of the run {run_name(lz, ndust)}: {folders}")
    return folders[0] if folders else pattern  # the pattern is shown in the missing file messages


def run_out_folder(lz, ndust):
    return f"_to_trash/local_box_{run_name(lz, ndust)}/"


def run_cache_folder(lz, ndust):
    """Cache of the z slice averages of each snapshot, see load_slice_averages"""
    return os.path.join(run_out_folder(lz, ndust), "binned_mean_grain_size")


CACHE_VERSION = 1  # increase it when slice_averages changes, to redo the cached files

# run of the single run figures, same environment variables as run_dustysettle_coala.py
LZ = int(os.environ.get("LZ", "128"))
NDUST = int(os.environ.get("NDUST", "50"))
RUN = run_name(LZ, NDUST)
DUMP_FOLDER = run_dump_folder(LZ, NDUST)
OUT_FOLDER = run_out_folder(LZ, NDUST)

# runs of the figures comparing them. Colour: N_dust, linestyle: L_z
LZ_LIST = [32, 64, 128]
NDUST_LIST = [10, 20, 30, 40, 50]
OUT_FOLDER_ALL_RUNS = f"_to_trash/local_box_all_runs_{drift_tag(DLNP_DLNR)}/"
TMAX_ORB = 1000  # end of the time axis, (t - t_inj) / T_orb
LZ_LINESTYLES = {32: ":", 64: "-", 128: "--"}
# plasma truncated so that the last N_dust is orange, not pale yellow
NDUST_CMAP = mcolors.ListedColormap(plt.colormaps["plasma"](np.linspace(0, 0.92, 256)))
NDUST_COLORS = dict(zip(NDUST_LIST, NDUST_CMAP(np.linspace(0, 1, len(NDUST_LIST)))))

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


def compute_validity_masks_z(avg):
    """Per z slice mask, from the slice averages. The empty slices take the mask of the closest
    non empty one"""
    count_z, rho_d_j_z = avg["count_z"], avg["rho_d_j_z"]
    ndust = rho_d_j_z.shape[0]
    St_j_z = np.full((len(count_z), ndust), np.nan)
    for iz in np.flatnonzero(count_z > 0):
        for i in np.flatnonzero(rho_d_j_z[:, iz] > avg["rhodust_eps"]):
            St_j_z[iz, i] = stokes_number(
                avg, avg["rho_grains"][i], avg["grain_size"][i], avg["rho_g_z"][iz], avg["cs_z"][iz]
            )

    # nan (no dust) compares to False, i.e. not masked
    with np.errstate(invalid="ignore"):
        masks = {
            "tva": np.any(St_j_z > avg["St_tva_max"], axis=1),
            "last_bin": avg["last_bin_frac_z"] > avg["last_bin_frac_max"],
            "frag": avg["dv_eff_z"] * avg["to_speed"] > avg["dv_frag_si"],
        }
    nearest = nearest_filled(count_z)
    return {k: m[nearest] for k, m in masks.items()}


# ----------------------------------------------------------------------------------------
# Same quantities as analyse_and_plot in run_dustysettle_coala.py
# ----------------------------------------------------------------------------------------
def load_analysis_dic(filename):
    with np.load(filename) as f:
        return {k: (f[k].item() if f[k].ndim == 0 else f[k]) for k in f.files}


def snapshot_filename(dump_folder, t_orb):
    """Snapshot at t - t_inj = t_orb T_orb"""
    j = round((TINJECT_ORB + t_orb) / DT_ANALYSIS_ORB)
    return os.path.join(dump_folder, "analysis", f"analysis_{j:04d}.npz")


def check_snapshot_time(dic, filename, t_orb):
    """A wrong DT_ANALYSIS_ORB would silently pick snapshots at other times"""
    tt = (dic["t"] - dic["tinject"]) * dic["omega_k"] / (2 * np.pi)
    if abs(tt - t_orb) > 0.5 * DT_ANALYSIS_ORB:
        sys.exit(f"{filename} is at t - t_inj = {tt:.1f} T_orb, not {t_orb}: check DT_ANALYSIS_ORB")


def load_snapshots(load=load_analysis_dic):
    """Snapshot at each time of TIMES_ORB, read with ``load``: load_analysis_dic (particles) or
    load_slice_averages (cached z slice averages)"""
    dics = []
    for t_orb in TIMES_ORB:
        fn = snapshot_filename(DUMP_FOLDER, t_orb)
        if not os.path.exists(fn):
            sys.exit(f"missing {fn} (run {RUN}, t - t_inj = {t_orb} T_orb), cwd = {os.getcwd()}")
        dic = load(fn)
        check_snapshot_time(dic, fn, t_orb)
        dics.append(dic)
    return dics


def load_dust_mass(lz, ndust):
    """Dust mass of each grain size bin vs time of a run, from the injection: (t - t_inj) / T_orb
    (nt,) and M_j (nt, ndust). None (with a warning) if the run has no output with dust yet"""
    fn = os.path.join(run_dump_folder(lz, ndust), "dust_mass.json")
    try:
        with open(fn) as f:
            data = json.load(f)["dust_mass"]
    except (FileNotFoundError, json.JSONDecodeError) as e:  # JSONDecodeError: being written
        print(f"warning: {run_name(lz, ndust)} skipped, cannot read {fn} ({type(e).__name__})")
        return None
    t = np.array([d["t"] for d in data])
    m = np.array([d["dust_mass"] for d in data], dtype=float).reshape(len(data), -1)
    with_dust = np.flatnonzero(~np.isnan(m).any(axis=1))  # nan before the injection
    if len(with_dust) == 0:
        print(f"warning: {run_name(lz, ndust)} skipped, no output after the dust injection")
        return None
    t, m = t[with_dust[0] :], m[with_dust[0] :]
    # the first output with dust is at t_inj
    return (t - t[0]) / (t[0] / TINJECT_ORB), m


def nearest_filled(count_z):
    """Index of the closest non empty slice of each slice (itself if not empty)"""
    filled = np.flatnonzero(count_z > 0)
    if len(filled) == 0:
        return np.arange(len(count_z))
    return filled[np.argmin(np.abs(np.arange(len(count_z))[:, None] - filled), axis=1)]


def stokes_number(dic, rho_grain, a_grain, rho_g, cs):
    """Epstein St = t_s Omega_K, all in code units"""
    return epstein_stopping_time(rho_grain, a_grain, rho_g, cs, dic["gamma"]) * dic["omega_k"]


def slice_averages(dic):
    """Averages of a snapshot in the lz slices over |z| < 2.5H, in code units (nan in the empty
    slices), with every field of the snapshot which is not per particle"""
    z, s_j, cs = dic["z"], dic["s_j"], dic["soundspeed"]
    rho = dic["pmass"] * (dic["hfact"] / dic["hpart"]) ** 3
    rho_d_j = s_j**2
    rho_d = rho_d_j.sum(axis=1)
    dv_eff = np.nan_to_num(compute_delta_v_eff(s_j, dic["delta_v"]))

    range_plot = 2.5 * dic["H"]
    z_edges = np.linspace(-range_plot, range_plot, dic["lz"] + 1)
    count_z = np.histogram(z, bins=z_edges)[0]

    def slice_sum(w):
        return np.histogram(z, bins=z_edges, weights=w)[0]

    per_particle = ("z", "hpart", "soundspeed", "s_j", "ds_j_dt", "delta_v")
    avg = {k: v for k, v in dic.items() if k not in per_particle}
    with np.errstate(invalid="ignore", divide="ignore"):
        avg.update(
            z_edges=z_edges,
            count_z=count_z,
            rho_d_j_z=np.stack([slice_sum(rho_d_j_i) for rho_d_j_i in rho_d_j.T]) / count_z,
            rho_g_z=slice_sum(rho - rho_d) / count_z,
            cs_z=slice_sum(cs) / count_z,
            # dust mass fraction in the last bin and dust mass weighted Delta v_eff
            last_bin_frac_z=slice_sum(rho_d_j[:, -1]) / slice_sum(rho_d),
            dv_eff_z=slice_sum(rho_d * dv_eff) / slice_sum(rho_d),
        )
    return avg


def load_slice_averages(filename, lz=LZ, ndust=NDUST):
    """slice_averages of a snapshot file of the run (lz, ndust), cached in run_cache_folder
    (binned_mean_grain_size_XXXX.npz). The cached file is redone if the snapshot or CACHE_VERSION changed"""
    j = os.path.basename(filename).removeprefix("analysis_")
    cache_folder = run_cache_folder(lz, ndust)
    cached = os.path.join(cache_folder, f"binned_mean_grain_size_{j}")
    stat = os.stat(filename)
    key = dict(
        cache_version=CACHE_VERSION, source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns
    )
    if os.path.exists(cached):
        avg = load_analysis_dic(cached)
        if all(avg.get(k) == v for k, v in key.items()):
            return avg

    avg = slice_averages(load_analysis_dic(filename)) | key
    os.makedirs(cache_folder, exist_ok=True)
    # written then renamed, so that an interrupted script never leaves a truncated file
    tmp = f"{cached}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **avg)
    os.replace(tmp, cached)
    return avg


def slice_data(avg):
    """Slice averaged maps (SI densities), St(z, a) and validity masks, from slice_averages"""
    z_edges, count_z = avg["z_edges"], avg["count_z"]
    a_edges = avg["grain_size_si_edges"]
    a_St = np.logspace(np.log10(a_edges[0]), np.log10(a_edges[-1]), 200)
    St_z_a = np.full((len(a_St), len(count_z)), np.nan)
    for iz in np.flatnonzero(count_z > 0):
        St_z_a[:, iz] = stokes_number(
            avg,
            avg["rho_grains"][0],
            a_St * avg["m_to_code"],
            avg["rho_g_z"][iz],
            avg["cs_z"][iz],
        )
    return dict(
        z_edges=z_edges,
        z_centers=0.5 * (z_edges[1:] + z_edges[:-1]),
        count_z=count_z,
        rho_d_j_z=avg["rho_d_j_z"] * avg["to_dens"],
        rho_g_z=avg["rho_g_z"] * avg["to_dens"],
        a_St=a_St,
        St_z_a=St_z_a[:, nearest_filled(count_z)],
        masks=compute_validity_masks_z(avg),
        range_plot=z_edges[-1],
    )


def panel_data(dic):
    """slice_data of a snapshot, with the densities of each particle"""
    to_dens = dic["to_dens"]
    rho = dic["pmass"] * (dic["hfact"] / dic["hpart"]) ** 3
    rho_d_j = dic["s_j"] ** 2
    rho_d = rho_d_j.sum(axis=1)
    return dict(
        slice_data(slice_averages(dic)),
        z=dic["z"],
        rho_g=(rho - rho_d) * to_dens,
        rho_d=rho_d * to_dens,
        rho_d_j=rho_d_j * to_dens,
    )


def eps_z_bins(avg):
    """From the slice averages (load_slice_averages), for each |z|/H bin:
    eps (N_ZBINS, ndust), a_crit (N_ZBINS,) the grain size where St = St_tva_max (geometric
    mean over the slices), flag_frac (N_ZBINS,) fraction of the slices with the last bin or
    the Delta v_eff mask active, mask_frac {mask: (N_ZBINS,)} fraction of the slices with each
    mask active"""
    p = slice_data(avg)
    filled = p["count_z"] > 0
    zh = np.abs(p["z_centers"]) / avg["H"]
    ib = np.digitize(zh, ZH_EDGES) - 1  # bin of each slice centre
    eps = np.full((N_ZBINS, p["rho_d_j_z"].shape[0]), np.nan)
    a_crit = np.full(N_ZBINS, np.nan)
    flag_frac = np.zeros(N_ZBINS)
    flagged = p["masks"]["last_bin"] | p["masks"]["frag"]
    mask_frac = {k: np.zeros(N_ZBINS) for k in p["masks"]}
    log_St0 = np.log10(avg["St_tva_max"])
    for b in range(N_ZBINS):
        sel = (ib == b) & filled
        if sel.any():
            eps[b] = p["rho_d_j_z"][:, sel].mean(axis=1) / p["rho_g_z"][sel].mean()
            log_a = [
                np.interp(log_St0, np.log10(p["St_z_a"][:, i]), np.log10(p["a_St"]))
                for i in np.flatnonzero(sel)
            ]
            a_crit[b] = 10 ** np.mean(log_a)
            flag_frac[b] = flagged[sel].mean()
            for k, msk in p["masks"].items():
                mask_frac[k][b] = msk[sel].mean()
    return eps, a_crit, flag_frac, mask_frac


def add_runs_legend(fig):
    """N_dust colours and black L_z line style proxies, above the figure in 4 columns: N_dust
    first, then L_z, row by row"""
    handles = [
        Line2D([0], [0], color=NDUST_COLORS[nd], label=rf"$N_{{\rm dust}} = {nd}$")
        for nd in NDUST_LIST
    ] + [
        Line2D([0], [0], color="0.0", ls=LZ_LINESTYLES[lz], label=rf"$L_z = {lz}$")
        for lz in LZ_LIST
    ]
    ncols = 4
    handles += [Line2D([0], [0], lw=0, label=" ")] * (-len(handles) % ncols)
    fig.legend(
        # matplotlib fills the columns first
        handles=[h for c in range(ncols) for h in handles[c::ncols]],
        loc="outside upper center",
        ncols=ncols,
        handlelength=1.5,
        handletextpad=0.4,
        borderaxespad=0.2,
        columnspacing=1.0,
    )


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
