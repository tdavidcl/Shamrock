"""
Dusty settling test with the Ramses solver
==========================================

Perform the dust settling test of the SPH solver (``examples/sph/run_dustysettle_tva.py``) in a
local stratified box with the Ramses (Godunov) solver: the gas is in vertical hydrostatic
equilibrium in the potential of a central mass (``cfg.add_ext_force_vertical_disc_potential``),
and each dust species, a separate pressureless fluid coupled to the gas by drag (not the
terminal velocity approximation of the SPH test), settles towards the midplane.

For now the stopping times are fixed: they are the Epstein stopping times of each grain size at
the midplane density, so the Stokes numbers do not depend on :math:`z` (unlike in the SPH test).
The dust profiles are compared to a 1D reference solution of the dust continuity and momentum
equations with the same fixed Stokes numbers, the gas being at rest. As in the SPH test, the gas is
first relaxed alone (its velocities are damped), and the dust is only injected once it is at rest. The largest grains
(St ~ 0.45) collapse onto the midplane in less than an orbit, which this reference cannot
resolve, so their reference is only shown until then.

If you want to change the resolution, you can set the NXY (number of cells along x and y) and NZ
(number of cells along z) environment variables. NZ should be a multiple of NXY.

Example (from build directory):
```bash
NXY=64 NZ=512 ./shamrock --sycl-cfg 0:0 --smi --loglevel 1 --rscript ../examples/ramses/run_dustysettle.py
```
"""

# sphinx_gallery_multi_image = "single"

# %%
# Imports
# ------------------------------------------

import json
import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.animation import PillowWriter
from matplotlib.lines import Line2D
from scipy.linalg import solve_banded
from shamrock.utils.DustMRNDistribution import DustMRNDistribution
from shamrock.utils.numba_helper import maybe_njit
from shamrock.utils.plot import show_image_sequence

import shamrock

# If we use the shamrock executable to run this script instead of the python interpreter,
# we should not initialize the system as the shamrock executable needs to handle specific MPI logic
if not shamrock.sys.is_initialized():
    shamrock.change_loglevel(1)
    shamrock.sys.init("0:0")

from shamrock.model_ramses import HLL, InstantBarotropic

# %%
# Use shamrock documentation style for matplotlib
# ------------------------------------------

shamrock.matplotlib.set_shamrock_mpl_style()

# %%
# Define simulation parameters and unit system
# ------------------------------------------

si = shamrock.UnitSystem()
sicte = shamrock.Constants(si)
codeu = shamrock.UnitSystem(
    unit_time=3600 * 24 * 365,
    unit_length=sicte.au(),
    unit_mass=sicte.sol_mass(),
)
ucte = shamrock.Constants(codeu)

# Disc / box (same as the SPH test)
rho_i_si = 4e-11  # Initial density [kg/m^3]
rho_i = rho_i_si * codeu.get("kg") * codeu.get("m") ** -3
rho_i *= 0.2  # the input density does not match exactly the stable one
central_mass = 1  # Central mass
R0 = 20  # Where are we in radius
H_r_0 = 0.05  # Disc aspect ratio
gamma = 1.4  # Adiabatic index (the gas is kept isothermal by the barotropic cooling)
box_H_count = 8  # half height of the box in number of H

# Dust (same grains as the SPH test)
ndust = 5
mrn_pow = 3.5
# The SPH test uses a 250 nm cutoff (like standard MRN), which leaves the three largest bins
# empty, which a separate dust fluid cannot handle (the dust velocity is rhovel_dust / rho_dust).
# Cut at the largest grain size instead, so that every bin is loaded.
mrn_cutoff_si = 1e-2
epsilon_base = 0.01
rho_grains_si_edges = np.array([2.3 * 1000 for i in range(ndust + 1)])
grain_size_si_edges = np.logspace(-9, -2, ndust + 1)
eps_floor = 1e-10  # dust to gas ratio floor, to avoid empty dust cells

# Resolution (cells)
# The problem is 1D, but a thin column of blocks gives one patch per block, which is very
# inefficient. Use a stack of cubes of nxy^3 cells instead (one patch per cube): by default 8
# cubes of 32^3 cells.
nxy = int(os.environ.get("NXY", "32"))
nz = int(os.environ.get("NZ", "256"))
block_nside = 2  # cells per block side in the Ramses solver

# Time, in units of the orbital period at R0
t_orb = 2 * np.pi * np.sqrt(R0**3 / (ucte.G() * central_mass))
# As in the SPH test, the gas is first relaxed alone, and the dust is injected only once it is at
# rest: the gas velocities are damped (set to zero) every dt_damp until tinject.
tinject = 2.0 * t_orb  # time at which the dust is injected
dt_damp = 0.05 * t_orb  # time between two dampings of the gas velocity before the injection
t_end = tinject + 3.0 * t_orb
dt_analysis = 0.1 * t_orb  # time between two analysis plots

# Solver
Csafe = 0.4

# Analytical reference
reference_Nz = 4000
reference_zrange = 3.5  # in units of H

# Paths
sim_folder = f"_to_trash/ramses_dusty_settle_{nz}/"
dump_folder = sim_folder + "dump/"

# Plotting
cmap = "plasma"
dpi = 200

# %%
# Derived physical scales and grid geometry
# ------------------------------------------

G = ucte.G()


def kep_profile(r):
    return (G * central_mass / r) ** 0.5


def omega_k(r):
    return kep_profile(r) / r


H = H_r_0 * R0
cs = H * omega_k(R0)
Omega0 = omega_k(R0)
vK = kep_profile(R0)

print(f"cs = {cs}")
print(f"H = {H}")

mrn_distribution = DustMRNDistribution(
    codeu, mrn_pow, mrn_cutoff_si, grain_size_si_edges, rho_grains_si_edges
)

# box [0, Lxy]^2 x [-Lz / 2, Lz / 2], centered on the midplane with the grid coordinate offset
# (the Ramses integer grid starts at the origin)
Lz = 2 * box_H_count * H
dx = Lz / nz
Lxy = nxy * dx

nblock_xy = nxy // block_nside
nblock_z = nz // block_nside
scale_fact = dx / 1  # one int coordinate unit per cell, blocks of size block_nside

# midplane density with the same total mass per unit area as the SPH test (box of half height 8 H)
rho_mid = rho_i * 2 * 8 * H / (np.sqrt(2 * np.pi) * H)

print(f"dx = {dx}, Lz = {Lz}, rho_mid = {rho_mid}")


def rho_g_profile(z):
    """Isothermal hydrostatic equilibrium in the vertical disc potential (z from the midplane)

    phi(z) = G M sqrt(R0^2 + z^2) / R0^2, rho = rho_mid exp(-(phi(z) - phi(0)) / cs^2)
    ~ rho_mid exp(-z^2 / (2 H^2)) for z << R0
    """
    return rho_mid * np.exp(-(R0 / H**2) * (np.sqrt(R0**2 + z**2) - R0))


def dust_mask(z):
    # only put dust at |z| < 1.75 H (same as the SPH test)
    return 1 / (1 + np.exp((np.abs(z) - 1.75 * H) / (H / 16)))


# dust to gas ratio of each species
dtg = np.array(
    [mrn_distribution.mrn_weight[j] * epsilon_base / (1 - epsilon_base) for j in range(ndust)]
)

# %%
# Fixed stopping times
# ------------------------------------------
#
# TODO: switch to the Epstein drag (stopping times depending on the local gas density) once it is
# implemented in the Ramses solver. For now the stopping times are the Epstein ones at the
# midplane, and are constant in the whole box.

ts = np.array(
    [
        shamrock.phys.epstein_stopping_time(
            rho_grain=mrn_distribution.rho_grains[j],
            s_grain=mrn_distribution.grain_size[j],
            rho=rho_mid,
            cs=cs,
            gamma=gamma,
        )
        for j in range(ndust)
    ]
)
St = ts * Omega0

for j in range(ndust):
    print(
        f"dust {j}: s = {mrn_distribution.grain_size_si[j]:.2e} [m], "
        f"dust to gas = {dtg[j]:.2e}, ts = {ts[j]:.3e}, St = {St[j]:.3e}"
    )

# %%
# Reference solution
# ------------------------------------------
#
# 1D dust continuity and momentum equations with a fixed Stokes number, for a gas at rest, solved
# with a Crank-Nicolson scheme (same scheme as the reference of the SPH test, with a constant
# Stokes number, the vertical disc potential of the solver, and an implicit drag for St << tau). In units of R0 for lengths,
# 1/Omega for times and vK for velocities:
#
# d_t rho + d_z (rho v) = 0
# d_t v + v d_z v = - z / sqrt(1 + z^2) - v / St


@maybe_njit
def _S_rho_system(rho, v, vp, hz, tau, Nz):
    npts = Nz + 2

    ab_A = np.zeros((3, npts))
    bd_main = np.zeros(npts)
    bd_lower = np.zeros(npts)
    bd_upper = np.zeros(npts)

    for j in range(1, Nz + 1):
        C1 = -tau / (8 * hz) * (v[j + 1] + vp[j + 1])
        C2 = -tau / (8 * hz) * (v[j - 1] + vp[j - 1])

        ab_A[2, j - 1] = C2
        ab_A[1, j] = 1.0
        ab_A[0, j + 1] = -C1

        bd_lower[j] = -C2
        bd_main[j] = 1.0
        bd_upper[j] = C1

    C = -tau / (8 * hz) * (vp[0] + v[0] - vp[1] - v[1])
    ab_A[1, 0] = 0.5 + C
    ab_A[0, 1] = 0.5 + C
    bd_main[0] = 0.5 - C
    bd_upper[0] = 0.5 - C

    C = -tau / (8 * hz) * (vp[-1] + v[-1] - vp[-2] - v[-2])
    ab_A[2, npts - 2] = 0.5 - C
    ab_A[1, npts - 1] = 0.5 - C
    bd_lower[npts - 1] = 0.5 + C
    bd_main[npts - 1] = 0.5 + C

    r = bd_main * rho
    r[1:] += bd_lower[1:] * rho[:-1]
    r[:-1] += bd_upper[:-1] * rho[1:]

    return ab_A, r


def S_rho(rho, v, vp, hz, tau, Nz):
    ab_A, r = _S_rho_system(rho, v, vp, hz, tau, Nz)
    ret = np.maximum(solve_banded((1, 1), ab_A, r), 0)

    # The species that settle faster than they are resolved collapse onto the midplane, the
    # scheme then oscillates around 0 outside of it. Once the density reaches 0 on one side, zero
    # it up to the boundary (same as the reference of the SPH test).
    center = len(ret) // 2
    right = ret[center:]
    ret[center:] = right * ~(np.cumsum(right == 0) > 0)
    left = ret[: center + 1][::-1]
    ret[: center + 1] = (left * ~(np.cumsum(left == 0) > 0))[::-1]

    return ret


@maybe_njit
def _S_v_system(v, vp, hz, zbar, tau, Nz, St_j):
    # Crank-Nicolson on the drag if the time step resolves the stopping time, backward Euler
    # otherwise (Crank-Nicolson is not L-stable, and would make the velocity oscillate around the
    # terminal velocity for St << tau)
    theta = 0.5 if St_j > tau else 1.0

    npts = Nz + 2

    ab_A = np.zeros((3, npts))
    bd_main = np.zeros(npts)
    bd_lower = np.zeros(npts)
    bd_upper = np.zeros(npts)
    E0 = np.zeros_like(v)

    for j in range(1, Nz + 1):
        # vertical disc potential of the solver
        E0[j] = -zbar[j] / np.sqrt(1 + zbar[j] ** 2)

        E1 = (v[j] + vp[j]) / (8 * hz)
        E2_impl = theta / St_j
        E2_expl = (1.0 - theta) / St_j

        ab_A[2, j - 1] = -E1
        ab_A[1, j] = 1.0 / tau + E2_impl
        ab_A[0, j + 1] = E1

        bd_lower[j] = E1
        bd_main[j] = 1.0 / tau - E2_expl
        bd_upper[j] = -E1

    ab_A[1, 0] = 1
    ab_A[0, 1] = 1
    ab_A[2, npts - 2] = 1
    ab_A[1, npts - 1] = 1

    r = bd_main * v
    r[1:] += bd_lower[1:] * v[:-1]
    r[:-1] += bd_upper[:-1] * v[1:]
    r += E0

    return ab_A, r


def S_v(v, vp, hz, zbar, tau, Nz, St_j):
    ab_A, r = _S_v_system(v, vp, hz, zbar, tau, Nz, St_j)
    return solve_banded((1, 1), ab_A, r)


class ReferenceDustySettle:
    """Settling of one dust species with a fixed Stokes number"""

    def __init__(self, St_j, dtg_j, Nz, z_gas, rho_gas):
        self.St_j = St_j
        self.Nz = Nz

        zout = reference_zrange * H / R0
        self.hz = 2 * zout / Nz
        self.zbar = np.linspace(-zout - 0.5 * self.hz, zout + 0.5 * self.hz, Nz + 2)

        self.tau = 0.025  # time step, in units of 1 / Omega

        self.z = self.zbar * R0
        # relaxed gas profile at the injection
        self.rho_g = np.interp(self.z, z_gas, rho_gas)
        self.rho_d = (dtg_j * dust_mask(self.z) + eps_floor) * self.rho_g
        self.v_d = np.zeros_like(self.z)
        self.tbar = 0.0
        self.mass0 = np.sum(self.rho_d)
        self.resolved = True

    def advance(self, tau):
        Nz, hz = self.Nz, self.hz
        rhop = S_rho(self.rho_d, self.v_d, self.v_d, hz, tau, Nz)
        vp = S_v(self.v_d, self.v_d, hz, self.zbar, tau, Nz, self.St_j)
        rhop = S_rho(self.rho_d, self.v_d, vp, hz, tau, Nz)
        self.v_d = S_v(self.v_d, vp, hz, self.zbar, tau, Nz, self.St_j)
        self.rho_d = rhop
        self.tbar += tau

    def advance_until(self, t):
        tbar_target = t * Omega0
        while self.resolved and self.tbar < tbar_target - 1e-12:
            self.advance(min(self.tau, tbar_target - self.tbar))

            # A species with St close to 1/2 collapses onto the midplane within an orbit, which
            # the reference cannot resolve: it stops conserving the dust mass. It is then no
            # longer a reference, and is not plotted anymore.
            if abs(np.sum(self.rho_d) / self.mass0 - 1) > 1e-6:
                self.resolved = False
                print(
                    f"reference with St = {self.St_j:.3e} unresolved at t = {self.tbar:.2f} / Omega"
                )

    def epsilon(self):
        return self.rho_d / self.rho_g

    def v_dust(self):
        return self.v_d * vK


reference = None  # set at the injection, from the relaxed gas profile


def compute_L2_error(z, field, z_ref, field_ref):
    """L2 error between a field and the reference, on the grid of the reference"""
    isort = np.argsort(z)
    field_interp = np.interp(z_ref, z[isort], field[isort])
    trap_func = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # noqa: NPY201
    return np.sqrt(trap_func((field_interp - field_ref) ** 2, z_ref))


# %%
# Simulation setup
# ------------------------------------------

if shamrock.sys.world_rank() == 0:
    os.makedirs(dump_folder, exist_ok=True)

ctx = shamrock.Context()
ctx.pdata_layout_new()

model = shamrock.get_Model_Ramses(context=ctx, vector_type="f64_3", grid_repr="i64_3")

cfg = model.gen_default_config()
cfg.set_scale_factor(scale_fact)
cfg.set_Csafe(Csafe)
cfg.set_units(codeu)
cfg.set_riemann_solver(HLL)
cfg.set_slope_lim_minmod()
cfg.set_face_time_interpolation(True)

# isothermal gas: the internal energy is reset onto P = cs^2 rho after each step
# (the density never reaches rho0)
cfg.set_eos_adiabatic(gamma)
cfg.set_cooling_mode(InstantBarotropic(rho0=1e30, gamma0=gamma, cs0=cs))

cfg.set_dust_mode_dhll(ndust)
# TODO: switch to the Epstein drag once it is implemented in the Ramses solver
cfg.set_drag_mode_irk1(False)
for j in range(ndust):
    cfg.set_alpha_values(1.0 / ts[j])

cfg.set_grid_coord_offset((0.0, 0.0, -Lz / 2))
cfg.add_ext_force_vertical_disc_potential(central_mass=central_mass, R0=R0)

for axis in ["x", "y", "z"]:
    cfg.set_boundary_condition(axis, "periodic")

model.set_solver_config(cfg)

model.init_scheduler(int(1e7), 1)
model.make_base_grid(
    (0, 0, 0), (block_nside, block_nside, block_nside), (nblock_xy, nblock_xy, nblock_z)
)


def zc(rmin, rmax):
    """height of the cell center above the midplane"""
    return 0.5 * (rmin[2] + rmax[2])


def rho_map(rmin, rmax):
    return rho_g_profile(zc(rmin, rmax))


def rhoetot_map(rmin, rmax):
    return cs * cs * rho_g_profile(zc(rmin, rmax)) / (gamma - 1)


def make_rho_dust_map(dtg_j):
    def rho_dust_map(rmin, rmax):
        z = zc(rmin, rmax)
        return (dtg_j * dust_mask(z) + eps_floor) * rho_g_profile(z)

    return rho_dust_map


def zero_vel(rmin, rmax):
    return (0.0, 0.0, 0.0)


def damp_velocities():
    """Set the gas and dust velocities to zero

    The step with dt = 0 that follows only resets the internal energy onto the isothermal
    barotrope (and so removes the kinetic energy from the total energy).
    """
    model.set_field_value_lambda_f64_3("rhovel", zero_vel)
    for j in range(ndust):
        model.set_field_value_lambda_f64_3("rhovel_dust", zero_vel, j)
    model.evolve_once_override_time(model.get_time(), 0.0)


# gas only (the dust is at the floor density) until the injection
model.set_field_value_lambda_f64("rho", rho_map)
model.set_field_value_lambda_f64_3("rhovel", zero_vel)
model.set_field_value_lambda_f64("rhoetot", rhoetot_map)
for j in range(ndust):
    model.set_field_value_lambda_f64("rho_dust", make_rho_dust_map(0.0), j)
    model.set_field_value_lambda_f64_3("rhovel_dust", zero_vel, j)

# %%
# Analysis helpers
# ------------------------------------------

cell_z = None  # cell centers heights, the grid is fixed


def get_profiles():
    """Collect the fields, with the height of each cell (all the columns are averaged)"""
    global cell_z

    data = ctx.collect_data()
    if shamrock.sys.world_rank() != 0:
        return None

    if cell_z is None:
        # all the blocks have the same size (no AMR), so the cell centers are the center of the
        # first block's cells shifted by each block's position
        cell_min = np.array(data["cell_min"])
        block_size = len(data["rho"]) // len(cell_min)
        b0 = (tuple(map(int, cell_min[0])), tuple(map(int, data["cell_max"][0])))
        z_in_block0 = np.array([zc(*model.get_cell_coords(b0, lid)) for lid in range(block_size)])
        block_shift_z = (cell_min[:, 2] - cell_min[0, 2]) * scale_fact
        cell_z = (block_shift_z[:, None] + z_in_block0[None, :]).reshape(-1)

    rho = np.array(data["rho"])
    vz = np.array(data["rhovel"])[:, 2] / rho
    rho_d = np.array(data["rho_dust"]).reshape(-1, ndust)
    vz_d = np.array(data["rhovel_dust"]).reshape(-1, ndust, 3)[:, :, 2] / rho_d

    # average over the columns (the problem is 1D)
    z_levels, inv = np.unique(np.round(cell_z / dx, 6), return_inverse=True)
    count = np.bincount(inv)

    def col_avg(f):
        return np.bincount(inv, weights=f) / count

    prof = {
        "z": z_levels * dx,
        "rho_g": col_avg(rho),
        "vz_g": col_avg(vz),
        "rho_d": np.stack([col_avg(rho_d[:, j]) for j in range(ndust)], axis=1),
        "vz_d": np.stack([col_avg(vz_d[:, j]) for j in range(ndust)], axis=1),
        "dust_mass": (np.sum(rho_d, axis=0) * dx**3).tolist(),
        "gas_mass": float(np.sum(rho) * dx**3),
    }
    return prof


def save_analysis_data(filename, key, value, ianalysis, t):
    if shamrock.sys.world_rank() == 0:
        filepath = os.path.join(dump_folder, filename)
        try:
            with open(filepath, "r") as fp:
                data = json.load(fp)
        except (FileNotFoundError, json.JSONDecodeError):
            data = {key: []}
        data[key] = data[key][:ianalysis]
        data[key].append({"t": t, key: value})
        with open(filepath, "w") as fp:
            json.dump(data, fp, indent=4)


def load_data_from_json(filename, key):
    filepath = os.path.join(dump_folder, filename)
    with open(filepath, "r") as fp:
        data = json.load(fp)[key]
    return np.array([d["t"] for d in data]), np.array([d[key] for d in data])


# %%
# Plotting
# ------------------------------------------

to_dens = codeu.to("kg") * codeu.to("m") ** -3
to_speed = codeu.to("m") / codeu.to("s")

dust_cmap = plt.colormaps[cmap]
dust_norm = mcolors.LogNorm(
    vmin=mrn_distribution.grain_size_si.min(), vmax=mrn_distribution.grain_size_si.max() * 10
)
dust_colors = dust_cmap(dust_norm(mrn_distribution.grain_size_si))


def analyse_and_plot(ianalysis):
    t = model.get_time() - tinject

    for ref in reference:
        ref.advance_until(t)

    prof = get_profiles()
    if prof is None:
        return

    z = prof["z"]
    rho_g = prof["rho_g"]
    rho_d = prof["rho_d"]
    eps = rho_d / rho_g[:, None]

    l2_error = [
        compute_L2_error(z, eps[:, j], reference[j].z, reference[j].epsilon())
        if reference[j].resolved
        else np.nan
        for j in range(ndust)
    ]
    save_analysis_data("l2_error.json", "l2_error", l2_error, ianalysis, t)
    save_analysis_data("dust_mass.json", "dust_mass", prof["dust_mass"], ianalysis, t)
    save_analysis_data("gas_mass.json", "gas_mass", prof["gas_mass"], ianalysis, t)
    imax = np.argmax(np.abs(prof["vz_g"]))
    save_analysis_data(
        "max_vz_gas.json",
        "max_vz_gas",
        [float(np.abs(prof["vz_g"][imax]) / cs), float(z[imax] / H)],
        ianalysis,
        t,
    )

    fig = plt.figure(figsize=(12, 7), dpi=dpi)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.7, 1], wspace=0.2)
    ax_rho = fig.add_subplot(gs[0, 0])
    ax_eps = fig.add_subplot(gs[0, 1])
    ax_v = fig.add_subplot(gs[1, :])

    fig.suptitle(f"t - tinject = {t:.2f} [yr] = {t / t_orb:.2f} orbits")
    fig.subplots_adjust(left=0.08, right=1.05, wspace=0.35)

    for j in range(ndust):
        c = dust_colors[j]
        ref = reference[j]
        ax_rho.plot(z, rho_d[:, j] * to_dens, ".", color=c, ms=3)
        ax_eps.plot(z, eps[:, j], ".", color=c, ms=3)
        # the reference assumes a gas at rest, so compare the drift velocity v_d - v_g to it
        ax_v.plot(z, (prof["vz_d"][:, j] - prof["vz_g"]) * to_speed, ".", color=c, ms=3)
        if ref.resolved:
            ax_rho.plot(ref.z, ref.rho_d * to_dens, "--", color="0.0", lw=0.8)
            ax_eps.plot(ref.z, ref.epsilon(), "--", color="0.0", lw=0.8)
            ax_v.plot(ref.z, ref.v_dust() * to_speed, "--", color="0.0", lw=0.8)

    ax_rho.plot(z, rho_g * to_dens, ".", color="0.0", ms=3)
    ax_rho.plot(z, np.sum(rho_d, axis=1) * to_dens, ".", color="0.5", ms=3)
    # residual gas velocity (zero in the reference)
    ax_v.plot(z, prof["vz_g"] * to_speed, ".", color="0.0", ms=3)

    range_plot = 2.5 * H

    ax_rho.set_ylabel(r"$\rho$ [kg/m$^3$]")
    ax_rho.set_xlabel(r"$z$")
    ax_rho.set_yscale("log")
    ax_rho.set_ylim(1e-20, 1e-8)
    ax_rho.set_xlim(-range_plot, range_plot)

    ax_eps.set_ylabel(r"$\rho_{{\rm d},j} / \rho_{\rm g}$")
    ax_eps.set_xlabel(r"$z$")
    ax_eps.set_yscale("log")
    ax_eps.set_ylim(1e-5, 1e-1)
    ax_eps.set_xlim(-range_plot, range_plot)

    ax_v.set_ylabel(r"$\Delta v_{z,j} = v_{z,j} - v_{z,{\rm g}}$, $v_{z,{\rm g}}$ [m/s]")
    ax_v.set_xlabel(r"$z$")
    ax_v.set_xlim(-range_plot, range_plot)
    ax_v.set_yscale("symlog", linthresh=1.0)
    ax_v.set_ylim(-4e3, 4e3)

    handles = [
        Line2D([0], [0], linestyle="none", marker="o", color="0.0", markeredgecolor="none"),
        Line2D([0], [0], linestyle="none", marker="o", color="0.5", markeredgecolor="none"),
        Line2D([0], [0], linestyle="--", color="0.0"),
    ]
    shamrock.matplotlib.add_cmap_legend_entry(
        ax_rho,
        dust_cmap,
        label="dust species",
        extra_handles=handles,
        extra_labels=["gas", "dust sum", "reference"],
        loc="upper right",
        fontsize=8,
    )

    dust_sm = cm.ScalarMappable(cmap=dust_cmap, norm=dust_norm)
    dust_sm.set_array([])
    cbar = fig.colorbar(dust_sm, ax=[ax_rho, ax_eps, ax_v], pad=0.03, shrink=0.95, aspect=40)
    cbar.set_label(r"grain size $s$ [m]")

    os.makedirs(f"{dump_folder}/plots", exist_ok=True)
    plt.savefig(f"{dump_folder}/plots/vert_slice_dens_{ianalysis:04d}.png")
    plt.close()


# %%
# Run simulation
# ------------------------------------------

# relaxation of the gas alone
relax_history = []
for t in np.arange(dt_damp, tinject + 0.5 * dt_damp, dt_damp):
    model.evolve_until(t)
    prof = get_profiles()
    if prof is not None:
        vz_g = np.abs(prof["vz_g"]) / cs
        inner = np.abs(prof["z"]) < reference_zrange * H
        relax_history.append((t, float(np.max(vz_g)), float(np.max(vz_g[inner]))))
        print(
            f"relaxation: t = {t / t_orb:.2f} orbits, max |v_z,g| / cs = {relax_history[-1][1]:.3e}"
            f" (|z| < {reference_zrange} H: {relax_history[-1][2]:.3e})"
        )
    damp_velocities()

# dust injection, at rest, in the relaxed gas
for j in range(ndust):
    model.set_field_value_lambda_f64("rho_dust", make_rho_dust_map(dtg[j]), j)
damp_velocities()

prof = get_profiles()
if prof is not None:
    reference = [
        ReferenceDustySettle(St[j], dtg[j], reference_Nz, prof["z"], prof["rho_g"])
        for j in range(ndust)
    ]

    t, max_vz, max_vz_inner = np.array(relax_history).T
    plt.figure()
    plt.plot(t / t_orb, max_vz, "o-", label="whole box")
    plt.plot(t / t_orb, max_vz_inner, "o-", label=f"$|z| < {reference_zrange} H$")
    plt.legend()
    plt.xlabel("t [orbits]")
    plt.ylabel(r"max $|v_{z,{\rm g}}| / c_s$ before damping")
    plt.yscale("log")
    plt.title("Gas relaxation before the dust injection")
    plt.tight_layout()
    os.makedirs(f"{dump_folder}/plots", exist_ok=True)
    plt.savefig(f"{dump_folder}/plots/relaxation.png")
    plt.show()

# settling, compared to the reference
t_analysis = np.arange(0.0, t_end - tinject + 0.5 * dt_analysis, dt_analysis)
for ianalysis, t in enumerate(t_analysis):
    model.evolve_until(tinject + t)
    analyse_and_plot(ianalysis)

# %%
# Build animation from plot sequence
# ------------------------------------------

if shamrock.sys.world_rank() == 0:
    ani = show_image_sequence(f"{dump_folder}/plots/vert_slice_dens_*.png")
    writer = PillowWriter(fps=15, metadata=dict(artist="Me"), bitrate=1800)
    ani.save("_to_trash/dustysettle_vert_slice_ramses.gif", writer=writer)
    plt.show()

# %%
# Plot dust mass conservation history
# ------------------------------------------

if shamrock.sys.world_rank() == 0:
    t, dust_mass = load_data_from_json("dust_mass.json", "dust_mass")
    _, gas_mass = load_data_from_json("gas_mass.json", "gas_mass")

    plt.figure()
    for j in range(ndust):
        plt.plot(
            t / t_orb,
            dust_mass[:, j] / dust_mass[0, j] - 1,
            color=dust_colors[j],
            label=f"dust {j}, s = {mrn_distribution.grain_size_si[j]:.1e} [m], St = {St[j]:.1e}",
        )
    plt.plot(t / t_orb, gas_mass / gas_mass[0] - 1, color="0.0", linestyle="--", label="gas")
    plt.xlabel("t [orbits]")
    plt.ylabel(r"$\delta M / M_0$")
    plt.yscale("symlog", linthresh=1e-14)
    plt.title("Mass conservation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{dump_folder}/plots/mass_history.png")
    plt.show()

# %%
# Plot L2 error history
# ------------------------------------------

if shamrock.sys.world_rank() == 0:
    t, l2_error = load_data_from_json("l2_error.json", "l2_error")

    plt.figure()
    for j in range(ndust):
        plt.plot(
            t / t_orb,
            l2_error[:, j],
            color=dust_colors[j],
            label=f"dust {j}, s = {mrn_distribution.grain_size_si[j]:.1e} [m], St = {St[j]:.1e}",
        )
    plt.legend()
    plt.xlabel("t [orbits]")
    plt.ylabel(r"L2 error on $\rho_{{\rm d},j} / \rho_{\rm g}$")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(f"{dump_folder}/plots/l2_error.png")
    plt.show()

# %%
# Test result
# ------------------------------------------

if shamrock.sys.world_rank() == 0:
    _, max_vz_gas = load_data_from_json("max_vz_gas.json", "max_vz_gas")

    print("##### Test result #####")
    result = {
        "t": float(t[-1]),
        "l2_error": l2_error[-1].tolist(),
        "dust_mass": (dust_mass[-1] / dust_mass[0] - 1).tolist(),
        "gas_mass": float(gas_mass[-1] / gas_mass[0] - 1),
        # max |v_z| of the gas over cs during the run, and where (in units of H)
        "max_vz_gas_over_cs": float(np.max(max_vz_gas[:, 0])),
        "z_max_vz_gas_over_H": float(max_vz_gas[np.argmax(max_vz_gas[:, 0]), 1]),
        "St": St.tolist(),
        "nz": nz,
    }
    print(result)

    json.dump(result, open(f"{dump_folder}/test_result.json", "w"), indent=4)
