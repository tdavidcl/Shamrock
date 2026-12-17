"""
Dusty SPH disc with COALA coagulation
=====================================

Global dusty disc (monofluid TVA dust, Epstein drag) with the dust size distribution
optionally evolved by the COALA coagulation source term.

This is the global disc setup of the coagulation paper, ported from the
``dust_analysis2`` branch (commit c1893baf, ``examples/sph/run_dustydisc.py``) to main.
The file is not prefixed with ``run_`` so that the documentation build does not run it
(the simulation never stops by itself, ``t_end = inf``).

The run is controlled by three environment variables:

* ``NPART``: number of SPH particles (default ``1e5``),
* ``NDUST``: number of dust bins, ``0`` for a gas only disc (default ``0``),
* ``COALA``: ``True`` to enable the COALA coagulation source term (default ``False``).

Outputs go to ``_to_trash/circular_dustydisc_{NDUST}_{NPART}_M6_coala_{COALA}/``.

Times are counted in T_orb = 89.4 yr, the orbital period at 20 au used by the COALA local box
(``run_dustysettle_coala.py``): light analyses every 0.1 T_orb, plots, profiles and r-z maps
every 2 T_orb, restart checkpoints every 10 min of walltime (``dump/``, purged) and kept
snapshots every 10 T_orb (``snapshots/``, never purged) for post-processing.

Example (from the build directory):
```bash
NPART=1e6 NDUST=20 COALA=True ./shamrock --sycl-cfg 0:0 --smi --loglevel 1 \
    --rscript ../examples/sph/dustydisc_coala.py
```
"""

# sphinx_gallery_multi_image = "single"

import json
import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.lines import Line2D
from shamrock.external import coala
from shamrock.utils.dump import ShamrockDumpHandleHelper
from shamrock.utils.DustMRNDistribution import DustMRNDistribution
from shamrock.utils.numba_helper import maybe_njit
from shamrock.utils.SimulationRunner import SimulationRunner, callback, simulation_setup

import shamrock

shamrock.enable_experimental_features()

# If we use the shamrock executable to run this script instead of the python interpreter,
# we should not initialize the system as the shamrock executable needs to handle specific MPI logic
if not shamrock.sys.is_initialized():
    shamrock.change_loglevel(1)
    shamrock.sys.init("0:0")

# %%
# Use shamrock documentation style for matplotlib
shamrock.matplotlib.set_shamrock_mpl_style()

# %%
# Sim parameters
si = shamrock.UnitSystem()
sicte = shamrock.Constants(si)
codeu = shamrock.UnitSystem(
    unit_time=sicte.year(),  # year
    unit_length=sicte.au(),  # astro unit
    unit_mass=sicte.sol_mass(),
)
ucte = shamrock.Constants(codeu)

codeu_kg_m3 = codeu.get("kg") * codeu.get("m", power=-3)

# CLI Parameters
Npart = int(float(os.environ.get("NPART", "1e5")))
ndust = int(os.environ.get("NDUST", "0"))
use_coala = os.environ.get("COALA", "False") == "True"

if shamrock.sys.world_rank() == 0:
    print("-" * 60)
    print("Simulation parameters:")
    params = [("Npart", Npart), ("ndust", ndust), ("use_coala", use_coala)]
    name_w = max(len(name) for name, _ in params)
    val_w = max(len(str(val)) for _, val in params)
    sep = "+-" + "-" * name_w + "-+-" + "-" * val_w + "-+"
    print(sep)
    print(f"| {'param':<{name_w}} | {'value':<{val_w}} |")
    print(sep)
    for name, val in params:
        print(f"| {name:<{name_w}} | {val!s:<{val_w}} |")
    print(sep)
    print("-" * 60)

# Domain decomposition parameters
scheduler_split_val = int(1.0e7)  # split patches with more than 1e7 particles
scheduler_merge_val = scheduler_split_val // 16

# Sink parameters
center_mass = 1.0
center_racc = 8.0  # au

# Analysis and dump frequencies, on the clock of the COALA local box
# (examples/sph/run_dustysettle_coala.py, #2851): the orbital period at R0 = 20 au (89.4 yr).
# The dust is injected at t = 0 here, so these times are also times since the injection.
t_orb_local_box = 2 * np.pi * np.sqrt(20.0**3 / (ucte.G() * center_mass))
dt_stop_fast = 0.1 * t_orb_local_box  # light analyses (histories, Sigma_j(r))
fast_plot_every = 10  # redraw the history plots every 10 fast analyses (1 T_orb)
dt_stop = 2 * t_orb_local_box  # everything else (images, profiles, r-z maps)
dt_snapshot = 10 * t_orb_local_box  # kept dumps, to make new plots after the run

# Disc parameters
disc = shamrock.utils.disc_setup.StandardDisc(
    units=codeu,
    center_mass=center_mass,
    disc_mass=0.05,  # sol mass
    rin=10.0,  # au
    rout=150.0,  # au
    H_r_0=0.1,
    q=0.5,
    p=3.0 / 2.0,
    r0=10.0,
    rotation="subkeplerian_3d",
    inner_tapering=True,
)

# Viscosity parameter
alpha_AV = 1.0e-3 / 0.08
alpha_u = 1.0
beta_AV = 2.0

# Dust parameters
kernel = "M6"
gamma = 1.4
t_inject = 0.0

if ndust > 0:
    mrn_pow = 3.5
    mrn_cutoff_si = 250e-9  # would be 250e-9 normally

    epsilon_base = 0.01

    rho_grains_si_edges = np.array([2.3 * 1000 for _ in range(ndust + 1)])  # 2.3 g.cm^-3
    grain_size_si_edges = np.logspace(-9, -2, ndust + 1)  # 10um -> 1mm

    mrn_distribution = DustMRNDistribution(
        codeu, mrn_pow, mrn_cutoff_si, grain_size_si_edges, rho_grains_si_edges
    )

if ndust > 0 and use_coala is True:
    # "poor man" fragmentation: pairs of bins with |dv_ij| above this do not coagulate.
    # 1e6 m/s is never reached in the disc, so this is effectively disabled.
    # (this argument was called dv_max on the dust_analysis2 branch)
    vfrag_threshold = 1000000 * codeu.get("m") / codeu.get("s")
    Q = 5
    # COALA dust density floor, same as examples/sph/run_dustysettle_coala.py (#2851).
    # The 1e6/1e7 cluster runs (dust_analysis2, c1893baf) used 1e-17 in code units
    # (sol_mass / au^3), i.e. ~5.9e-21 kg/m^3.
    rhodust_eps_si = 1e-23  # [kg/m^3]
    rhodust_eps = rhodust_eps_si * codeu.get("kg") * codeu.get("m") ** -3
    # Not on dust_analysis2: main integrates the COALA source term on s_j implicitly over
    # dt_eff = max(dt, tau_frac * rhodust_eps / |S|). 10 is main's default.
    tau_frac = 10.0
    K0_multiplier = 1

# Integrator parameters
C_cour = 0.1
C_force = 0.1

sim_folder = f"_to_trash/circular_dustydisc_{ndust}_{Npart}_{kernel}_coala_{use_coala}/"

dump_folder = sim_folder + "dump/"
analysis_folder = sim_folder + "analysis/"
plot_folder = analysis_folder + "plots/"

dump_prefix = dump_folder + "dump_"

# dumps kept for post-processing, separate from the (purged) restart checkpoints
snapshot_folder = sim_folder + "snapshots/"
snapshot_prefix = snapshot_folder + "snapshot_"

# %%
# Create the dump directory if it does not exist
if shamrock.sys.world_rank() == 0:
    os.makedirs(sim_folder, exist_ok=True)
    os.makedirs(dump_folder, exist_ok=True)
    os.makedirs(snapshot_folder, exist_ok=True)
    os.makedirs(analysis_folder, exist_ok=True)
    os.makedirs(plot_folder, exist_ok=True)

# %%
# Utility functions and quantities deduced from the base one

# Deduced quantities

bsize = disc.rout * 2
bmin = (-bsize, -bsize, -bsize)
bmax = (bsize, bsize, bsize)
profiles = disc.get_profiles()

if ndust > 0:
    grain_size = mrn_distribution.grain_size
    grain_size_si = mrn_distribution.grain_size_si
    rho_grains = mrn_distribution.rho_grains
    massgrid_edges = mrn_distribution.massgrid_edges
    mrn_weight = mrn_distribution.mrn_weight


if ndust > 0 and use_coala is True:
    K0 = np.pi * ((4.0 / 3.0) * np.pi * mrn_distribution.rho_grains[0]) ** (-2.0 / 3.0)
    K0 *= K0_multiplier
    print(f"K0 = {K0}")

    tabflux_coag = coala.coala_precalc_tabflux_coag(K0, ndust, Q, mrn_distribution.massgrid_edges)

# %%
# Start the context
# The context holds the data of the code
# We then init the layout of the field (e.g. the list of fields used by the solver)

ctx = shamrock.Context()
ctx.pdata_layout_new()

# %%
# Attach a SPH model to the context

model = shamrock.get_Model_SPH(context=ctx, vector_type="f64_3", sph_kernel=kernel)


def compute_sj_new_j(patchdata, j):
    pmass = model.get_particle_mass()

    hpart = patchdata["hpart"]
    rho = pmass * (model.get_hfact() / np.array(hpart)) ** 3

    epsilon_target = epsilon_base * mrn_weight[j]
    s = np.sqrt(rho * epsilon_target)

    return s


def setup_model():
    global disc_mass

    # Generate the default config
    cfg = model.gen_default_config()
    # cfg.set_artif_viscosity_ConstantDisc(alpha_u=alpha_u, alpha_AV=alpha_AV, beta_AV=beta_AV)

    cfg.set_artif_viscosity_VaryingCD10(
        alpha_min=0.0, alpha_max=1, sigma_decay=0.1, alpha_u=1, beta_AV=2
    )

    cfg.set_eos_locally_isothermalLP07(cs0=disc.cs0(), q=disc.q, r0=disc.r0)

    if ndust > 0:
        cfg.set_dust_mode_monofluid_tva(
            nvar=ndust, cfl_density_threshold=1e-22 * codeu_kg_m3, clamp_dust_frac=0.95
        )
        cfg.set_dust_drag_epstein(gamma, grain_size, rho_grains)
        if use_coala:
            cfg.set_dust_evol_coala_coag(
                rhodust_eps=rhodust_eps,
                vfrag_threshold=vfrag_threshold,
                massgrid=massgrid_edges,
                tabflux_coag=tabflux_coag,
                tau_frac=tau_frac,
            )

    cfg.add_kill_sphere(center=(0, 0, 0), radius=bsize)  # kill particles outside the simulation box

    cfg.set_units(codeu)
    cfg.set_particle_mass(disc.part_mass(Npart))
    # Set the CFL
    cfg.set_cfl_cour(C_cour)
    cfg.set_cfl_force(C_force)
    cfg.set_show_cfl_detail(True)

    # On a chaotic disc, we disable to two stage search to avoid giant leaves
    cfg.set_tree_reduction_level(6)
    cfg.set_two_stage_search(False)
    cfg.set_smoothing_length_density_based_neigh_lim(500)

    cfg.set_save_dt_to_fields(True)

    # Set the solver config to be the one stored in cfg
    model.set_solver_config(cfg)

    # Print the solver config
    model.get_current_config().print_status()

    # Init the scheduler & fields
    model.init_scheduler(scheduler_split_val, scheduler_merge_val)

    # Set the simulation box size
    model.resize_simulation_box(bmin, bmax)

    # Create the setup

    setup = model.get_setup()
    gen_disc = disc.make_generator(setup, Npart, random_seed=666)

    # Print the dot graph of the setup
    if shamrock.sys.world_rank() == 0:
        print(gen_disc.get_dot())

    # Apply the setup
    setup.apply_setup(gen_disc)

    # correct the momentum and barycenter of the disc to 0
    analysis_momentum = shamrock.model_sph.analysisTotalMomentum(model=model)
    total_momentum = analysis_momentum.get_total_momentum()

    if shamrock.sys.world_rank() == 0:
        print(f"disc momentum = {total_momentum}")

    model.apply_momentum_offset((-total_momentum[0], -total_momentum[1], -total_momentum[2]))

    # Correct the barycenter before adding the sink
    analysis_barycenter = shamrock.model_sph.analysisBarycenter(model=model)
    barycenter, disc_mass = analysis_barycenter.get_barycenter()

    if shamrock.sys.world_rank() == 0:
        print(f"disc barycenter = {barycenter}")

    model.apply_position_offset((-barycenter[0], -barycenter[1], -barycenter[2]))

    total_momentum = shamrock.model_sph.analysisTotalMomentum(model=model).get_total_momentum()

    if shamrock.sys.world_rank() == 0:
        print(f"disc momentum after correction = {total_momentum}")

    barycenter, disc_mass = shamrock.model_sph.analysisBarycenter(model=model).get_barycenter()

    if shamrock.sys.world_rank() == 0:
        print(f"disc barycenter after correction = {barycenter}")

    if not np.allclose(total_momentum, 0.0):
        raise RuntimeError("disc momentum is not 0")
    if not np.allclose(barycenter, 0.0):
        raise RuntimeError("disc barycenter is not 0")

    # now that the barycenter & momentum are 0, we can add the sink
    model.add_sink(center_mass, (0, 0, 0), (0, 0, 0), center_racc)

    # Run a single step to init the integrator and smoothing length of the particles
    # Here the htolerance is the maximum factor of evolution of the smoothing length in each
    # Smoothing length iterations, increasing it affect the performance negatively but increase the
    # convergence rate of the smoothing length
    # this is why we increase it temporely to 1.3 before lowering it back to 1.1 (default value)
    # Note that both ``change_htolerances`` can be removed and it will work the same but would converge
    # more slowly at the first timestep

    model.change_htolerances(coarse=1.3, fine=1.1)
    model.timestep()
    model.change_htolerances(coarse=1.1, fine=1.1)


# %%
# Prepare the simulation class


class Simulation(SimulationRunner):
    # Use the global vars defined at the top of the file
    t_end = np.inf
    dump_prefix = dump_prefix

    analysis_modules = []
    analysis_modules_fast = []

    @callback(at_tsim=[t_inject])
    def inject_dust(self, _):
        for k in range(ndust):

            def compute_sj_new(patchdata):
                return compute_sj_new_j(patchdata, k)

            self.model.overwrite_field_value_f64("s_j", compute_sj_new, k)

        self.model.set_dt(0.0)  # to help the corrector on next step after adding dust

    def ana_module_run(self, a, ianalysis, do_plot=True):
        a.analysis_save(ianalysis)

        if not do_plot:
            return

        if hasattr(a, "make_plot"):
            a.make_plot(
                ianalysis,
                **a.render_args,
            )

        if hasattr(a, "plot_perf_history"):
            a.plot_perf_history(close_plots=True)

        if hasattr(a, "plot_history"):
            a.plot_history(close_plots=True)

    @callback(tsim_interval=dt_stop)  # Do the analysis every dt_stop
    def analysis(self, ianalysis):
        for a in self.analysis_modules:
            self.ana_module_run(a, ianalysis)

    @callback(tsim_interval=dt_stop_fast)  # Do the fast analysis every dt_stop_fast
    def analysis_fast(self, ianalysis):
        # the history plots reread every record, so redraw them only every few records
        do_plot = ianalysis % fast_plot_every == 0
        for a in self.analysis_modules_fast:
            self.ana_module_run(a, ianalysis, do_plot=do_plot)

    @callback(tsim_interval=dt_snapshot)  # Keep a dump every dt_snapshot for post-processing
    def snapshot(self, isnapshot):
        if not hasattr(self, "snapshot_helper"):
            self.snapshot_helper = ShamrockDumpHandleHelper(
                self.model, snapshot_prefix, metadata=True
            )

        # same metadata as the checkpoints, so that a run can also restart from a snapshot
        metadata = {
            "cur_t": self.cur_t,
            "cur_iter_count": self.cur_iter_count,
        }
        for ic, c in enumerate(self._callbacks):
            metadata[c.name] = self._callbacks_state[ic].to_dict()

        self.snapshot_helper.write_dump(isnapshot, metadata=metadata)

    @callback(walltime_interval=60 * 10)  # Checkpoint the simulation every 10 minutes
    def checkpoint(self, icheckpoint):
        self.do_checkpoint(icheckpoint, purge_old_dumps=True, keep_first=1, keep_last=3)

    @simulation_setup
    def setup(self):
        setup_model()


sim = Simulation(model)


from shamrock.utils.analysis import (
    AnalysisHelper,
    ColumnParticleCount,
    MassAnalysis,
    PerfHistory,
    SliceDtPart,
    StandardPlotHelper,
)

# %%
# Dust fields
#
# On dust_analysis2 these lived in ``shamrock.utils.analysis.compute_field_dust``, which is not
# on main. Each ``*_getter`` returns the per-patch custom getter, and each ``compute_*`` wraps it
# into a field with ``model.compute_field``. The renders below pass the getter itself
# (``"custom"`` field + ``custom_getter``), because main's ``StandardPlotHelper`` only accepts a
# field name, not a precomputed field.


def _dust_cfg(model):
    cfg_json = model.get_current_config().to_json()
    ndust = cfg_json["dust_config"]["mode"]["ndust"]
    drag_mode = cfg_json["dust_config"]["drag_mode"]
    return ndust, drag_mode


def rho_dj_getter(model, j):
    ndust, _ = _dust_cfg(model)

    if not j < ndust:
        raise ValueError(f"dust bin index j={j} is out of range, expected j < ndust={ndust}")

    def int_getter(size: int, dic_out: dict, ndust: int = ndust, jdust=j) -> np.array:
        s = dic_out["s_j"].reshape(-1, ndust)
        return s[:, jdust] ** 2  # rho dust

    return maybe_njit(int_getter)


def rho_d_getter(model):
    ndust, _ = _dust_cfg(model)

    def int_getter(size: int, dic_out: dict, ndust: int = ndust) -> np.array:
        s = dic_out["s_j"].reshape(-1, ndust)
        return np.sum(s**2, axis=-1)  # rho dust

    return maybe_njit(int_getter)


def rho_g_getter(model):
    ndust, _ = _dust_cfg(model)

    hfact = model.get_hfact()
    pmass = model.get_particle_mass()

    def int_getter(
        size: int, dic_out: dict, ndust: int = ndust, hfact=hfact, pmass=pmass
    ) -> np.array:
        s = dic_out["s_j"].reshape(-1, ndust)

        rho = pmass * (hfact / dic_out["hpart"]) ** 3
        rho_dust = np.sum(s**2, axis=-1)  # rho dust

        return rho - rho_dust

    return maybe_njit(int_getter)


def s_mean_getter(model):
    ndust, drag_mode = _dust_cfg(model)
    grain_size = np.asarray(drag_mode["grains_sizes"])

    def int_getter(
        size: int,
        dic_out: dict,
        ndust: int = ndust,
        grain_size: np.ndarray = grain_size,
    ) -> np.array:
        s_j = dic_out["s_j"].reshape(-1, ndust)

        rho_d = s_j**2

        rho_d_integ = np.sum(rho_d, axis=1)
        rho_d_s_integ = np.sum(rho_d * grain_size, axis=1)

        s_mean = rho_d_s_integ / rho_d_integ
        return s_mean

    return maybe_njit(int_getter)


def dlog_s_mean_dt_getter(model):
    ndust, drag_mode = _dust_cfg(model)
    grain_size = np.asarray(drag_mode["grains_sizes"])

    def int_getter(
        size: int,
        dic_out: dict,
        ndust: int = ndust,
        grain_size: np.ndarray = grain_size,
    ) -> np.array:
        s_j = dic_out["s_j"].reshape(-1, ndust)
        ds_j_dt = dic_out["ds_j_dt"].reshape(-1, ndust)

        rho_d = s_j**2
        drhod_dt = 2 * s_j * ds_j_dt

        rho_d_integ = np.sum(rho_d, axis=1)
        drhod_dt_integ = np.sum(drhod_dt, axis=1)

        rho_d_s_integ = np.sum(rho_d * grain_size, axis=1)
        drho_d_s_dt_integ = np.sum(drhod_dt * grain_size, axis=1)

        s_mean = rho_d_s_integ / rho_d_integ
        ds_mean_dt = (
            drho_d_s_dt_integ * rho_d_integ - drhod_dt_integ * rho_d_s_integ
        ) / rho_d_integ**2

        return ds_mean_dt / s_mean

    return maybe_njit(int_getter)


def effective_dust_col_speed_getter(model):
    ndust, _ = _dust_cfg(model)

    def int_getter(
        size: int,
        dic_out: dict,
        ndust: int = ndust,
    ) -> np.array:
        s_j = dic_out["s_j"].reshape(-1, ndust)

        delta_v = dic_out["delta_v"].reshape(-1, ndust, 3)
        rho_d = s_j**2

        Npart = rho_d.shape[0]

        # sum_i sum_j rho_i * rho_j == (sum_i rho_i)**2
        denom = np.sum(rho_d, axis=1) ** 2

        # sum_i sum_j rho_i * rho_j * |dv_i - dv_j|, accumulated pair by pair
        # over the (small) ndust axis instead of materializing a
        # (Npart, ndust, ndust) array. dv_ii == 0 and dv_ij == dv_ji, so only
        # the i<j pairs are needed, each counted twice.
        numer = np.zeros(Npart)
        for i in range(ndust):
            for j in range(i + 1, ndust):
                dv_ij = np.linalg.norm(delta_v[:, i, :] - delta_v[:, j, :], axis=-1)
                numer += 2 * rho_d[:, i] * rho_d[:, j] * dv_ij

        return numer / denom

    return maybe_njit(int_getter)


def compute_rho_dj(model, j):
    return model.compute_field("custom", "f64", rho_dj_getter(model, j))


def compute_rho_d(model):
    return model.compute_field("custom", "f64", rho_d_getter(model))


def compute_rho_g(model):
    return model.compute_field("custom", "f64", rho_g_getter(model))


def slice_render_custom(helper, getter, do_normalization, min_normalization):
    return helper.slice_render(
        "custom",
        "f64",
        do_normalization=do_normalization,
        min_normalization=min_normalization,
        custom_getter=getter,
    )


perf_analysis = PerfHistory(model, analysis_folder, "perf_history")
sim.analysis_modules_fast.append(perf_analysis)

mass_analysis = MassAnalysis(model, analysis_folder, "mass_history")
sim.analysis_modules_fast.append(mass_analysis)


# %%
# Dust mass history, including the dust accreted by the sinks (from the dustydisc of #1947)


class DustMassAnalysis:
    def __init__(self, model, analysis_folder, analysis_prefix):
        self.model = model
        self.analysis_helper = AnalysisHelper(analysis_folder, analysis_prefix)
        self.analysis = shamrock.model_sph.analysisDustMass(model=model)
        self.render_args = {}

    def analysis_save(self, ianalysis):
        dust_mass = self.analysis.get_dust_mass()

        # before the dust injection all the dust masses are zero, store nans instead
        if np.max(dust_mass) == 0:
            dust_mass = [np.nan for _ in range(ndust)]

        # mass of the sinks and dust mass accreted by the sinks (summed over all sinks)
        sinks = self.model.get_sinks()
        sink_mass = float(sum(s["mass"] for s in sinks))
        sink_dust_mass = np.zeros(ndust)
        for s in sinks:
            if "accreted_dust_mass" in s:
                sink_dust_mass += np.array(s["accreted_dust_mass"])

        self.analysis_helper.analysis_save(
            ianalysis,
            {
                "time": self.model.get_time(),
                "dust_mass": dust_mass,
                "sink_mass": sink_mass,
                "sink_dust_mass": sink_dust_mass,
            },
        )

    def plot_history(self, close_plots=True):
        if shamrock.sys.world_rank() != 0:
            return

        t = []
        dust_mass = []
        sink_mass = []
        sink_dust_mass = []
        for ianalysis in self.analysis_helper.get_list_analysis_id():
            ld = self.analysis_helper.load_analysis(ianalysis).item()
            t.append(ld["time"])
            dust_mass.append(ld["dust_mass"])
            sink_mass.append(ld.get("sink_mass", np.nan))
            sink_dust_mass.append(ld.get("sink_dust_mass", [np.nan] * ndust))

        t = np.array(t)
        dust_mass = np.array(dust_mass, dtype=float)
        sink_mass = np.array(sink_mass, dtype=float)
        sink_dust_mass = np.array(sink_dust_mass, dtype=float)

        if np.all(np.isnan(dust_mass[:, 0])):
            return  # no dust yet

        # first record after the dust injection
        iinject = np.argmax(~np.isnan(dust_mass)[:, 0])
        t = t - t[iinject]

        # dust in the disc + dust accreted by the sinks (missing sink records count as 0)
        dust_mass_with_sinks = dust_mass + np.nan_to_num(sink_dust_mass, nan=0.0)

        total_dust_mass = np.sum(dust_mass_with_sinks, axis=1)
        total_dust_mass_0 = total_dust_mass[iinject]

        # The bins above the MRN cutoff start empty (and coagulation moves mass between bins),
        # so the per bin change is normalised by the total initial dust mass, not by the bin's own.
        plt.figure(dpi=250)
        for k in range(ndust):
            mh = dust_mass_with_sinks[:, k]
            plt.plot(
                t,
                (mh - mh[iinject]) / total_dust_mass_0,
                label=f"dust {k}, s = {mrn_distribution.grain_size_si[k]:.1e} [m]",
            )

        plt.plot(
            t,
            (total_dust_mass / total_dust_mass_0) - 1,
            color="grey",
            label="total dust mass",
            linestyle="--",
        )

        plt.xlabel("t - t_inject [yr]")
        plt.ylabel("$\\delta M_{dust} / M_{dust,tot,0}$")
        plt.yscale("symlog", linthresh=1e-8)
        plt.title("Dust mass conservation (disc + accreted by sinks)")
        plt.legend(fontsize=5)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_folder, "dust_mass_history.png"))
        plt.close()

        for k in range(ndust):
            plt.figure(dpi=250)
            plt.plot(t, dust_mass[:, k])
            plt.xlabel("t - t_inject [yr]")
            plt.ylabel(f"$M_{{dust,{k}}}$ [M_sol]")
            plt.title(f"s = {mrn_distribution.grain_size_si[k]:.1e} [m]")
            plt.tight_layout()
            plt.savefig(os.path.join(plot_folder, f"dust_history_dust_{k}.png"))
            plt.close()

        # dust mass accreted by the sinks
        plt.figure(dpi=250)
        for k in range(ndust):
            plt.plot(
                t,
                sink_dust_mass[:, k],
                label=f"dust {k}, s = {mrn_distribution.grain_size_si[k]:.1e} [m]",
            )
        plt.plot(
            t,
            np.sum(sink_dust_mass, axis=1),
            color="grey",
            label="total dust mass",
            linestyle="--",
        )
        plt.xlabel("t - t_inject [yr]")
        plt.ylabel("$M_{dust,sink}$ [M_sol]")
        plt.yscale("log")
        plt.title("Dust mass accreted by the sinks")
        plt.legend(fontsize=5)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_folder, "sink_dust_mass_history.png"))
        plt.close()


if ndust > 0:
    dust_mass_analysis = DustMassAnalysis(model, analysis_folder, "dust_mass")
    sim.analysis_modules_fast.append(dust_mass_analysis)


# %%
# History of the CFL timestep of every condition (from the dustydisc of #1947)


class CFLHistoryAnalysis:
    # Plot labels for the CFL edge names (unlisted names are shown as-is)
    labels = {
        "cfl_dt": "$\\Delta t_{\\rm all}$",
        "cfl_dt_courant": "$\\Delta t_{\\rm cour}$",
        "cfl_dt_force": "$\\Delta t_{\\rm force}$",
        "cfl_dt_dust1_fluid": "$\\Delta t_{\\rm 1-fluid}$",
        "cfl_dt_dust_drift": "$\\Delta t_{\\rm drift}$",
    }

    def __init__(self, model, analysis_folder, analysis_prefix):
        self.model = model
        self.analysis_helper = AnalysisHelper(analysis_folder, analysis_prefix)
        self.render_args = {}

    def analysis_save(self, ianalysis):
        self.analysis_helper.analysis_save(
            ianalysis,
            {"time": self.model.get_time(), "cfl_dts": dict(self.model.get_last_cfl_dts())},
        )

    def plot_history(self, close_plots=True):
        if shamrock.sys.world_rank() != 0:
            return

        ids = self.analysis_helper.get_list_analysis_id()

        t = []
        cfl_dts = {}
        for i, ianalysis in enumerate(ids):
            ld = self.analysis_helper.load_analysis(ianalysis).item()
            t.append(ld["time"])
            for name, value in ld["cfl_dts"].items():
                cfl_dts.setdefault(name, [np.nan] * i).append(value)
            # pad conditions missing from this record
            for values in cfl_dts.values():
                if len(values) < len(t):
                    values.append(np.nan)

        t = np.array(t)

        plt.figure(dpi=250)
        for name in sorted(cfl_dts):
            values = np.array(cfl_dts[name], dtype=float)
            # hide unset (0 before the first step) and "no constraint" (f64_max) values
            values[(values <= 0) | (values > 1e300) | ~np.isfinite(values)] = np.nan
            if np.all(np.isnan(values)):
                continue
            plt.plot(
                t,
                values,
                label=self.labels.get(name, name),
                color="black" if name == "cfl_dt" else None,
                linestyle="--" if name == "cfl_dt" else "-",
            )

        plt.xlabel("t [yr]")
        plt.ylabel("$\\Delta t$ [yr]")
        plt.yscale("log")
        plt.title("CFL timesteps")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plot_folder, "cfl_history.png"))
        plt.close()


cfl_history_analysis = CFLHistoryAnalysis(model, analysis_folder, "cfl_history")
sim.analysis_modules_fast.append(cfl_history_analysis)


def ColumnAverageDustSizePlot(
    model,
    ext_r,
    nx,
    ny,
    ex,
    ey,
    center,
    analysis_folder,
    analysis_prefix,
):
    def compute_s_mean_integ(helper):
        return helper.column_average_render(
            "custom", "f64", custom_getter=s_mean_getter(helper.model)
        )

    return StandardPlotHelper(
        model,
        ext_r,
        nx,
        ny,
        ex,
        ey,
        center,
        analysis_folder,
        analysis_prefix,
        compute_function=compute_s_mean_integ,
    )


def SliceDustSizePlot(
    model,
    ext_r,
    nx,
    ny,
    ex,
    ey,
    center,
    analysis_folder,
    analysis_prefix,
    do_normalization=True,
    min_normalization=1e-9,
):
    def compute_s_mean_slice(helper):
        return slice_render_custom(
            helper,
            s_mean_getter(helper.model),
            do_normalization=do_normalization,
            min_normalization=min_normalization,
        )

    return StandardPlotHelper(
        model,
        ext_r,
        nx,
        ny,
        ex,
        ey,
        center,
        analysis_folder,
        analysis_prefix,
        compute_function=compute_s_mean_slice,
    )


def SliceDVeffPlot(
    model,
    ext_r,
    nx,
    ny,
    ex,
    ey,
    center,
    analysis_folder,
    analysis_prefix,
    do_normalization=True,
    min_normalization=1e-9,
):
    def compute_s_mean_slice(helper):
        return slice_render_custom(
            helper,
            effective_dust_col_speed_getter(helper.model),
            do_normalization=do_normalization,
            min_normalization=min_normalization,
        )

    return StandardPlotHelper(
        model,
        ext_r,
        nx,
        ny,
        ex,
        ey,
        center,
        analysis_folder,
        analysis_prefix,
        compute_function=compute_s_mean_slice,
    )


def SliceDustEvolSizePlot(
    model,
    ext_r,
    nx,
    ny,
    ex,
    ey,
    center,
    analysis_folder,
    analysis_prefix,
    do_normalization=True,
    min_normalization=1e-9,
):
    def compute_dlog_s_dt_mean_slice(helper):
        return slice_render_custom(
            helper,
            dlog_s_mean_dt_getter(helper.model),
            do_normalization=do_normalization,
            min_normalization=min_normalization,
        )

    return StandardPlotHelper(
        model,
        ext_r,
        nx,
        ny,
        ex,
        ey,
        center,
        analysis_folder,
        analysis_prefix,
        compute_function=compute_dlog_s_dt_mean_slice,
    )


def SliceRhoGasPlot(
    model,
    ext_r,
    nx,
    ny,
    ex,
    ey,
    center,
    analysis_folder,
    analysis_prefix,
    do_normalization=True,
    min_normalization=1e-9,
):
    def compute_rho_g_slice(helper):
        return slice_render_custom(
            helper,
            rho_g_getter(helper.model),
            do_normalization=do_normalization,
            min_normalization=min_normalization,
        )

    return StandardPlotHelper(
        model,
        ext_r,
        nx,
        ny,
        ex,
        ey,
        center,
        analysis_folder,
        analysis_prefix,
        compute_function=compute_rho_g_slice,
    )


def SliceRhoDustPlot(
    model,
    ext_r,
    nx,
    ny,
    ex,
    ey,
    center,
    analysis_folder,
    analysis_prefix,
    do_normalization=True,
    min_normalization=1e-9,
):
    def compute_rho_d_slice(helper):
        return slice_render_custom(
            helper,
            rho_d_getter(helper.model),
            do_normalization=do_normalization,
            min_normalization=min_normalization,
        )

    return StandardPlotHelper(
        model,
        ext_r,
        nx,
        ny,
        ex,
        ey,
        center,
        analysis_folder,
        analysis_prefix,
        compute_function=compute_rho_d_slice,
    )


def SliceRhoDustSpeciePlot(
    model,
    ext_r,
    nx,
    ny,
    ex,
    ey,
    center,
    analysis_folder,
    analysis_prefix,
    jdust,
    do_normalization=True,
    min_normalization=1e-9,
):
    def compute_rho_dj_slice(helper):
        return slice_render_custom(
            helper,
            rho_dj_getter(helper.model, helper.jdust),
            do_normalization=do_normalization,
            min_normalization=min_normalization,
        )

    tmp = StandardPlotHelper(
        model,
        ext_r,
        nx,
        ny,
        ex,
        ey,
        center,
        analysis_folder,
        analysis_prefix,
        compute_function=compute_rho_dj_slice,
    )
    tmp.jdust = jdust
    return tmp


def SliceAlphaAVPlot(
    model,
    ext_r,
    nx,
    ny,
    ex,
    ey,
    center,
    analysis_folder,
    analysis_prefix,
    do_normalization=True,
    min_normalization=1e-9,
):
    def compute_alpha_av_slice(helper):
        return helper.slice_render(
            "alpha_AV",
            "f64",
            do_normalization=do_normalization,
            min_normalization=min_normalization,
        )

    return StandardPlotHelper(
        model,
        ext_r,
        nx,
        ny,
        ex,
        ey,
        center,
        analysis_folder,
        analysis_prefix,
        compute_function=compute_alpha_av_slice,
    )


def vz_cs_getter(model):

    def int_getter(size: int, dic_out: dict) -> np.array:
        return dic_out["vxyz"][:, 2] / dic_out["soundspeed"]

    return maybe_njit(int_getter)


def delta_vtheta_cs_getter(model):

    vel_profile_jit = maybe_njit(profiles.vtheta_kepler)

    def internal(
        size: int, x: np.array, y: np.array, vx: np.array, vy: np.array, vz: np.array
    ) -> np.array:
        r = np.sqrt(x**2 + y**2)
        r_safe = r + 1e-9
        v_theta = (-y * vx + x * vy) / r_safe
        v_relative = v_theta - vel_profile_jit(r)
        return v_relative

    def int_getter(size: int, dic_out: dict) -> np.array:
        return (
            internal(
                size,
                dic_out["xyz"][:, 0],
                dic_out["xyz"][:, 1],
                dic_out["vxyz"][:, 0],
                dic_out["vxyz"][:, 1],
                dic_out["vxyz"][:, 2],
            )
            / dic_out["soundspeed"]
        )

    return maybe_njit(int_getter)


def angular_momt_getter(model, Lprojection=(0.0, 0.0, 1.0)):

    pmass = model.get_particle_mass()
    hfact = model.get_hfact()

    vel_profile_jit = maybe_njit(profiles.vtheta_kepler)

    def internal(
        x: np.array,
        y: np.array,
        z: np.array,
        vx: np.array,
        vy: np.array,
        vz: np.array,
        hpart: np.array,
        cs: np.array,
    ) -> np.array:
        rho = pmass * (hfact / hpart) ** 3
        P = cs**2 * rho  # TODO: use true pressure

        r = np.sqrt(x**2 + y**2)
        r_safe = r + 1e-9
        v_r = (x * vx + y * vy) / r_safe
        v_theta = (-y * vx + x * vy) / r_safe

        delta_vtheta = v_theta - vel_profile_jit(r)
        alpha = rho * v_r * delta_vtheta / P

        return alpha

    internal = maybe_njit(internal)

    def int_getter(size: int, dic_out: dict) -> np.array:
        return internal(
            dic_out["xyz"][:, 0],
            dic_out["xyz"][:, 1],
            dic_out["xyz"][:, 2],
            dic_out["vxyz"][:, 0],
            dic_out["vxyz"][:, 1],
            dic_out["vxyz"][:, 2],
            dic_out["hpart"],
            dic_out["soundspeed"],
        )

    return maybe_njit(int_getter)


def SliceVzCs(
    model,
    ext_r,
    nx,
    ny,
    ex,
    ey,
    center,
    analysis_folder,
    analysis_prefix,
    do_normalization=True,
    min_normalization=1e-9,
):
    def compute_alpha_av_slice(helper):
        return slice_render_custom(
            helper,
            vz_cs_getter(helper.model),
            do_normalization=do_normalization,
            min_normalization=min_normalization,
        )

    return StandardPlotHelper(
        model,
        ext_r,
        nx,
        ny,
        ex,
        ey,
        center,
        analysis_folder,
        analysis_prefix,
        compute_function=compute_alpha_av_slice,
    )


def SliceDVthetaCs(
    model,
    ext_r,
    nx,
    ny,
    ex,
    ey,
    center,
    analysis_folder,
    analysis_prefix,
    do_normalization=True,
    min_normalization=1e-9,
):
    def compute_dvtheta_cs_slice(helper):
        return slice_render_custom(
            helper,
            delta_vtheta_cs_getter(helper.model),
            do_normalization=do_normalization,
            min_normalization=min_normalization,
        )

    return StandardPlotHelper(
        model,
        ext_r,
        nx,
        ny,
        ex,
        ey,
        center,
        analysis_folder,
        analysis_prefix,
        compute_function=compute_dvtheta_cs_slice,
    )


def SliceAlphaTransport(
    model,
    ext_r,
    nx,
    ny,
    ex,
    ey,
    center,
    analysis_folder,
    analysis_prefix,
    do_normalization=True,
    min_normalization=1e-9,
):
    def compute_alpha_momt(helper):
        return slice_render_custom(
            helper,
            angular_momt_getter(helper.model),
            do_normalization=do_normalization,
            min_normalization=min_normalization,
        )

    return StandardPlotHelper(
        model,
        ext_r,
        nx,
        ny,
        ex,
        ey,
        center,
        analysis_folder,
        analysis_prefix,
        compute_function=compute_alpha_momt,
    )


face_on_render_kwargs = {
    "x_unit": "au",
    "y_unit": "au",
    "time_unit": "year",
    "x_label": "x",
    "y_label": "y",
}

slice_params = {
    "ext_r": disc.rout * 0.6 / (16.0 / 9.0),  # aspect ratio of 16:9
    "nx": 1920,
    "ny": 1080,
    "ex": (1, 0, 0),
    "ey": (0, 0, 1),
    "center": ((disc.rin + disc.rout) / 2, 0, 0),
}

sink_params = {
    "sink_scale_factor": 1,
    "sink_color": "green",
    "sink_linewidth": 1,
    "sink_fill": False,
}

max_rho_plot = 1e-9
min_rho_plot = 1e-16

if ndust > 0:
    col_smean_plot = ColumnAverageDustSizePlot(
        model,
        ext_r=disc.rout * 1.5,
        nx=1024,
        ny=1024,
        ex=(1, 0, 0),
        ey=(0, 1, 0),
        center=(0, 0, 0),
        analysis_folder=analysis_folder,
        analysis_prefix="s_mean_column/plot",
    )
    col_smean_plot.render_args = {
        **face_on_render_kwargs,
        "field_unit": "m",
        "field_label": "$\\langle s \\rangle$",
        "vmin": mrn_distribution.grain_size_si.min(),
        "vmax": mrn_distribution.grain_size_si.max(),
        "contour_list": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
        "norm": "log",
    }

    sim.analysis_modules.append(col_smean_plot)

    slice_smean_plot = SliceDustSizePlot(
        model,
        **slice_params,
        analysis_folder=analysis_folder,
        analysis_prefix="s_mean_slice/plot",
    )

    slice_smean_plot.render_args = {
        **face_on_render_kwargs,
        "field_unit": "m",
        "field_label": "$\\langle s \\rangle$",
        "vmin": mrn_distribution.grain_size_si.min(),
        "vmax": mrn_distribution.grain_size_si.max(),
        "contour_list": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
        "norm": "log",
    }

    sim.analysis_modules.append(slice_smean_plot)

    slice_dveff = SliceDVeffPlot(
        model,
        **slice_params,
        analysis_folder=analysis_folder,
        analysis_prefix="delta_v_eff/plot",
    )

    slice_dveff.render_args = {
        **face_on_render_kwargs,
        "field_unit": "m.s^-1",
        "field_label": "$v_{\\rm eff}$",
        "vmin": 1e-4,
        "vmax": 1000,
        "contour_list": [1e-4, 1e-3, 1e-2, 1e-1, 1e-0, 10, 100],
        "norm": "log",
    }

    sim.analysis_modules.append(slice_dveff)

    slice_smean_evol_plot = SliceDustEvolSizePlot(
        model,
        **slice_params,
        analysis_folder=analysis_folder,
        analysis_prefix="s_mean_evol_slice/plot",
    )

    rnorm = mcolors.SymLogNorm(
        vmin=-1e-2,
        vmax=1e-2,
        linthresh=1e-5,
    )

    slice_smean_evol_plot.render_args = {
        **face_on_render_kwargs,
        "field_unit": "yr^-1",
        "field_label": r"$\partial_t{ \langle s \rangle}  / \langle s \rangle$",
        "contour_list": [-1, -1e-1, -1e-2, -1e-3, -1e-4, -1e-5, 0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1],
        "cmap": "seismic",
        "cmap_bad_color": "white",
        "norm": rnorm,
    }

    sim.analysis_modules.append(slice_smean_evol_plot)

    slice_rhog = SliceRhoGasPlot(
        model,
        **slice_params,
        analysis_folder=analysis_folder,
        analysis_prefix="rho_gas_slice/plot",
    )

    slice_rhog.render_args = {
        **face_on_render_kwargs,
        "field_unit": "kg.m^-3",
        "field_label": "$\\rho_{{\\rm g}}$",
        "vmin": min_rho_plot,
        "vmax": max_rho_plot,
        "norm": "log",
        **sink_params,
    }

    sim.analysis_modules.append(slice_rhog)

    slice_rhod = SliceRhoDustPlot(
        model,
        **slice_params,
        analysis_folder=analysis_folder,
        analysis_prefix="rho_dust_slice_all/plot",
    )

    slice_rhod.render_args = {
        **face_on_render_kwargs,
        "field_unit": "kg.m^-3",
        "field_label": "$\\rho_{{\\rm d}}$",
        "vmin": 0.02 * min_rho_plot,
        "vmax": 0.02 * max_rho_plot,
        "norm": "log",
        **sink_params,
    }

    sim.analysis_modules.append(slice_rhod)

    for j in range(ndust):
        slice_rhodj = SliceRhoDustSpeciePlot(
            model,
            **slice_params,
            analysis_folder=analysis_folder,
            analysis_prefix=f"rho_dust_slice_{j}/plot",
            jdust=j,
        )

        slice_rhodj.render_args = {
            **face_on_render_kwargs,
            "field_unit": "kg.m^-3",
            "field_label": f"$\\rho_{{\\rm d , {j} }}$",
            "vmin": 0.01 * min_rho_plot,
            "vmax": 0.01 * max_rho_plot,
            "norm": "log",
            **sink_params,
            "extra_title": f"[$s_{{grain}}$ = {mrn_distribution.grain_size_si[j]:.2e} m]",
        }

        sim.analysis_modules.append(slice_rhodj)

v_z_slice_plot = SliceVzCs(
    model,
    **slice_params,
    analysis_folder=analysis_folder,
    analysis_prefix="v_z_slice/plot",
    do_normalization=True,
)

v_z_slice_plot.render_args = {
    **face_on_render_kwargs,
    "field_unit": None,
    "field_label": "$\\mathrm{v}_z / c_s$",
    "cmap": "seismic",
    "cmap_bad_color": "white",
    "vmin": -0.2,
    "vmax": 0.2,
    **sink_params,
}

sim.analysis_modules.append(v_z_slice_plot)


dvtheta_cs_slice_plot = SliceDVthetaCs(
    model,
    **slice_params,
    analysis_folder=analysis_folder,
    analysis_prefix="dvtheta_cs_slice/plot",
    do_normalization=True,
)

dvtheta_cs_slice_plot.render_args = {
    **face_on_render_kwargs,
    "field_unit": None,
    "field_label": "$(\\mathrm{v}_{\\theta} - v_k) / c_s$",
    "cmap": "seismic",
    "cmap_bad_color": "white",
    "vmin": -0.4,
    "vmax": 0.4,
    **sink_params,
}

sim.analysis_modules.append(dvtheta_cs_slice_plot)


dt_part_slice_plot = SliceDtPart(
    model,
    **slice_params,
    analysis_folder=analysis_folder,
    analysis_prefix="dt_part_slice/plot",
)

dt_part_slice_plot.render_args = {
    **face_on_render_kwargs,
    "field_unit": "year",
    "field_label": "$\\Delta t$",
    "vmin": 1e-4,
    "vmax": 100,
    "norm": "log",
    "contour_list": [1e-2, 1e-1, 1, 10, 100],
    **sink_params,
}

sim.analysis_modules.append(dt_part_slice_plot)

column_particle_count_plot = ColumnParticleCount(
    model,
    ext_r=disc.rout * 1.5,
    nx=1024,
    ny=1024,
    ex=(1, 0, 0),
    ey=(0, 1, 0),
    center=(0, 0, 0),
    analysis_folder=analysis_folder,
    analysis_prefix="particle_count/plot",
)

column_particle_count_plot.render_args = {
    **face_on_render_kwargs,
    "field_unit": None,
    "field_label": "$\\int \\frac{1}{h_\\mathrm{part}} \\, \\mathrm{{d}} z$",
    "vmin": 1,
    "vmax": 1e2,
    "norm": "log",
    "contour_list": [1, 10, 100, 1000],
    **sink_params,
}

sim.analysis_modules.append(column_particle_count_plot)

alpha_av_plot = SliceAlphaAVPlot(
    model,
    **slice_params,
    analysis_folder=analysis_folder,
    analysis_prefix="alpha_av_slice/plot",
    do_normalization=True,
)

alpha_av_plot.render_args = {
    **face_on_render_kwargs,
    "field_unit": None,
    "field_label": "$\\alpha_{\\rm AV}$",
    "vmin": 1e-6,
    "vmax": 1,
    "norm": "log",
    "contour_list": [1e-4, 1e-3, 1e-2, 1e-1],
    **sink_params,
}

sim.analysis_modules.append(alpha_av_plot)


alpha_av_momt = SliceAlphaTransport(
    model,
    **slice_params,
    analysis_folder=analysis_folder,
    analysis_prefix="alpha_momt_slice/plot",
    do_normalization=True,
)

alpha_av_momt.render_args = {
    **face_on_render_kwargs,
    "field_unit": None,
    "field_label": "$\\alpha_{\\rm L}$",
    "vmin": 1e-6,
    "vmax": 1,
    "norm": "log",
    "contour_list": [1e-4, 1e-3, 1e-2, 1e-1],
    **sink_params,
}

sim.analysis_modules.append(alpha_av_momt)


class radial_profile_plot:
    def __init__(self):
        self.profile_plot = AnalysisHelper(
            analysis_folder=os.path.join(analysis_folder, "plots"),
            analysis_prefix="density_profile/plot",
        )
        self.render_args = {}

    def analysis_save(self, ianalysis):
        def internal(size: int, x: np.array, y: np.array) -> np.array:
            r = np.sqrt(x**2 + y**2)
            return r

        def custom_getter_r(size: int, dic_out: dict) -> np.array:
            return internal(
                size,
                dic_out["xyz"][:, 0],
                dic_out["xyz"][:, 1],
            )

        x_min = center_racc / 1.1
        x_max = disc.rout * 2
        x_min_log = np.log10(x_min)
        x_max_log = np.log10(x_max)

        bin_edges_x1d = np.logspace(x_min_log, x_max_log, 1025)

        dens_fact = codeu.to("kg") * codeu.to("m", power=-3)

        rho_t_field = model.compute_field("rho", "f64")
        r_field = model.compute_field("custom", "f64", custom_getter_r)

        rho_g_field = compute_rho_g(model)
        rho_d_field = compute_rho_d(model)

        dic_ret = {
            "time": model.get_time(),
            "bin_edges_x1d": bin_edges_x1d,
        }

        histo_rho_t = shamrock.compute_histogram(
            bin_edges=bin_edges_x1d,
            x_field=r_field,
            y_field=rho_t_field,
            do_average=True,
        )

        histo_rho_g = shamrock.compute_histogram(
            bin_edges=bin_edges_x1d,
            x_field=r_field,
            y_field=rho_g_field,
            do_average=True,
        )

        histo_rho_d = shamrock.compute_histogram(
            bin_edges=bin_edges_x1d,
            x_field=r_field,
            y_field=rho_d_field,
            do_average=True,
        )

        dic_ret["histo_rho_t"] = np.array(histo_rho_t) * dens_fact
        dic_ret["histo_rho_g"] = np.array(histo_rho_g) * dens_fact
        dic_ret["histo_rho_d"] = np.array(histo_rho_d) * dens_fact

        dic_ret["histo_rho_d_j"] = []

        for jdust in range(ndust):
            rhod_j_field = compute_rho_dj(model, jdust)

            histo_rho_d_j = shamrock.compute_histogram(
                bin_edges=bin_edges_x1d,
                x_field=r_field,
                y_field=rhod_j_field,
                do_average=True,
            )

            dic_ret["histo_rho_d_j"].append(np.array(histo_rho_d_j) * dens_fact)

        self.profile_plot.analysis_save(ianalysis, dic_ret)

    def plot_func(self, iplot, data):

        data = data.item()
        print(data.keys())

        time = data["time"]

        bin_edges_x1d = data["bin_edges_x1d"]

        bin_center = (bin_edges_x1d[:-1] + bin_edges_x1d[1:]) / 2

        fig = plt.figure(dpi=250, figsize=(8, 5))

        dust_cmap = plt.colormaps["plasma"]
        dust_norm = mcolors.LogNorm(vmin=grain_size_si.min(), vmax=grain_size_si.max() * 10)
        dust_colors = dust_cmap(dust_norm(grain_size_si))

        plt.plot(bin_center, data["histo_rho_t"], "--")
        plt.plot(bin_center, data["histo_rho_g"], color="0.0")
        plt.plot(bin_center, data["histo_rho_d"], color="0.5")

        for jdust in range(ndust):
            c = dust_colors[jdust]
            plt.plot(bin_center, data["histo_rho_d_j"][jdust], color=c)

        plt.xlabel("r [au]")
        plt.ylabel("$\\langle \\rho \\rangle_z$ [kg.m^-3]")

        plt.xscale("log")
        plt.yscale("log")

        plt.xlim(np.min(bin_edges_x1d), np.max(bin_edges_x1d))
        plt.ylim(min_rho_plot, max_rho_plot)

        text = f"t = {time:0.3f} [yr]"
        from matplotlib.offsetbox import AnchoredText

        anchored_text = AnchoredText(text, loc=2)
        plt.gca().add_artist(anchored_text)

        dust_sm = cm.ScalarMappable(cmap=dust_cmap, norm=dust_norm)
        dust_sm.set_array([])
        cbar = fig.colorbar(dust_sm, ax=plt.gca(), pad=0.02, shrink=0.85)
        cbar.set_label(r"grain size $s$ [m]")

        gas_handle = Line2D(
            [0],
            [0],
            linestyle="none",
            marker="o",
            markersize=5,
            markerfacecolor="0.",
            markeredgecolor="none",
            label="gas",
        )

        dust_handle = Line2D(
            [0],
            [0],
            linestyle="none",
            marker="o",
            markersize=5,
            markerfacecolor="0.5",
            markeredgecolor="none",
            label="dust",
        )
        plt.gca().legend(handles=[gas_handle, dust_handle], loc="upper right", fontsize=8)

        plt.savefig(self.profile_plot.analysis_prefix + f"_curves_{iplot:07}.png")
        plt.savefig(self.profile_plot.analysis_prefix + f"_curves_{iplot:07}.pdf")
        plt.close()

        fig, axs = plt.subplots(
            2, 1, dpi=250, figsize=(10, 7), sharex=True, gridspec_kw={"wspace": 0.0, "hspace": 0}
        )
        axs[0].plot(bin_center, data["histo_rho_t"], "--", label="total")
        axs[0].plot(bin_center, data["histo_rho_g"], color="0.0", label="gas")
        axs[0].plot(bin_center, data["histo_rho_d"], color="0.5", label="dust")

        for jdust in range(ndust):
            axs[0].plot(bin_center, data["histo_rho_d_j"][jdust], color=dust_colors[jdust])

        axs[1].set_xlabel("r [au]")
        axs[0].set_ylabel("$\\langle \\rho \\rangle_z$ [kg.m^-3]")

        axs[0].set_xscale("log")
        axs[0].set_yscale("log")

        axs[0].set_xlim(np.min(bin_edges_x1d), np.max(bin_edges_x1d))
        axs[0].set_ylim(min_rho_plot * 1.1, max_rho_plot)  # 1.1 to avoid the tick

        axs[0].legend(loc="upper right", fontsize=8)

        im = np.zeros((ndust, len(bin_center)))

        for jdust in range(ndust):
            im[jdust, :] = data["histo_rho_d_j"][jdust]

        rho_norm = mcolors.LogNorm(
            vmin=min_rho_plot * epsilon_base, vmax=max_rho_plot * epsilon_base
        )
        im = np.where(im <= 0, 1e-30, im)

        axs[1].pcolormesh(
            bin_edges_x1d,
            grain_size_si_edges,
            im,
            cmap=dust_cmap,
            norm=rho_norm,
            shading="auto",
            rasterized=True,
        )
        axs[1].set_ylabel("grain size [m]")
        axs[1].set_yscale("log")
        axs[1].set_ylim(grain_size_si_edges[0], grain_size_si_edges[-1])

        rho_sm = cm.ScalarMappable(cmap=dust_cmap, norm=rho_norm)
        rho_sm.set_array([])
        fig.subplots_adjust(right=0.88)
        cbar_dust = fig.colorbar(
            dust_sm, ax=axs[0], pad=0.03, fraction=0.025, aspect=20, shrink=0.85
        )
        cbar_dust.set_label(r"grain size $s$ [m]")
        cbar_rho = fig.colorbar(rho_sm, ax=axs[1], pad=0.03, fraction=0.025, aspect=20, shrink=0.85)
        cbar_rho.set_label(r"$\langle \rho(r,s_{{grain}}) \rangle_z$ [kg.m^-3]")

        text = f"t = {time:0.3f} [yr]"
        from matplotlib.offsetbox import AnchoredText

        anchored_text = AnchoredText(text, loc=2)
        axs[0].add_artist(anchored_text)

        plt.savefig(self.profile_plot.analysis_prefix + f"_image_{iplot:07}.png")
        plt.savefig(self.profile_plot.analysis_prefix + f"_image_{iplot:07}.pdf")
        plt.close()

    def make_plot(self, iplot):
        self.profile_plot.make_plot(iplot, self.plot_func)

    def render_all(self):
        self.profile_plot.render_all(self.plot_func)


class vert_slices_plots:
    def __init__(self):
        self.profile_plot = AnalysisHelper(
            analysis_folder=os.path.join(analysis_folder, "plots"),
            analysis_prefix="vert_slices/plot",
        )
        self.rcenters = [20, 50, 100]
        self.rextents_fact = 0.25
        self.render_args = {}

    def analysis_save(self, ianalysis):

        z_r_extent = 4 * disc.H_r_0
        z_r_edges = np.linspace(-z_r_extent, z_r_extent, 1025)

        dens_fact = codeu.to("kg") * codeu.to("m", power=-3)

        dic_ret = {
            "time": model.get_time(),
            "z_r_edges": z_r_edges,
            "rcases": [{} for _ in self.rcenters],
        }

        rho_t_field = model.compute_field("rho", "f64")

        rho_g_field = compute_rho_g(model)
        rho_d_field = compute_rho_d(model)

        rho_d_j_fields = []
        for jdust in range(ndust):
            rho_d_j_fields.append(compute_rho_dj(model, jdust))

        for ir, rcenter in enumerate(self.rcenters):
            r_extent = rcenter * self.rextents_fact

            r_min = rcenter - r_extent
            r_max = rcenter + r_extent

            def internal(size: int, x: np.array, y: np.array, z: np.array) -> np.array:
                r = np.sqrt(x**2 + y**2)
                # make a mask for the particles inside the ring
                valid = (r >= r_min) & (r <= r_max)
                # fill a array with nans
                out = np.full_like(z, np.nan, dtype=np.float64)
                # replace nans by values in the ring
                out[valid] = z[valid] / r[valid]

                # show average of the array
                # print(f"Average of the array: {np.nanmean(r[valid])} for r = {r_extent} rmin = {r_min} rmax = {r_max}")

                return out

            def custom_getter(size: int, dic_out: dict) -> np.array:
                return internal(
                    size,
                    dic_out["xyz"][:, 0],
                    dic_out["xyz"][:, 1],
                    dic_out["xyz"][:, 2],
                )

            z_r_field = model.compute_field("custom", "f64", custom_getter)

            histo_rho_t = shamrock.compute_histogram(
                bin_edges=z_r_edges,
                x_field=z_r_field,
                y_field=rho_t_field,
                do_average=True,
            )

            histo_rho_g = shamrock.compute_histogram(
                bin_edges=z_r_edges,
                x_field=z_r_field,
                y_field=rho_g_field,
                do_average=True,
            )

            histo_rho_d = shamrock.compute_histogram(
                bin_edges=z_r_edges,
                x_field=z_r_field,
                y_field=rho_d_field,
                do_average=True,
            )

            dic_ret["rcases"][ir]["histo_rho_t"] = np.array(histo_rho_t) * dens_fact
            dic_ret["rcases"][ir]["histo_rho_g"] = np.array(histo_rho_g) * dens_fact
            dic_ret["rcases"][ir]["histo_rho_d"] = np.array(histo_rho_d) * dens_fact

            dic_ret["rcases"][ir]["histo_rho_d_j"] = []

            for jdust in range(ndust):
                histo_rho_d_j = shamrock.compute_histogram(
                    bin_edges=z_r_edges,
                    x_field=z_r_field,
                    y_field=rho_d_j_fields[jdust],
                    do_average=True,
                )

                dic_ret["rcases"][ir]["histo_rho_d_j"].append(np.array(histo_rho_d_j) * dens_fact)

        self.profile_plot.analysis_save(ianalysis, dic_ret)

    def plot_func(self, iplot, data):

        data = data.item()

        time = data["time"]
        z_r_edges = data["z_r_edges"]

        bin_center = (z_r_edges[:-1] + z_r_edges[1:]) / 2

        dust_cmap = plt.colormaps["plasma"]
        dust_norm = mcolors.LogNorm(vmin=grain_size_si.min(), vmax=grain_size_si.max() * 10)
        dust_colors = dust_cmap(dust_norm(grain_size_si))

        fig, axs = plt.subplots(
            2,
            len(self.rcenters),
            figsize=(15, 7),
            dpi=250,
            sharex=True,
            sharey="row",
            gridspec_kw={"wspace": 0.0, "hspace": 0},
        )
        rho_norm = mcolors.LogNorm(
            vmin=min_rho_plot * epsilon_base, vmax=max_rho_plot * epsilon_base
        )
        for ir, rcenter in enumerate(self.rcenters):
            axs[0, ir].plot(bin_center, data["rcases"][ir]["histo_rho_t"], "--", label="total")
            axs[0, ir].plot(bin_center, data["rcases"][ir]["histo_rho_g"], color="0.0", label="gas")
            axs[0, ir].plot(
                bin_center, data["rcases"][ir]["histo_rho_d"], color="0.5", label="dust"
            )

            for jdust in range(ndust):
                axs[0, ir].plot(
                    bin_center, data["rcases"][ir]["histo_rho_d_j"][jdust], color=dust_colors[jdust]
                )

            axs[0, ir].set_yscale("log")
            axs[0, ir].set_xlim(np.min(z_r_edges), np.max(z_r_edges))
            axs[0, ir].set_ylim(1.1 * min_rho_plot, max_rho_plot)  # 1.1 to avoid the tick
            axs[0, ir].legend(loc="upper right", fontsize=8)

            axs[0, ir].set_title(rf"$r \in {rcenter} \pm {self.rextents_fact * rcenter}$")
            if ir == 0:
                axs[0, ir].set_ylabel(r"$\langle \rho \rangle_r$ [kg.m^-3]")
            else:
                axs[0, ir].tick_params(labelleft=False, left=False)
            axs[0, ir].tick_params(labelbottom=False)

            im = np.zeros((ndust, len(bin_center)))

            for jdust in range(ndust):
                im[jdust, :] = data["rcases"][ir]["histo_rho_d_j"][jdust]

            im = np.where(im <= 0, 1e-30, im)

            axs[1, ir].pcolormesh(
                z_r_edges,
                grain_size_si_edges,
                im,
                cmap=dust_cmap,
                norm=rho_norm,
                shading="auto",
                rasterized=True,
            )

            if ir == 0:
                axs[1, ir].set_ylabel(r"grain size $s$ [m]")
            else:
                axs[1, ir].tick_params(labelleft=False, left=False)

            axs[1, ir].set_xlim(np.min(z_r_edges), np.max(z_r_edges))
            axs[1, ir].set_ylim(grain_size_si_edges[0], grain_size_si_edges[-1])

            axs[1, ir].set_yscale("log")

            labels = axs[1, ir].get_xticklabels()
            if ir > 0 and labels:
                labels[0].set_visible(False)
            if ir < len(self.rcenters) - 1 and labels:
                labels[-1].set_visible(False)

            axs[1, ir].set_xlabel(r"z/r")

        dust_sm = cm.ScalarMappable(cmap=dust_cmap, norm=dust_norm)
        dust_sm.set_array([])
        rho_sm = cm.ScalarMappable(cmap=dust_cmap, norm=rho_norm)
        rho_sm.set_array([])
        fig.tight_layout(rect=[0, 0, 0.94, 1])
        cbar_dust = fig.colorbar(
            dust_sm, ax=axs[0, :], pad=0.03, fraction=0.025, aspect=20, shrink=0.85
        )
        cbar_dust.set_label(r"grain size $s$ [m]")
        cbar_rho = fig.colorbar(
            rho_sm, ax=axs[1, :], pad=0.03, fraction=0.025, aspect=20, shrink=0.85
        )
        cbar_rho.set_label(r"$\langle \rho(z/r,s_{\mathrm{grain}}) \rangle_r$ [kg.m^-3]")

        text = f"t = {time:0.3f} [yr]"
        from matplotlib.offsetbox import AnchoredText

        anchored_text = AnchoredText(text, loc=2)
        axs[0, 0].add_artist(anchored_text)

        plt.savefig(self.profile_plot.analysis_prefix + f"_vert_slices_{iplot:07}.png")
        plt.savefig(self.profile_plot.analysis_prefix + f"_vert_slices_{iplot:07}.pdf")
        plt.close()

        for ir, rcenter in enumerate(self.rcenters):
            plt.figure()

            im = np.zeros((ndust, len(bin_center)))

            for jdust in range(ndust):
                im[jdust, :] = data["rcases"][ir]["histo_rho_d_j"][jdust]

            z_r_bins = np.linspace(0, 0.25, 10)

            zr_cmap = plt.colormaps["plasma"]
            zr_norm = mcolors.Normalize(vmin=z_r_bins[0], vmax=z_r_bins[-1])

            second_hand_plot_dat = {"grain_size_si": grain_size_si.tolist()}
            z_r_bin_dat = []

            for ibin in range(len(z_r_bins) - 1):
                z_r_min = z_r_bins[ibin]
                z_r_max = z_r_bins[ibin + 1]
                z_r_bin_center = 0.5 * (z_r_min + z_r_max)

                # compute the average between z_r_min and z_r_max of im[:, :] to get a <rho_d> (jdust) curve
                mask = (bin_center >= z_r_min) & (bin_center < z_r_max)
                rho_avg_z_r = np.nanmean(im[:, mask], axis=1)

                plt.plot(grain_size_si, rho_avg_z_r, color=zr_cmap(zr_norm(z_r_bin_center)))

                z_r_bin_dat.append(
                    {
                        "rho_avg_z_r": rho_avg_z_r.tolist(),
                        "z_r_min": z_r_min.tolist(),
                        "z_r_max": z_r_max.tolist(),
                    }
                )

            second_hand_plot_dat["z_r_bin_dat"] = z_r_bin_dat

            mean_dist = np.nanmean(im, axis=1)
            plt.plot(grain_size_si, mean_dist, linestyle="dashed", c="grey", label="mean")
            second_hand_plot_dat["mean_dist"] = mean_dist.tolist()

            with open(
                self.profile_plot.analysis_prefix + f"_second_hand_plot_{rcenter}_{iplot:07}.json",
                "w",
            ) as f:
                json.dump(second_hand_plot_dat, f)

            handles, labels = plt.gca().get_legend_handles_labels()
            shamrock.matplotlib.add_cmap_legend_entry(
                plt.gca(),
                dust_cmap,
                label=r"$\rho_{z/r}(s_{\rm grain})$",
                extra_handles=handles,
                extra_labels=labels,
                loc="best",
                fontsize=12,
            )

            zr_sm = cm.ScalarMappable(cmap=zr_cmap, norm=zr_norm)
            zr_sm.set_array([])
            cbar_zr = plt.colorbar(zr_sm, ax=plt.gca())
            cbar_zr.set_label("z/r")

            plt.xlabel("grain size [m]")
            plt.ylabel(r"$\langle \rho_d \rangle_{z/r}$ [$kg.m^{-3}$]")
            plt.xscale("log")
            plt.yscale("log")
            plt.xlim(np.min(grain_size_si), np.max(grain_size_si))
            plt.ylim(1e-16, 2e-12)
            plt.title(rf"r = {rcenter} [au] {text}")
            plt.tight_layout(pad=0.2)

            plt.savefig(self.profile_plot.analysis_prefix + f"_distrib_{rcenter}_{iplot:07}.png")
            plt.savefig(self.profile_plot.analysis_prefix + f"_distrib_{rcenter}_{iplot:07}.pdf")

            plt.close()

    def make_plot(self, iplot):
        self.profile_plot.make_plot(iplot, self.plot_func)

    def render_all(self):
        self.profile_plot.render_all(self.plot_func)


if ndust > 0:
    rad_plot = radial_profile_plot()
    vert_plot = vert_slices_plots()

    sim.analysis_modules.append(rad_plot)
    sim.analysis_modules.append(vert_plot)


# %%
# Paper analyses: dust r-z maps and surface densities per bin
#
# Both are binned on the host with ``np.bincount`` inside a custom getter (``compute_histogram``
# costs nbins x Npart, too much for a 2D grid). Each MPI rank writes its partial sums to a
# file and rank 0 sums them, so this also works with several ranks.

paper_r_edges = np.logspace(np.log10(center_racc), np.log10(300.0), 129)  # [au]
paper_zr_edges = np.linspace(0.0, 0.4, 33)  # |z|/r, i.e. 0 -> 4 H/R


def accumulate_on_grid(model, ncells, cell_index_and_values, nvals, tmp_prefix):
    """
    Sum per particle values on a grid of ``ncells`` cells, over all particles of all ranks.

    ``cell_index_and_values(dic_out)`` returns, for the particles of one patch, the cell index
    (-1 outside the grid) and an array of shape (Npart, nvals) of the values to sum.
    Returns an array of shape (ncells, nvals) on rank 0, None on the other ranks.
    """
    acc = np.zeros((ncells, nvals))

    def getter(size: int, dic_out: dict) -> np.array:
        idx, vals = cell_index_and_values(dic_out)
        valid = idx >= 0
        for k in range(nvals):
            acc[:, k] += np.bincount(idx[valid], weights=vals[valid, k], minlength=ncells)
        return np.zeros(size)

    model.compute_field("custom", "f64", getter)

    nranks = shamrock.sys.world_size()
    if nranks == 1:
        return acc

    rank = shamrock.sys.world_rank()
    np.save(f"{tmp_prefix}_rank{rank}.npy", acc)
    shamrock.sys.mpi_barrier()
    ret = None
    if rank == 0:
        ret = np.zeros_like(acc)
        for r in range(nranks):
            fname = f"{tmp_prefix}_rank{r}.npy"
            ret += np.load(fname)
            os.remove(fname)
    shamrock.sys.mpi_barrier()
    return ret


def particle_dust_quantities(dic_out):
    """rho, rho_d_j, drho_d_j/dt and the Delta v_eff numerator of the particles of a patch"""
    pmass = model.get_particle_mass()
    hfact = model.get_hfact()

    rho = pmass * (hfact / np.asarray(dic_out["hpart"])) ** 3
    s_j = np.asarray(dic_out["s_j"]).reshape(-1, ndust)
    ds_j_dt = np.asarray(dic_out["ds_j_dt"]).reshape(-1, ndust)
    delta_v = np.asarray(dic_out["delta_v"]).reshape(-1, ndust, 3)

    rho_d_j = s_j**2
    drho_d_j_dt = 2 * s_j * ds_j_dt

    # sum_l sum_m rho_l rho_m |dv_m - dv_l| (numerator of Delta v_eff, see compute_delta_v_eff)
    dv_num = np.zeros(rho.shape[0])
    for i in range(ndust):
        for j in range(i + 1, ndust):
            dv_ij = np.linalg.norm(delta_v[:, i, :] - delta_v[:, j, :], axis=-1)
            dv_num += 2 * rho_d_j[:, i] * rho_d_j[:, j] * dv_ij

    return rho, rho_d_j, drho_d_j_dt, dv_num


class DustRZMaps:
    """
    Azimuthally averaged maps in (r, |z|/r) of the gas and of every dust bin.

    Per cell (particle averages): rho, rho_g, cs, rho_d_j and drho_d_j/dt for every bin, and
    the mass weighted Delta v_eff. The three validity masks of the paper are evaluated per cell
    from these averages, as in the local box (run_dustysettle_coala.py):
    St > 0.3 in a bin with rho_d_j > rhodust_eps, last bin > 1% of the dust mass, and
    Delta v_eff > 1 m/s. Everything is saved in code units together with the unit factors.
    """

    def __init__(self):
        self.helper = AnalysisHelper(
            analysis_folder=os.path.join(analysis_folder, "paper"),
            analysis_prefix="dust_rz_maps",
        )
        self.render_args = {}

    def analysis_save(self, ianalysis):
        nr = len(paper_r_edges) - 1
        nz = len(paper_zr_edges) - 1
        ncells = nr * nz

        nvals = 5 + 2 * ndust  # count, rho, cs, rho_d, dv_num, rho_d_j, drho_d_j_dt

        def cell_index_and_values(dic_out):
            xyz = np.asarray(dic_out["xyz"])
            r = np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2)
            zr = np.abs(xyz[:, 2]) / r
            ir = np.searchsorted(paper_r_edges, r, side="right") - 1
            iz = np.searchsorted(paper_zr_edges, zr, side="right") - 1
            inside = (ir >= 0) & (ir < nr) & (iz >= 0) & (iz < nz)
            idx = np.where(inside, ir * nz + iz, -1)

            rho, rho_d_j, drho_d_j_dt, dv_num = particle_dust_quantities(dic_out)
            rho_d = np.sum(rho_d_j, axis=1)

            vals = np.empty((r.shape[0], nvals))
            vals[:, 0] = 1.0
            vals[:, 1] = rho
            vals[:, 2] = np.asarray(dic_out["soundspeed"])
            vals[:, 3] = rho_d
            # rho_d-weighted Delta v_eff: rho_d * (dv_num / rho_d^2)
            vals[:, 4] = np.where(rho_d > 0, dv_num / np.where(rho_d > 0, rho_d, 1.0), 0.0)
            vals[:, 5 : 5 + ndust] = rho_d_j
            vals[:, 5 + ndust :] = drho_d_j_dt
            return idx, vals

        sums = accumulate_on_grid(
            model,
            ncells,
            cell_index_and_values,
            nvals,
            os.path.join(analysis_folder, "paper", f"tmp_rz_{ianalysis:07}"),
        )

        if shamrock.sys.world_rank() != 0:
            return

        count = sums[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            inv = np.where(count > 0, 1.0 / count, np.nan)
            rho = (sums[:, 1] * inv).reshape(nr, nz)
            cs = (sums[:, 2] * inv).reshape(nr, nz)
            rho_d = (sums[:, 3] * inv).reshape(nr, nz)
            delta_v_eff = (sums[:, 4] / sums[:, 3]).reshape(nr, nz)  # rho_d weighted
            rho_d_j = (sums[:, 5 : 5 + ndust] * inv[:, None]).reshape(nr, nz, ndust)
            drho_d_j_dt = (sums[:, 5 + ndust :] * inv[:, None]).reshape(nr, nz, ndust)

            # mass weighted mean size and its log time derivative
            a_mean = np.sum(rho_d_j * grain_size, axis=-1) / rho_d
            drho_d_dt = np.sum(drho_d_j_dt, axis=-1)
            da_mean_dt = (np.sum(drho_d_j_dt * grain_size, axis=-1) - a_mean * drho_d_dt) / rho_d
            dlog_a_mean_dt = da_mean_dt / a_mean

            # validity masks (cell averages, bin centre sizes)
            r_c = np.sqrt(paper_r_edges[:-1] * paper_r_edges[1:])
            omega_k = np.array([profiles.omega_k(r) for r in r_c])
            St_j = (
                np.sqrt(np.pi * gamma / 8.0)
                * rho_grains[None, None, :]
                * grain_size[None, None, :]
                / (rho * cs)[:, :, None]
                * omega_k[:, None, None]
            )
            populated = rho_d_j > (rhodust_eps if use_coala else 0.0)
            St_max = np.max(np.where(populated, St_j, 0.0), axis=-1)
            last_bin_frac = rho_d_j[:, :, -1] / rho_d

        to_dens = codeu.to("kg") * codeu.to("m", power=-3)
        to_speed = codeu.to("m") * codeu.to("s", power=-1)

        mask_tva = St_max > 0.3
        mask_last_bin = last_bin_frac > 0.01
        mask_dv = delta_v_eff * to_speed > 1.0

        self.helper.analysis_save(
            ianalysis,
            {
                "time": model.get_time(),
                "r_edges": paper_r_edges,
                "zr_edges": paper_zr_edges,
                "grain_size": grain_size,
                "grain_size_si": grain_size_si,
                "grain_size_si_edges": grain_size_si_edges,
                "rho_grains": rho_grains,
                "rhodust_eps": rhodust_eps if use_coala else 0.0,
                "count": count.reshape(nr, nz),
                "rho": rho,
                "rho_g": rho - rho_d,
                "cs": cs,
                "rho_d": rho_d,
                "rho_d_j": rho_d_j.astype(np.float32),
                "drho_d_j_dt": drho_d_j_dt.astype(np.float32),
                "delta_v_eff": delta_v_eff,
                "a_mean": a_mean,
                "dlog_a_mean_dt": dlog_a_mean_dt,
                "St_max": St_max,
                "last_bin_frac": last_bin_frac,
                "mask_tva": mask_tva,
                "mask_last_bin": mask_last_bin,
                "mask_dv": mask_dv,
                "to_dens": to_dens,
                "to_speed": to_speed,
                "to_length_si": codeu.to("m"),
                "to_time_yr": codeu.to("year"),
            },
        )

    def make_plot(self, iplot):
        def plot_func(iplot, data):
            d = data.item()
            fig, axs = plt.subplots(3, 1, figsize=(8, 8), dpi=200, sharex=True)
            masks = d["mask_tva"] | d["mask_last_bin"] | d["mask_dv"]
            fields = [
                (
                    d["a_mean"] * d["to_length_si"],
                    "$\\langle a \\rangle$ [m]",
                    "viridis",
                    mcolors.LogNorm(1e-9, 1e-2),
                ),
                (
                    d["dlog_a_mean_dt"] / d["to_time_yr"],
                    "$\\partial_t \\langle a \\rangle / \\langle a \\rangle$ [yr$^{-1}$]",
                    "seismic",
                    mcolors.SymLogNorm(linthresh=1e-6, vmin=-1e-2, vmax=1e-2),
                ),
                (
                    d["delta_v_eff"] * d["to_speed"],
                    "$\\Delta v_{\\rm eff}$ [m/s]",
                    "magma",
                    mcolors.LogNorm(1e-4, 10),
                ),
            ]
            for ax, (f, label, cmap, norm) in zip(axs, fields):
                im = ax.pcolormesh(
                    d["r_edges"],
                    d["zr_edges"],
                    f.T,
                    cmap=cmap,
                    norm=norm,
                    shading="auto",
                    rasterized=True,
                )
                ax.contourf(
                    np.sqrt(d["r_edges"][:-1] * d["r_edges"][1:]),
                    0.5 * (d["zr_edges"][:-1] + d["zr_edges"][1:]),
                    masks.T.astype(float),
                    levels=[0.5, 1.5],
                    hatches=["////"],
                    colors="none",
                )
                fig.colorbar(im, ax=ax, label=label)
                ax.set_ylabel("|z|/r")
                ax.set_xscale("log")
            axs[-1].set_xlabel("r [au]")
            axs[0].set_title(f"t = {d['time']:.1f} yr (hatched: masked)")
            fig.tight_layout()
            fig.savefig(self.helper.analysis_prefix + f"{iplot:07}.png")
            plt.close(fig)

        self.helper.make_plot(iplot, plot_func)


class DustSurfaceDensity:
    """
    Surface density of the gas and of every dust bin, Sigma(r) and Sigma_j(r), in annuli
    (sum of the particle masses / annulus area), for the opacity and front analyses.
    """

    def __init__(self):
        self.helper = AnalysisHelper(
            analysis_folder=os.path.join(analysis_folder, "paper"),
            analysis_prefix="dust_sigma",
        )
        self.render_args = {}
        self.r_edges = np.logspace(np.log10(center_racc), np.log10(300.0), 257)  # [au]

    def analysis_save(self, ianalysis):
        nr = len(self.r_edges) - 1
        pmass = model.get_particle_mass()
        r_edges = self.r_edges

        def cell_index_and_values(dic_out):
            xyz = np.asarray(dic_out["xyz"])
            r = np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2)
            ir = np.searchsorted(r_edges, r, side="right") - 1
            idx = np.where((ir >= 0) & (ir < nr), ir, -1)

            rho, rho_d_j, _, _ = particle_dust_quantities(dic_out)
            eps_j = rho_d_j / rho[:, None]

            vals = np.empty((r.shape[0], 1 + ndust))
            vals[:, 0] = pmass * (1 - np.sum(eps_j, axis=1))  # gas mass
            vals[:, 1:] = pmass * eps_j  # dust mass per bin
            return idx, vals

        sums = accumulate_on_grid(
            model,
            nr,
            cell_index_and_values,
            1 + ndust,
            os.path.join(analysis_folder, "paper", f"tmp_sigma_{ianalysis:07}"),
        )

        if shamrock.sys.world_rank() != 0:
            return

        area = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
        to_sigma = codeu.to("kg") * codeu.to("m", power=-2)

        self.helper.analysis_save(
            ianalysis,
            {
                "time": model.get_time(),
                "r_edges": r_edges,
                "grain_size_si": grain_size_si,
                "grain_size_si_edges": grain_size_si_edges,
                "rho_grains_si": rho_grains * codeu.to("kg") * codeu.to("m", power=-3),
                "sigma_g": sums[:, 0] / area,
                "sigma_d_j": sums[:, 1:] / area[:, None],
                "to_sigma": to_sigma,
            },
        )

    def make_plot(self, iplot):
        def plot_func(iplot, data):
            d = data.item()
            r_c = np.sqrt(d["r_edges"][:-1] * d["r_edges"][1:])
            cmap = plt.colormaps["plasma"]
            norm = mcolors.LogNorm(
                vmin=d["grain_size_si"].min(), vmax=d["grain_size_si"].max() * 10
            )
            plt.figure(dpi=200, figsize=(8, 5))
            plt.plot(r_c, d["sigma_g"] * d["to_sigma"], color="0.0", label="gas")
            plt.plot(r_c, np.sum(d["sigma_d_j"], axis=1) * d["to_sigma"], color="0.5", label="dust")
            for k in range(d["sigma_d_j"].shape[1]):
                plt.plot(
                    r_c,
                    d["sigma_d_j"][:, k] * d["to_sigma"],
                    color=cmap(norm(d["grain_size_si"][k])),
                )
            plt.xscale("log")
            plt.yscale("log")
            plt.ylim(1e-8, 1e4)
            plt.xlabel("r [au]")
            plt.ylabel("$\\Sigma$ [kg.m$^{-2}$]")
            plt.title(f"t = {d['time']:.1f} yr")
            plt.legend()
            plt.tight_layout()
            plt.savefig(self.helper.analysis_prefix + f"{iplot:07}.png")
            plt.close()

        self.helper.make_plot(iplot, plot_func)


if ndust > 0:
    sim.analysis_modules.append(DustRZMaps())
    sim.analysis_modules_fast.append(DustSurfaceDensity())


# %%
# Create the output subfolders of the analysis modules.
# The dust_analysis2 helpers created them on the fly, main's do not, and the prefixes above
# (e.g. ``s_mean_column/plot``) write into subfolders.


def make_analysis_dirs(modules):
    attrs = [
        "analysis_prefix",
        "plot_prefix",
        "npy_data_filename",
        "json_data_filename",
        "plot_filename",
    ]
    for a in modules:
        for obj in (a, getattr(a, "profile_plot", None), getattr(a, "helper", None)):
            if obj is None:
                continue
            for attr in attrs:
                path = getattr(obj, attr, None)
                if isinstance(path, str) and os.path.dirname(path):
                    os.makedirs(os.path.dirname(path), exist_ok=True)


if shamrock.sys.world_rank() == 0:
    make_analysis_dirs(sim.analysis_modules + sim.analysis_modules_fast)

sim.run()
