"""
SPH ghost zones with per direction margins
==========================================

Run the same SPH setups with the uniform ghost zone criterion and with the per direction
margins (lambda = Ext - AABB) criterion, and check that both give the same particles state.

The per direction criterion keeps every ghost that can interact with a receiver particle (a pair
interacts if r_ab < max(l_a, l_b)). The default uniform criterion extends the receiver patches by
the receiver radius only, so it can miss pairs where only the sender particle ball reaches the
receiver particle (kernel edge, small contributions). The two runs therefore differ slightly
(about 1e-5 relative here), hence the loose tolerance below. Once the uniform
criterion is made symmetric (max of the sender and receiver radii), the two should agree to
round-off over every step and the tolerance can be tightened.
"""

import numpy as np

import shamrock

# If we use the shamrock executable to run this script instead of the python interpreter,
# we should not initialize the system as the shamrock executable needs to handle specific MPI logic
if not shamrock.sys.is_initialized():
    shamrock.change_loglevel(1)
    shamrock.sys.init("0:0")

nsteps = 5
rtol = 1e-3  # see the module docstring

# %%
# Disc around a sink (free boundaries, strong h gradient across patches)


def run_disc(per_direction_margins):
    Npart = 20000
    disc_mass = 0.01
    center_mass = 1
    rout = 10
    rin = 1
    q = 0.5
    p = 3.0 / 2.0
    H_r_in = 0.05

    ctx = shamrock.Context()
    ctx.pdata_layout_new()
    model = shamrock.get_Model_SPH(context=ctx, vector_type="f64_3", sph_kernel="M4")

    si = shamrock.UnitSystem()
    sicte = shamrock.Constants(si)
    codeu = shamrock.UnitSystem(
        unit_time=3600 * 24 * 365, unit_length=sicte.au(), unit_mass=sicte.sol_mass()
    )
    G = shamrock.Constants(codeu).G()

    def omega_k(r):
        return (G * center_mass / r) ** 0.5 / r

    def cs_profile(r):
        return ((r / rin) ** (-q)) * (H_r_in * rin) * omega_k(rin)

    cfg = model.gen_default_config()
    cfg.set_artif_viscosity_ConstantDisc(alpha_u=1, alpha_AV=1e-3 / 0.08, beta_AV=2)
    cfg.set_eos_locally_isothermalLP07(cs0=cs_profile(rin), q=q, r0=1)
    cfg.set_units(codeu)
    cfg.set_ghost_per_direction_margins(per_direction_margins)
    model.set_solver_config(cfg)

    model.init_scheduler(2000, 1)
    model.resize_simulation_box((-2 * rout,) * 3, (2 * rout,) * 3)

    pmass = disc_mass / Npart
    model.set_particle_mass(pmass)
    model.add_sink(center_mass, (0, 0, 0), (0, 0, 0), 0.1)

    setup = model.get_setup()
    gen_disc = setup.make_generator_disc_mc(
        part_mass=pmass,
        disc_mass=disc_mass,
        r_in=rin,
        r_out=rout,
        sigma_profile=lambda r: (r / rin) ** (-p),
        H_profile=lambda r: cs_profile(r) / omega_k(r),
        rot_profile=lambda r: ((G * center_mass / r) - (2 * p + q) * cs_profile(r) ** 2) ** 0.5,
        cs_profile=cs_profile,
        random_seed=666,
    )
    setup.apply_setup(gen_disc)

    model.set_cfl_cour(0.3)
    model.set_cfl_force(0.25)
    model.change_htolerance(1.3)
    model.timestep()
    model.change_htolerance(1.1)

    for _ in range(nsteps):
        model.timestep()

    return ctx.collect_data()


# %%
# Kelvin-Helmholtz layers (periodic boundaries, two particle spacings)


def run_kh(per_direction_margins):
    resol = 24
    thick = 6
    fact = 2 / 3
    gamma = 1.4

    ctx = shamrock.Context()
    ctx.pdata_layout_new()
    model = shamrock.get_Model_SPH(context=ctx, vector_type="f64_3", sph_kernel="M6")

    cfg = model.gen_default_config()
    cfg.set_artif_viscosity_VaryingCD10(
        alpha_min=0.0, alpha_max=1, sigma_decay=0.1, alpha_u=1, beta_AV=2
    )
    cfg.set_boundary_periodic()
    cfg.set_eos_adiabatic(gamma)
    cfg.set_ghost_per_direction_margins(per_direction_margins)
    model.set_solver_config(cfg)

    model.init_scheduler(1000, 1)

    (xs, ys, zs) = model.get_box_dim_fcc_3d(1, resol, resol, thick)
    dr = 1 / xs
    (xs, ys, zs) = model.get_box_dim_fcc_3d(dr, resol, resol, thick)
    model.resize_simulation_box((-xs / 2, -ys / 2, -zs / 2), (xs / 2, ys / 2, zs / 2))

    y_itf = ys / 4
    model.add_cube_fcc_3d(dr, (-xs / 2, -ys / 2, -zs / 2), (xs / 2, -y_itf, zs / 2))
    model.add_cube_fcc_3d(dr, (-xs / 2, y_itf, -zs / 2), (xs / 2, ys / 2, zs / 2))
    model.add_cube_fcc_3d(dr * fact, (-xs / 2, -y_itf, -zs / 2), (xs / 2, y_itf, zs / 2))

    model.set_value_in_a_box("uint", "f64", 3.5 / ((gamma - 1) * 1), (-xs, -ys, -zs), (xs, ys, zs))

    def vel_func(r):
        x, y, z = r
        sigma = 0.05 / (2**0.5)
        pert = np.sin(4 * np.pi * x / xs) * (
            np.exp(-((y - y_itf) ** 2) / (2 * sigma**2))
            + np.exp(-((y + y_itf) ** 2) / (2 * sigma**2))
        )
        vx = 0.5 if np.abs(y) > y_itf else -0.5
        return (vx, 0.01 * pert, 0)

    model.set_field_value_lambda_f64_3("vxyz", vel_func)

    totmass = (xs * ys * zs / 2) * (1 + 1 / fact**3)
    model.set_particle_mass(model.total_mass_to_part_mass(totmass))

    model.set_cfl_cour(0.3)
    model.set_cfl_force(0.25)

    for _ in range(nsteps):
        model.timestep()

    return ctx.collect_data()


# %%
# Compare the two criteria


def compare(name, run):
    ref = run(False)
    new = run(True)

    if shamrock.sys.world_rank() > 0:
        return

    # the ghost zones do not change the order of the local particles, so both runs can be
    # compared element by element
    assert len(ref["xyz"]) == len(new["xyz"]), f"{name}: particle counts differ"

    worst = 0.0
    for field in ["xyz", "vxyz", "hpart", "uint", "axyz"]:
        if field not in ref:
            continue
        a = np.asarray(ref[field])
        b = np.asarray(new[field])
        scale = np.max(np.abs(a))
        err = np.max(np.abs(a - b)) / scale if scale > 0 else np.max(np.abs(a - b))
        worst = max(worst, err)
        print(f"{name}: {field:6s} max relative difference = {err:.3e}")

    assert worst < rtol, f"{name}: per direction margins changed the result ({worst:.3e})"


compare("disc", run_disc)
compare("kh", run_kh)
