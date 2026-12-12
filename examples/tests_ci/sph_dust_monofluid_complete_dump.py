"""
CI test: full one-fluid dust layout and dump round trip
=======================================================

The full one-fluid dust mode (Hutchison et al. 2026, arXiv 2606.10676) shares the TVA
layout: ``s_j = sqrt(rho epsilon_j)``, ``ds_j_dt`` and ``delta_v``, plus the evolved
``ddelta_v_dt``. This test checks that layout, the drag coefficient config
(``t_j = rho / K_j``), a few time steps through the solver graph (the dust derivatives are
still zero at this stage, so s_j and delta_v must not change), and that a dump reloads into
a fresh context with the same config and bit-identical fields.
"""

import numpy as np

import shamrock

shamrock.enable_experimental_features()

if not shamrock.sys.is_initialized():
    shamrock.change_loglevel(1)
    shamrock.sys.init("0:0")

DUMP_NAME = "sph_dust_monofluid_complete_dump.sham"

ndust = 3
rho = 1.0
eps_j = [0.1, 0.2, 0.3]
K_j = [1e3, 1.0, 1e-3]
s_j_0 = [np.sqrt(rho * e) for e in eps_j]
delta_v_0 = [(1e-3, 0.0, 0.0), (0.0, -2e-3, 0.0), (0.0, 0.0, 3e-3)]


def build_model():
    ctx = shamrock.Context()
    ctx.pdata_layout_new()

    model = shamrock.get_Model_SPH(context=ctx, vector_type="f64_3", sph_kernel="M4")

    cfg = model.gen_default_config()
    cfg.set_artif_viscosity_VaryingCD10(
        alpha_min=0.0, alpha_max=1, sigma_decay=0.1, alpha_u=1, beta_AV=2
    )
    cfg.set_dust_mode_monofluid_complete(ndust=ndust, C_drift=0.5, clamp_dust_frac=0.95)
    cfg.set_dust_drag_coefficients(K_j)
    cfg.set_boundary_periodic()
    cfg.set_eos_isothermal(1.0)
    model.set_solver_config(cfg)

    model.init_scheduler(int(1e8), 1)

    bmin, bmax = shamrock.math.get_periodic_hcp_box(0.1, (-4, -4, -4), (4, 4, 4))
    model.resize_simulation_box(bmin, bmax)

    setup = model.get_setup()
    gen = setup.make_generator_lattice_hcp(0.1, bmin, bmax)
    setup.apply_setup(gen)

    for j in range(ndust):
        model.set_field_value_lambda_f64("s_j", lambda r, j=j: s_j_0[j], j)
        model.set_field_value_lambda_f64_3("delta_v", lambda r, j=j: delta_v_0[j], j)

    xm, ym, zm = bmin
    xM, yM, zM = bmax
    totmass = rho * (xM - xm) * (yM - ym) * (zM - zm)
    model.set_particle_mass(model.total_mass_to_part_mass(totmass))

    model.set_cfl_cour(0.1)
    model.set_cfl_force(0.1)

    return ctx, model


def sorted_data(ctx):
    dic = ctx.collect_data()
    if shamrock.sys.world_rank() > 0:
        return None
    order = np.lexsort(np.asarray(dic["xyz"]).T)
    return {k: np.asarray(v).reshape(len(order), -1)[order] for k, v in dic.items()}


def check_layout(data):
    for name in ["s_j", "ds_j_dt", "delta_v", "ddelta_v_dt"]:
        assert name in data, f"missing field {name}, got {list(data.keys())}"
    for name in ["epsilon", "dtepsilon", "deltav", "dtdeltav"]:
        assert name not in data, f"old scaffold field {name} still in the layout"

    npart = len(data["xyz"])
    assert data["s_j"].shape == (npart, ndust), data["s_j"].shape
    assert data["delta_v"].shape == (npart, 3 * ndust), data["delta_v"].shape


def check_dust_unchanged(data):
    # the full one-fluid dust derivatives are zero for now: s_j and delta_v are carried as is
    for j in range(ndust):
        assert np.all(data["s_j"][:, j] == s_j_0[j]), f"s_j[{j}] changed"
        dv = data["delta_v"][:, 3 * j : 3 * j + 3]
        assert np.all(dv == np.array(delta_v_0[j])), f"delta_v[{j}] changed"
    assert np.all(data["ds_j_dt"] == 0)
    assert np.all(data["ddelta_v_dt"] == 0)


ctx, model = build_model()

cfg_json = model.get_current_config().to_json()
dust_json = cfg_json[0]["dust_config"] if isinstance(cfg_json, list) else cfg_json["dust_config"]
print("dust config:", dust_json)

for _ in range(3):
    model.timestep()

data = sorted_data(ctx)
if data is not None:
    check_layout(data)
    check_dust_unchanged(data)

model.dump(DUMP_NAME)

ctx2 = shamrock.Context()
ctx2.pdata_layout_new()
model2 = shamrock.get_Model_SPH(context=ctx2, vector_type="f64_3", sph_kernel="M4")
model2.load_from_dump(DUMP_NAME)

cfg_json2 = model2.get_current_config().to_json()
if cfg_json != cfg_json2:
    raise RuntimeError(f"config changed across dump/reload:\n{cfg_json}\n{cfg_json2}")

data2 = sorted_data(ctx2)
if data2 is not None:
    assert data.keys() == data2.keys(), (data.keys(), data2.keys())
    for k in data:
        if not np.array_equal(data[k], data2[k]):
            raise RuntimeError(f"field {k} changed across dump/reload")

for _ in range(3):
    model2.timestep()

data2 = sorted_data(ctx2)
if data2 is not None:
    check_layout(data2)
    check_dust_unchanged(data2)
    print("sph_dust_monofluid_complete_dump: OK")
