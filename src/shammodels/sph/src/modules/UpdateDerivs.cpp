// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file UpdateDerivs.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shambase/DistributedData.hpp"
#include "shambase/memory.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shambackends/math.hpp"
#include "shamcomm/logs.hpp"
#include "shammath/sphkernels.hpp"
#include "shammodels/sph/SolverConfig.hpp"
#include "shammodels/sph/math/density.hpp"
#include "shammodels/sph/math/forces.hpp"
#include "shammodels/sph/math/mhd.hpp"
#include "shammodels/sph/math/q_ab.hpp"
#include "shammodels/sph/modules/ComputeDustTtilde.hpp"
#include "shammodels/sph/modules/MonoFluidTVADeltav.hpp"
#include "shammodels/sph/modules/NodeComputePressureGrad.hpp"
#include "shammodels/sph/modules/NodeEvolveDustCOALASourceTerm.hpp"
#include "shammodels/sph/modules/NodeMonofluidTVAAddSourceTerm.hpp"
#include "shammodels/sph/modules/NodeMonofluidTVASmoothSPositivityLimiter.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsConstantAV.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsConstantAVMHD.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsConstantDiscAV.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsConstantDiscAVMHD.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsMHD.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsMonofluidTVA.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsVaryingAlphaAV.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsVaryingAlphaAVDustTVA.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsVaryingAlphaAVMHD.hpp"
#include "shammodels/sph/modules/SetDustStoppingTimeConstant.hpp"
#include "shammodels/sph/modules/SetDustStoppingTimeEpstein.hpp"
#include "shammodels/sph/modules/UpdateDerivs.hpp"
#include "shamphys/mhd.hpp"
#include "shamrock/patch/PatchDataFieldSpan.hpp"
#include "shamrock/scheduler/SchedulerUtility.hpp"
#include "shamrock/solvergraph/FieldRefs.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include <memory>
#include <vector>

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs(Tscal dt_hydro) {

    Cfg_AV cfg_av       = solver_config.artif_viscosity;
    Cfg_MHD cfg_mhd     = solver_config.mhd_config;
    DustConfig cfg_dust = solver_config.dust_config;

    // dt += hydro _dt
    if (Constant *v = std::get_if<Constant>(&cfg_av.config)) {
        update_derivs_constantAV(*v);
    } else if (VaryingMM97 *v = std::get_if<VaryingMM97>(&cfg_av.config)) {
        update_derivs_mm97(*v);
    } else if (VaryingCD10 *v = std::get_if<VaryingCD10>(&cfg_av.config)) {
        update_derivs_cd10(*v);
    } else if (ConstantDisc *v = std::get_if<ConstantDisc>(&cfg_av.config)) {
        update_derivs_disc_visco(*v);
    } else if (None *v = std::get_if<None>(&cfg_av.config)) {
        shambase::throw_unimplemented();
    } else {
        shambase::throw_unimplemented();
    }

    // dt += MHD _dt
    if (IdealMHD *v = std::get_if<IdealMHD>(&cfg_mhd.configMHD)) {
        update_derivs_mhd(*v);
    } else if (NonIdealMHD *v = std::get_if<NonIdealMHD>(&cfg_mhd.configMHD)) {
        update_derivs_nimhd(*v);
    } else if (NoneMHD *v = std::get_if<NoneMHD>(&cfg_mhd.configMHD)) {
        // do nothing as god intended
    } else {
        shambase::throw_unimplemented();
    }

    // dt += dust _dt
    if (cfg_dust.has_s_j_field()) {
        // we can do it separately because the backreaction is done only through the pressure
        update_derivs_dust_monofluid_tva_Sj(cfg_dust, dt_hydro);
    }
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_noAV(None cfg) {}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_constantAV(
    Constant cfg) {
    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf  = ghost_layout.get_field_idx<Tscal>("uint");
    u32 ivxyz_interf  = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");

    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    auto &part_counts            = storage.part_counts;
    auto &part_counts_with_ghost = storage.part_counts_with_ghost;
    auto &xyz_refs               = storage.positions_with_ghosts;
    auto &pressure_field         = storage.pressure;
    auto &soundspeed_field       = storage.soundspeed;

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> uint_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("uint", "u");
    {
        shambase::get_check_ref(uint_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iuint_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> vxyz_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("vxyz", "v");
    {
        shambase::get_check_ref(vxyz_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tvec>(ivxyz_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
    {
        shambase::get_check_ref(hpart_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(ihpart_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> omega_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("omega", "omega");
    {
        shambase::get_check_ref(omega_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iomega_interf));
                }));
    }

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;

    auto axyz_refs  = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tvec>>("axyz");
    auto duint_refs = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("duint");
    auto gpart_mass
        = solver_graph.get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>("gpart_mass");

    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_u
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_u", "alpha_u");
    {
        shambase::get_check_ref(alpha_u).data = cfg.alpha_u;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_AV", "alpha_AV");
    {
        shambase::get_check_ref(alpha_AV).data = cfg.alpha_AV;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> beta_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("beta_AV", "beta_AV");
    {
        shambase::get_check_ref(beta_AV).data = cfg.beta_AV;
    }

    // with MHD the signal velocity uses the fast magnetosonic speed instead of cs
    if (solver_config.has_field_b_on_rho()) {
        u32 iB_on_rho_interf = ghost_layout.get_field_idx<Tvec>("B/rho");

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> B_on_rho_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("B/rho", "B/rho");
        {
            shambase::get_check_ref(B_on_rho_refs)
                .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tvec>(iB_on_rho_interf));
                    }));
        }

        std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> mu_0
            = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("mu_0", "\\mu_0");
        {
            shambase::get_check_ref(mu_0).data = solver_config.get_constant_mu_0();
        }

        std::shared_ptr<NodeUpdateDerivsConstantAVMHD<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsConstantAVMHD<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                alpha_AV,
                beta_AV,
                mu_0,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                B_on_rho_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    } else {
        std::shared_ptr<NodeUpdateDerivsConstantAV<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsConstantAV<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                alpha_AV,
                beta_AV,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    }
}
template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_mm97(VaryingMM97 cfg) {
    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 ixyz   = pdl.get_field_idx<Tvec>("xyz");
    const u32 ivxyz  = pdl.get_field_idx<Tvec>("vxyz");
    const u32 iaxyz  = pdl.get_field_idx<Tvec>("axyz");
    const u32 iuint  = pdl.get_field_idx<Tscal>("uint");
    const u32 iduint = pdl.get_field_idx<Tscal>("duint");
    const u32 ihpart = pdl.get_field_idx<Tscal>("hpart");

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf  = ghost_layout.get_field_idx<Tscal>("uint");
    u32 ivxyz_interf  = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");

    auto &merged_xyzh                                 = storage.merged_xyzh.get();
    shamrock::solvergraph::Field<Tscal> &omega        = shambase::get_check_ref(storage.omega);
    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    auto &part_counts            = storage.part_counts;
    auto &part_counts_with_ghost = storage.part_counts_with_ghost;
    auto &xyz_refs               = storage.positions_with_ghosts;
    auto &pressure_field         = storage.pressure;
    auto &soundspeed_field       = storage.soundspeed;

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> uint_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("uint", "u");
    {
        shambase::get_check_ref(uint_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iuint_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> vxyz_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("vxyz", "v");
    {
        shambase::get_check_ref(vxyz_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tvec>(ivxyz_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
    { // if was just reset before this call
        shambase::get_check_ref(hpart_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(ihpart_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> omega_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("omega", "omega");
    {
        shambase::get_check_ref(omega_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iomega_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> alpha_av_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("alpha_av", "alpha_av");
    {
        shambase::DistributedData<std::reference_wrapper<PatchDataField<Tscal>>> refs{};
        scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
            refs.add_obj(
                cur_p.id_patch, std::ref(storage.alpha_av_ghost.get().get(cur_p.id_patch)));
        });
        shambase::get_check_ref(alpha_av_refs).set_refs(refs);
    }

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;

    auto axyz_refs  = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tvec>>("axyz");
    auto duint_refs = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("duint");
    auto gpart_mass
        = solver_graph.get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>("gpart_mass");

    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_u
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_u", "alpha_u");
    {
        shambase::get_check_ref(alpha_u).data = cfg.alpha_u;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> beta_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("beta_AV", "beta_AV");
    {
        shambase::get_check_ref(beta_AV).data = cfg.beta_AV;
    }

    if (solver_config.has_field_b_on_rho()) { // common for IMHD & NIMHD
        u32 iB_on_rho_interf = ghost_layout.get_field_idx<Tvec>("B/rho");

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> B_on_rho_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("B/rho", "B/rho");
        {
            shambase::get_check_ref(B_on_rho_refs)
                .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tvec>(iB_on_rho_interf));
                    }));
        }

        std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> mu_0
            = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("mu_0", "\\mu_0");
        {
            shambase::get_check_ref(mu_0).data = solver_config.get_constant_mu_0();
        }

        std::shared_ptr<NodeUpdateDerivsVaryingAlphaAVMHD<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsVaryingAlphaAVMHD<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                beta_AV,
                mu_0,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                alpha_av_refs,
                B_on_rho_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    } else {
        std::shared_ptr<NodeUpdateDerivsVaryingAlphaAV<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsVaryingAlphaAV<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                beta_AV,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                alpha_av_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    }
}
template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_cd10(VaryingCD10 cfg) {
    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 ixyz   = pdl.get_field_idx<Tvec>("xyz");
    const u32 ivxyz  = pdl.get_field_idx<Tvec>("vxyz");
    const u32 iaxyz  = pdl.get_field_idx<Tvec>("axyz");
    const u32 iuint  = pdl.get_field_idx<Tscal>("uint");
    const u32 iduint = pdl.get_field_idx<Tscal>("duint");
    const u32 ihpart = pdl.get_field_idx<Tscal>("hpart");

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf  = ghost_layout.get_field_idx<Tscal>("uint");
    u32 ivxyz_interf  = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");

    auto &merged_xyzh                                 = storage.merged_xyzh.get();
    shamrock::solvergraph::Field<Tscal> &omega        = shambase::get_check_ref(storage.omega);
    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    auto &part_counts            = storage.part_counts;
    auto &part_counts_with_ghost = storage.part_counts_with_ghost;
    auto &xyz_refs               = storage.positions_with_ghosts;
    auto &pressure_field         = storage.pressure;
    auto &soundspeed_field       = storage.soundspeed;

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> uint_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("uint", "u");
    {
        shambase::get_check_ref(uint_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iuint_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> vxyz_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("vxyz", "v");
    {
        shambase::get_check_ref(vxyz_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tvec>(ivxyz_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
    { // if was just reset before this call
        shambase::get_check_ref(hpart_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(ihpart_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> omega_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("omega", "omega");
    {
        shambase::get_check_ref(omega_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iomega_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> alpha_av_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("alpha_av", "alpha_av");
    {
        shambase::DistributedData<std::reference_wrapper<PatchDataField<Tscal>>> refs{};
        scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
            refs.add_obj(
                cur_p.id_patch, std::ref(storage.alpha_av_ghost.get().get(cur_p.id_patch)));
        });
        shambase::get_check_ref(alpha_av_refs).set_refs(refs);
    }

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;

    auto axyz_refs  = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tvec>>("axyz");
    auto duint_refs = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("duint");
    auto gpart_mass
        = solver_graph.get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>("gpart_mass");

    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_u
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_u", "alpha_u");
    {
        shambase::get_check_ref(alpha_u).data = cfg.alpha_u;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> beta_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("beta_AV", "beta_AV");
    {
        shambase::get_check_ref(beta_AV).data = cfg.beta_AV;
    }

    if (solver_config.dust_config.should_use_dust_av()) {
        u32 ndust       = solver_config.dust_config.get_dust_nvar();
        u32 is_j_interf = ghost_layout.get_field_idx<Tscal>("s_j");

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> s_j_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("s_j", "s_j");
        {
            shambase::get_check_ref(s_j_refs).set_refs(
                mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tscal>(is_j_interf));
                    }));
        }

        std::shared_ptr<NodeUpdateDerivsVaryingAlphaAVDustTVA<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsVaryingAlphaAVDustTVA<Tvec, SPHKernel>>(ndust);
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                beta_AV,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                alpha_av_refs,
                s_j_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    } else if (solver_config.has_field_b_on_rho()) { // common for IMHD & NIMHD
        u32 iB_on_rho_interf = ghost_layout.get_field_idx<Tvec>("B/rho");

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> B_on_rho_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("B/rho", "B/rho");
        {
            shambase::get_check_ref(B_on_rho_refs)
                .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tvec>(iB_on_rho_interf));
                    }));
        }

        std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> mu_0
            = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("mu_0", "\\mu_0");
        {
            shambase::get_check_ref(mu_0).data = solver_config.get_constant_mu_0();
        }

        std::shared_ptr<NodeUpdateDerivsVaryingAlphaAVMHD<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsVaryingAlphaAVMHD<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                beta_AV,
                mu_0,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                alpha_av_refs,
                B_on_rho_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    } else {
        std::shared_ptr<NodeUpdateDerivsVaryingAlphaAV<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsVaryingAlphaAV<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                beta_AV,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                alpha_av_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    }
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_disc_visco(
    ConstantDisc cfg) {
    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf  = ghost_layout.get_field_idx<Tscal>("uint");
    u32 ivxyz_interf  = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");

    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    auto &part_counts            = storage.part_counts;
    auto &part_counts_with_ghost = storage.part_counts_with_ghost;
    auto &xyz_refs               = storage.positions_with_ghosts;
    auto &pressure_field         = storage.pressure;
    auto &soundspeed_field       = storage.soundspeed;

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> uint_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("uint", "u");
    {
        shambase::get_check_ref(uint_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iuint_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> vxyz_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("vxyz", "v");
    {
        shambase::get_check_ref(vxyz_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tvec>(ivxyz_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
    {
        shambase::get_check_ref(hpart_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(ihpart_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> omega_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("omega", "omega");
    {
        shambase::get_check_ref(omega_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iomega_interf));
                }));
    }

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;

    auto axyz_refs  = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tvec>>("axyz");
    auto duint_refs = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("duint");
    auto gpart_mass
        = solver_graph.get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>("gpart_mass");

    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_u
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_u", "alpha_u");
    {
        shambase::get_check_ref(alpha_u).data = cfg.alpha_u;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_AV", "alpha_AV");
    {
        shambase::get_check_ref(alpha_AV).data = cfg.alpha_AV;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> beta_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("beta_AV", "beta_AV");
    {
        shambase::get_check_ref(beta_AV).data = cfg.beta_AV;
    }

    // with MHD the signal velocity uses the fast magnetosonic speed instead of cs
    // @@@ not entirely sure that's correct, maybe only if alfven point not
    // reached within the disc ?
    if (solver_config.has_field_b_on_rho()) {
        u32 iB_on_rho_interf = ghost_layout.get_field_idx<Tvec>("B/rho");

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> B_on_rho_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("B/rho", "B/rho");
        {
            shambase::get_check_ref(B_on_rho_refs)
                .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tvec>(iB_on_rho_interf));
                    }));
        }

        std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> mu_0
            = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("mu_0", "\\mu_0");
        {
            shambase::get_check_ref(mu_0).data = solver_config.get_constant_mu_0();
        }

        std::shared_ptr<NodeUpdateDerivsConstantDiscAVMHD<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsConstantDiscAVMHD<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                alpha_AV,
                beta_AV,
                mu_0,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                B_on_rho_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    } else {
        std::shared_ptr<NodeUpdateDerivsConstantDiscAV<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsConstantDiscAV<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                alpha_AV,
                beta_AV,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    }
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_mhd(IdealMHD cfg) {
    update_derivs_mhd_impl(
        shamrock::sph::mhd::MHDType::Ideal,
        cfg.sigma_mhd,
        cfg.alpha_B,
        /*etaO=*/Tscal(0),
        /*etaH=*/Tscal(0),
        /*etaAD=*/Tscal(0),
        /*eta_fields=*/false,
        cfg.tensile_corr,
        cfg.density_weighting);
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_nimhd(NonIdealMHD cfg) {
    update_derivs_mhd_impl(
        shamrock::sph::mhd::MHDType::NonIdeal,
        cfg.sigma_mhd,
        cfg.alpha_B,
        cfg.etaO,
        cfg.etaH,
        cfg.etaAD,
        /*eta_fields=*/cfg.eta_fields || cfg.eta_semi_constant,
        cfg.tensile_corr,
        cfg.density_weighting);
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_mhd_impl(
    shamrock::sph::mhd::MHDType mhd_mode,
    Tscal sigma_mhd,
    Tscal alpha_B,
    Tscal etaO,
    Tscal etaH,
    Tscal etaAD,
    bool eta_fields,
    TensileCorrection tensile_corr,
    MHDDensityWeighting density_weighting) {

    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;
    using shamrock::solvergraph::FieldRefs;
    using shamrock::solvergraph::IDataEdge;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    bool do_MHD_debug = solver_config.do_MHD_debug();
    bool do_nimhd     = solver_config.do_nimhd();

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());

    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;

    // refs to a field of the merged ghost layer
    auto ghost_refs = [&](auto type_tag, const std::string &name, const std::string &tex) {
        using T    = typename decltype(type_tag)::type;
        u32 ifield = ghost_layout.get_field_idx<T>(name);
        auto refs  = FieldRefs<T>::make_shared(name, tex);
        refs->set_refs(mpdats.map<std::reference_wrapper<PatchDataField<T>>>(
            [&](u64 id, PatchDataLayer &mpdat) {
                return std::ref(mpdat.get_field<T>(ifield));
            }));
        return refs;
    };

    // refs to a field of the patchdata (no ghosts)
    auto pdat_refs = [&](auto type_tag, const std::string &name, const std::string &tex) {
        using T    = typename decltype(type_tag)::type;
        u32 ifield = pdl.get_field_idx<T>(name);
        auto refs  = FieldRefs<T>::make_shared(name, tex);
        shambase::DistributedData<std::reference_wrapper<PatchDataField<T>>> field_refs;
        scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
            field_refs.add_obj(cur_p.id_patch, std::ref(pdat.get_field<T>(ifield)));
        });
        refs->set_refs(field_refs);
        return refs;
    };

    auto make_scal = [](const std::string &name, const std::string &tex, Tscal value) {
        auto edge  = IDataEdge<Tscal>::make_shared(name, tex);
        edge->data = value;
        return edge;
    };

    using tag_vec  = std::type_identity<Tvec>;
    using tag_scal = std::type_identity<Tscal>;

    auto gpart_mass = solver_graph.get_edge_ptr<IDataEdge<Tscal>>("gpart_mass");

    auto mu_0_edge      = make_scal("mu_0", "\\mu_0", solver_config.get_constant_mu_0());
    auto sigma_mhd_edge = make_scal("sigma_mhd", "\\sigma_{\\rm mhd}", sigma_mhd);
    auto alpha_B_edge   = make_scal("alpha_B", "\\alpha_B", alpha_B);
    auto eta_o_const    = make_scal("etaO", "\\eta_O", etaO);
    auto eta_h_const    = make_scal("etaH", "\\eta_H", etaH);
    auto eta_ad_const   = make_scal("etaAD", "\\eta_{AD}", etaAD);

    auto vxyz_refs      = ghost_refs(tag_vec{}, "vxyz", "v");
    auto hpart_refs     = ghost_refs(tag_scal{}, "hpart", "h");
    auto omega_refs     = ghost_refs(tag_scal{}, "omega", "\\Omega");
    auto B_on_rho_refs  = ghost_refs(tag_vec{}, "B/rho", "B/\\rho");
    auto psi_on_ch_refs = ghost_refs(tag_scal{}, "psi/ch", "\\psi/c_h");

    auto axyz_refs       = solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz");
    auto duint_refs      = solver_graph.get_edge_ptr<FieldRefs<Tscal>>("duint");
    auto dB_on_rho_refs  = solver_graph.get_edge_ptr<FieldRefs<Tvec>>("dB/rho");
    auto dpsi_on_ch_refs = solver_graph.get_edge_ptr<FieldRefs<Tscal>>("dpsi/ch");
    auto drho_dt_refs    = pdat_refs(tag_scal{}, "drho/dt", "d\\rho/dt");

    using OptVec  = std::optional<std::shared_ptr<FieldRefs<Tvec>>>;
    using OptScal = std::optional<std::shared_ptr<FieldRefs<Tscal>>>;

    OptVec J_refs = std::nullopt;
    if (do_nimhd) {
        auto refs = FieldRefs<Tvec>::make_shared("J", "\\mathbf{J}");
        refs->set_refs(storage.MagCurrentJ_ghost.get()
                           .template map<std::reference_wrapper<PatchDataField<Tvec>>>(
                               [&](u64 id, PatchDataField<Tvec> &J) {
                                   return std::ref(J);
                               }));
        J_refs = refs;
    }

    OptScal eta_o_refs  = std::nullopt;
    OptScal eta_h_refs  = std::nullopt;
    OptScal eta_ad_refs = std::nullopt;
    if (eta_fields) {
        eta_o_refs  = ghost_refs(tag_scal{}, "eta_o", "\\eta_O");
        eta_h_refs  = ghost_refs(tag_scal{}, "eta_h", "\\eta_H");
        eta_ad_refs = ghost_refs(tag_scal{}, "eta_ad", "\\eta_{AD}");
    }

    OptVec mag_pressure_refs = std::nullopt;
    OptVec mag_tension_refs  = std::nullopt;
    OptVec gas_pressure_refs = std::nullopt;
    OptVec tensile_corr_refs = std::nullopt;
    OptScal psi_propag_refs  = std::nullopt;
    OptScal psi_diff_refs    = std::nullopt;
    OptScal psi_cons_refs    = std::nullopt;
    OptScal u_mhd_refs       = std::nullopt;
    if (do_MHD_debug) {
        mag_pressure_refs = pdat_refs(tag_vec{}, "mag_pressure", "mag_pressure");
        mag_tension_refs  = pdat_refs(tag_vec{}, "mag_tension", "mag_tension");
        gas_pressure_refs = pdat_refs(tag_vec{}, "gas_pressure", "gas_pressure");
        tensile_corr_refs = pdat_refs(tag_vec{}, "tensile_corr", "tensile_corr");
        psi_propag_refs   = pdat_refs(tag_scal{}, "psi_propag", "psi_propag");
        psi_diff_refs     = pdat_refs(tag_scal{}, "psi_diff", "psi_diff");
        psi_cons_refs     = pdat_refs(tag_scal{}, "psi_cons", "psi_cons");
        u_mhd_refs        = pdat_refs(tag_scal{}, "u_mhd", "u_mhd");
    }

    std::shared_ptr<NodeUpdateDerivsMHD<Tvec, SPHKernel>> node
        = std::make_shared<NodeUpdateDerivsMHD<Tvec, SPHKernel>>(
            mhd_mode, tensile_corr, density_weighting, do_nimhd, eta_fields, do_MHD_debug);
    {
        node->set_edges(
            gpart_mass,
            mu_0_edge,
            sigma_mhd_edge,
            alpha_B_edge,
            eta_o_const,
            eta_h_const,
            eta_ad_const,
            storage.part_counts,
            storage.part_counts_with_ghost,
            storage.positions_with_ghosts,
            vxyz_refs,
            hpart_refs,
            omega_refs,
            storage.soundspeed,
            storage.pressure,
            B_on_rho_refs,
            psi_on_ch_refs,
            storage.neigh_cache,
            J_refs,
            eta_o_refs,
            eta_h_refs,
            eta_ad_refs,
            axyz_refs,
            duint_refs,
            dB_on_rho_refs,
            dpsi_on_ch_refs,
            drho_dt_refs,
            mag_pressure_refs,
            mag_tension_refs,
            gas_pressure_refs,
            tensile_corr_refs,
            psi_propag_refs,
            psi_diff_refs,
            psi_cons_refs,
            u_mhd_refs);
    }
    node->evaluate();
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_dust_monofluid_tva_Sj(
    DustConfig cfg, Tscal dt_hydro) {

    using MonofluidTVA = typename DustConfig::MonofluidTVA;

    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 ixyz     = pdl.get_field_idx<Tvec>("xyz");
    const u32 ivxyz    = pdl.get_field_idx<Tvec>("vxyz");
    const u32 iaxyz    = pdl.get_field_idx<Tvec>("axyz");
    const u32 ihpart   = pdl.get_field_idx<Tscal>("hpart");
    const u32 is_j     = pdl.get_field_idx<Tscal>("s_j");
    const u32 ids_j_dt = pdl.get_field_idx<Tscal>("ds_j_dt");

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 ivxyz_interf  = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");
    u32 is_j_interf   = ghost_layout.get_field_idx<Tscal>("s_j");

    u32 ndust = cfg.get_dust_nvar();

    auto &merged_xyzh                                 = storage.merged_xyzh.get();
    shamrock::solvergraph::Field<Tscal> &omega        = shambase::get_check_ref(storage.omega);
    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    auto &part_counts            = storage.part_counts;
    auto &part_counts_with_ghost = storage.part_counts_with_ghost;
    auto &xyz_refs               = storage.positions_with_ghosts;
    auto &pressure_field         = storage.pressure;

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;
    auto gpart_mass
        = solver_graph.get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>("gpart_mass");

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> vxyz_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("vxyz", "v");
    {
        shambase::get_check_ref(vxyz_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tvec>(ivxyz_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
    { // if was just reset before this call
        shambase::get_check_ref(hpart_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(ihpart_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> omega_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("omega", "omega");
    {
        shambase::get_check_ref(omega_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iomega_interf));
                }));
    }

    // s_j_interf
    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> s_j_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("s_j", "s_j");
    {
        shambase::get_check_ref(s_j_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(is_j_interf));
                }));
    }

    auto t_j_field
        = storage.solver_graph.template get_edge_ptr<shamrock::solvergraph::Field<Tscal>>("Ts_j");

    std::shared_ptr<shamrock::solvergraph::Field<Tscal>> Ttilde_sj_field
        = std::make_shared<shamrock::solvergraph::Field<Tscal>>(ndust, "Ttilde_sj", "Ttilde_sj");

    auto ds_j_dt_refs
        = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("ds_j_dt");

    std::shared_ptr<ComputeDustTtilde<Tvec, SPHKernel>> node_tj
        = std::make_shared<ComputeDustTtilde<Tvec, SPHKernel>>(ndust);
    {
        node_tj->set_edges(
            gpart_mass, part_counts_with_ghost, hpart_refs, s_j_refs, t_j_field, Ttilde_sj_field);
    }
    node_tj->evaluate();

    MonofluidTVA &cfg_monofluid_tva
        = shambase::get_check_ref((std::get_if<MonofluidTVA>(&cfg.current_mode)));

    // the pair gate is independent of the limiter choice; when combined with the smooth limiter
    // it replaces its per-particle xi switch
    const bool use_pair_gate = cfg_monofluid_tva.pair_gate_s_positivity_limiter;

    std::shared_ptr<NodeUpdateDerivsMonofluidTVA<Tvec, SPHKernel>> node
        = std::make_shared<NodeUpdateDerivsMonofluidTVA<Tvec, SPHKernel>>(ndust, use_pair_gate);
    {
        node->set_edges(
            gpart_mass,
            part_counts,
            part_counts_with_ghost,
            xyz_refs,
            hpart_refs,
            vxyz_refs,
            omega_refs,
            pressure_field,
            s_j_refs,
            Ttilde_sj_field,
            storage.neigh_cache,
            ds_j_dt_refs);
    }
    node->evaluate();

    if (DustEvolCoalaCoag<Tscal> *cfg_evol
        = std::get_if<DustEvolCoalaCoag<Tscal>>(&cfg.dust_evol_config)) {

        auto massgrid  = shamrock::solvergraph::IDataEdge<std::vector<Tscal>>::make_shared("", "");
        massgrid->data = cfg_evol->massgrid;

        auto tabflux_coag
            = shamrock::solvergraph::IDataEdge<std::vector<Tscal>>::make_shared("", "");
        tabflux_coag->data = cfg_evol->tabflux_coag;

        auto rhodust_eps  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
        rhodust_eps->data = cfg_evol->rhodust_eps;

        auto tau_frac  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
        tau_frac->data = cfg_evol->tau_frac;

        auto vfrag_threshold  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
        vfrag_threshold->data = cfg_evol->vfrag_threshold;

        auto dt_hydro_edge  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
        dt_hydro_edge->data = dt_hydro;

        std::shared_ptr<shamrock::solvergraph::Field<Tvec>> grad_P_on_rho
            = std::make_shared<shamrock::solvergraph::Field<Tvec>>(1, "grad P/rho", "grad P/rho");

        std::shared_ptr<shamrock::solvergraph::Field<Tvec>> delta_v
            = std::make_shared<shamrock::solvergraph::Field<Tvec>>(ndust, "Delta v", "Delta v");

        std::shared_ptr<shamrock::solvergraph::Field<Tscal>> S_coag
            = std::make_shared<shamrock::solvergraph::Field<Tscal>>(ndust, "S_coag", "S_coag");

        auto press_grad_node      = std::make_shared<NodeComputePressureGrad<Tvec, SPHKernel>>();
        auto delta_v_node         = std::make_shared<MonoFluidTVADeltav<Tvec, SPHKernel>>(ndust);
        auto node                 = std::make_shared<NodeEvolveDustCOALASourceTerm<Tvec>>(ndust);
        auto node_add_source_term = std::make_shared<NodeMonofluidTVAAddSourceTerm<Tvec>>(ndust);

        press_grad_node->set_edges(
            gpart_mass,
            part_counts,
            part_counts_with_ghost,
            xyz_refs,
            hpart_refs,
            omega_refs,
            pressure_field,
            storage.neigh_cache,
            grad_P_on_rho);

        delta_v_node->set_edges(
            gpart_mass, part_counts, hpart_refs, grad_P_on_rho, s_j_refs, t_j_field, delta_v);

        node->set_edges(
            rhodust_eps,
            vfrag_threshold,
            massgrid,
            tabflux_coag,
            part_counts,
            s_j_refs,
            delta_v,
            S_coag);

        node_add_source_term->set_edges(
            part_counts, rhodust_eps, tau_frac, dt_hydro_edge, S_coag, s_j_refs, ds_j_dt_refs);

        press_grad_node->evaluate();
        delta_v_node->evaluate();
        node->evaluate();

        // here we could compute the sum of S_coag to see if we are fucking up the dust mass
        // conservation

        node_add_source_term->evaluate();
    }

    if (cfg_monofluid_tva.smooth_s_positivity_limiter) {
        // with the pair gate the xi switch was already applied pairwise in the TVA derivative,
        // only the restoring term (phi) remains
        std::shared_ptr<NodeMonofluidTVASmoothSPositivityLimiter<Tvec>> node_limiter
            = std::make_shared<NodeMonofluidTVASmoothSPositivityLimiter<Tvec>>(
                ndust, !use_pair_gate);
        {
            node_limiter->set_edges(part_counts, s_j_refs, Ttilde_sj_field, ds_j_dt_refs);
        }
        node_limiter->evaluate();
    }

    if (cfg_monofluid_tva.pure_diffusion_mode) {
        // reset accelerations & du/dt to 0

        const u32 iaxyz  = pdl.get_field_idx<Tvec>("axyz");
        const u32 iduint = pdl.get_field_idx<Tscal>("duint");

        scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
            pdat.get_field_buf_ref<Tvec>(iaxyz).fill({0, 0, 0});
            pdat.get_field_buf_ref<Tscal>(iduint).fill(0);
        });
    }
}

using namespace shammath;
template class shammodels::sph::modules::UpdateDerivs<f64_3, M4>;
template class shammodels::sph::modules::UpdateDerivs<f64_3, M6>;
template class shammodels::sph::modules::UpdateDerivs<f64_3, M8>;

template class shammodels::sph::modules::UpdateDerivs<f64_3, C2>;
template class shammodels::sph::modules::UpdateDerivs<f64_3, C4>;
template class shammodels::sph::modules::UpdateDerivs<f64_3, C6>;
