// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file GhostZones.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/stacktrace.hpp"
#include "shambase/time.hpp"
#include "shammodels/zeus/modules/GhostZones.hpp"
#include "shammodels/common/modules/ExtractGhostLayer.hpp"
#include "shammodels/common/modules/FindGhostLayerIndices.hpp"
#include "shammodels/common/modules/FuseGhostLayer.hpp"
#include "shammodels/common/modules/TransformGhostLayer.hpp"
#include "shamrock/scheduler/InterfacesUtility.hpp"
#include "shamrock/solvergraph/CopyPatchDataLayerFields.hpp"
#include "shamrock/solvergraph/ExchangeGhostLayer.hpp"
#include "shamrock/solvergraph/PatchDataLayerDDShared.hpp"
#include "shamrock/solvergraph/PatchDataLayerEdge.hpp"

namespace {

    using namespace shammodels::common::modules;

    /// Zeus only supports periodic boundaries
    constexpr GhostLayerGenMode ghost_layer_gen_mode{
        GhostType::Periodic, GhostType::Periodic, GhostType::Periodic};

} // namespace

template<class Tvec, class TgridVec>
void shammodels::zeus::modules::GhostZones<Tvec, TgridVec>::build_ghost_cache() {

    StackEntry stack_loc{};

    using namespace shamrock::patch;

    // set the inputs
    SimulationBoxInfo &sim_box = scheduler().get_sim_box();
    auto [bmin, bmax]          = sim_box.get_bounding_box<TgridVec>();
    auto transf                = sim_box.get_patch_transform<TgridVec>();

    sim_box_edge->value    = shammath::AABB<TgridVec>(bmin, bmax);
    patch_tree->patch_tree = std::ref(storage.serial_patch_tree.get());

    scheduler().for_each_global_patch([&](const Patch &p) {
        auto pbounds = transf.to_obj_coord(p);
        global_patch_boxes->values.add_obj(
            p.id_patch, shammath::AABB<TgridVec>{pbounds.lower, pbounds.upper});
    });

    scheduler().for_each_local_patch([&](const Patch &p) {
        local_patch_ids->data.push_back(p.id_patch);
    });

    scheduler().for_each_patchdata_nonempty([&](const Patch &p, PatchDataLayer &pdat) {
        source_patches->patchdatas.add_obj(p.id_patch, std::ref(pdat));
    });

    // find which cells are in the ghost layer of another patch
    FindGhostLayerCandidates<TgridVec> find_candidates(ghost_layer_gen_mode);
    find_candidates.set_edges(
        local_patch_ids, sim_box_edge, patch_tree, global_patch_boxes, ghost_layers_candidates);
    find_candidates.evaluate();

    FindGhostLayerIndices<TgridVec> find_indices(ghost_layer_gen_mode);
    find_indices.set_edges(
        sim_box_edge, source_patches, ghost_layers_candidates, global_patch_boxes, idx_in_ghost);
    find_indices.evaluate();
}

template<class Tvec, class TgridVec>
void shammodels::zeus::modules::GhostZones<Tvec, TgridVec>::exchange_ghost() {

    StackEntry stack_loc{};

    shambase::Timer timer_interf;
    timer_interf.start();

    using namespace shamrock::patch;
    using namespace shamrock;

    using AMRBlock = typename Config::AMRBlock;

    // setup ghost layout
    storage.ghost_layout.set(std::make_shared<shamrock::patch::PatchDataLayerLayout>());
    std::shared_ptr<shamrock::patch::PatchDataLayerLayout> ghost_layout_ptr
        = storage.ghost_layout.get();
    shamrock::patch::PatchDataLayerLayout &ghost_layout = shambase::get_check_ref(ghost_layout_ptr);

    ghost_layout.add_field<TgridVec>("cell_min", 1);
    ghost_layout.add_field<TgridVec>("cell_max", 1);
    ghost_layout.add_field<Tscal>("rho", AMRBlock::block_size);
    ghost_layout.add_field<Tscal>("eint", AMRBlock::block_size);
    ghost_layout.add_field<Tvec>("vel", AMRBlock::block_size);

    auto merged_patchdata = std::make_shared<solvergraph::PatchDataLayerEdge>(
        "merged_patchdata_ghost", "patchdata_{\\rm ghost}", ghost_layout_ptr);
    auto ghost_layer
        = std::make_shared<solvergraph::PatchDataLayerDDShared>("ghost_layer", "ghost_layer");

    // copy the patch fields, then append the ghost layers received from the other patches
    solvergraph::CopyPatchDataLayerFields copy_fields(
        scheduler().get_layout_ptr_old(), ghost_layout_ptr);
    copy_fields.set_edges(source_patches, merged_patchdata);
    copy_fields.evaluate();

    ExtractGhostLayer extract_gz(ghost_layout_ptr);
    extract_gz.set_edges(merged_patchdata, idx_in_ghost, ghost_layer);
    extract_gz.evaluate();

    TransformGhostLayer<Tvec, TgridVec> transform_gz(
        ghost_layer_gen_mode, true, true, true, ghost_layout_ptr);
    transform_gz.set_edges(sim_box_edge, ghost_layers_candidates, ghost_layer);
    transform_gz.evaluate();

    solvergraph::ExchangeGhostLayer exchange_gz(ghost_layout_ptr);
    exchange_gz.set_edges(patch_rank_owner, ghost_layer);
    exchange_gz.evaluate();

    FuseGhostLayer fuse_gz{};
    fuse_gz.set_edges(ghost_layer, merged_patchdata);
    fuse_gz.evaluate();

    storage.merged_patchdata_ghost.set(
        merged_patchdata->extract_patchdatas().template map<MergedPatchData>(
            [&](u64 id_patch, PatchDataLayer &pdat) {
                u32 total_elements = pdat.get_obj_cnt();
                return MergedPatchData{
                    .original_elements = source_patches->get(id_patch).get_obj_cnt(),
                    .total_elements    = total_elements,
                    .pdat              = std::move(pdat),
                    .pdl               = ghost_layout};
            }));

    timer_interf.stop();
    storage.timings_details.interface += timer_interf.elapsed_sec();
}

template class shammodels::zeus::modules::GhostZones<f64_3, i64_3>;
