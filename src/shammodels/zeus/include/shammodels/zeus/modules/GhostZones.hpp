// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#pragma once

/**
 * @file GhostZones.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambackends/vec.hpp"
#include "shammodels/common/modules/FindGhostLayerCandidates.hpp"
#include "shammodels/zeus/Solver.hpp"
#include "shammodels/zeus/modules/SolverStorage.hpp"
#include "shamrock/solvergraph/DDSharedBuffers.hpp"
#include "shamrock/solvergraph/DDSharedScalar.hpp"
#include "shamrock/solvergraph/PatchDataLayerRefs.hpp"
#include "shamrock/solvergraph/RankGetter.hpp"
#include "shamrock/solvergraph/ScalarEdge.hpp"
#include "shamrock/solvergraph/ScalarsEdge.hpp"
#include "shamrock/solvergraph/SerialPatchTreeEdge.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"

namespace shammodels::zeus::modules {

    template<class Tvec, class TgridVec>
    class GhostZones {
        public:
        using Tscal              = shambase::VecComponent<Tvec>;
        using Tgridscal          = shambase::VecComponent<TgridVec>;
        static constexpr u32 dim = shambase::VectorProperties<Tvec>::dimension;

        using Config  = SolverConfig<Tvec, TgridVec>;
        using Storage = SolverStorage<Tvec, TgridVec, u64>;

        ShamrockCtx &context;
        Config &solver_config;
        Storage &storage;

        GhostZones(ShamrockCtx &context, Config &solver_config, Storage &storage)
            : context(context), solver_config(solver_config), storage(storage) {}

        /// Find the cells of each patch that are in the ghost layer of the other patches
        void build_ghost_cache();

        /// Set storage.merged_patchdata_ghost to the patch fields followed by their ghost layers
        void exchange_ghost();

        private:
        inline PatchScheduler &scheduler() { return shambase::get_check_ref(context.sched); }

        // edges of the ghost layer nodes, shared by build_ghost_cache and exchange_ghost

        std::shared_ptr<shamrock::solvergraph::RankGetter> patch_rank_owner
            = std::make_shared<shamrock::solvergraph::RankGetter>(
                [this](u64 id) -> u32 {
                    return scheduler().get_patch_rank_owner(id);
                },
                "patch_rank_owner",
                "rank");

        std::shared_ptr<shamrock::solvergraph::IDataEdge<std::vector<u64>>> local_patch_ids
            = std::make_shared<shamrock::solvergraph::IDataEdge<std::vector<u64>>>(
                "local_patch_ids", "local_patch_ids");

        std::shared_ptr<shamrock::solvergraph::ScalarEdge<shammath::AABB<TgridVec>>> sim_box_edge
            = std::make_shared<shamrock::solvergraph::ScalarEdge<shammath::AABB<TgridVec>>>(
                "sim_box", "sim_box");

        std::shared_ptr<shamrock::solvergraph::SerialPatchTreeRefEdge<TgridVec>> patch_tree
            = std::make_shared<shamrock::solvergraph::SerialPatchTreeRefEdge<TgridVec>>(
                "sptree", "sptree");

        std::shared_ptr<shamrock::solvergraph::ScalarsEdge<shammath::AABB<TgridVec>>>
            global_patch_boxes
            = std::make_shared<shamrock::solvergraph::ScalarsEdge<shammath::AABB<TgridVec>>>(
                "global_patch_boxes", "global_patch_boxes");

        std::shared_ptr<shamrock::solvergraph::PatchDataLayerRefs> source_patches
            = std::make_shared<shamrock::solvergraph::PatchDataLayerRefs>(
                "source_patches", "P_{\\rm source}");

        std::shared_ptr<
            shamrock::solvergraph::DDSharedScalar<common::modules::GhostLayerCandidateInfos>>
            ghost_layers_candidates = std::make_shared<
                shamrock::solvergraph::DDSharedScalar<common::modules::GhostLayerCandidateInfos>>(
                "ghost_layers_candidates", "ghost_layers_candidates");

        std::shared_ptr<shamrock::solvergraph::DDSharedBuffers<u32>> idx_in_ghost
            = std::make_shared<shamrock::solvergraph::DDSharedBuffers<u32>>(
                "idx_in_ghost", "idx_in_ghost");
    };
} // namespace shammodels::zeus::modules
