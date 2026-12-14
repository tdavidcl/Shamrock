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
 * @file ComputeGhostMargins.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Solvergraph node computing the per direction ghost margins of every patch
 *
 */

#include "shambackends/vec.hpp"
#include "shammath/CoordRange.hpp"
#include "shammodels/sph/GhostMargins.hpp"
#include "shamrock/scheduler/PatchScheduler.hpp"
#include "shamrock/solvergraph/IFieldRefs.hpp"
#include "shamrock/solvergraph/PatchtreeFieldEdge.hpp"
#include "shamrock/solvergraph/ScalarsEdge.hpp"
#include "shamrock/solvergraph/SerialPatchTreeEdge.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::IFieldRefs<Tvec>, positions)                                       \
    X_RO(shamrock::solvergraph::IFieldRefs<Tscal>, hpart)                                          \
    X_RO(shamrock::solvergraph::ScalarsEdge<shammath::CoordRange<Tvec>>, local_patch_boxes)        \
    X_RO(shamrock::solvergraph::SerialPatchTreeRefEdge<Tvec>, patch_tree)                          \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::ScalarsEdge<GhostMargins<Tvec>>, margins)                          \
    X_RW(shamrock::solvergraph::PatchtreeFieldEdge<GhostMargins<Tvec>>, margins_tree)

namespace shammodels::sph::modules {

    /**
     * @brief Compute the per direction ghost margins lambda of every patch
     *
     * For each local patch P of box `local_patch_boxes`, with particles b at `positions` r_b and
     * interaction radius l_b = h_b * h_evol_max * rkern,
     * `lambda^- = max(P.lower - min_b(r_b - l_b), 0)` and
     * `lambda^+ = max(max_b(r_b + l_b) - P.upper, 0)` (componentwise). Patches absent from
     * `positions` (empty patches) get the lowest representable margins, as the uniform path
     * does for their interaction radius.
     *
     * The local margins are gathered on every rank (`margins`, every global patch) and reduced up
     * the patch tree with a componentwise max (`margins_tree`): children boxes are within their
     * parent box and margins are >= 0, so the parent box extended by the reduced margins contains
     * every extended child box.
     *
     * Only min / max reductions are involved, so the result does not depend on the reduction
     * order (deterministic).
     *
     * @tparam Tvec position vector type
     */
    template<class Tvec>
    class ComputeGhostMargins : public shamrock::solvergraph::INode {

        using Tscal   = shambase::VecComponent<Tvec>;
        using Margins = GhostMargins<Tvec>;

        PatchScheduler &sched;
        Tscal h_evol_max;
        Tscal rkern;

        public:
        /**
         * @param sched patch scheduler (patch list for the gather, patch tree reduction)
         * @param h_evol_max tolerance on h applied to the interaction radius
         * @param rkern kernel radius
         */
        ComputeGhostMargins(PatchScheduler &sched, Tscal h_evol_max, Tscal rkern)
            : sched(sched), h_evol_max(h_evol_max), rkern(rkern) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal();

        inline virtual std::string _impl_get_label() const { return "ComputeGhostMargins"; };

        virtual std::string _impl_get_tex() const;
    };

} // namespace shammodels::sph::modules

#undef NODE_EDGES
