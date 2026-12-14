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
 * @file BuildGhostInterfaceIdTable.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Solvergraph node selecting the ids of the particles sent through each ghost interface
 *
 */

#include "shambackends/vec.hpp"
#include "shammodels/sph/BasicSPHGhosts.hpp"
#include "shamrock/solvergraph/DDSharedScalar.hpp"
#include "shamrock/solvergraph/IFieldRefs.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::IFieldRefs<Tvec>, positions)                                       \
    X_RO(shamrock::solvergraph::DDSharedScalar<InterfaceBuildInfos>, interface_infos)              \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldRefs<Tscal>, hpart)                                 \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::DDSharedScalar<InterfaceIdTable>, interface_id_table)

namespace shammodels::sph::modules {

    /**
     * @brief Build the id table of every ghost interface
     *
     * For each interface (sender -> receiver) described in `interface_infos`, select the ids of
     * the particles of the sender patch that lie within the interface cut volume.
     *
     * If the optional `hpart` edge is set, the per particle object-group criterion is used
     * instead: a sender particle b of interaction radius l_b = h_b * h_evol_max * rkern is kept
     * if it lies in the extended receiver box `recv_ext` (it is in the ball of a receiver
     * particle) or within l_b of the receiver box `recv_box` (a receiver particle is in its
     * ball). This selects a subset of the cut volume selection. Interfaces
     * that end up empty are dropped, as are interfaces whose sender is not in `positions` (which
     * only holds non-empty patches). A warning is emitted if the ghost volume of a patch is too
     * large compared to the patch itself.
     *
     * @tparam Tvec position vector type
     */
    template<class Tvec>
    class BuildGhostInterfaceIdTable : public shamrock::solvergraph::INode {

        using GhostHandle         = BasicSPHGhostHandler<Tvec>;
        using InterfaceBuildInfos = typename GhostHandle::InterfaceBuildInfos;
        using InterfaceIdTable    = typename GhostHandle::InterfaceIdTable;
        using Tscal               = shambase::VecComponent<Tvec>;

        /// the interaction radius of a particle is h * h_evol_max * rkern (only used with `hpart`)
        Tscal h_evol_max;
        Tscal rkern;

        public:
        /**
         * @param h_evol_max tolerance on h applied to the interaction radius
         * @param rkern kernel radius
         */
        BuildGhostInterfaceIdTable(Tscal h_evol_max, Tscal rkern)
            : h_evol_max(h_evol_max), rkern(rkern) {}

        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        void _impl_evaluate_internal();

        inline virtual std::string _impl_get_label() const { return "BuildGhostInterfaceIdTable"; };

        virtual std::string _impl_get_tex() const;
    };

} // namespace shammodels::sph::modules

#undef NODE_EDGES
