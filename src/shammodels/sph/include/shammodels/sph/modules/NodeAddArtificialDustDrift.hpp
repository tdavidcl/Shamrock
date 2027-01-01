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
 * @file NodeAddArtificialDustDrift.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Add an artificial (non-physical) drift to the dust differential velocities
 *
 */

#include "shambackends/kernel_call_distrib.hpp"
#include "shambackends/vec.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"
#include "shamsys/NodeInstance.hpp"

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    /* counts */                                                                                   \
    X_RO(shamrock::solvergraph::Indexes<u32>, part_counts)                                         \
                                                                                                   \
    /* scalars */                                                                                  \
    X_RO(shamrock::solvergraph::IDataEdge<Tvec>, artificial_drift_acceleration)                    \
                                                                                                   \
    /* fields */                                                                                   \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, t_j)                                            \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, delta_v)                                         \
                                                                                                   \
    /* outputs */                                                                                  \
    X_RW(shamrock::solvergraph::IFieldSpan<Tvec>, delta_v_with_drift)

namespace shammodels::sph::modules {

    /**
     * @brief delta_v_with_drift_j = delta_v_j + t_j * artificial_drift_acceleration
     *
     * Written to a separate field, such that only the consumers of delta_v_with_drift (COALA) see
     * the artificial term.
     */
    template<class Tvec>
    class NodeAddArtificialDustDrift : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        u32 ndust;

        public:
        NodeAddArtificialDustDrift(u32 ndust) : ndust(ndust) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {

            __shamrock_stack_entry();

            auto edges = get_edges();

            auto &part_counts = edges.part_counts.indexes;

            edges.t_j.check_sizes(part_counts);
            edges.delta_v.check_sizes(part_counts);
            edges.delta_v_with_drift.ensure_sizes(part_counts);

            const Tvec drift_acc = edges.artificial_drift_acceleration.data;

            auto total_specie_count = part_counts.template map<u32>([&](u64 id, u32 count) {
                return count * ndust;
            });

            sham::distributed_data_kernel_call(
                shamsys::instance::get_compute_scheduler_ptr(),
                sham::DDMultiRef{edges.t_j.get_spans(), edges.delta_v.get_spans()},
                sham::DDMultiRef{edges.delta_v_with_drift.get_spans()},
                total_specie_count,
                [drift_acc](
                    u32 i,
                    const Tscal *__restrict t_j,
                    const Tvec *__restrict delta_v,
                    Tvec *__restrict delta_v_with_drift) {
                    delta_v_with_drift[i] = delta_v[i] + t_j[i] * drift_acc;
                });
        }

        inline virtual std::string _impl_get_label() const { return "NodeAddArtificialDustDrift"; };

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                Artificial (non-physical) dust drift

                \begin{align}
                {delta_v_with_drift}_{i,j} &= {delta_v}_{i,j}
                    + {t_j}_{i,j} \, {artificial_drift_acceleration} \\
                i &\in [0,{part_counts}) \\
                j &\in [0,{ndust})
                \end{align}
            )tex";

            replace_edges_tex_symbols(tex);

            shambase::replace_all(tex, "{ndust}", sham::format("{}", ndust));

            return tex;
        };
    };
} // namespace shammodels::sph::modules

#undef NODE_EDGES
