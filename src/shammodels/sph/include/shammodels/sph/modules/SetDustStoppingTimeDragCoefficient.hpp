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
 * @file SetDustStoppingTimeDragCoefficient.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Stopping times from constant drag coefficients, t_j = rho / K_j
 *
 */

#include "shambase/string.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shambackends/vec.hpp"
#include "shammodels/sph/math/density.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"
#include "shamsys/NodeInstance.hpp"
#include <vector>

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    /* scalars */                                                                                  \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, gpart_mass)                                      \
    X_RO(shamrock::solvergraph::IDataEdge<std::vector<Tscal>>, K_j)                                \
                                                                                                   \
    /* counts */                                                                                   \
    X_RO(shamrock::solvergraph::Indexes<u32>, part_counts)                                         \
                                                                                                   \
    /* fields */                                                                                   \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, hpart)                                          \
                                                                                                   \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, t_j)

namespace shammodels::sph::modules {

    template<class Tvec, template<class> class SPHKernel>
    class SetDustStoppingTimeDragCoefficient : public shamrock::solvergraph::INode {

        using Tscal  = shambase::VecComponent<Tvec>;
        using Kernel = SPHKernel<Tscal>;

        u32 ndust;
        std::unique_ptr<sham::DeviceBuffer<Tscal>> K_j;

        public:
        SetDustStoppingTimeDragCoefficient(u32 ndust) : ndust(ndust) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {

            __shamrock_stack_entry();

            auto edges = get_edges();

            auto &part_counts                    = edges.part_counts.indexes;
            const std::vector<Tscal> &inputs_K_j = edges.K_j.data;
            SHAM_ASSERT(inputs_K_j.size() == ndust);

            // ensure that the output edges are of size part_counts
            edges.t_j.ensure_sizes(part_counts);

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            if (!K_j) {
                K_j = std::make_unique<sham::DeviceBuffer<Tscal>>(ndust, dev_sched);
            }

            K_j->resize(ndust);
            K_j->copy_from_stdvec(inputs_K_j);

            auto &q = shamsys::instance::get_compute_scheduler().get_queue();

            const Tscal pmass = edges.gpart_mass.data;

            part_counts.for_each([&](u64 id, u32 count) {
                sham::kernel_call(
                    q,
                    sham::MultiRef{*K_j, edges.hpart.get_spans().get(id)},
                    sham::MultiRef{edges.t_j.get_spans().get(id)},
                    count * ndust,
                    [ndust = ndust, pmass](
                        u32 thread_id,
                        const Tscal *__restrict K_j,
                        const Tscal *__restrict hpart,
                        Tscal *__restrict t_j) {
                        u32 jdust = thread_id % ndust;
                        u32 id_a  = thread_id / ndust;

                        using namespace shamrock::sph;
                        Tscal rho_a = rho_h(pmass, hpart[id_a], Kernel::hfactd);

                        t_j[thread_id] = rho_a / K_j[jdust];
                    });
            });
        }

        inline virtual std::string _impl_get_label() const {
            return "SetDustStoppingTimeDragCoefficient";
        };

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                SetDustStoppingTimeDragCoefficient (Hutchison et al. 2026)

                \begin{align}
                \rho_i &= {gpart_mass} \left( \frac{h_{\rm fact}}{ {hpart}_i } \right)^3 \\
                {t_j}_{i,j} &= \frac{ \rho_i }{ {K_j}_j } \\
                i &\in [0,{part_counts}) \\
                j &\in [0,{ndust}) \\
                h_{\rm fact} &= {hfact}
                \end{align}
            )tex";

            replace_edges_tex_symbols(tex);

            shambase::replace_all(tex, "{ndust}", sham::format("{}", ndust));
            shambase::replace_all(tex, "{hfact}", sham::format("{}", Kernel::hfactd));

            return tex;
        };
    };
} // namespace shammodels::sph::modules

#undef NODE_EDGES
