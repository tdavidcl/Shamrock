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
 * @file SinkParticlesUpdate.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambackends/typeAliasVec.hpp"
#include "shambackends/vec.hpp"
#include "shammodels/sph/SolverConfig.hpp"
#include "shammodels/sph/modules/SolverStorage.hpp"
#include "shamrock/scheduler/ShamrockCtx.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include <functional>
#include <memory>

namespace shammodels::sph::modules {

    template<class Tvec, template<class> class SPHKernel>
    class SinkParticlesUpdate {
        public:
        using Tscal              = shambase::VecComponent<Tvec>;
        static constexpr u32 dim = shambase::VectorProperties<Tvec>::dimension;
        using Kernel             = SPHKernel<Tscal>;

        using Config  = SolverConfig<Tvec, SPHKernel>;
        using Storage = SolverStorage<Tvec, u32>;

        ShamrockCtx &context;
        Config &solver_config;
        Storage &storage;

        SinkParticlesUpdate(ShamrockCtx &context, Config &solver_config, Storage &storage)
            : context(context), solver_config(solver_config), storage(storage) {}

        /// Getter of a solver graph constant edge requested on demand (e.g.
        /// Solver::get_constant_G_edge), only called if it is actually needed
        using ConstantEdgeGetter
            = std::function<std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>>()>;

        /**
         * @brief Add the gravitational forces between the sinks and the SPH particles
         *
         * @param get_constant_G_edge getter of the edge holding G (see
         * Solver::get_constant_G_edge), only called if there are sinks
         */
        void compute_sph_forces(const ConstantEdgeGetter &get_constant_G_edge);

        private:
        inline PatchScheduler &scheduler() { return shambase::get_check_ref(context.sched); }
    };

} // namespace shammodels::sph::modules
