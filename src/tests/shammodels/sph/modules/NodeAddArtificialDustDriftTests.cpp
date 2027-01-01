// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambackends/vec.hpp"
#include "shammodels/sph/SolverConfig.hpp"
#include "shammodels/sph/modules/NodeAddArtificialDustDrift.hpp"
#include "shamrock/solvergraph/Field.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamtest/shamtest.hpp"
#include <memory>
#include <vector>

NEW_TEST(Unittest, "shammodels/sph/modules/NodeAddArtificialDustDrift", 1) {
    using Tvec  = f64_3;
    using Tscal = f64;
    using namespace shamrock;
    using namespace shammodels::sph::modules;

    u32 ndust = 2;
    u32 N     = 2;

    auto part_counts = std::make_shared<solvergraph::Indexes<u32>>("", "");
    part_counts->indexes.add_obj(0, u32{N});

    // t_j also has the ghosts in the solver
    auto part_counts_with_ghost = std::make_shared<solvergraph::Indexes<u32>>("", "");
    part_counts_with_ghost->indexes.add_obj(0, u32{N + 1});

    auto drift_acc  = solvergraph::IDataEdge<Tvec>::make_shared("", "");
    drift_acc->data = Tvec{-2, 0, 1};

    auto t_j     = std::make_shared<solvergraph::Field<Tscal>>(ndust, "t_j", "t_j");
    auto delta_v = std::make_shared<solvergraph::Field<Tvec>>(ndust, "delta_v", "delta_v");
    auto out     = std::make_shared<solvergraph::Field<Tvec>>(ndust, "out", "out");

    t_j->ensure_sizes(part_counts_with_ghost->indexes);
    delta_v->ensure_sizes(part_counts->indexes);

    std::vector<Tvec> dv_in = {{0, 0, 0}, {1, 2, 3}, {0, 0, -1}, {0.5, 0, 0}};
    t_j->get_buf(0).copy_from_stdvec({1, 2, 0, 0.5, 100, 100});
    delta_v->get_buf(0).copy_from_stdvec(dv_in);

    NodeAddArtificialDustDrift<Tvec> node(ndust);
    node.set_edges(part_counts, drift_acc, t_j, delta_v, out);
    node.evaluate();

    std::vector<Tvec> expected = {{-2, 0, 1}, {-3, 2, 5}, {0, 0, -1}, {-0.5, 0, 0.5}};

    std::vector<Tvec> got      = out->get_buf(0).copy_to_stdvec();
    std::vector<Tvec> dv_after = delta_v->get_buf(0).copy_to_stdvec();
    REQUIRE_EQUAL(got.size(), expected.size());
    for (u32 i = 0; i < expected.size(); i++) {
        REQUIRE(sham::equals(got[i], expected[i]));
        // the input is left untouched
        REQUIRE(sham::equals(dv_after[i], dv_in[i]));
    }
}

NEW_TEST(Unittest, "shammodels/sph/DustEvolCoalaCoag_json", 1) {
    using DustConfig = shammodels::sph::DustConfig<f64>;

    DustConfig cfg;
    cfg.set_dust_evol_coala(
        {.rhodust_eps                   = 1e-20,
         .vfrag_threshold               = 1,
         .massgrid                      = {1, 2},
         .tabflux_coag                  = {1},
         .artificial_drift_acceleration = {-0.1, 0, 0.3}});

    nlohmann::json j;
    cfg.evol_mode_to_json(j);
    j = nlohmann::json::parse(j.dump(4));

    using Coag = shammodels::sph::DustEvolCoalaCoag<f64>;

    DustConfig out;
    out.evol_mode_from_json(j);
    const Coag &coag = std::get<Coag>(out.dust_evol_config);
    REQUIRE(sham::equals(coag.artificial_drift_acceleration, f64_3{-0.1, 0, 0.3}));
    REQUIRE(coag.has_artificial_drift());

    // dumps older than the option
    j.erase("artificial_drift_acceleration");
    out.evol_mode_from_json(j);
    REQUIRE(!std::get<Coag>(out.dust_evol_config).has_artificial_drift());
}
