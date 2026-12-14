// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file ComputeGhostMargins.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/stacktrace.hpp"
#include "shambase/string.hpp"
#include "shamalgs/primitives/reduction.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/math.hpp"
#include "shammodels/sph/modules/ComputeGhostMargins.hpp"
#include "shamrock/patch/PatchField.hpp"
#include "shamrock/scheduler/SerialPatchTree.hpp"
#include "shamsys/NodeInstance.hpp"
#include <unordered_set>
#include <vector>

template<class Tvec>
void shammodels::sph::modules::ComputeGhostMargins<Tvec>::_impl_evaluate_internal() {
    __shamrock_stack_entry();

    auto edges = get_edges();

    auto dev_sched       = shamsys::instance::get_compute_scheduler_ptr();
    sham::DeviceQueue &q = shambase::get_check_ref(dev_sched).get_queue();

    std::vector<u64> ids_vec = edges.positions.get_refs().get_ids();
    std::unordered_set<u64> non_empty(ids_vec.begin(), ids_vec.end());

    // lower and upper margins are gathered separately since only Tvec has an MPI type
    shambase::DistributedData<Tvec> lower_local;
    shambase::DistributedData<Tvec> upper_local;

    const Tscal h_evol_max = this->h_evol_max;
    const Tscal rkern      = this->rkern;

    edges.local_patch_boxes.values.for_each(
        [&](u64 id_patch, const shammath::CoordRange<Tvec> &patch_box) {
            if (non_empty.find(id_patch) == non_empty.end()) {
                lower_local.add_obj(id_patch, shambase::VectorProperties<Tvec>::get_min());
                upper_local.add_obj(id_patch, shambase::VectorProperties<Tvec>::get_min());
                return;
            }

            PatchDataField<Tvec> &xyz    = edges.positions.get_field(id_patch);
            PatchDataField<Tscal> &hpart = edges.hpart.get_field(id_patch);
            u32 obj_cnt                  = xyz.get_obj_cnt();

            sham::DeviceBuffer<Tvec> ball_lower(obj_cnt, dev_sched);
            sham::DeviceBuffer<Tvec> ball_upper(obj_cnt, dev_sched);

            sham::kernel_call(
                q,
                sham::MultiRef{xyz.get_buf(), hpart.get_buf()},
                sham::MultiRef{ball_lower, ball_upper},
                obj_cnt,
                [h_evol_max, rkern](
                    u32 i,
                    const Tvec *__restrict r,
                    const Tscal *__restrict h,
                    Tvec *__restrict lower,
                    Tvec *__restrict upper) {
                    Tscal l  = h[i] * h_evol_max * rkern;
                    lower[i] = r[i] - l;
                    upper[i] = r[i] + l;
                });

            Tvec ext_lower = shamalgs::primitives::min(dev_sched, ball_lower, 0, obj_cnt);
            Tvec ext_upper = shamalgs::primitives::max(dev_sched, ball_upper, 0, obj_cnt);

            lower_local.add_obj(id_patch, sham::max(patch_box.lower - ext_lower, Tvec(0)));
            upper_local.add_obj(id_patch, sham::max(ext_upper - patch_box.upper, Tvec(0)));
        });

    shambase::DistributedData<Tvec> lower_all = sched.distrib_data_local_to_all_simple(lower_local);
    shambase::DistributedData<Tvec> upper_all = sched.distrib_data_local_to_all_simple(upper_local);

    shambase::DistributedData<Margins> margins_all;
    lower_all.for_each([&](u64 id_patch, Tvec &lower) {
        margins_all.add_obj(id_patch, Margins{lower, upper_all.get(id_patch)});
    });

    shamrock::patch::PatchField<Margins> margins_patch(std::move(margins_all));

    SerialPatchTree<Tvec> &sptree = edges.patch_tree.get_patch_tree();

    edges.margins_tree.patchtree_field = sptree.make_patch_tree_field(
        sched,
        shamsys::instance::get_compute_queue(),
        margins_patch,
        [](Margins m0,
           Margins m1,
           Margins m2,
           Margins m3,
           Margins m4,
           Margins m5,
           Margins m6,
           Margins m7) {
            return Margins{
                sham::max_8points(
                    m0.lower, m1.lower, m2.lower, m3.lower, m4.lower, m5.lower, m6.lower, m7.lower),
                sham::max_8points(
                    m0.upper,
                    m1.upper,
                    m2.upper,
                    m3.upper,
                    m4.upper,
                    m5.upper,
                    m6.upper,
                    m7.upper)};
        });

    edges.margins.values = std::move(margins_patch.field_all);
}

template<class Tvec>
std::string shammodels::sph::modules::ComputeGhostMargins<Tvec>::_impl_get_tex() const {
    auto positions    = get_ro_edge_base(0).get_tex_symbol();
    auto hpart        = get_ro_edge_base(1).get_tex_symbol();
    auto margins      = get_rw_edge_base(0).get_tex_symbol();
    auto margins_tree = get_rw_edge_base(1).get_tex_symbol();

    std::string tex = R"tex(
        Compute the per direction ghost margins

        \begin{align}
        l_b &= {hpart}_b \cdot h_{\rm evol, max} \cdot R_{\rm kern} \\
        {margins}^-_P &= \max\left(P^- - \min_{b \in P}({positions}_b - l_b), 0\right) \\
        {margins}^+_P &= \max\left(\max_{b \in P}({positions}_b + l_b) - P^+, 0\right)
        \end{align}

        ${margins_tree}$ : componentwise max of ${margins}$ over each patch tree node
    )tex";

    shambase::replace_all(tex, "{positions}", positions);
    shambase::replace_all(tex, "{hpart}", hpart);
    shambase::replace_all(tex, "{margins}", margins);
    shambase::replace_all(tex, "{margins_tree}", margins_tree);

    return tex;
}

template class shammodels::sph::modules::ComputeGhostMargins<f64_3>;
