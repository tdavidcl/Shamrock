// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file RadixTree.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 */

#include "shamtree/RadixTree.hpp"
#include "shamalgs/memory.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamsys/legacy/sycl_handler.hpp"
#include "shamtree/MortonKernels.hpp"
#include "shamtree/RadixTreeMortonBuilder.hpp"
#include <tuple>

template<class u_morton, class vec3>
RadixTree<u_morton, vec3>::RadixTree(
    sycl::queue &queue,
    std::tuple<vec3, vec3> treebox,
    sycl::buffer<vec3> &pos_buf,
    u32 cnt_obj,
    u32 reduc_level) {
    if (cnt_obj > i32_max - 1) {
        throw shambase::make_except_with_loc<std::runtime_error>(
            "number of element in patch above i32_max-1");
    }

    shamlog_debug_sycl_ln("RadixTree", "box dim :", std::get<0>(treebox), std::get<1>(treebox));

    bounding_box = treebox;

    tree_morton_codes.build(queue, shammath::CoordRange<vec3>{treebox}, cnt_obj, pos_buf);

    bool one_cell_mode;

    tree_reduced_morton_codes.build(
        queue, tree_morton_codes.obj_cnt, reduc_level, tree_morton_codes, one_cell_mode);

    if (!one_cell_mode) {
        tree_struct.build(
            queue,
            tree_reduced_morton_codes.tree_leaf_count - 1,
            *tree_reduced_morton_codes.buf_tree_morton);
    } else {
        tree_struct.build_one_cell_mode();
    }
}

template<class u_morton, class vec3>
RadixTree<u_morton, vec3>::RadixTree(
    sycl::queue &queue,
    std::tuple<vec3, vec3> treebox,
    const std::unique_ptr<sycl::buffer<vec3>> &pos_buf,
    u32 cnt_obj,
    u32 reduc_level)
    : RadixTree(queue, treebox, shambase::get_check_ref(pos_buf), cnt_obj, reduc_level) {}

template<class u_morton, class Tvec>
RadixTree<u_morton, Tvec>::RadixTree(
    sham::DeviceScheduler_ptr dev_sched,
    std::tuple<Tvec, Tvec> treebox,
    sham::DeviceBuffer<Tvec> &pos_buf,
    u32 cnt_obj,
    u32 reduc_level) {

    sycl::queue &queue = dev_sched->get_queue().q;

    if (cnt_obj > i32_max - 1) {
        throw shambase::make_except_with_loc<std::runtime_error>(
            "number of element in patch above i32_max-1");
    }

    shamlog_debug_sycl_ln("RadixTree", "box dim :", std::get<0>(treebox), std::get<1>(treebox));

    bounding_box = treebox;

    tree_morton_codes.build(dev_sched, shammath::CoordRange<Tvec>{treebox}, cnt_obj, pos_buf);

    bool one_cell_mode;

    tree_reduced_morton_codes.build(
        queue, tree_morton_codes.obj_cnt, reduc_level, tree_morton_codes, one_cell_mode);

    if (!one_cell_mode) {
        tree_struct.build(
            queue,
            tree_reduced_morton_codes.tree_leaf_count - 1,
            *tree_reduced_morton_codes.buf_tree_morton);
    } else {
        tree_struct.build_one_cell_mode();
    }
}

template<class u_morton, class vec3>
void RadixTree<u_morton, vec3>::serialize(shamalgs::SerializeHelper &serializer) {
    StackEntry stack_loc{};

    serializer.write(std::get<0>(bounding_box));
    serializer.write(std::get<1>(bounding_box));
    tree_morton_codes.serialize(serializer);
    tree_reduced_morton_codes.serialize(serializer);
    tree_struct.serialize(serializer);
    tree_cell_ranges.serialize(serializer);
}

template<class u_morton, class pos_t>
shamalgs::SerializeSize RadixTree<u_morton, pos_t>::serialize_byte_size() {
    using H = shamalgs::SerializeHelper;
    return H::serialize_byte_size<pos_t>() * 2 + tree_morton_codes.serialize_byte_size()
           + tree_reduced_morton_codes.serialize_byte_size() + tree_struct.serialize_byte_size()
           + tree_cell_ranges.serialize_byte_size();
}

template<class u_morton, class pos_t>
RadixTree<u_morton, pos_t> RadixTree<u_morton, pos_t>::deserialize(
    shamalgs::SerializeHelper &serializer) {
    StackEntry stack_loc{};

    RadixTree ret;

    serializer.load(std::get<0>(ret.bounding_box));
    serializer.load(std::get<1>(ret.bounding_box));

    using namespace shamrock::tree;

    ret.tree_morton_codes         = TreeMortonCodes<u_morton>::deserialize(serializer);
    ret.tree_reduced_morton_codes = TreeReducedMortonCodes<u_morton>::deserialize(serializer);
    ret.tree_struct               = TreeStructure<u_morton>::deserialize(serializer);
    ret.tree_cell_ranges          = TreeCellRanges<u_morton, pos_t>::deserialize(serializer);

    return ret;
}

template<class u_morton, class vec3>
void RadixTree<u_morton, vec3>::compute_cell_ibounding_box(sycl::queue &queue) {
    StackEntry stack_loc{};
    tree_cell_ranges.build1(queue, tree_reduced_morton_codes, tree_struct);
}

template<class morton_t, class pos_t>
void RadixTree<morton_t, pos_t>::convert_bounding_box(sycl::queue &queue) {
    StackEntry stack_loc{};
    u32 total_count = tree_struct.internal_cell_count + tree_reduced_morton_codes.tree_leaf_count;
    tree_cell_ranges.build2(queue, total_count, bounding_box);
}

template class RadixTree<u32, f32_3>;
template class RadixTree<u64, f32_3>;

template class RadixTree<u32, f64_3>;
template class RadixTree<u64, f64_3>;

template class RadixTree<u32, u32_3>;
template class RadixTree<u64, u32_3>;

template class RadixTree<u32, u64_3>;
template class RadixTree<u64, u64_3>;

template class RadixTree<u32, i64_3>;
template class RadixTree<u64, i64_3>;
