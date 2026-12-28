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
 * @file RadixTree.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 */

#include "shamalgs/memory.hpp"
#include "shammath/sfc/morton.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamsys/legacy/log.hpp"
#include "shamtree/RadixTreeField.hpp"
#include "shamtree/TreeCellRanges.hpp"
#include "shamtree/TreeMortonCodes.hpp"
#include "shamtree/TreeReducedMortonCodes.hpp"
#include "shamtree/TreeStructure.hpp"
#include "shamtree/interaction_crit.hpp"
#include "shamtree/kernels/compute_ranges.hpp"
#include "shamtree/kernels/convert_ranges.hpp"
#include "shamtree/kernels/geometry_utils.hpp"
#include "shamtree/kernels/karras_alg.hpp"
#include "shamtree/kernels/reduction_alg.hpp"
#include "shamtree/key_morton_sort.hpp"
#include <array>
#include <memory>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

/**
 * @brief The radix tree
 *
 * @tparam Umorton the morton representation
 * @tparam Tvec The position representation
 */
template<class Umorton, class Tvec>
class RadixTree {

    static constexpr u32 dim = shambase::VectorProperties<Tvec>::dimension;

    using Morton = shamrock::sfc::MortonCodes<Umorton, 3>;

    RadixTree() = default;

    public:
    using ipos_t  = typename shamrock::sfc::MortonCodes<Umorton, dim>::int_vec_repr;
    using coord_t = typename shambase::VectorProperties<Tvec>::component_type;

    static constexpr u32 tree_depth = Morton::significant_bits + 1;

    std::tuple<Tvec, Tvec> bounding_box;

    // build by the RadixTreeMortonBuilder
    shamrock::tree::TreeMortonCodes<Umorton> tree_morton_codes;
    shamrock::tree::TreeReducedMortonCodes<Umorton> tree_reduced_morton_codes;

    // Karras alg
    shamrock::tree::TreeStructure<Umorton> tree_struct;

    shamrock::tree::TreeCellRanges<Umorton, Tvec> tree_cell_ranges;

    inline bool is_tree_built() { return tree_struct.is_built(); }

    inline bool are_range_int_built() { return tree_cell_ranges.are_range_int_built(); }

    inline bool are_range_float_built() { return tree_cell_ranges.are_range_float_built(); }

    void serialize(shamalgs::SerializeHelper &serializer);

    shamalgs::SerializeSize serialize_byte_size();

    static RadixTree deserialize(shamalgs::SerializeHelper &serializer);

    inline friend bool operator==(const RadixTree &t1, const RadixTree &t2) {
        bool cmp = true;
        cmp      = cmp && sham::equals(std::get<0>(t1.bounding_box), std::get<0>(t2.bounding_box));
        cmp      = cmp && sham::equals(std::get<1>(t1.bounding_box), std::get<1>(t2.bounding_box));
        cmp      = cmp && t1.tree_morton_codes == t2.tree_morton_codes;
        cmp      = cmp && t1.tree_reduced_morton_codes == t2.tree_reduced_morton_codes;
        cmp      = cmp && t1.tree_struct == t2.tree_struct;
        cmp      = cmp && t1.tree_cell_ranges == t2.tree_cell_ranges;
        return cmp;
    }

    void compute_cell_ibounding_box(sycl::queue &queue);
    void convert_bounding_box(sycl::queue &queue);

    RadixTree(
        sycl::queue &queue,
        std::tuple<Tvec, Tvec> treebox,
        const std::unique_ptr<sycl::buffer<Tvec>> &pos_buf,
        u32 cnt_obj,
        u32 reduc_level);

    RadixTree(
        sycl::queue &queue,
        std::tuple<Tvec, Tvec> treebox,
        sycl::buffer<Tvec> &pos_buf,
        u32 cnt_obj,
        u32 reduc_level);

    RadixTree(
        sham::DeviceScheduler_ptr dev_sched,
        std::tuple<Tvec, Tvec> treebox,
        sham::DeviceBuffer<Tvec> &pos_buf,
        u32 cnt_obj,
        u32 reduc_level);

    inline RadixTree(const RadixTree &other)
        : bounding_box(other.bounding_box), tree_morton_codes{other.tree_morton_codes},
          tree_reduced_morton_codes(other.tree_reduced_morton_codes), // size = leaf cnt
          tree_struct{other.tree_struct}, tree_cell_ranges(other.tree_cell_ranges) {}

    [[nodiscard]] inline u64 memsize() const {
        u64 sum = 0;

        sum += sizeof(bounding_box);

        auto add_ptr = [&](auto &a) {
            if (a) {
                sum += a->byte_size();
            }
        };

        sum += tree_morton_codes.memsize();
        sum += tree_reduced_morton_codes.memsize();
        sum += tree_struct.memsize();
        sum += tree_cell_ranges.memsize();

        return sum;
    }

    template<class T>
    using RadixTreeField = RadixTreeField<T>;

    template<class LambdaForEachCell>
    std::pair<std::set<u32>, std::set<u32>> get_walk_res_set(LambdaForEachCell &&interact_cd) const;

    static RadixTree make_empty() { return RadixTree(); }

    class LeafIterator {

        sycl::accessor<u32, 1, sycl::access::mode::read, sycl::target::device> particle_index_map;
        sycl::accessor<u32, 1, sycl::access::mode::read, sycl::target::device> reduc_index_map;

        public:
        LeafIterator(RadixTree &rtree, sycl::handler &cgh)
            : particle_index_map(rtree.tree_morton_codes.buf_particle_index_map
                                     ->template get_access<sycl::access::mode::read>(cgh)),
              reduc_index_map(rtree.tree_reduced_morton_codes.buf_reduc_index_map
                                  ->template get_access<sycl::access::mode::read>(cgh)) {}

        template<class Func>
        inline void iter_object_in_leaf(u32 leaf_id, Func &&func_it) const noexcept {
            // loop on particle indexes
            uint min_ids = reduc_index_map[leaf_id];
            uint max_ids = reduc_index_map[leaf_id + 1];

            for (unsigned int id_s = min_ids; id_s < max_ids; id_s++) {

                // recover old index before morton sort
                uint id_b = particle_index_map[id_s];

                // iteration function
                func_it(id_b);
            }
        }
    };

    inline LeafIterator get_leaf_access(sycl::handler &device_handler) {
        return LeafIterator(*this, device_handler);
    }
};

template<class u_morton, class vec3>
template<class LambdaForEachCell>
inline std::pair<std::set<u32>, std::set<u32>> RadixTree<u_morton, vec3>::get_walk_res_set(
    LambdaForEachCell &&interact_cd) const {

    std::set<u32> leaf_list;
    std::set<u32> rejected_list;

    auto particle_index_map = sycl::host_accessor{*tree_morton_codes.buf_particle_index_map};
    auto cell_index_map     = sycl::host_accessor{*tree_reduced_morton_codes.buf_reduc_index_map};
    auto rchild_id          = sycl::host_accessor{*tree_struct.buf_rchild_id};
    auto lchild_id          = sycl::host_accessor{*tree_struct.buf_lchild_id};
    auto rchild_flag        = sycl::host_accessor{*tree_struct.buf_rchild_flag};
    auto lchild_flag        = sycl::host_accessor{*tree_struct.buf_lchild_flag};

    // sycl::range<1> range_leaf = sycl::range<1>{tree_leaf_count};

    u32 leaf_offset = tree_struct.internal_cell_count;

    u32 stack_cursor = tree_depth - 1;
    std::array<u32, tree_depth> id_stack;
    id_stack[stack_cursor] = 0;

    while (stack_cursor < tree_depth) {

        u32 current_node_id    = id_stack[stack_cursor];
        id_stack[stack_cursor] = tree_depth;
        stack_cursor++;

        if (interact_cd(current_node_id)) {

            // leaf and can interact => force
            if (current_node_id >= leaf_offset) {

                leaf_list.insert(current_node_id);

                // can interact not leaf => stack
            } else {

                u32 lid = lchild_id[current_node_id] + leaf_offset * lchild_flag[current_node_id];
                u32 rid = rchild_id[current_node_id] + leaf_offset * rchild_flag[current_node_id];

                id_stack[stack_cursor - 1] = rid;
                stack_cursor--;

                id_stack[stack_cursor - 1] = lid;
                stack_cursor--;
            }
        } else {
            // grav

            rejected_list.insert(current_node_id);
        }
    }

    return std::pair<std::set<u32>, std::set<u32>>{std::move(leaf_list), std::move(rejected_list)};
}

// TODO move h iter thing + multipoles to a tree field class

namespace walker {

    template<class u_morton, class vec3>
    class Radix_tree_accessor {
        public:
        sycl::accessor<u32, 1, sycl::access::mode::read, sycl::target::device> particle_index_map;
        sycl::accessor<u32, 1, sycl::access::mode::read, sycl::target::device> cell_index_map;
        sycl::accessor<u32, 1, sycl::access::mode::read, sycl::target::device> rchild_id;
        sycl::accessor<u32, 1, sycl::access::mode::read, sycl::target::device> lchild_id;
        sycl::accessor<u8, 1, sycl::access::mode::read, sycl::target::device> rchild_flag;
        sycl::accessor<u8, 1, sycl::access::mode::read, sycl::target::device> lchild_flag;
        sycl::accessor<vec3, 1, sycl::access::mode::read, sycl::target::device> pos_min_cell;
        sycl::accessor<vec3, 1, sycl::access::mode::read, sycl::target::device> pos_max_cell;

        static constexpr u32 tree_depth = RadixTree<u_morton, vec3>::tree_depth;
        static constexpr u32 _nindex    = 4294967295;

        u32 leaf_offset;

        Radix_tree_accessor(RadixTree<u_morton, vec3> &rtree, sycl::handler &cgh)
            : particle_index_map(rtree.tree_morton_codes.buf_particle_index_map
                                     ->template get_access<sycl::access::mode::read>(cgh)),
              cell_index_map(rtree.tree_reduced_morton_codes.buf_reduc_index_map
                                 ->template get_access<sycl::access::mode::read>(cgh)),
              rchild_id(
                  rtree.tree_struct.buf_rchild_id->template get_access<sycl::access::mode::read>(
                      cgh)),
              lchild_id(
                  rtree.tree_struct.buf_lchild_id->template get_access<sycl::access::mode::read>(
                      cgh)),
              rchild_flag(
                  rtree.tree_struct.buf_rchild_flag->template get_access<sycl::access::mode::read>(
                      cgh)),
              lchild_flag(
                  rtree.tree_struct.buf_lchild_flag->template get_access<sycl::access::mode::read>(
                      cgh)),
              pos_min_cell(rtree.tree_cell_ranges.buf_pos_min_cell_flt
                               ->template get_access<sycl::access::mode::read>(cgh)),
              pos_max_cell(rtree.tree_cell_ranges.buf_pos_max_cell_flt
                               ->template get_access<sycl::access::mode::read>(cgh)),
              leaf_offset(rtree.tree_struct.internal_cell_count) {}
    };

    template<class Rta, class Functor_iter>
    inline void iter_object_in_cell(const Rta &acc, const u32 &cell_id, Functor_iter &&func_it) {
        // loop on particle indexes
        uint min_ids = acc.cell_index_map[cell_id - acc.leaf_offset];
        uint max_ids = acc.cell_index_map[cell_id + 1 - acc.leaf_offset];

        for (unsigned int id_s = min_ids; id_s < max_ids; id_s++) {

            // recover old index before morton sort
            uint id_b = acc.particle_index_map[id_s];

            // iteration function
            func_it(id_b);
        }

        /*
        std::array<u32, 16> stack_run;

        u32 run_cursor = 16;

        auto is_stack_full = [&]() -> bool{
            return run_cursor == 0;
        };

        auto is_stack_not_empty = [&]() -> bool{
            return run_cursor < 16;
        };

        auto push_stack = [&](u32 val){
            run_cursor --;
            stack_run[run_cursor] = val;
        };

        auto pop_stack = [&]() -> u32 {
            u32 v = stack_run[run_cursor];
            run_cursor ++;
            return v;
        };

        auto empty_stack = [&](){
            while (is_stack_not_empty()) {
                func_it(pop_stack());
            }
        };

        for (unsigned int id_s = min_ids; id_s < max_ids; id_s++) {
            uint id_b = acc.particle_index_map[id_s];

            if(is_stack_full()){
                empty_stack();
            }

            push_stack(id_b);

        }

        empty_stack();
        */
    }

    template<class Rta, class Functor_int_cd, class Functor_iter, class Functor_iter_excl>
    inline void rtree_for_cell(
        const Rta &acc,
        Functor_int_cd &&func_int_cd,
        Functor_iter &&func_it,
        Functor_iter_excl &&func_excl) {
        u32 stack_cursor = Rta::tree_depth - 1;
        std::array<u32, Rta::tree_depth> id_stack;
        id_stack[stack_cursor] = 0;

        while (stack_cursor < Rta::tree_depth) {

            u32 current_node_id    = id_stack[stack_cursor];
            id_stack[stack_cursor] = Rta::_nindex;
            stack_cursor++;

            bool cur_id_valid = func_int_cd(current_node_id);

            if (cur_id_valid) {

                // leaf and cell can interact
                if (current_node_id >= acc.leaf_offset) {

                    func_it(current_node_id);

                    // can interact not leaf => stack
                } else {

                    u32 lid = acc.lchild_id[current_node_id]
                              + acc.leaf_offset * acc.lchild_flag[current_node_id];
                    u32 rid = acc.rchild_id[current_node_id]
                              + acc.leaf_offset * acc.rchild_flag[current_node_id];

                    id_stack[stack_cursor - 1] = rid;
                    stack_cursor--;

                    id_stack[stack_cursor - 1] = lid;
                    stack_cursor--;
                }
            } else {
                // grav
                func_excl(current_node_id);
            }
        }
    }

    template<class Rta, class Functor_int_cd, class Functor_iter, class Functor_iter_excl>
    inline void rtree_for(
        const Rta &acc,
        Functor_int_cd &&func_int_cd,
        Functor_iter &&func_it,
        Functor_iter_excl &&func_excl) {
        u32 stack_cursor = Rta::tree_depth - 1;
        std::array<u32, Rta::tree_depth> id_stack;
        id_stack[stack_cursor] = 0;

        while (stack_cursor < Rta::tree_depth) {

            u32 current_node_id    = id_stack[stack_cursor];
            id_stack[stack_cursor] = Rta::_nindex;
            stack_cursor++;

            bool cur_id_valid = func_int_cd(current_node_id);

            if (cur_id_valid) {

                // leaf and can interact => force
                if (current_node_id >= acc.leaf_offset) {

                    // loop on particle indexes
                    // uint min_ids = acc.cell_index_map[current_node_id     -acc.leaf_offset];
                    // uint max_ids = acc.cell_index_map[current_node_id + 1 -acc.leaf_offset];
                    //
                    // for (unsigned int id_s = min_ids; id_s < max_ids; id_s++) {
                    //
                    //    //recover old index before morton sort
                    //    uint id_b = acc.particle_index_map[id_s];
                    //
                    //    //iteration function
                    //    func_it(id_b);
                    //}

                    iter_object_in_cell(acc, current_node_id, func_it);

                    // can interact not leaf => stack
                } else {

                    u32 lid = acc.lchild_id[current_node_id]
                              + acc.leaf_offset * acc.lchild_flag[current_node_id];
                    u32 rid = acc.rchild_id[current_node_id]
                              + acc.leaf_offset * acc.rchild_flag[current_node_id];

                    id_stack[stack_cursor - 1] = rid;
                    stack_cursor--;

                    id_stack[stack_cursor - 1] = lid;
                    stack_cursor--;
                }
            } else {
                // grav
                func_excl(current_node_id);
            }
        }
    }

    template<
        class Rta,
        class Functor_int_cd,
        class Functor_iter,
        class Functor_iter_excl,
        class arr_type>
    inline void rtree_for_fill_cache(Rta &acc, arr_type &cell_cache, Functor_int_cd &&func_int_cd) {

        constexpr u32 cache_sz = cell_cache.size();
        u32 cache_pos          = 0;

        auto push_in_cache = [&cell_cache, &cache_pos](u32 id) {
            cell_cache[cache_pos] = id;
            cache_pos++;
        };

        u32 stack_cursor = Rta::tree_depth - 1;
        std::array<u32, Rta::tree_depth> id_stack;
        id_stack[stack_cursor] = 0;

        auto get_el_cnt_in_stack = [&]() -> u32 {
            return Rta::tree_depth - stack_cursor;
        };

        while ((stack_cursor < Rta::tree_depth) && (cache_pos + get_el_cnt_in_stack < cache_sz)) {

            u32 current_node_id    = id_stack[stack_cursor];
            id_stack[stack_cursor] = Rta::_nindex;
            stack_cursor++;

            bool cur_id_valid = func_int_cd(current_node_id);

            if (cur_id_valid) {

                // leaf and can interact => force
                if (current_node_id >= acc.leaf_offset) {

                    // can interact => add to cache
                    push_in_cache(current_node_id);

                    // can interact not leaf => stack
                } else {

                    u32 lid = acc.lchild_id[current_node_id]
                              + acc.leaf_offset * acc.lchild_flag[current_node_id];
                    u32 rid = acc.rchild_id[current_node_id]
                              + acc.leaf_offset * acc.rchild_flag[current_node_id];

                    id_stack[stack_cursor - 1] = rid;
                    stack_cursor--;

                    id_stack[stack_cursor - 1] = lid;
                    stack_cursor--;
                }
            } else {
                // grav
                //.....
            }
        }

        while (stack_cursor < Rta::tree_depth) {
            u32 current_node_id    = id_stack[stack_cursor];
            id_stack[stack_cursor] = Rta::_nindex;
            stack_cursor++;
            push_in_cache(current_node_id);
        }

        if (cache_pos < cache_sz) {
            push_in_cache(u32_max);
        }
    }

    template<
        class Rta,
        class Functor_int_cd,
        class Functor_iter,
        class Functor_iter_excl,
        class arr_type>
    inline void rtree_for(
        Rta &acc, arr_type &cell_cache, Functor_int_cd &&func_int_cd, Functor_iter &&func_it) {

        constexpr u32 cache_sz = cell_cache.size();

        std::array<u32, Rta::tree_depth> id_stack;

        auto walk_step = [&](u32 start_id) {
            u32 stack_cursor       = Rta::tree_depth - 1;
            id_stack[stack_cursor] = start_id;

            while (stack_cursor < Rta::tree_depth) {

                u32 current_node_id    = id_stack[stack_cursor];
                id_stack[stack_cursor] = Rta::_nindex;
                stack_cursor++;

                bool cur_id_valid = func_int_cd(current_node_id);

                if (cur_id_valid) {

                    // leaf and can interact => force
                    if (current_node_id >= acc.leaf_offset) {

                        // loop on particle indexes
                        uint min_ids = acc.cell_index_map[current_node_id - acc.leaf_offset];
                        uint max_ids = acc.cell_index_map[current_node_id + 1 - acc.leaf_offset];

                        for (unsigned int id_s = min_ids; id_s < max_ids; id_s++) {

                            // recover old index before morton sort
                            uint id_b = acc.particle_index_map[id_s];

                            // iteration function
                            func_it(id_b);
                        }

                        // can interact not leaf => stack
                    } else {

                        u32 lid = acc.lchild_id[current_node_id]
                                  + acc.leaf_offset * acc.lchild_flag[current_node_id];
                        u32 rid = acc.rchild_id[current_node_id]
                                  + acc.leaf_offset * acc.rchild_flag[current_node_id];

                        id_stack[stack_cursor - 1] = rid;
                        stack_cursor--;

                        id_stack[stack_cursor - 1] = lid;
                        stack_cursor--;
                    }
                } else {
                    // grav
                    //...
                }
            }
        };

        for (u32 cache_pos = 0; cache_pos < cache_sz && cell_cache[cache_pos] != u32_max;
             cache_pos++) {
            walk_step(cache_pos);
        }
    }

} // namespace walker
