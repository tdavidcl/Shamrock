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
 * @file PoolRegistry.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Registry owning the USM memory pools.
 */

#include "shambase/aliases_int.hpp"
#include "shambase/exception.hpp"
#include "shambase/logs.hpp"
#include "sham/format/format.hpp"
#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/IUSMPool.hpp"
#include "shambackends/details/TrackedUSMPtr.hpp"
#include "shambackends/details/make_pool.hpp"
#include "shambackends/details/memoryHandle.hpp"
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sham::details {

    /// Owns the pools. They can be emptied but never deleted, hence ids are always valid.
    /// register_pool must not be called while another thread is using the registry.
    template<USMKindTarget target>
    class PoolRegistry {
        std::vector<std::unique_ptr<IUSMPool<target>>> pools; // null = disabled
        bool closed = false;                                  // see close

        /// null for no_pool, if the pool is disabled, or if the registry is closed
        IUSMPool<target> *find(u32 id) const {
            if (id < pools.size()) {
                return closed ? nullptr : pools[id].get();
            }
            if (id != no_pool) {
                shambase::throw_with_loc<std::invalid_argument>(sham::format(
                    "invalid USM pool id : {}, number of registered pools : {}", id, pools.size()));
            }
            return nullptr;
        }

        public:
        PoolRegistry() { register_pool("default"); } // always default_pool

        u32 register_pool(const std::string &name) {
            pools.push_back(make_pool<target>(name));
            return u32(pools.size() - 1);
        }

        void rebuild(u32 id) {
            if (id >= pools.size()) {
                shambase::throw_with_loc<std::invalid_argument>(
                    sham::format("can not rebuild USM pool id : {}", id));
            }
            IUSMPool<target> *ptr = find(id);
            if (!ptr) {
                return;
            }
            auto new_pool = make_pool<target>(ptr->name);
            pools[id]     = std::move(new_pool); // the old pool waits and frees its idle memory
        }

        void rebuild_all() {
            for (u32 id = 0; id < pools.size(); id++) {
                rebuild(id);
            }
        }

        std::string get_name(u32 id) const {
            auto *pool = find(id);
            return pool ? pool->name : "null";
        }

        std::optional<TrackedUSMPtr<target>> try_acquire(
            u32 id,
            size_t size,
            const std::shared_ptr<DeviceScheduler> &dev_sched,
            std::optional<size_t> alignment) {
            auto *pool = find(id);
            if (!pool) {
                shamlog_debug_alloc_ln(
                    "memoryHandle",
                    "acquire size :",
                    size,
                    "| pool id =",
                    id,
                    "| no pool (disabled or no_pool), direct allocation");
                return std::nullopt;
            }
            auto ret = pool->try_acquire(size, dev_sched, alignment);
            if (ret) {
                shamlog_debug_alloc_ln(
                    "memoryHandle",
                    "acquire size :",
                    size,
                    "| ptr =",
                    ret->get_hold().get_raw_ptr(),
                    "| served by pool",
                    pool->name);
            } else {
                shamlog_debug_alloc_ln(
                    "memoryHandle",
                    "acquire size :",
                    size,
                    "| pool",
                    pool->name,
                    "declined, direct allocation");
            }
            return ret;
        }

        bool try_give_back(u32 id, TrackedUSMPtr<target> &ptr) {
            auto *pool = find(id);
            if (!pool) {
                shamlog_debug_alloc_ln(
                    "memoryHandle",
                    "release size :",
                    ptr.get_hold().get_bytesize(),
                    "| pool id =",
                    id,
                    "| no pool (disabled or no_pool), direct free");
                return false;
            }
            // read before try_give_back, which may move from ptr
            size_t size   = ptr.get_hold().get_bytesize();
            void *raw_ptr = ptr.get_hold().get_raw_ptr();
            bool taken    = pool->try_give_back(ptr);
            if (taken) {
                shamlog_debug_alloc_ln(
                    "memoryHandle",
                    "release size :",
                    size,
                    "| ptr =",
                    raw_ptr,
                    "| taken back by pool",
                    pool->name);
            } else {
                shamlog_debug_alloc_ln(
                    "memoryHandle",
                    "release size :",
                    size,
                    "| ptr =",
                    raw_ptr,
                    "| pool",
                    pool->name,
                    "declined, direct free");
            }
            return taken;
        }

        void free_idle(u32 id) {
            if (auto *pool = find(id)) {
                pool->free_idle();
            }
        }

        /// Free the idle memory of every pool, then behave as if they were all disabled: memory
        /// released later is freed directly instead of going back to a pool.
        void close() {
            for (auto &pool : pools) {
                if (pool) {
                    pool->free_idle();
                }
            }
            closed = true;
        }
    };

    /// Registry of the pools of this USM target. It is never destroyed, such that no USM memory is
    /// freed by the static destructors, which run after the end of the SYCL runtime.
    template<USMKindTarget target>
    PoolRegistry<target> &get_pool_registry();

    /// Close the registries of all the USM targets, must be called while SYCL is still usable
    void close_pool_registries();

} // namespace sham::details
