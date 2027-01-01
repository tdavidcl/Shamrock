// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file memoryHandle.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/aliases_float.hpp"
#include "shambase/profiling/chrome.hpp"
#include "shambase/profiling/profiling.hpp"
#include "shambase/stacktrace.hpp"
#include "shambackends/DeviceScheduler.hpp"
#include "shambackends/MemPerfInfos.hpp"
#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/PoolRegistry.hpp"
#include "shamcomm/worldInfo.hpp"
#include <shambackends/details/memoryHandle.hpp>

namespace sham::details {

    template<USMKindTarget target>
    PoolRegistry<target> &get_pool_registry() {
        static auto *registry = new PoolRegistry<target>(); // never destroyed on purpose
        return *registry;
    }

    void close_pool_registries() {
        get_pool_registry<device>().close();
        get_pool_registry<shared>().close();
        get_pool_registry<host>().close();
    }

    template<USMKindTarget target>
    TrackedUSMPtr<target> acquire_usm_ptr(
        size_t size,
        const std::shared_ptr<DeviceScheduler> &dev_sched,
        std::optional<size_t> alignment,
        u32 pool_id) {

        __shamrock_stack_entry();

        // the pools are never called with a null size
        if (size == 0) {
            return TrackedUSMPtr<target>(USMPtrHolder<target>::create_nullptr(dev_sched));
        }

        // may come with the pending events of the previous owner of the memory
        if (auto ptr
            = get_pool_registry<target>().try_acquire(pool_id, size, dev_sched, alignment)) {
            return std::move(*ptr);
        }

        return TrackedUSMPtr<target>(USMPtrHolder<target>::create(size, dev_sched, alignment));
    }

    template<USMKindTarget target>
    void release_usm_ptr(TrackedUSMPtr<target> &&tracked_ptr, u32 pool_id) {

        __shamrock_stack_entry();

        // the pools are never called with a null size
        // tracked_ptr is moved from only if the pool takes it
        if (tracked_ptr.get_hold().get_bytesize() > 0
            && get_pool_registry<target>().try_give_back(pool_id, tracked_ptr)) {
            return;
        }

        // take ownership, the destructor waits for the events and frees the memory
        TrackedUSMPtr<target> to_free = std::move(tracked_ptr);
    }

#ifndef DOXYGEN
    template PoolRegistry<device> &get_pool_registry<device>();
    template PoolRegistry<shared> &get_pool_registry<shared>();
    template PoolRegistry<host> &get_pool_registry<host>();

    template TrackedUSMPtr<device> acquire_usm_ptr<device>(
        size_t, const DeviceScheduler_ptr &, std::optional<size_t>, u32);
    template TrackedUSMPtr<shared> acquire_usm_ptr<shared>(
        size_t, const DeviceScheduler_ptr &, std::optional<size_t>, u32);
    template TrackedUSMPtr<host> acquire_usm_ptr<host>(
        size_t, const DeviceScheduler_ptr &, std::optional<size_t>, u32);

    template void release_usm_ptr<device>(TrackedUSMPtr<device> &&tracked_ptr, u32 pool_id);
    template void release_usm_ptr<shared>(TrackedUSMPtr<shared> &&tracked_ptr, u32 pool_id);
    template void release_usm_ptr<host>(TrackedUSMPtr<host> &&tracked_ptr, u32 pool_id);
#endif

} // namespace sham::details
