// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file make_pool.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Factory of the USM memory pools, and the pool implementations.
 */

#include "shambackends/details/make_pool.hpp"
#include "shambackends/DeviceScheduler.hpp"
#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/IUSMPool.hpp"
#include "shambackends/details/TrackedUSMPtr.hpp"
#include "shamcmdopt/env.hpp"
#include <memory>
#include <optional>
#include <string>
#include <utility>

std::string SHAMROCK_ENABLE_POOL = shamcmdopt::getenv_str_default_register(
    "SHAMROCK_ENABLE_POOL", "0", "Route USM allocations through the memory pools (default: 0)");

namespace sham::details {

    /// Pool that keeps nothing: it allocates on acquire and frees on give back
    template<USMKindTarget target>
    class NoPool final : public IUSMPool<target> {
        public:
        using IUSMPool<target>::IUSMPool;

        std::optional<TrackedUSMPtr<target>> try_acquire(
            size_t size,
            const std::shared_ptr<DeviceScheduler> &dev_sched,
            std::optional<size_t> alignment) override {
            return TrackedUSMPtr<target>(USMPtrHolder<target>::create(size, dev_sched, alignment));
        }

        bool try_give_back(TrackedUSMPtr<target> &ptr) override {
            // take ownership, the destructor waits for the events and frees the memory
            TrackedUSMPtr<target> to_free = std::move(ptr);
            return true;
        }

        void free_idle() override {} // no idle memory
    };

    template<USMKindTarget target>
    std::unique_ptr<IUSMPool<target>> make_pool(const std::string &name) {
        if (SHAMROCK_ENABLE_POOL == "1") {
            return std::make_unique<NoPool<target>>(name);
        }
        return {}; // pools disabled
    }

#ifndef DOXYGEN
    template std::unique_ptr<IUSMPool<device>> make_pool<device>(const std::string &);
    template std::unique_ptr<IUSMPool<shared>> make_pool<shared>(const std::string &);
    template std::unique_ptr<IUSMPool<host>> make_pool<host>(const std::string &);
#endif

} // namespace sham::details
