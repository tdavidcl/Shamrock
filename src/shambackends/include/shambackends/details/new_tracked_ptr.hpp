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
 * @file new_tracked_ptr.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Allocation of a new tracked USM pointer, bypassing the pools.
 */

#include "shambackends/DeviceScheduler.hpp"
#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/TrackedUSMPtr.hpp"
#include <memory>
#include <optional>

namespace sham::details {

    /// Allocate a new tracked USM pointer
    template<USMKindTarget target>
    TrackedUSMPtr<target> new_tracked_ptr(
        size_t size,
        const std::shared_ptr<DeviceScheduler> &dev_sched,
        std::optional<size_t> alignment) {
        if (size > 0) {
            return TrackedUSMPtr<target>(USMPtrHolder<target>::create(size, dev_sched, alignment));
        } else {
            return TrackedUSMPtr<target>(USMPtrHolder<target>::create_nullptr(dev_sched));
        }
    }

} // namespace sham::details
