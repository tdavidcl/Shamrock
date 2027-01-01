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
 * @file make_pool.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Factory of the USM memory pools.
 */

#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/IUSMPool.hpp"
#include <memory>
#include <string>

namespace sham::details {

    /// Create the pool selected by the configuration for this name, null if it is disabled
    template<USMKindTarget target>
    std::unique_ptr<IUSMPool<target>> make_pool(const std::string &name);

} // namespace sham::details
