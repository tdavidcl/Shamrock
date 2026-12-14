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
 * @file GhostMargins.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Per direction ghost margins of a patch (the pair lambda = {lambda^-, lambda^+})
 *
 */

namespace shammodels::sph {

    /**
     * @brief Distances by which a box must be extended toward lower (`lower`) and higher
     * (`upper`) coordinates, per axis, to contain the interaction balls of a group of particles
     *
     * For a patch P holding the particles b of interaction radius l_b,
     * `lower = P.lower - min_b(r_b - l_b)` and `upper = max_b(r_b + l_b) - P.upper`, clamped at 0,
     * so that the extended box `[P.lower - lower, P.upper + upper]` contains every ball B(r_b,
     * l_b). This is the pair lambda = Ext - AABB of the ghost criteria note, taken relative to the
     * patch box. If every particle has the same radius l, both margins are at most l.
     *
     * @tparam Tvec position vector type
     */
    template<class Tvec>
    struct GhostMargins {
        Tvec lower; ///< extension toward lower coordinates (lambda^-)
        Tvec upper; ///< extension toward higher coordinates (lambda^+)
    };

} // namespace shammodels::sph
