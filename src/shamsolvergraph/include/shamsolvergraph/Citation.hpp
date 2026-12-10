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
 * @file Citation.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief A reference to a paper cited by a solver graph node
 */

#include <string>

namespace shamrock::solvergraph {

    /**
     * @brief A paper cited by a node, by its key in Shamrock's central bibliography
     * (`doc/shamrock.bib`), with a short note on what it is used for
     *
     * @code{.cpp}
     * std::vector<Citation> _impl_get_citations() const override {
     *     return {{"Paczynski1980", "pseudo-Newtonian potential"}};
     * }
     * @endcode
     */
    struct Citation {
        /// BibTeX key of the entry in `doc/shamrock.bib`
        std::string key;
        /// What the paper is used for in this node, e.g. "pseudo-Newtonian potential"
        std::string note;
    };

} // namespace shamrock::solvergraph
