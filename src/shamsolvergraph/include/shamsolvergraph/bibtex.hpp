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
 * @file bibtex.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Access to Shamrock's central BibTeX file, used by CitationUses::get_bibtex()
 *
 * The BibTeX entries live in a single file, `doc/shamrock.bib` (also used by Doxygen), which is
 * embedded in the library at build time. Nodes cite entries by key through
 * INode::_impl_get_citations, CitationCollector gathers them into a CitationUses, and
 * CitationUses::get_bibtex() renders the matching entries.
 */

#include <string_view>
#include <map>
#include <string>

namespace shamrock::solvergraph {

    /// Raw content of `doc/shamrock.bib`, embedded at build time
    std::string_view get_embedded_bib_source();

    /**
     * @brief Split a BibTeX source into its entries, keyed by citation key
     *
     * Each value is the whole entry text, from its `@` to its closing brace. `@comment`,
     * `@string` and `@preamble` blocks, and lines starting with `%`, are skipped.
     *
     * @throws std::invalid_argument on a malformed entry or a duplicated key
     */
    std::map<std::string, std::string> parse_bibtex_entries(std::string_view source);

    /// Entries of `doc/shamrock.bib`, parsed on first use
    const std::map<std::string, std::string> &get_bib_entries();

    /// Is `key` an entry of `doc/shamrock.bib`
    bool has_bib_entry(const std::string &key);

    /// Text of the entry `key` of `doc/shamrock.bib`. Throws std::invalid_argument if missing
    const std::string &get_bib_entry(const std::string &key);

} // namespace shamrock::solvergraph
