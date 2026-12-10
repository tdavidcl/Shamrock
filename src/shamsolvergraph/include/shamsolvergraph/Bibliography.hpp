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
 * @file Bibliography.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Collect the papers cited by the nodes of a solver graph and render them as BibTeX
 *
 * The BibTeX entries live in a single file, `doc/shamrock.bib` (also used by Doxygen), which is
 * embedded in the library at build time. Nodes cite entries by key through
 * INode::_impl_get_citations.
 */

#include "shambase/aliases_int.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include <string_view>
#include <map>
#include <set>
#include <string>
#include <utility>

namespace shamrock::solvergraph {

    /// Key of the Shamrock code paper, always included in a rendered bibliography
    inline constexpr const char *shamrock_paper_key = "DavidCleris.et.al2025";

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

    /**
     * @brief Walks nodes and graphs, and gathers the citations of every node it reaches
     *
     * A node is visited once even when it is reached several times (e.g. registered in the graph
     * and also nested in a sequence). Results are ordered by key, then by node label and note,
     * so they do not depend on traversal order.
     *
     * @code{.cpp}
     * CitationCollector collector;
     * collector.add_graph(storage.solver_graph);
     * collector.add_node(*storage.solver_sequence);
     * std::string bib = collector.render_bibliography();
     * @endcode
     */
    class CitationCollector {
        public:
        /// One use of a paper: the label of the citing node, and its note
        using Use = std::pair<std::string, std::string>;

        /// Add the citations of `node` and of every node nested in it
        void add_node(const INode &node);

        /// Add the citations of every node registered in `graph` (and of their nested nodes)
        void add_graph(const SolverGraph &graph);

        /// Citation key -> uses, as collected so far (Shamrock paper not included)
        inline const std::map<std::string, std::set<Use>> &get_uses() const { return uses; }

        /**
         * @brief Render the collected citations as a BibTeX file
         *
         * The Shamrock paper comes first, then every cited entry sorted by key. Above each
         * entry, `%` comment lines list the nodes citing it and why.
         *
         * @throws std::invalid_argument if a cited key is not in `doc/shamrock.bib`
         */
        std::string render_bibliography() const;

        private:
        std::set<u64> visited_nodes;
        std::map<std::string, std::set<Use>> uses;
    };

} // namespace shamrock::solvergraph
