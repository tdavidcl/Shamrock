// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file Bibliography.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 */

#include "shambase/exception.hpp"
#include "shambase/string.hpp"
#include "shamsolvergraph/Bibliography.hpp"
#include <cctype>
#include <stdexcept>

namespace {

    bool is_blank(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }

    std::string_view trim(std::string_view s) {
        while (!s.empty() && is_blank(s.front())) {
            s.remove_prefix(1);
        }
        while (!s.empty() && is_blank(s.back())) {
            s.remove_suffix(1);
        }
        return s;
    }

    std::string to_lower(std::string_view s) {
        std::string ret(s);
        for (auto &c : ret) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        return ret;
    }

    /// Index one past the delimiter closing the one opened at `open`, or npos if unbalanced
    size_t find_closing(std::string_view s, size_t open) {
        char open_c  = s[open];
        char close_c = (open_c == '{') ? '}' : ')';
        i64 depth    = 0;
        for (size_t i = open; i < s.size(); i++) {
            if (s[i] == open_c) {
                depth++;
            } else if (s[i] == close_c) {
                depth--;
                if (depth == 0) {
                    return i + 1;
                }
            }
        }
        return std::string_view::npos;
    }

} // namespace

namespace shamrock::solvergraph {

    std::map<std::string, std::string> parse_bibtex_entries(std::string_view src) {
        std::map<std::string, std::string> entries;

        size_t pos         = 0;
        bool at_line_start = true;
        while (pos < src.size()) {
            char c = src[pos];

            if (at_line_start && c == '%') { // comment line
                size_t eol = src.find('\n', pos);
                pos        = (eol == std::string_view::npos) ? src.size() : eol + 1;
                continue;
            }

            if (c != '@') {
                if (c == '\n') {
                    at_line_start = true;
                } else if (!is_blank(c)) {
                    at_line_start = false;
                }
                pos++;
                continue;
            }

            size_t start = pos;
            size_t open  = src.find_first_of("{(", pos);
            if (open == std::string_view::npos) {
                shambase::throw_with_loc<std::invalid_argument>(sham::format(
                    "malformed BibTeX: no opening brace after '@' at offset {}", start));
            }
            std::string type = to_lower(trim(src.substr(start + 1, open - start - 1)));

            size_t end = find_closing(src, open);
            if (end == std::string_view::npos) {
                shambase::throw_with_loc<std::invalid_argument>(sham::format(
                    "malformed BibTeX: unbalanced braces in entry starting at offset {}", start));
            }
            pos           = end;
            at_line_start = false;

            if (type == "comment" || type == "string" || type == "preamble") {
                continue;
            }

            size_t comma = src.find(',', open);
            if (comma == std::string_view::npos || comma > end) {
                shambase::throw_with_loc<std::invalid_argument>(sham::format(
                    "malformed BibTeX: entry starting at offset {} has no key", start));
            }
            std::string key(trim(src.substr(open + 1, comma - open - 1)));
            if (key.empty()) {
                shambase::throw_with_loc<std::invalid_argument>(sham::format(
                    "malformed BibTeX: entry starting at offset {} has an empty key", start));
            }

            auto [it, inserted] = entries.emplace(key, std::string(src.substr(start, end - start)));
            if (!inserted) {
                shambase::throw_with_loc<std::invalid_argument>(
                    sham::format("duplicated BibTeX key \"{}\"", key));
            }
        }

        return entries;
    }

    const std::map<std::string, std::string> &get_bib_entries() {
        static const std::map<std::string, std::string> entries
            = parse_bibtex_entries(get_embedded_bib_source());
        return entries;
    }

    bool has_bib_entry(const std::string &key) { return get_bib_entries().count(key) > 0; }

    const std::string &get_bib_entry(const std::string &key) {
        const auto &entries = get_bib_entries();
        auto it             = entries.find(key);
        if (it == entries.end()) {
            shambase::throw_with_loc<std::invalid_argument>(
                sham::format("\"{}\" is not an entry of doc/shamrock.bib", key));
        }
        return it->second;
    }

    void CitationCollector::add_node(const INode &node) {
        if (!visited_nodes.insert(node.get_uuid()).second) {
            return;
        }

        std::string label = node.get_label();
        for (const auto &citation : node.get_citations()) {
            uses[citation.key].insert({label, citation.note});
        }

        node.for_each_child([&](const INode &child) {
            add_node(child);
        });
    }

    void CitationCollector::add_graph(const SolverGraph &graph) {
        for (const auto &name : graph.get_node_names()) {
            add_node(graph.get_node_ref_base(name));
        }
    }

    std::string CitationCollector::render_bibliography() const {

        // fail on unknown keys before rendering anything, naming the nodes citing them
        for (const auto &[key, key_uses] : uses) {
            if (!has_bib_entry(key)) {
                std::string nodes;
                for (const auto &[label, note] : key_uses) {
                    nodes += sham::format(" `{}`", label);
                }
                shambase::throw_with_loc<std::invalid_argument>(sham::format(
                    "citation key \"{}\" (cited by node(s){}) is not an entry of "
                    "doc/shamrock.bib",
                    key,
                    nodes));
            }
        }

        std::string out = "% Bibliography of a Shamrock solver graph, generated by Shamrock.\n"
                          "% Above each entry: the nodes citing it, and what for.\n";

        out += sham::format("\n% {}\n%   Shamrock code\n", shamrock_paper_key);
        if (auto it = uses.find(shamrock_paper_key); it != uses.end()) {
            for (const auto &[label, note] : it->second) {
                out += sham::format("%   {}: {}\n", label, note);
            }
        }
        out += sham::format("{}\n", get_bib_entry(shamrock_paper_key));

        for (const auto &[key, key_uses] : uses) {
            if (key == shamrock_paper_key) {
                continue;
            }
            out += sham::format("\n% {}\n", key);
            for (const auto &[label, note] : key_uses) {
                out += sham::format("%   {}: {}\n", label, note);
            }
            out += sham::format("{}\n", get_bib_entry(key));
        }

        return out;
    }

    std::string SolverGraph::get_bibliography() const {
        CitationCollector collector;
        collector.add_graph(*this);
        return collector.render_bibliography();
    }

} // namespace shamrock::solvergraph
