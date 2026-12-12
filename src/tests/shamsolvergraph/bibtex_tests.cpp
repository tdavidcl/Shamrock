// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shamsolvergraph/Citation.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/bibtex.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include "shamtest/shamtest.hpp"
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

    /// A node citing whatever it is given
    class CitingNode : public shamrock::solvergraph::INode {
        std::string label;
        std::vector<Citation> citations;

        public:
        CitingNode(std::string label, std::vector<Citation> citations)
            : label(std::move(label)), citations(std::move(citations)) {}

        void _impl_evaluate_internal() override {}
        std::string _impl_get_label() const override { return label; }
        std::string _impl_get_tex() const override { return ""; }

        std::vector<Citation> _impl_get_citations() const override { return citations; }
    };

} // namespace

NEW_TEST(Unittest, "shamsolvergraph/bibtex/parse", 1) {
    using namespace shamrock::solvergraph;

    std::string src = "% a comment line with an @ sign\n"
                      "@comment{ignored, @ARTICLE{NotAnEntry, x = {1}} }\n"
                      "@ARTICLE{ KeyA ,\n  title = {{Nested} braces},\n}\n"
                      "\n"
                      "@misc(KeyB, note = \"x\")\n";

    auto entries = parse_bibtex_entries(src);

    REQUIRE_EQUAL(entries.size(), 2);
    REQUIRE_EQUAL(entries.count("KeyA"), 1);
    REQUIRE_EQUAL(entries.count("KeyB"), 1);
    REQUIRE_EQUAL(entries.at("KeyA"), "@ARTICLE{ KeyA ,\n  title = {{Nested} braces},\n}");
    REQUIRE_EQUAL(entries.at("KeyB"), "@misc(KeyB, note = \"x\")");

    REQUIRE_EXCEPTION_THROW(
        parse_bibtex_entries("@ARTICLE{A, x={1}}\n@ARTICLE{A, x={2}}"), std::invalid_argument);
    REQUIRE_EXCEPTION_THROW(parse_bibtex_entries("@ARTICLE{A, x={1}"), std::invalid_argument);
    REQUIRE_EXCEPTION_THROW(parse_bibtex_entries("@ARTICLE{A}"), std::invalid_argument);
}

NEW_TEST(Unittest, "shamsolvergraph/bibtex/embedded_bib", 1) {
    using namespace shamrock::solvergraph;

    // doc/shamrock.bib parses, and holds the Shamrock paper
    REQUIRE(has_bib_entry(shamrock_paper_key));
    REQUIRE(has_bib_entry("Phantom_2018"));
    REQUIRE(!has_bib_entry("not a key"));
    REQUIRE_EXCEPTION_THROW(get_bib_entry("not a key"), std::invalid_argument);
}

NEW_TEST(Unittest, "shamsolvergraph/bibtex/get_bibtex", 1) {
    using namespace shamrock::solvergraph;

    CitationUses uses{
        {"Zeus2d_main", {{"NodeA", "transport step"}}},
        {"Phantom_2018", {{"NodeA", "forces"}, {"NodeB", "forces"}}},
        {"Fargo3D_1", {{"NodeB", "orbital advection"}}},
    };

    std::string bib = uses.get_bibtex();

    auto pos_shamrock = bib.find(std::string("@ARTICLE{") + shamrock_paper_key);
    auto pos_fargo    = bib.find("@ARTICLE{Fargo3D_1");
    auto pos_phantom  = bib.find("@ARTICLE{Phantom_2018");
    auto pos_zeus     = bib.find("@ARTICLE{Zeus2d_main");

    REQUIRE(pos_shamrock != std::string::npos);
    REQUIRE(pos_fargo != std::string::npos);
    REQUIRE(pos_phantom != std::string::npos);
    REQUIRE(pos_zeus != std::string::npos);

    // Shamrock paper first, then sorted by key
    REQUIRE(pos_shamrock < pos_fargo);
    REQUIRE(pos_fargo < pos_phantom);
    REQUIRE(pos_phantom < pos_zeus);

    // each entry once, and the uses as comments
    REQUIRE_EQUAL(bib.find("@ARTICLE{Phantom_2018", pos_phantom + 1), std::string::npos);
    REQUIRE(bib.find("%   NodeA: forces\n") != std::string::npos);
    REQUIRE(bib.find("%   NodeB: orbital advection\n") != std::string::npos);

    // nothing cited: the Shamrock paper alone
    std::string bib_empty = CitationUses{}.get_bibtex();
    REQUIRE(bib_empty.find(shamrock_paper_key) != std::string::npos);
    REQUIRE(bib_empty.find("@ARTICLE{Phantom_2018") == std::string::npos);

    // unknown key
    CitationUses unknown{{"NoSuchKey", {{"BadNode", "typo"}}}};
    REQUIRE_EXCEPTION_THROW(unknown.get_bibtex(), std::invalid_argument);

    // from a graph
    SolverGraph graph{};
    graph.register_node("a", CitingNode("NodeA", {{"Phantom_2018", "forces"}}));
    std::string bib_graph = graph.get_citations().get_bibtex();
    REQUIRE(bib_graph.find("%   NodeA: forces\n") != std::string::npos);
    REQUIRE_EQUAL(graph.get_citations().get_bibtex(), bib_graph);

    SolverGraph bad{};
    bad.register_node("bad", CitingNode("BadNode", {{"NoSuchKey", "typo"}}));
    REQUIRE_EXCEPTION_THROW(bad.get_citations().get_bibtex(), std::invalid_argument);
}
