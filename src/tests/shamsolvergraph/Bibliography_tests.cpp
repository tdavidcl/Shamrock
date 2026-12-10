// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shamsolvergraph/Bibliography.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include "shamsolvergraph/node/OperationSequence.hpp"
#include "shamtest/shamtest.hpp"
#include <memory>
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

    /// The syntax a node author writes, checked to compile in a class outside the namespace
    class PaperNode : public shamrock::solvergraph::INode {
        public:
        void _impl_evaluate_internal() override {}
        std::string _impl_get_label() const override { return "PaperNode"; }
        std::string _impl_get_tex() const override { return ""; }

        std::vector<Citation> _impl_get_citations() const override {
            return {{"Phantom_2018", "artificial viscosity"}};
        }
    };

} // namespace

NEW_TEST(Unittest, "shamsolvergraph/Bibliography/parse", 1) {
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

NEW_TEST(Unittest, "shamsolvergraph/Bibliography/embedded_bib", 1) {
    using namespace shamrock::solvergraph;

    // doc/shamrock.bib parses, and holds the Shamrock paper
    REQUIRE(has_bib_entry(shamrock_paper_key));
    REQUIRE(has_bib_entry("Phantom_2018"));
    REQUIRE(!has_bib_entry("not a key"));
    REQUIRE_EXCEPTION_THROW(get_bib_entry("not a key"), std::invalid_argument);
}

NEW_TEST(Unittest, "shamsolvergraph/Bibliography/collect", 1) {
    using namespace shamrock::solvergraph;

    SolverGraph graph{};

    auto a = graph.register_node(
        "a", CitingNode("NodeA", {{"Zeus2d_main", "transport step"}, {"Phantom_2018", "forces"}}));
    auto b = std::make_shared<CitingNode>(
        "NodeB", std::vector<Citation>{{"Phantom_2018", "forces"}, {"Fargo3D_1", "orbital"}});
    auto c = std::make_shared<PaperNode>();

    // `a` is both registered and nested, `b` and `c` are only reachable through the sequence
    graph.register_node(
        "seq", OperationSequence("seq", std::vector<std::shared_ptr<INode>>{a, b, c}));

    CitationCollector collector;
    collector.add_graph(graph);
    const auto &uses = collector.get_uses();

    REQUIRE_EQUAL(uses.size(), 3);
    REQUIRE_EQUAL(uses.at("Zeus2d_main").size(), 1);
    REQUIRE_EQUAL(uses.at("Fargo3D_1").size(), 1);
    // NodeA and NodeB both cite it for "forces", PaperNode for "artificial viscosity"
    REQUIRE_EQUAL(uses.at("Phantom_2018").size(), 3);

    std::string bib = graph.get_bibliography();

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
    REQUIRE(bib.find("%   PaperNode: artificial viscosity\n") != std::string::npos);

    // same graph, same output
    REQUIRE_EQUAL(graph.get_bibliography(), bib);

    // empty graph: the Shamrock paper alone
    SolverGraph empty{};
    REQUIRE(empty.get_bibliography().find(shamrock_paper_key) != std::string::npos);

    // unknown key
    SolverGraph bad{};
    bad.register_node("bad", CitingNode("BadNode", {{"NoSuchKey", "typo"}}));
    REQUIRE_EXCEPTION_THROW(bad.get_bibliography(), std::invalid_argument);
}
