# ~~~
# SHAMROCK code for hydrodynamics
# Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
# SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
# Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
# ~~~

cmake_minimum_required(VERSION 3.9...3.10)

project(Shamsolvergraph CXX C)

# Whenever this glob's value changes, cmake will rerun and update the build with the
# new/removed files.
file(GLOB_RECURSE shamsolvergraph_srcs CONFIGURE_DEPENDS "*.cpp")

# Embed doc/shamrock.bib (the central bibliography cited by solver graph nodes) as a C++ source.
# The file is split in chunks of raw string literals to stay clear of compiler string literal
# length limits. Editing the .bib file reruns cmake, which regenerates the source.
set(SHAMROCK_BIB_FILE "${CMAKE_CURRENT_LIST_DIR}/../../doc/shamrock.bib")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SHAMROCK_BIB_FILE}")
file(READ "${SHAMROCK_BIB_FILE}" shamrock_bib_content)
string(LENGTH "${shamrock_bib_content}" shamrock_bib_length)
set(shamrock_bib_chunks "")
set(shamrock_bib_offset 0)
while(shamrock_bib_offset LESS shamrock_bib_length)
    string(SUBSTRING "${shamrock_bib_content}" ${shamrock_bib_offset} 4000 shamrock_bib_chunk)
    string(APPEND shamrock_bib_chunks "        R\"shambib(${shamrock_bib_chunk})shambib\",\n")
    math(EXPR shamrock_bib_offset "${shamrock_bib_offset} + 4000")
endwhile()
set(shamsolvergraph_bib_src "${CMAKE_CURRENT_BINARY_DIR}/generated/shamsolvergraph_bib.cpp")
configure_file(
    "${CMAKE_CURRENT_LIST_DIR}/src/shamsolvergraph_bib.cpp.in" "${shamsolvergraph_bib_src}" @ONLY
)
list(APPEND shamsolvergraph_srcs "${shamsolvergraph_bib_src}")

if(SHAMROCK_USE_SHARED_LIB)
    message("-- adding shamsolvergraph target (Shared lib)")
    add_library(shamsolvergraph SHARED ${shamsolvergraph_srcs})
else()
    message("-- adding shamsolvergraph target (object lib)")
    add_library(shamsolvergraph OBJECT ${shamsolvergraph_srcs})
endif()

add_library(shamsolvergraph::shamsolvergraph ALIAS shamsolvergraph)

target_link_libraries(shamsolvergraph PUBLIC shambase)
target_link_libraries(shamsolvergraph PUBLIC nlohmann_json::nlohmann_json)

target_include_directories(
    shamsolvergraph PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>"
                           "$<INSTALL_INTERFACE:include>"
)
