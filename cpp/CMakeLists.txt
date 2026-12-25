cmake_minimum_required(VERSION 3.16)
project(roost LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Torch is optional so pure C++ core + MCTS unit tests can build and run in
# CPU-only or CI environments without LibTorch installed.
find_package(Torch QUIET)
find_package(Threads REQUIRED)

set(ROOST_WARNING_FLAGS -fPIC -Wall -Wextra -Werror)
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")
set(
  CMAKE_CXX_FLAGS_DEBUG
  "${CMAKE_CXX_FLAGS_DEBUG} -O0 -ggdb -fsanitize=address,undefined -fno-omit-frame-pointer -fno-optimize-sibling-calls"
)

set(CORE_SOURCES
  src/game/Action.cpp
  src/game/GameState.cpp
  src/play/GTP.cpp
  src/play/Match.cpp
  src/player/MCTSPlayer.cpp
  src/player/RandomPlayer.cpp
  src/utils/Zobrist.cpp
)

add_library(roost_core STATIC ${CORE_SOURCES})
target_include_directories(roost_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/include)
target_link_libraries(roost_core PUBLIC Threads::Threads)
target_compile_options(roost_core PUBLIC ${ROOST_WARNING_FLAGS})
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  target_link_options(roost_core PUBLIC -fsanitize=address,undefined)
endif()

if(Torch_FOUND)
  message(STATUS "Found LibTorch: building roost executable and NN tests.")
  separate_arguments(ROOST_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  add_executable(roost src/main.cpp)
  target_link_libraries(roost PRIVATE roost_core "${TORCH_LIBRARIES}")
  target_compile_options(roost PRIVATE ${ROOST_TORCH_CXX_FLAGS})
else()
  message(STATUS "LibTorch not found: skipping roost executable and NN tests; building roost_core and core_unit_tests.")
endif()

# Format helper target.
set(BUILD_SUPPORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/build_support")
find_program(CLANG_FORMAT_BIN NAMES clang-format clang-format-18 clang-format-17)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(CLANG_FORMAT_BIN AND Python3_FOUND)
  add_custom_target(
    format
    ${Python3_EXECUTABLE}
    ${BUILD_SUPPORT_DIR}/run_clang_format.py
    ${CLANG_FORMAT_BIN}
    ${BUILD_SUPPORT_DIR}/clang_format_exclusions.txt
    --source_dirs
    "${CMAKE_CURRENT_SOURCE_DIR}/src,${CMAKE_CURRENT_SOURCE_DIR}/test"
    --fix
    --quiet
  )
endif()

# GoogleTest: prefer system package, fallback to FetchContent.
enable_testing()
find_package(GTest QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/609281088cfefc76f9d0ce82e1ff6c30cc3591e5.zip
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  if(NOT TARGET GTest::gtest_main AND TARGET gtest_main)
    add_library(GTest::gtest_main ALIAS gtest_main)
  endif()
endif()

add_executable(
  core_unit_tests
  test/batching_evaluator_test.cpp
  test/game_test.cpp
)
target_link_libraries(core_unit_tests PRIVATE roost_core GTest::gtest_main)
add_test(NAME core_unit_tests COMMAND core_unit_tests)

add_executable(roost_oracle test/envgo_oracle.cpp)
target_link_libraries(roost_oracle PRIVATE roost_core)
add_dependencies(core_unit_tests roost_oracle)

if(Torch_FOUND)
  add_executable(nn_unit_tests test/player_test.cpp)
  target_link_libraries(nn_unit_tests PRIVATE roost_core GTest::gtest_main "${TORCH_LIBRARIES}")
  target_compile_options(nn_unit_tests PRIVATE ${ROOST_TORCH_CXX_FLAGS})
  add_test(NAME nn_unit_tests COMMAND nn_unit_tests)
endif()