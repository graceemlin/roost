cmake_minimum_required(VERSION 3.16)
project(roost LANGUAGES CXX)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING
    "Build type (Release, Debug, RelWithDebInfo, MinSizeRel)" FORCE
  )
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Torch is optional so pure C++ core + MCTS unit tests can build and run in
# CPU-only or CI environments without LibTorch installed.
find_package(Torch QUIET)
find_package(Threads REQUIRED)

set(ROOST_SANITIZER "" CACHE STRING
  "Sanitizer mode: '' or auto (Debug ASan+UBSan), address, thread, or none"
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

set(ROOST_GNU_CLANG
  "$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:AppleClang>>"
)
target_compile_options(
  roost_core
  PUBLIC
    "$<${ROOST_GNU_CLANG}:-fPIC;-Wall;-Wextra;-Werror>"
    "$<$<AND:${ROOST_GNU_CLANG},$<CONFIG:Release>>:-O3>"
    "$<$<AND:${ROOST_GNU_CLANG},$<CONFIG:Debug>>:-O0;-ggdb>"
)

string(TOLOWER "${ROOST_SANITIZER}" ROOST_SAN_MODE)
if(ROOST_SAN_MODE STREQUAL "" OR ROOST_SAN_MODE STREQUAL "auto")
  set(ROOST_SAN_COND "$<AND:${ROOST_GNU_CLANG},$<CONFIG:Debug>>")
  target_compile_options(
    roost_core
    PUBLIC
      "$<${ROOST_SAN_COND}:-fsanitize=address;-fsanitize=undefined;-fno-omit-frame-pointer;-fno-optimize-sibling-calls>"
  )
  target_link_options(
    roost_core
    PUBLIC
      "$<${ROOST_SAN_COND}:-fsanitize=address;-fsanitize=undefined>"
  )
elseif(ROOST_SAN_MODE STREQUAL "address")
  target_compile_options(
    roost_core
    PUBLIC
      "$<${ROOST_GNU_CLANG}:-fsanitize=address;-fsanitize=undefined;-fno-omit-frame-pointer;-fno-optimize-sibling-calls>"
  )
  target_link_options(
    roost_core
    PUBLIC
      "$<${ROOST_GNU_CLANG}:-fsanitize=address;-fsanitize=undefined>"
  )
elseif(ROOST_SAN_MODE STREQUAL "thread")
  target_compile_options(
    roost_core
    PUBLIC
      "$<${ROOST_GNU_CLANG}:-fsanitize=thread;-fno-omit-frame-pointer>"
  )
  target_link_options(
    roost_core
    PUBLIC
      "$<${ROOST_GNU_CLANG}:-fsanitize=thread>"
  )
elseif(NOT ROOST_SAN_MODE STREQUAL "none")
  message(FATAL_ERROR
    "Unsupported ROOST_SANITIZER='${ROOST_SANITIZER}'. "
    "Use '', auto, address, thread, or none."
  )
endif()

set(ROOST_TORCH_OLD_ABI OFF)
if(Torch_FOUND)
  message(STATUS "Found LibTorch: building roost executable and NN tests.")
  separate_arguments(ROOST_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  if(ROOST_TORCH_CXX_FLAGS)
    # Apply Torch ABI flags to roost_core so all targets share one C++ ABI.
    target_compile_options(roost_core PUBLIC ${ROOST_TORCH_CXX_FLAGS})
    if(TORCH_CXX_FLAGS MATCHES "_GLIBCXX_USE_CXX11_ABI=0")
      set(ROOST_TORCH_OLD_ABI ON)
    endif()
  endif()
  add_executable(roost src/main.cpp)
  target_link_libraries(roost PRIVATE roost_core "${TORCH_LIBRARIES}")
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

# GoogleTest: prefer system package unless LibTorch uses pre-C++11 ABI,
# which mismatches ABI=1 system libgtest.
enable_testing()
set(GTest_FOUND FALSE)
if(NOT ROOST_TORCH_OLD_ABI)
  find_package(GTest QUIET)
else()
  message(STATUS "LibTorch uses pre-C++11 ABI: building GoogleTest with matching ABI.")
endif()
if(NOT GTest_FOUND)
  if(ROOST_TORCH_OLD_ABI AND ROOST_TORCH_CXX_FLAGS)
    add_compile_options(${ROOST_TORCH_CXX_FLAGS})
  endif()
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
  test/mcts_batch_test.cpp
  test/symmetry_test.cpp
)
target_link_libraries(core_unit_tests PRIVATE roost_core GTest::gtest_main)
add_test(NAME core_unit_tests COMMAND core_unit_tests)

add_executable(roost_oracle test/envgo_oracle.cpp)
target_link_libraries(roost_oracle PRIVATE roost_core)
add_dependencies(core_unit_tests roost_oracle)

if(Torch_FOUND)
  add_executable(nn_unit_tests test/player_test.cpp)
  target_link_libraries(nn_unit_tests PRIVATE roost_core GTest::gtest_main "${TORCH_LIBRARIES}")
  add_test(NAME nn_unit_tests COMMAND nn_unit_tests)
endif()
