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

option(ROOST_ENABLE_ONNXRUNTIME "Build optional ONNX Runtime inference backend" OFF)
set(ROOST_ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime install root (include/ and lib/)")

set(ROOST_HAS_ONNXRUNTIME OFF)
set(ROOST_ORT_LIB_DIR "")
if(ROOST_ENABLE_ONNXRUNTIME)
  if(NOT "${ROOST_ONNXRUNTIME_ROOT}" STREQUAL "${_ROOST_LAST_ORT_ROOT}")
    unset(ROOST_ORT_INCLUDE_DIR CACHE)
    unset(ROOST_ORT_LIBRARY CACHE)
    set(_ROOST_LAST_ORT_ROOT "${ROOST_ONNXRUNTIME_ROOT}" CACHE INTERNAL "")
  endif()
  if(ROOST_ONNXRUNTIME_ROOT)
    find_path(ROOST_ORT_INCLUDE_DIR NAMES onnxruntime_cxx_api.h
      PATHS "${ROOST_ONNXRUNTIME_ROOT}/include" "${ROOST_ONNXRUNTIME_ROOT}/include/onnxruntime/core/session"
      NO_DEFAULT_PATH)
    find_library(ROOST_ORT_LIBRARY NAMES onnxruntime
      PATHS "${ROOST_ONNXRUNTIME_ROOT}/lib" "${ROOST_ONNXRUNTIME_ROOT}/lib64"
      NO_DEFAULT_PATH)
  else()
    find_path(ROOST_ORT_INCLUDE_DIR NAMES onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime/core/session)
    find_library(ROOST_ORT_LIBRARY NAMES onnxruntime)
  endif()
  if(NOT ROOST_ORT_INCLUDE_DIR OR NOT ROOST_ORT_LIBRARY)
    message(FATAL_ERROR "ROOST_ENABLE_ONNXRUNTIME=ON but ONNX Runtime was not found; set ROOST_ONNXRUNTIME_ROOT.")
  endif()
  get_filename_component(ROOST_ORT_LIB_DIR "${ROOST_ORT_LIBRARY}" DIRECTORY)
  add_library(roost_onnxruntime INTERFACE)
  target_include_directories(roost_onnxruntime SYSTEM INTERFACE "${ROOST_ORT_INCLUDE_DIR}")
  target_link_libraries(roost_onnxruntime INTERFACE "${ROOST_ORT_LIBRARY}")
  target_compile_definitions(roost_onnxruntime INTERFACE ROOST_HAS_ONNXRUNTIME)
  set(ROOST_HAS_ONNXRUNTIME ON)
  message(STATUS "Found ONNX Runtime: ${ROOST_ORT_LIBRARY}")
endif()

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
  src/player/SymmetryEvaluator.cpp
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
  message(STATUS "Found LibTorch: enabling LibTorch backend and NN tests.")
  separate_arguments(ROOST_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  if(ROOST_TORCH_CXX_FLAGS)
    # Apply Torch ABI flags to roost_core so all targets share one C++ ABI.
    target_compile_options(roost_core PUBLIC ${ROOST_TORCH_CXX_FLAGS})
    if(TORCH_CXX_FLAGS MATCHES "_GLIBCXX_USE_CXX11_ABI=0")
      set(ROOST_TORCH_OLD_ABI ON)
    endif()
  endif()
endif()

if(Torch_FOUND OR ROOST_HAS_ONNXRUNTIME)
  add_executable(roost src/main.cpp)
  target_link_libraries(roost PRIVATE roost_core)
  if(Torch_FOUND)
    target_link_libraries(roost PRIVATE "${TORCH_LIBRARIES}")
    target_compile_definitions(roost PRIVATE ROOST_HAS_LIBTORCH)
  endif()
  if(ROOST_HAS_ONNXRUNTIME)
    target_link_libraries(roost PRIVATE roost_onnxruntime)
    set_target_properties(roost PROPERTIES BUILD_RPATH "${ROOST_ORT_LIB_DIR}")
  endif()
else()
  message(STATUS "Neither LibTorch nor ONNX Runtime enabled: skipping roost executable; building roost_core and core_unit_tests.")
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
    URL_HASH SHA256=5cf189eb6847b4f8fc603a3ffff3b0771c08eec7dd4bd961bfd45477dd13eb73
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

if(ROOST_HAS_ONNXRUNTIME)
  add_executable(onnx_unit_tests test/onnx_test.cpp)
  target_link_libraries(onnx_unit_tests PRIVATE roost_core GTest::gtest_main roost_onnxruntime)
  set_target_properties(onnx_unit_tests PROPERTIES BUILD_RPATH "${ROOST_ORT_LIB_DIR}")
  add_test(NAME onnx_unit_tests COMMAND onnx_unit_tests)
endif()
