cmake_minimum_required(VERSION 3.24)
project(neural_compute_engine VERSION 0.1.0 LANGUAGES CXX)

add_library(nce STATIC src/core/shape.cpp src/core/tensor.cpp src/core/graph.cpp src/core/executor.cpp
    src/operators/arithmetic.cpp src/operators/matmul.cpp src/operators/activation.cpp
    src/operators/cnn.cpp)
target_include_directories(nce PUBLIC include)
target_compile_features(nce PUBLIC cxx_std_17)
set_target_properties(nce PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    target_compile_options(nce PRIVATE /W4)
else()
    target_compile_options(nce PRIVATE -Wall -Wextra -Wpedantic)
endif()

option(NCE_BUILD_PYTHON "Build the Python extension" OFF)
if(NCE_BUILD_PYTHON)
    find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_native NO_EXTRAS src/bindings/python_bindings.cpp)
    target_link_libraries(_native PRIVATE nce)
    if(MINGW)
        target_link_options(_native PRIVATE -static)
    endif()
    install(TARGETS _native LIBRARY DESTINATION neural_compute_engine
                            RUNTIME DESTINATION neural_compute_engine)
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(GTest 1.14 CONFIG QUIET)
    if(NOT GTest_FOUND)
        include(FetchContent)
        set(INSTALL_GTEST OFF CACHE BOOL "")
        set(BUILD_GMOCK OFF CACHE BOOL "")
        set(gtest_force_shared_crt ON CACHE BOOL "")
        FetchContent_Declare(googletest
            URL https://codeload.github.com/google/googletest/tar.gz/refs/tags/v1.14.0
            URL_HASH SHA256=8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7)
        FetchContent_MakeAvailable(googletest)
    endif()
    add_executable(nce_tests tests/cpp/test_tensor.cpp tests/cpp/test_graph.cpp
        tests/cpp/test_arithmetic.cpp tests/cpp/test_matmul.cpp tests/cpp/test_activation.cpp
        tests/cpp/test_cnn.cpp)
    target_link_libraries(nce_tests PRIVATE nce GTest::gtest_main)
    include(GoogleTest)
    gtest_discover_tests(nce_tests DISCOVERY_MODE PRE_TEST)
endif()

option(NCE_BUILD_BENCHMARKS "Build the native inference benchmark" OFF)
if(NCE_BUILD_BENCHMARKS)
    add_executable(nce_bench benchmarks/benchmark_operators.cpp)
    target_link_libraries(nce_bench PRIVATE nce)
    if(WIN32)
        target_link_libraries(nce_bench PRIVATE psapi)
    endif()
endif()
