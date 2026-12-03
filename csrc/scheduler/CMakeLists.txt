cmake_minimum_required(VERSION 3.22)
project(miniinfer_scheduler LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Header-only core: zero libtorch / CUDA linkage.
add_library(miniinfer_scheduler_core INTERFACE)
target_include_directories(miniinfer_scheduler_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(miniinfer_scheduler_core INTERFACE -Wall -Wextra -Wno-missing-field-initializers)

option(MINIINFER_SANITIZE "ASAN+UBSAN for the C++ tests" ON)
option(MINIINFER_BUILD_PYTHON "Build pybind11 Python extension using torch's bundled headers" ON)

add_executable(miniinfer_scheduler_tests
    tests/main.cpp
    tests/test_block_pool.cpp
    tests/test_prefix_index.cpp
    tests/test_scheduler.cpp)
target_link_libraries(miniinfer_scheduler_tests PRIVATE miniinfer_scheduler_core)
target_include_directories(miniinfer_scheduler_tests PRIVATE tests)
if(MINIINFER_SANITIZE)
    target_compile_options(miniinfer_scheduler_tests PRIVATE -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=undefined)
    target_link_options(miniinfer_scheduler_tests PRIVATE -fsanitize=address,undefined)
endif()

enable_testing()
add_test(NAME scheduler_tests COMMAND miniinfer_scheduler_tests)

if(MINIINFER_BUILD_PYTHON)
    set(Python3_FIND_VIRTUALENV FIRST)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import torch.utils.cpp_extension as e; print(e.include_paths()[0])"
        OUTPUT_VARIABLE TORCH_INCLUDE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE TORCH_INC_RC
    )
    if(NOT TORCH_INC_RC EQUAL 0 OR NOT EXISTS "${TORCH_INCLUDE_DIR}/pybind11/pybind11.h")
        message(FATAL_ERROR "Bundled pybind11 headers not found under torch include dir: ${TORCH_INCLUDE_DIR}")
    endif()
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
        OUTPUT_VARIABLE PY_EXT_SUFFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    add_library(miniinfer_scheduler MODULE bindings/python_module.cpp)
    target_link_libraries(miniinfer_scheduler PRIVATE miniinfer_scheduler_core Python3::Module)
    target_include_directories(miniinfer_scheduler PRIVATE "${TORCH_INCLUDE_DIR}")
    target_compile_options(miniinfer_scheduler PRIVATE -O3 -fvisibility=hidden)
    set_target_properties(miniinfer_scheduler PROPERTIES PREFIX "" SUFFIX "${PY_EXT_SUFFIX}")
endif()
