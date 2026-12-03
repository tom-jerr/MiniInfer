cmake_minimum_required(VERSION 3.22)
project(miniinfer_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MINIINFER_SANITIZE "ASAN+UBSAN for the core C++ tests" ON)
option(MINIINFER_BUILD_PYTHON "Build pybind11 Python extensions using torch's bundled headers" ON)

find_package(Threads REQUIRED)

# Shared compile flags (zero libtorch / CUDA linkage).
add_library(miniinfer_common INTERFACE)
target_compile_options(miniinfer_common INTERFACE -Wall -Wextra -Wno-missing-field-initializers)

# 1. Scheduler (control plane)
add_library(miniinfer_scheduler_core INTERFACE)
target_include_directories(miniinfer_scheduler_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/scheduler)
target_link_libraries(miniinfer_scheduler_core INTERFACE miniinfer_common)

add_executable(miniinfer_scheduler_tests
    scheduler/tests/main.cpp
    scheduler/tests/test_block_pool.cpp
    scheduler/tests/test_prefix_index.cpp
    scheduler/tests/test_scheduler.cpp)
target_link_libraries(miniinfer_scheduler_tests PRIVATE miniinfer_scheduler_core)
target_include_directories(miniinfer_scheduler_tests PRIVATE scheduler/tests)

# 2. Streaming Detokenizer & Stop-Matcher
add_library(miniinfer_tokenizer_core INTERFACE)
target_include_directories(miniinfer_tokenizer_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/tokenizer)
target_link_libraries(miniinfer_tokenizer_core INTERFACE miniinfer_common)

add_executable(miniinfer_tokenizer_tests
    scheduler/tests/main.cpp
    tokenizer/tests/test_detokenizer.cpp)
target_link_libraries(miniinfer_tokenizer_tests PRIVATE miniinfer_tokenizer_core)
target_include_directories(miniinfer_tokenizer_tests PRIVATE scheduler/tests)

# 3. Lightweight OpenAI HTTP/SSE Server
add_library(miniinfer_server_core INTERFACE)
target_include_directories(miniinfer_server_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/server)
target_link_libraries(miniinfer_server_core INTERFACE miniinfer_common Threads::Threads)

add_executable(miniinfer_server_tests
    scheduler/tests/main.cpp
    server/tests/test_http_server.cpp)
target_link_libraries(miniinfer_server_tests PRIVATE miniinfer_server_core)
target_include_directories(miniinfer_server_tests PRIVATE scheduler/tests)

# 4. vLLM-Rust-style layered Frontend (server + chat + text + engine IPC)
add_library(miniinfer_frontend_core INTERFACE)
target_include_directories(miniinfer_frontend_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/frontend)
target_link_libraries(miniinfer_frontend_core INTERFACE
    miniinfer_common miniinfer_tokenizer_core miniinfer_server_core Threads::Threads)

add_executable(miniinfer_frontend_tests
    scheduler/tests/main.cpp
    frontend/tests/test_frontend.cpp)
target_link_libraries(miniinfer_frontend_tests PRIVATE miniinfer_frontend_core)
target_include_directories(miniinfer_frontend_tests PRIVATE scheduler/tests)

if(MINIINFER_SANITIZE)
    foreach(t miniinfer_scheduler_tests miniinfer_tokenizer_tests miniinfer_server_tests miniinfer_frontend_tests)
        target_compile_options(${t} PRIVATE -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=undefined)
        target_link_options(${t} PRIVATE -fsanitize=address,undefined)
    endforeach()
endif()

enable_testing()
add_test(NAME scheduler_tests COMMAND miniinfer_scheduler_tests)
add_test(NAME tokenizer_tests COMMAND miniinfer_tokenizer_tests)
add_test(NAME server_tests COMMAND miniinfer_server_tests)
add_test(NAME frontend_tests COMMAND miniinfer_frontend_tests)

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

    macro(miniinfer_add_py_module name src core_lib)
        add_library(${name} MODULE ${src})
        target_link_libraries(${name} PRIVATE ${core_lib} Python3::Module)
        target_include_directories(${name} PRIVATE "${TORCH_INCLUDE_DIR}")
        target_compile_options(${name} PRIVATE -O3 -fvisibility=hidden)
        set_target_properties(${name} PROPERTIES PREFIX "" SUFFIX "${PY_EXT_SUFFIX}")
    endmacro()

    miniinfer_add_py_module(miniinfer_scheduler scheduler/bindings/python_module.cpp miniinfer_scheduler_core)
    miniinfer_add_py_module(miniinfer_tokenizer tokenizer/bindings/python_module.cpp miniinfer_tokenizer_core)
    miniinfer_add_py_module(miniinfer_server server/bindings/python_module.cpp miniinfer_server_core)
    miniinfer_add_py_module(miniinfer_frontend frontend/bindings/python_module.cpp miniinfer_frontend_core)
endif()
