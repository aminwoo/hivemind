cmake_minimum_required(VERSION 3.16)

if(POLICY CMP0146)
    cmake_policy(SET CMP0146 OLD)
endif()
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

project(hivemind VERSION 3.0.3 LANGUAGES CXX)

# Defaults to tensorrt so existing build commands are unaffected; the
# onnxruntime backend is opt-in and needs no CUDA.
set(HIVEMIND_BACKEND "tensorrt" CACHE STRING
    "Inference backend: tensorrt (NVIDIA, FP16) or onnxruntime (portable, FP32)")
set_property(CACHE HIVEMIND_BACKEND PROPERTY STRINGS onnxruntime tensorrt)
option(HIVEMIND_FAST_BUILD "Favor faster local builds over maximum runtime optimization" ON)
option(HIVEMIND_USE_UNITY_BUILD "Enable unity builds for project targets" ON)
option(HIVEMIND_USE_CCACHE "Use ccache when available" ON)
option(HIVEMIND_NATIVE_ARCH "Optimize for the build machine's CPU" ON)
option(HIVEMIND_USE_PEXT "Use BMI2 PEXT for sliding attacks (benchmark first; slower on most CPUs tested)" OFF)
option(HIVEMIND_ORT_FP16 "Use native FP16 tensors with the ONNX Runtime backend" OFF)
set(HIVEMIND_SEARCH_WORKERS 4 CACHE STRING "Search workers per engine, each with its own TensorRT context")
option(HIVEMIND_PORTABLE_BUNDLE "Use relocatable runtime search paths for release packaging" OFF)
# Single-file releases: link ONNX Runtime statically (ONNXRuntime_ROOT holds a
# merged static library, see scripts/build_static_onnxruntime.py) and compile
# a network into the executable.
option(HIVEMIND_ORT_STATIC "Link a static ONNX Runtime and the C++ runtime into the executable" OFF)
set(HIVEMIND_EMBED_MODEL "" CACHE FILEPATH "ONNX network to compile into the executable (onnxruntime only)")
set(HIVEMIND_EMBED_LICENSES "" CACHE FILEPATH "License texts to compile into the executable (printed by --licenses)")
if(HIVEMIND_ORT_STATIC AND MSVC)
    # The static ONNX Runtime is built against the static C++ runtime, which
    # also spares users the Visual C++ Redistributable.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Set C++ version and optimization level. Keep compiler flags portable: GNU
# switches passed unconditionally here used to make the ONNX Runtime backend
# fail during CMake's first compiler check on Visual Studio.
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(HIVEMIND_USE_CCACHE)
    find_program(CCACHE_PROGRAM ccache)
    if(CCACHE_PROGRAM)
        set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    endif()
endif()

# Fast local builds trade some runtime optimization for much shorter compile/link times.
set(HIVEMIND_COMMON_DEFINITIONS NDEBUG NNUE_EMBEDDING_OFF
    HIVEMIND_NUM_SEARCH_THREADS=${HIVEMIND_SEARCH_WORKERS})
if(MSVC)
    set(HIVEMIND_COMMON_FLAGS /W4 /O2)
else()
    set(HIVEMIND_COMMON_FLAGS -Wall)
endif()
if(HIVEMIND_USE_PEXT)
    list(APPEND HIVEMIND_COMMON_DEFINITIONS HIVEMIND_ENABLE_PEXT)
endif()
if(HIVEMIND_NATIVE_ARCH)
    if(MSVC)
        list(APPEND HIVEMIND_COMMON_FLAGS /arch:AVX2)
    else()
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag(-march=native HIVEMIND_HAS_MARCH_NATIVE)
        if(HIVEMIND_HAS_MARCH_NATIVE)
            list(APPEND HIVEMIND_COMMON_FLAGS -march=native)
        else()
            # Apple clang on Apple Silicon rejects -march=native and spells it -mcpu.
            check_cxx_compiler_flag(-mcpu=native HIVEMIND_HAS_MCPU_NATIVE)
            if(HIVEMIND_HAS_MCPU_NATIVE)
                list(APPEND HIVEMIND_COMMON_FLAGS -mcpu=native)
            endif()
        endif()
    endif()
endif()
if(HIVEMIND_FAST_BUILD OR MSVC)
    if(NOT MSVC)
        list(APPEND HIVEMIND_COMMON_FLAGS -O2)
    endif()
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION FALSE)
else()
    # Not -Ofast: its -ffinite-math-only folds away the search's NaN and
    # infinity checks, which stalled release builds at ~10 nodes per second.
    list(APPEND HIVEMIND_COMMON_FLAGS -O3 -flto)
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -flto")
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()
add_compile_options(${HIVEMIND_COMMON_FLAGS})
add_compile_definitions(${HIVEMIND_COMMON_DEFINITIONS})
if(WIN32)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# Add source files
set(LIB_SOURCES
    src/common/globals.cc
    src/environment/board.cc
    src/environment/planes.cc
    src/environment/zobrist.cc
    # src/nn/engine.cc or engine_ort.cc is appended below per backend
    src/nn/onnx_utils.cc
    src/nn/embedded_files.cc
    src/search/agent.cc
    src/search/single_board.cc
    src/search/mate_probe.cc
    src/search/node.cc
    src/search/searchthread.cc
    src/interface/uci.cc
    src/tools/benchmark.cc
    src/tools/selfplay.cc
    src/tools/teacher_data.cc
    src/tools/distill_data.cc
    src/tools/search_diag.cc
    src/tools/tournament.cc
)

if(HIVEMIND_BACKEND STREQUAL "tensorrt")
    list(APPEND LIB_SOURCES src/nn/engine.cc)

    # For finding FindTensorRT.cmake
    set(CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake" ${CMAKE_MODULE_PATH})

    if(NOT TensorRT_DIR)
        if(DEFINED ENV{TensorRT_DIR})
            set(TensorRT_DIR $ENV{TensorRT_DIR})
        else()
            set(TensorRT_DIR /usr/src/tensorrt/)
        endif()
    endif()
    if(NOT CUDA_TOOLKIT_ROOT_DIR)
        set(CUDA_TOOLKIT_ROOT_DIR /usr/local/cuda)
    endif()

    find_package(TensorRT REQUIRED)

    # Hivemind contains no .cu translation units, so it only needs the CUDA
    # Runtime headers and library. Locate those directly instead of requiring
    # nvcc/the full CUDA Toolkit; this also supports NVIDIA's redistributable
    # cudart archive in the Windows and Linux release jobs.
    find_path(CUDA_INCLUDE_DIR
        NAMES cuda_runtime_api.h
        HINTS ${CUDA_TOOLKIT_ROOT_DIR}/include)
    if(WIN32)
        find_library(CUDA_CUDART_LIBRARY
            NAMES cudart
            HINTS ${CUDA_TOOLKIT_ROOT_DIR}/lib/x64)
    else()
        find_library(CUDA_CUDART_LIBRARY
            NAMES cudart
            HINTS
                ${CUDA_TOOLKIT_ROOT_DIR}/lib64
                ${CUDA_TOOLKIT_ROOT_DIR}/lib
                ${CUDA_TOOLKIT_ROOT_DIR}/targets/x86_64-linux/lib)
    endif()
    if(NOT CUDA_INCLUDE_DIR OR NOT CUDA_CUDART_LIBRARY)
        message(FATAL_ERROR
            "CUDA Runtime not found below CUDA_TOOLKIT_ROOT_DIR "
            "(${CUDA_TOOLKIT_ROOT_DIR}).")
    endif()
    set(CUDA_INCLUDE_DIRS ${CUDA_INCLUDE_DIR})
    set(CUDA_LIBRARIES ${CUDA_CUDART_LIBRARY})
    message(STATUS "CUDA Runtime: ${CUDA_CUDART_LIBRARY}")

    set(CMAKE_BUILD_RPATH "${TensorRT_DIR}/lib;${CUDA_TOOLKIT_ROOT_DIR}/lib64;${CUDA_TOOLKIT_ROOT_DIR}/lib")
    set(CMAKE_INSTALL_RPATH "${TensorRT_DIR}/lib;${CUDA_TOOLKIT_ROOT_DIR}/lib64;${CUDA_TOOLKIT_ROOT_DIR}/lib")
elseif(HIVEMIND_BACKEND STREQUAL "onnxruntime")
    list(APPEND LIB_SOURCES src/nn/engine_ort.cc src/nn/openvino.cc)
    # Where tools/fetch_openvino.py puts ONNX Runtime's OpenVINO plugin.
    # Loaded only at run time, so it need not exist yet.
    set_property(SOURCE src/nn/openvino.cc APPEND PROPERTY COMPILE_DEFINITIONS
        HIVEMIND_OPENVINO_PLUGIN="${CMAKE_CURRENT_SOURCE_DIR}/../third_party/openvino/${CMAKE_SHARED_LIBRARY_PREFIX}onnxruntime_providers_openvino_plugin${CMAKE_SHARED_LIBRARY_SUFFIX}")

    # Prefer a vendored runtime (third_party/onnxruntime), fall back to the system.
    if(NOT ONNXRuntime_ROOT)
        if(DEFINED ENV{ONNXRuntime_ROOT})
            set(ONNXRuntime_ROOT $ENV{ONNXRuntime_ROOT})
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime")
            set(ONNXRuntime_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime")
        endif()
    endif()

    find_path(ONNXRuntime_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS ${ONNXRuntime_ROOT}/include
        PATH_SUFFIXES onnxruntime onnxruntime/core/session)
    if(HIVEMIND_ORT_STATIC)
        find_library(ONNXRuntime_LIBRARY
            NAMES onnxruntime_static ${CMAKE_STATIC_LIBRARY_PREFIX}onnxruntime${CMAKE_STATIC_LIBRARY_SUFFIX}
            HINTS ${ONNXRuntime_ROOT}/lib NO_DEFAULT_PATH)
    else()
        find_library(ONNXRuntime_LIBRARY NAMES onnxruntime
            HINTS ${ONNXRuntime_ROOT}/lib)
    endif()

    if(NOT ONNXRuntime_INCLUDE_DIR OR NOT ONNXRuntime_LIBRARY)
        message(FATAL_ERROR
            "ONNX Runtime not found. Install onnxruntime-devel, or download a "
            "release into third_party/onnxruntime, or pass -DONNXRuntime_ROOT=<dir>.")
    endif()
    message(STATUS "ONNX Runtime: ${ONNXRuntime_LIBRARY}")

    get_filename_component(ONNXRuntime_LIBDIR "${ONNXRuntime_LIBRARY}" DIRECTORY)
    if(HIVEMIND_ORT_STATIC)
        # Nothing to find at run time.
    elseif(UNIX)
        set(CMAKE_BUILD_RPATH "${ONNXRuntime_LIBDIR}")
        set(CMAKE_INSTALL_RPATH "$ORIGIN;$ORIGIN/lib;$ORIGIN/../lib;${ONNXRuntime_LIBDIR}")
        if(HIVEMIND_PORTABLE_BUNDLE)
            set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
            if(APPLE)
                set(CMAKE_INSTALL_RPATH "@loader_path/../lib")
            else()
                set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")
            endif()
        endif()
    elseif(WIN32)
        find_file(ONNXRuntime_DLL NAMES onnxruntime.dll
            HINTS ${ONNXRuntime_ROOT}/lib ${ONNXRuntime_ROOT}/bin)
        if(NOT ONNXRuntime_DLL)
            message(FATAL_ERROR
                "onnxruntime.dll not found below ONNXRuntime_ROOT (${ONNXRuntime_ROOT}).")
        endif()
    endif()
else()
    message(FATAL_ERROR "Unknown HIVEMIND_BACKEND '${HIVEMIND_BACKEND}'")
endif()

# Files compiled into the executable for single-file releases. The .incbin
# (or Windows resource) is outside the compiler's dependency tracking, so
# list each file as a dependency of the object that carries it.
set(HIVEMIND_EMBEDDED_DEFINITIONS "")
set(HIVEMIND_EMBEDDED_FILES "")
set(HIVEMIND_EMBEDDED_RC "")
if(HIVEMIND_EMBED_MODEL AND NOT HIVEMIND_BACKEND STREQUAL "onnxruntime")
    message(FATAL_ERROR "HIVEMIND_EMBED_MODEL needs the onnxruntime backend")
endif()
foreach(kind MODEL LICENSES)
    if(HIVEMIND_EMBED_${kind})
        get_filename_component(path "${HIVEMIND_EMBED_${kind}}" ABSOLUTE)
        if(NOT EXISTS "${path}")
            message(FATAL_ERROR "HIVEMIND_EMBED_${kind} not found: ${path}")
        endif()
        file(TO_CMAKE_PATH "${path}" path)
        message(STATUS "Embedding ${kind}: ${path}")
        string(TOLOWER "${kind}" name)
        list(APPEND HIVEMIND_EMBEDDED_DEFINITIONS "HIVEMIND_EMBED_${kind}_PATH=\"${path}\"")
        list(APPEND HIVEMIND_EMBEDDED_FILES "${path}")
        string(APPEND HIVEMIND_EMBEDDED_RC "hivemind_embedded_${name} RCDATA \"${path}\"\n")
    endif()
endforeach()
# Never in a unity batch: its assembler and Windows headers stay out of
# other sources (windows.h defines macros such as INFINITE).
set_source_files_properties(src/nn/embedded_files.cc PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
if(HIVEMIND_EMBEDDED_FILES)
    set_source_files_properties(src/nn/embedded_files.cc PROPERTIES
        COMPILE_DEFINITIONS "${HIVEMIND_EMBEDDED_DEFINITIONS}"
        OBJECT_DEPENDS "${HIVEMIND_EMBEDDED_FILES}")
endif()

find_package(Threads REQUIRED)

add_subdirectory(src/Fairy-Stockfish)

if(HIVEMIND_USE_UNITY_BUILD)
    set_target_properties(Fairy-Stockfish PROPERTIES UNITY_BUILD ON UNITY_BUILD_BATCH_SIZE 8)
endif()

add_library(${PROJECT_NAME}_lib STATIC ${LIB_SOURCES})
if(HIVEMIND_BACKEND STREQUAL "tensorrt")
    target_include_directories(${PROJECT_NAME}_lib SYSTEM PUBLIC ${CUDA_INCLUDE_DIRS} ${TensorRT_INCLUDE_DIRS})
    target_compile_definitions(${PROJECT_NAME}_lib PUBLIC HIVEMIND_BACKEND_TENSORRT)
else()
    target_include_directories(${PROJECT_NAME}_lib SYSTEM PUBLIC ${ONNXRuntime_INCLUDE_DIR})
    target_compile_definitions(${PROJECT_NAME}_lib PUBLIC HIVEMIND_BACKEND_ONNXRUNTIME)
    if(HIVEMIND_ORT_FP16)
        target_compile_definitions(${PROJECT_NAME}_lib PUBLIC HIVEMIND_ORT_FP16)
    endif()
endif()
target_include_directories(${PROJECT_NAME}_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(HIVEMIND_BACKEND STREQUAL "tensorrt")
    target_compile_definitions(${PROJECT_NAME}_lib PUBLIC
        TENSORRT_LIBRARY_DIR="${TensorRT_DIR}/lib"
        HIVEMIND_WORKSPACE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
        HIVEMIND_FP16_CONVERTER_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/scripts/convert_onnx_fp16.py"
    )
endif()
if(HIVEMIND_USE_UNITY_BUILD)
    set_target_properties(${PROJECT_NAME}_lib PROPERTIES UNITY_BUILD ON UNITY_BUILD_BATCH_SIZE 8)
endif()
if(HIVEMIND_BACKEND STREQUAL "tensorrt")
    target_link_libraries(${PROJECT_NAME}_lib PUBLIC ${CUDA_LIBRARIES} ${TensorRT_LIBRARIES})
else()
    target_link_libraries(${PROJECT_NAME}_lib PUBLIC ${ONNXRuntime_LIBRARY})
    if(HIVEMIND_ORT_STATIC AND APPLE)
        target_link_libraries(${PROJECT_NAME}_lib PUBLIC
            "-framework Foundation" "-framework CoreML")
    endif()
endif()
target_link_libraries(${PROJECT_NAME}_lib PUBLIC ${CMAKE_THREAD_LIBS_INIT} Fairy-Stockfish Threads::Threads)
target_link_libraries(${PROJECT_NAME}_lib PUBLIC ${CMAKE_DL_LIBS})

add_executable(${PROJECT_NAME} src/main.cc)
if(WIN32)
    set_target_properties(${PROJECT_NAME} PROPERTIES OUTPUT_NAME hivemind)
else()
    set_target_properties(${PROJECT_NAME} PROPERTIES OUTPUT_NAME hivemind.bin)
endif()
if(HIVEMIND_USE_UNITY_BUILD)
    set_target_properties(${PROJECT_NAME} PROPERTIES UNITY_BUILD ON UNITY_BUILD_BATCH_SIZE 8)
endif()
target_link_libraries(${PROJECT_NAME} PRIVATE ${PROJECT_NAME}_lib)
target_compile_definitions(${PROJECT_NAME} PRIVATE
    HIVEMIND_VERSION="${PROJECT_VERSION}")
if(HIVEMIND_EMBEDDED_RC AND WIN32)
    # MSVC has no .incbin: carry the files as RCDATA resources.
    file(WRITE "${CMAKE_BINARY_DIR}/embedded_files.rc" "${HIVEMIND_EMBEDDED_RC}")
    target_sources(${PROJECT_NAME} PRIVATE "${CMAKE_BINARY_DIR}/embedded_files.rc")
    set_source_files_properties("${CMAKE_BINARY_DIR}/embedded_files.rc" PROPERTIES
        OBJECT_DEPENDS "${HIVEMIND_EMBEDDED_FILES}")
endif()
if(HIVEMIND_ORT_STATIC)
    # ONNX Runtime is built with one section per function; drop the ones
    # nothing calls (most of its operator kernels).
    if(MSVC)
        target_link_options(${PROJECT_NAME} PRIVATE /OPT:REF /OPT:ICF)
    elseif(APPLE)
        target_link_options(${PROJECT_NAME} PRIVATE -Wl,-dead_strip)
    else()
        target_link_options(${PROJECT_NAME} PRIVATE -static-libstdc++ -static-libgcc -Wl,--gc-sections)
    endif()
endif()

if(WIN32 AND HIVEMIND_BACKEND STREQUAL "onnxruntime" AND NOT HIVEMIND_ORT_STATIC)
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNXRuntime_DLL}" "$<TARGET_FILE_DIR:${PROJECT_NAME}>"
        COMMENT "Copying ONNX Runtime beside hivemind.exe")
elseif(UNIX AND HIVEMIND_BACKEND STREQUAL "tensorrt")
    file(WRITE "${CMAKE_BINARY_DIR}/hivemind"
    "#!/bin/sh\n"
    "set -e\n"
    "SCRIPT_DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
    "export LD_LIBRARY_PATH=\"${TensorRT_DIR}/lib:${CUDA_TOOLKIT_ROOT_DIR}/lib64:${CUDA_TOOLKIT_ROOT_DIR}/lib\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}\"\n"
    "exec \"$SCRIPT_DIR/hivemind.bin\" \"$@\"\n")
else()
    # RPATH already points at the runtime; the wrapper just keeps the same entry point.
    file(WRITE "${CMAKE_BINARY_DIR}/hivemind"
    "#!/bin/sh\n"
    "set -e\n"
    "SCRIPT_DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
    "exec \"$SCRIPT_DIR/hivemind.bin\" \"$@\"\n")
endif()
if(UNIX)
    execute_process(COMMAND /bin/chmod 755 "${CMAKE_BINARY_DIR}/hivemind")
endif()

include(CTest)
enable_testing()
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
