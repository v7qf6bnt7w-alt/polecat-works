cmake_minimum_required(VERSION 3.25)

cmake_policy(SET CMP0091 NEW)
project(PicoGKRuntimeLinux VERSION 26.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(_default_upstream_root "$ENV{PICOGK_UPSTREAM_ROOT}")
if(NOT _default_upstream_root)
    set(_default_upstream_root "$ENV{HOME}/src/PicoGK.Legacy")
endif()

set(PICOGK_UPSTREAM_ROOT "${_default_upstream_root}"
    CACHE PATH "Path to PicoGK C++/OpenVDB/oneTBB/GLFW/ImGui runtime source checkout")

include(cmake/PicoGKLinuxPlatform.cmake)

set(PICOGK_NATIVE_OUTPUT_DIR
    "${CMAKE_BINARY_DIR}/artifacts/runtimes/${PICOGK_RID}/native"
    CACHE PATH "Output directory for Linux native shared libraries")
file(MAKE_DIRECTORY "${PICOGK_NATIVE_OUTPUT_DIR}")

foreach(required_file IN ITEMS
    "PicoGKRuntime/Source/PicoGKLibrary.cpp"
    "PicoGKRuntime/API/PicoGK.h"
    "third_party/openvdb/openvdb/openvdb/Grid.cc"
    "third_party/openvdb/openvdb/openvdb/io/DelayedLoadMetadata.cc"
    "third_party/oneTBB/CMakeLists.txt"
    "third_party/glfw/CMakeLists.txt"
    "third_party/imgui/imgui.cpp")
    if(NOT EXISTS "${PICOGK_UPSTREAM_ROOT}/${required_file}")
        message(FATAL_ERROR
            "Missing ${PICOGK_UPSTREAM_ROOT}/${required_file}. "
            "Set -DPICOGK_UPSTREAM_ROOT=/path/to/PicoGK.Legacy or PICOGK_UPSTREAM_ROOT env var.")
    endif()
endforeach()

set(TBB_TEST OFF CACHE BOOL "" FORCE)
set(TBB_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TBB_INSTALL OFF CACHE BOOL "" FORCE)
set(TBBMALLOC_BUILD OFF CACHE BOOL "" FORCE)
set(TBBMALLOC_PROXY_BUILD OFF CACHE BOOL "" FORCE)
set(TBB_DISABLE_HWLOC_AUTOMATIC_SEARCH ON CACHE BOOL "" FORCE)
set(TCM_BUILD OFF CACHE BOOL "" FORCE)

set(BUILD_SHARED_LIBS ON)
add_subdirectory(
    "${PICOGK_UPSTREAM_ROOT}/third_party/oneTBB"
    "${CMAKE_BINARY_DIR}/third_party/oneTBB"
    EXCLUDE_FROM_ALL)

set(BUILD_SHARED_LIBS OFF)

add_subdirectory(PicoVDB)
if(NOT TARGET PicoGK::PicoVDB)
    message(FATAL_ERROR "Expected PicoGK::PicoVDB target.")
endif()

set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
set(GLFW_LIBRARY_TYPE STATIC CACHE STRING "" FORCE)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(GLFW_BUILD_X11 ON CACHE BOOL "" FORCE)
    set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
endif()
add_subdirectory(
    "${PICOGK_UPSTREAM_ROOT}/third_party/glfw"
    "${CMAKE_BINARY_DIR}/third_party/glfw"
    EXCLUDE_FROM_ALL)
find_package(OpenGL REQUIRED)

include(cmake/PicoGKLinuxRuntime.cmake)
