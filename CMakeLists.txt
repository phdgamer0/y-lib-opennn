cmake_minimum_required(VERSION 3.16)
project(y-lib-opennn)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
include(FetchContent)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(OpenNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(OpenNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(OpenNN_BUILD_BLANK OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
if(WIN32) # Eigen would look for a Fortran compiler for its BLAS and LAPACK, which nothing here uses (the runner has a gfortran that cannot link)
    set(EIGEN_BUILD_BLAS OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_LAPACK OFF CACHE BOOL "" FORCE)
endif()
FetchContent_Declare(
    opennn
    # pinned: OpenNN master dropped opennn/opennn.h (2026-04); v8.0.1 is the last release with it
    URL https://github.com/Artelnics/opennn/archive/refs/tags/v8.0.1.zip
)
FetchContent_MakeAvailable(opennn)
FetchContent_Declare(
    eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip
)
FetchContent_MakeAvailable(eigen)
# y-- source tree to compile against; yenv passes its installed toolchain
set(YLANG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../y---lang" CACHE PATH "y-- source directory")
set(YLIB_KIT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../y-lib-kit" CACHE PATH "folder of ymmlib.hpp")
file(GLOB GENERATED ${CMAKE_CURRENT_SOURCE_DIR}/src_gen/*.cpp)
add_library(y-opennn SHARED module.cpp src/rt.cpp ${GENERATED})
# symbols come from the ymm process at load time
if(APPLE)
    target_link_options(y-opennn PRIVATE -undefined dynamic_lookup)
endif()
target_include_directories(y-opennn PRIVATE ${YLANG_DIR}/include ${YLANG_DIR}/include/ylang ${YLANG_DIR}/src ${YLIB_KIT_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src_gen ${opennn_SOURCE_DIR} ${eigen_SOURCE_DIR})
target_link_libraries(y-opennn PRIVATE opennn)
# a binding of a function OpenNN declares but never defines would end the program when called: refuse the build (on Windows the link of the DLL does that)
if(NOT WIN32)
    add_custom_command(TARGET y-opennn POST_BUILD
        COMMAND sh -c "missing=$(nm -D --undefined-only $<TARGET_FILE:y-opennn> | grep -c opennn); if [ $missing -ne 0 ]; then nm -D --undefined-only $<TARGET_FILE:y-opennn> | grep opennn | c++filt; echo 'error: the binding uses OpenNN functions that are declared but not defined; add them to UNDEFINED in gen/generate.py'; exit 1; fi"
        VERBATIM)
endif()
