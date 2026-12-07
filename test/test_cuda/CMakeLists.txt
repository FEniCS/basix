# Downstream CUDA project that compiles the installed Basix headers with
# nvcc and uses the library from a .cu translation unit. A GPU is not
# required.
#
#   cmake -DCMAKE_CUDA_COMPILER=nvcc -B build -S .
#   cmake --build build
#   build/a.out
cmake_minimum_required(VERSION 3.21)

project(basix_test_cuda LANGUAGES CXX CUDA)

find_package(Basix REQUIRED CONFIG)

# Generate a header that includes every installed Basix header, so that
# nvcc sees the whole public interface.
get_target_property(
  basix_include_dirs
  Basix::basix
  INTERFACE_INCLUDE_DIRECTORIES
)
file(
  GLOB basix_headers
  RELATIVE "${basix_include_dirs}"
  "${basix_include_dirs}/basix/*.h"
  "${basix_include_dirs}/basix/*.hpp"
)
if(NOT basix_headers)
  message(FATAL_ERROR "No installed Basix headers found.")
endif()
list(TRANSFORM basix_headers PREPEND "#include <")
list(TRANSFORM basix_headers APPEND ">\n")
list(JOIN basix_headers "" includes)
file(
  GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/basix_headers.h
  CONTENT "${includes}"
)

add_executable(a.out main.cu)
target_include_directories(a.out PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_compile_features(a.out PRIVATE cuda_std_20)
set_target_properties(a.out PROPERTIES CUDA_EXTENSIONS OFF)
target_link_libraries(a.out PRIVATE Basix::basix)
