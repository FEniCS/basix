# Downstream CUDA project for the installed Basix (see main.cu).
#
#   cmake -B build -S .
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
find_path(
  basix_include_dir
  basix/finite-element.h
  HINTS ${basix_include_dirs}
  NO_DEFAULT_PATH
  REQUIRED
)
file(
  GLOB basix_headers
  RELATIVE "${basix_include_dir}"
  CONFIGURE_DEPENDS
  "${basix_include_dir}/basix/*.h"
  "${basix_include_dir}/basix/*.hpp"
)
list(TRANSFORM basix_headers PREPEND "#include <")
list(TRANSFORM basix_headers APPEND ">\n")
list(JOIN basix_headers "" includes)
file(
  GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/basix_headers.h
  CONTENT "${includes}"
)

add_executable(a.out main.cu)
target_include_directories(a.out PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_compile_features(a.out PRIVATE cuda_std_23)
# Fail on any nvcc front-end warning in the Basix headers
target_compile_options(a.out PRIVATE --Werror=all-warnings)
target_link_libraries(a.out PRIVATE Basix::basix)
