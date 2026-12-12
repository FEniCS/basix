# Example of CMakeLists.txt for downstream C++ project (eg DOLFINx or a Basix demo)
# Used to check correctly installed package during tests and wheel creation.
cmake_minimum_required(VERSION 3.16)

project(basix_test)

# Use Python for detecting Basix
include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/BasixPythonHints.cmake)
find_package(Basix REQUIRED CONFIG HINTS ${BASIX_PY_DIR})

# Basix::basix carries the compile definition BASIX_USE_STD_MDSPAN if
# Basix uses std::mdspan. This works for both the CMake config and the
# CPS package (CMake >= 4.3).
get_target_property(_basix_defs Basix::basix INTERFACE_COMPILE_DEFINITIONS)
if("BASIX_USE_STD_MDSPAN" IN_LIST _basix_defs)
  set(_basix_mdspan std)
else()
  set(_basix_mdspan kokkos)
endif()
message(STATUS "Basix mdspan implementation: ${_basix_mdspan}")

# BasixConfig.cmake also sets Basix_MDSPAN. A CPS package cannot carry
# variables, so it is not set if Basix was found through one.
if(NOT Basix_DIR MATCHES "/cps/" AND NOT Basix_MDSPAN STREQUAL _basix_mdspan)
  message(
    FATAL_ERROR
    "Basix_MDSPAN ('${Basix_MDSPAN}') does not match the Basix::basix "
    "compile definitions ('${_basix_mdspan}')"
  )
endif()

add_executable(a.out main.cpp)
if(BASIX_PY_DIR AND IS_DIRECTORY ${BASIX_PY_DIR}/../fenics_basix.libs)
  set_target_properties(
    a.out
    PROPERTIES BUILD_RPATH ${BASIX_PY_DIR}/../fenics_basix.libs
  )
  set_target_properties(
    a.out
    PROPERTIES INSTALL_RPATH ${BASIX_PY_DIR}/../fenics_basix.libs
  )
endif()
if(WIN32 AND BASIX_PY_DIR)
  # Windows has no rpath: copy basix.dll and any vendored dlls next to
  # the executable instead.
  file(
    GLOB _basix_dlls
    ${BASIX_PY_DIR}/*.dll
    ${BASIX_PY_DIR}/../fenics_basix.libs/*.dll
  )
  add_custom_command(
    TARGET a.out
    POST_BUILD
    COMMAND
      ${CMAKE_COMMAND} -E copy_if_different ${_basix_dlls}
      $<TARGET_FILE_DIR:a.out>
  )
endif()

target_link_libraries(a.out PRIVATE Basix::basix)
