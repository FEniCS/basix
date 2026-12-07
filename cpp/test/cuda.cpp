// Copyright (c) 2026 Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <concepts>
#include <limits>
#include <vector>

// Defined in cuda_nvcc.cu, which is compiled by nvcc
template <std::floating_point T>
std::vector<T> tabulate_p1_nvcc();

TEMPLATE_TEST_CASE("Basix code compiled by nvcc", "[cuda]", float, double)
{
  // The P1 basis functions are the barycentric coordinates of the point
  // (0.125, 0.25).
  const std::vector<TestType> values = tabulate_p1_nvcc<TestType>();
  const double tol = 32 * std::numeric_limits<TestType>::epsilon();
  REQUIRE(values.size() == 3);
  CHECK(values[0] == Catch::Approx(0.625).margin(tol));
  CHECK(values[1] == Catch::Approx(0.125).margin(tol));
  CHECK(values[2] == Catch::Approx(0.25).margin(tol));
}
