// Copyright (c) 2026 Garth N. Wells
// FEniCS Project
// SPDX-License-Identifier:    MIT

#include <catch2/catch_test_macros.hpp>

bool check_cuda_tabulation();

TEST_CASE("Basix code compiled by nvcc", "[cuda]")
{
  CHECK(check_cuda_tabulation());
}
