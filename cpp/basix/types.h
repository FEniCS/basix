// Copyright (C) 2025 Paul T. Kühner
//
// This file is part of Basix (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    MIT

#pragma once

// Keep the vendored mdspan implementation in its own namespace rather
// than injecting it into namespace std, where it can clash with a
// standard library <mdspan>
#ifndef MDSPAN_IMPL_STANDARD_NAMESPACE
#define MDSPAN_IMPL_STANDARD_NAMESPACE Kokkos
#endif
#include "mdspan.hpp"

namespace basix
{
/// @private mdspan namespace
namespace md = MDSPAN_IMPL_STANDARD_NAMESPACE;

/// @private mdarray namespace
namespace mdex = MDSPAN_IMPL_STANDARD_NAMESPACE::MDSPAN_IMPL_PROPOSED_NAMESPACE;
} // namespace basix
