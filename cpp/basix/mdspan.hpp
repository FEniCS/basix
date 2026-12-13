// Copyright (C) 2025 Paul T. Kühner
//
// This file is part of Basix (https://www.fenicsproject.org)
//
// SPDX-License-Identifier:    MIT

#pragma once

// Another mdspan single header (e.g. from Kokkos) shares the include
// guards of the vendored copy. If it was included first, the vendored
// copy would be skipped and Basix code compiled against an
// implementation that libbasix was not built with.
#if defined(MDSPAN_SINGLE_HEADER_INCLUDE_GUARD_) || defined(MDSPAN_HPP_)       \
    || defined(MDARRAY_HPP_)
#error "Another mdspan implementation was included before basix/mdspan.hpp. \
Basix must use its vendored mdspan; include basix/mdspan.hpp first and \
do not mix it with other copies of the Kokkos mdspan header."
#endif

// Keep the vendored implementation out of namespace std. libbasix is
// built with these namespaces, so code that uses Basix must agree.
#ifndef MDSPAN_IMPL_STANDARD_NAMESPACE
#define MDSPAN_IMPL_STANDARD_NAMESPACE Kokkos
#endif
#ifndef MDSPAN_IMPL_PROPOSED_NAMESPACE
#define MDSPAN_IMPL_PROPOSED_NAMESPACE experimental
#endif

/// @private
#define BASIX_MDSPAN_CAT_IMPL(a, b) a##b
/// @private
#define BASIX_MDSPAN_CAT(a, b) BASIX_MDSPAN_CAT_IMPL(a, b)
/// @private
#define BASIX_MDSPAN_NS_Kokkos 1
/// @private
#define BASIX_MDSPAN_NS_experimental 1
#if !BASIX_MDSPAN_CAT(BASIX_MDSPAN_NS_, MDSPAN_IMPL_STANDARD_NAMESPACE)        \
    || !BASIX_MDSPAN_CAT(BASIX_MDSPAN_NS_, MDSPAN_IMPL_PROPOSED_NAMESPACE)
#error "Basix requires MDSPAN_IMPL_STANDARD_NAMESPACE=Kokkos and \
MDSPAN_IMPL_PROPOSED_NAMESPACE=experimental, the namespaces libbasix \
is built with. Do not define them to other values."
#endif
#undef BASIX_MDSPAN_NS_Kokkos
#undef BASIX_MDSPAN_NS_experimental
#undef BASIX_MDSPAN_CAT
#undef BASIX_MDSPAN_CAT_IMPL

#include "detail/mdspan.hpp"

namespace basix
{
/// @private mdspan namespace
namespace md = MDSPAN_IMPL_STANDARD_NAMESPACE;

/// @private mdarray namespace
namespace mdex = MDSPAN_IMPL_STANDARD_NAMESPACE::MDSPAN_IMPL_PROPOSED_NAMESPACE;
} // namespace basix
