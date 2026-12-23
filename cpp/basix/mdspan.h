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
#error "Another mdspan implementation was included before basix/mdspan.h. \
Basix must use its vendored mdspan; include basix/mdspan.h first and \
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

// The vendored header disables the bracket operator for clang <= 17.0.0,
// to work around an LLVM bug fixed in 17.0.1. Apple Clang has its own
// version numbers: Apple Clang 17 is based on LLVM 19, so is unaffected.
#if !defined(MDSPAN_USE_BRACKET_OPERATOR) && defined(__apple_build_version__)  \
    && defined(__cpp_multidimensional_subscript) && __clang_major__ >= 17
#define MDSPAN_USE_BRACKET_OPERATOR 1
#endif

#include "detail/mdspan.hpp"

// Basix indexes mdspans with the C++23 multidimensional subscript
// operator, A[i, j]. The vendored header enables it by default for C++23
// compilers that support it.
#if !MDSPAN_USE_BRACKET_OPERATOR
#error "Basix requires the C++23 multidimensional subscript operator \
(A[i, j]) for mdspan. Compile as C++23 with a compiler that supports it, \
and do not define MDSPAN_USE_BRACKET_OPERATOR=0."
#endif

namespace basix
{
/// @private mdspan namespace
namespace md = MDSPAN_IMPL_STANDARD_NAMESPACE;

/// @private mdarray namespace
namespace mdex = MDSPAN_IMPL_STANDARD_NAMESPACE::MDSPAN_IMPL_PROPOSED_NAMESPACE;
} // namespace basix
