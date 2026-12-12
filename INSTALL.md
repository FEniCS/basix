# Installation

## Standard

Basix can be installed using:

```console
pip install .
```

## Advanced

It is also possible to install the C++ and Python interfaces separately
(see below). This is useful if you only need the C++ interface or during
development.

### C++ library

In the `cpp/` directory:

```console
cmake -DCMAKE_BUILD_TYPE=Release -B build-dir -S .
cmake --build build-dir
cmake --install build-dir
```

Using the CMake build type `Release` or `RelWithDebInfo` is strongly recommended
for performance.

### Python interface

After installing the C++ library, install the Python interface by
running in the directory `python/`:

```console
pip install .
```

For a debug and editable build for development:

```console
pip -v install --check-build-dependencies -Cbuild-dir="build" -Ccmake.build-type="Developer" -Cinstall.strip=false --no-build-isolation -e .
```

When using the `--no-build-isolation` option all build dependencies must
already be installed, e.g. via `pip install --group build`
(see `python/pyproject.toml`).

RPATH manipulation can be disabled by passing
`-Ccmake.args=-DBASIX_SET_INSTALL_RPATH=FALSE`.

## Running the unit tests

To install Basix and the extra dependencies required to run the Python
unit tests:

```console
pip install --group test .
```

From the directory `python/` the tests can be run with:

```console
pytest test/
```

The C++ unit tests in `cpp/test/` are built against an installed Basix
and require [Catch2](https://github.com/catchorg/Catch2) 3. From the
repository root:

```console
cmake -DCMAKE_BUILD_TYPE=Developer -B build-dir-test -S cpp/test
cmake --build build-dir-test
ctest --test-dir build-dir-test --output-on-failure
```

## Dependencies

### C++

Basix requires a C++23 compiler and depends on BLAS and LAPACK.

Basix uses `std::mdspan` from the C++ standard library if it is
available, and otherwise falls back to the vendored Kokkos reference
implementation (`basix/mdspan.hpp`). The CMake option `BASIX_MDSPAN`
(`auto`, the default, `std` or `kokkos`) overrides the choice. The
implementation in use is recorded as follows. For `std::mdspan`,
`BASIX_USE_STD_MDSPAN` is defined in the installed `basix/config.h` and
exported as an interface compile definition of the `Basix::basix`
target (so it is in the target's `INTERFACE_COMPILE_DEFINITIONS`
whether Basix is found through its CMake config or its CPS package,
and in the `Cflags` of `basix.pc`). The Basix CMake config also sets
`Basix_MDSPAN` (`std` or `kokkos`), and `basix.pc` has an `mdspan`
variable with the same value.

### External dependency metadata

Both `pyproject.toml` files declare non-Python build dependencies in an
`[external]` table using the draft [PEP 725](https://peps.python.org/pep-0725/)
format and dependency identifiers described by
[PEP 804](https://peps.python.org/pep-0804/). In the future this will allow Basix
to be built on all packaging platforms supporting PEP 804, without duplicating
non-Python build dependency information.

### Python

Python build and runtime dependencies are fetched automatically by pip
when using the standard install approach. Building from source also
requires the external dependencies described above.

Basix specifies the optional extra `optional` for enabling optional
features, and the dependency groups `build`, `docs`, `lint`, `test`,
and `ci` for installing build dependencies, building documentation,
linting, testing and continuous integration, respectively, e.g.:

```console
pip install --group docs --group lint .
```

On `main`, `optional` and `test` need the development version of UFL,
so install it first:

```console
pip install git+https://github.com/FEniCS/ufl.git
```
