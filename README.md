# crv

A header-only C++26 library exploring DSP abstractions via heavy template
metaprogramming: compile-time / runtime value variants, hoisting, constexpr
directed graphs, and flexible SIMD vectorization.

The design and motivation are described in a talk; see
[sketches/design-notes/](sketches/design-notes/) for written notes.

> **Status: experimental.** This is a research / sketch codebase. APIs are
> changing, internal include paths and namespaces are still in flux, and some
> targets (notably the `asm` disassembly dump) are temporarily broken. See
> [CLAUDE.md](CLAUDE.md) for the current architectural overview.

## Requirements

- CMake ≥ 3.23
- A C++26 compiler — currently pinned to Homebrew clang (`/opt/homebrew/opt/llvm/bin/clang++`) in `CMakeLists.txt`
- No external runtime dependencies (Catch2 is fetched automatically for tests)

## Building

```bash
git clone https://github.com/scztt/crv
cd crv

# Configure
cmake -S . -B cmake-build-Debug -DCMAKE_BUILD_TYPE=Debug

# Build everything
cmake --build cmake-build-Debug -j 4
```

The build is template-heavy and individual compilation units can use several
GB of RAM. Cap parallelism with `-j 4` on machines with less than 32 GB.

## Running

```bash
# Catch2 test suite
./cmake-build-Debug/tests

# topic demos
./cmake-build-Debug/examples              # all
./cmake-build-Debug/examples 3            # by number
./cmake-build-Debug/examples simd cv      # by short name
./cmake-build-Debug/examples --help       # list available demos
```

## Author

Scott Carver
@scztt
http://artificia.org
scott at artifica.org