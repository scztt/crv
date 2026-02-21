# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`crv` is a header-only C++26 library exploring DSP abstractions via heavy template metaprogramming. It originated as a SuperCollider plugin but the current code is a generic DSP-graph + SIMD-vectorization toolkit with no SuperCollider runtime dependency.

The library namespace is `crv`. There are no external runtime dependencies — only Catch2 (test framework, fetched by CMake) is pulled in for the test binary.

The design is described in a talk; written notes live in `sketches/design-notes/`. The talk frames four pillars: (1) compile-time/runtime value variants + hoisting, (2) constexpr directed graphs, (3) flexible SIMD vectorization, (4) parametric benchmarking. The `examples/` directory contains one runnable file per pillar.

## Build Commands

Builds use Homebrew clang (set via CMake) for C++26 support. The build dir convention in this repo is `cmake-build-Debug` (already configured).

```bash
# Fresh configure (only needed after CMakeLists.txt changes)
cmake -S . -B cmake-build-Debug -DCMAKE_BUILD_TYPE=Debug

# Build all targets
cmake --build cmake-build-Debug -j 4

# Build just one target
cmake --build cmake-build-Debug --target tests -j 4
cmake --build cmake-build-Debug --target examples -j 4
cmake --build cmake-build-Debug --target benchmarks -j 4

# Run tests (Catch2 binary)
./cmake-build-Debug/tests

# Run a single Catch2 test by name or tag
./cmake-build-Debug/tests "[digraph]"
./cmake-build-Debug/tests "make_node: input count and id wiring"

# Run the example dispatcher
./cmake-build-Debug/examples              # all examples
./cmake-build-Debug/examples 3            # by number
./cmake-build-Debug/examples simd cv      # by short name (multi-select)

# Format
clang-format -i include/crv/**/*.hpp tests/**/*.cpp examples/*.cpp
```

This codebase is template-heavy. **Parallel builds can exhaust RAM** (one clang process can use 4-8 GB compiling a single file). Cap with `-j 4` (or set `CMAKE_BUILD_PARALLEL_LEVEL=4`) on machines with <32 GB.

## Repository Layout

```
include/crv/         Library headers (header-only; namespace crv)
  compile_time_values{,_impl,_ops}.hpp    cv<>/rv<> variant, apply_values
  properties.hpp                          typed key-value bundles
  hoist.hpp                               value + range hoisting
  graph/{digraph,graph_processing,memory}.hpp     DAG + traversals + block_memory
  node_syntax.hpp                         nodes:: sugar over digraph
  simd/{all,block,block_functions,block_operators,vector,vector_functions}.hpp
  util/                                   helpers: forwarders, property defs, iterate, etc
tests/<area>/        Per-subsystem tests (graph/, simd/, compile_time/, ...)
tests/support/       Test-only helpers (graph_helpers.hpp)
examples/            Runnable demos, one per slide pillar, dispatched via main.cpp
benchmarks/          Perf benchmarks + assembly-readability targets
sketches/            Sandbox: design notes, archived/dead code, talk demos
```

Internal `#include`s in library + test code use the prefixed form: `#include <crv/basic_types.hpp>`, `#include <crv/simd/block.hpp>`. The `target_include_directories` for the library is `include/`, not `include/crv/`.

## Architecture

### The four library pillars

Each builds on the previous.

**1. Compile-time/runtime value variants (`compile_time_values.hpp`).**
`cv<V>` is a value-in-a-type (like `std::integral_constant`); `runtime_value<T>{x}` is a value-in-a-field with the same interface. Concepts (`is_cv_any`, `is_rv_any`, `is_crv_any`) constrain functions. `apply_values<lambda>(args...)` is the applicative: cv args + constexpr-invocable function → cv result; any rv arg → rv result. This is the foundation everything else builds on.

`properties<spec1, spec2, ...>` is a typed key-value bundle on top. Each field can be cv or rv independently; cv fields take zero storage. Field access via `prop[spec]` is a compile-time static_cast. Mixins (e.g. `row_getter`) layer interface on top.

**2. Hoisting (`hoist.hpp`).**
`hoist::values<spec, V1, V2, ...>` rewrites a `properties<>` instance so that if a runtime field matches one of `V1..VN`, it becomes a cv inside the dispatched body — moving branches from the inner loop to the function entry. `hoist::range{start, size}` partitions a runtime size into power-of-two cv chunks, the foundation of SIMD-tail handling.

**3. Constexpr directed graphs (`graph/digraph.hpp`, `node_syntax.hpp`).**
`make_node(value, inputs...)` creates a node whose id is derived from its *type* — two structurally-identical nodes are the same node (diamonds dedup naturally). `make_graph(output_node)` walks the DAG and produces a `graph<>` description. Traversals:
- `visit_fold(visitor, graph)` — depth-first, returns the root's result
- `visit_fold_transform(visitor, graph)` — returns a new graph with relabeled values
- `visit_fold_stateful(visitor, graph, states)` — stateful nodes return `(value, new_state)`
- `visit_map(visitor, g1, g2, ...)` — zip across multiple graphs

The `nodes::` namespace (`node_syntax.hpp`) provides sugar (`n::load`, `n::cursor()`, operator overloads on nodes for arithmetic, pipe syntax with `_` placeholders).

**4. SIMD (`simd/*.hpp`).**
`simd::block<T, R, C, axis>` is an R×C tile backed by a GCC/clang vector type. `axis::col` packs columns contiguously (time-vectorized); `axis::row` packs rows (voice-vectorized). Most arithmetic is defined element-wise on `block`. `block_memory<T>` (in `graph/memory.hpp`) is a `properties<>` describing a backing buffer — when alignment is cv, slicing computes alignment at compile time, giving zero-cost alignment correctness through the type system.

### Why this works together

The same `make_graph(...)` description compiles to different SIMD shapes by changing block dimensions and axis. Hoisting drives the runtime-N → cv-chunk-N split that lets SIMD inner loops fully specialize. Properties keep parameter passing zero-cost when values are known. The whole stack is designed so a single graph definition can be compiled into many specialized inner-loop variants, parameterized by hoist strategy and block layout.

## Test Conventions

Tests are organized by subsystem under `tests/<area>/`. Each file uses Catch2's `TEST_CASE("description", "[tags]")` form. Tags follow the file's subsystem (e.g. `[digraph]`, `[simd]`, `[hoist]`).

`tests/util/property_definitions.cpp` is unusual: it contains **only `static_assert`s**, no `TEST_CASE` blocks. It's a pure compile-time test that fails the build if invariants break.

Prefer focused, single-concept tests over multi-`SECTION` suites that test fringe visitor semantics. When you add a new test, look for an existing file in the right `tests/<area>/` subdirectory before creating a new one.

## Assembly Analysis

```bash
cmake --build cmake-build-Debug --target asm
# Output: cmake-build-Debug/asm/window_assembly.s, interpolation_assembly.s
```

The `asm_bin` executable compiles `benchmarks/{window,interpolation}_assembly.cpp` with `-O3 -march=native` plus vectorization flags. A POST_BUILD step runs `cmake/dump_asm.sh` over the resulting `.o` files using `llvm-objdump` (filtered to global function symbols only) and demangles via `llvm-cxxfilt`. This excludes the thousands of template instantiations and keeps just the test functions.

Assembly source files use this pattern:
```cpp
extern "C" __attribute__((noinline))
simd::block<float, 1, 16, axis::col> my_func(float param) {
    // graph evaluation or SIMD code under test
}
```
The `extern "C"` + `noinline` is essential — it produces a clean symbol name in the dumped assembly and prevents the function being inlined into a test harness. To add a new assembly source file, append its source stem to `ASM_SOURCE_STEMS` in `CMakeLists.txt` and add the `.cpp` to `asm_bin`'s source list.

## Things to Avoid

- Don't add SuperCollider, KFR, PFR, or Petra dependencies back. The library is now standalone — references to those in any historical docs or commit messages are obsolete.
- Don't introduce `using namespace phs;` — the old namespace was renamed to `crv`.
- Don't add files under `plugins/` — that tree was removed; sources live in `include/crv/`.
- Avoid `#include`s that omit the `crv/` prefix in new code (`<basic_types.hpp>` instead of `<crv/basic_types.hpp>`). The bare form may currently resolve due to leftover include paths but it's not the intended convention.
