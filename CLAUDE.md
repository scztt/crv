# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ArrayUGens is a SuperCollider plugin for audio processing that provides array-based unit generators. It's written in modern C++ (C++26) and uses template metaprogramming for efficient vectorized audio processing.

## Build Commands

**Standard build (from root workspace directory):**
```bash
mkdir -p cmake-build-Debug
cd cmake-build-Debug && cmake -DCMAKE_BUILD_TYPE=Debug ..
cd .. && /opt/homebrew/bin/cmake --build /Volumes/chrys-rescue/_final/_code/arrayugens/cmake-build-Debug --config Debug --target all --
```

**Quick build (existing build directory, from root workspace):**
```bash
/opt/homebrew/bin/cmake --build /Volumes/chrys-rescue/_final/_code/arrayugens/cmake-build-Debug --config Debug --target all --
```

**Build just tests:**
```bash
/opt/homebrew/bin/cmake --build /Volumes/chrys-rescue/_final/_code/arrayugens/cmake-build-Debug --config Debug --target tests --
```

**Running tests:**
```bash
./cmake-build-Debug/tests
```

**Code formatting:**
```bash
clang-format -i plugins/ArrayUGens/*.cpp plugins/ArrayUGens/*.hpp
```

**Regenerate CMakeLists.txt after adding/removing files:**
```bash
./regenerate
```

## Architecture

### Core Components

- **ArrayUGens.hpp/cpp**: Main plugin class implementing SuperCollider UGen interface
- **InterfaceTable.hpp/cpp**: Wrapper for SuperCollider's interface table system
- **Utilities (util/ directory)**: Macros and helper functions for template metaprogramming
- **Template System**: Extensive use of template metaprogramming for compile-time code generation

### Key Design Patterns

1. **Template-based Parameter System**: Uses compile-time type information to generate different parameter handling code paths
2. **Vectorized Processing**: KFR library integration for SIMD-optimized audio processing
3. **Buffer Management**: Sophisticated buffer parameter system supporting both individual values and arrays
4. **Chunk-based Processing**: Processes audio in chunks of 32 samples for efficiency

### Dependencies

- **KFR**: High-performance DSP library (included as submodule in third_party/kfr)
- **PFR**: Reflection library for struct introspection (third_party/pfr)  
- **Petra**: Compile-time string/enum utilities (third_party/petra)
- **Catch2**: Testing framework (fetched automatically)

### Build Configuration

- C++26 standard required
- Builds for both scsynth and supernova SuperCollider servers
- Optimization flags enabled for Clang (includes optimization reports)
- Native architecture optimization available via NATIVE option

## Development Workflow

1. The `regenerate` script updates CMakeLists.txt when files are added/removed
2. Template instantiation happens at compile time - errors may be verbose
3. Buffer parameters can be either single values or arrays (determined at runtime)
4. Audio processing uses vectorized operations via KFR wherever possible

## Assembly Analysis

The `asm` build target compiles designated source files with `-O3` and dumps readable disassembly for the functions you care about.

**Build and view:**
```bash
cmake --build cmake-build-Debug --target asm
# Output: cmake-build-Debug/asm/window_assembly.s, interpolation_assembly.s, etc.
```

**How it works:**
- `asm_bin` is a real executable target compiled with `-O3 -march=native` plus vectorization flags, so the codegen matches production quality.
- After linking, `cmake/dump_asm.sh` runs `llvm-objdump` on each `.o` file, filtering to only **global function symbols** (`g     F` in the symbol table). This excludes the thousands of template instantiations and keeps only your `extern "C"` / `extern __attribute__((noinline))` test functions.
- Output is demangled via `llvm-cxxfilt`, so C++ function names are readable.
- Vectorization diagnostics (`-Rpass=loop-vectorize`, `-Rpass-missed=loop-vectorize`) print during compilation, showing which loops were/weren't vectorized.

**Writing an assembly test file:**

1. Create `tests/my_assembly.cpp`.
2. Write functions using `extern "C" __attribute__((noinline))` so they get clean symbol names and aren't inlined away:
   ```cpp
   extern "C" __attribute__((noinline))
   simd::block<float, 1, 16, axis::col> my_func(float param) {
       // ... graph evaluation or SIMD code ...
   }
   ```
3. Add a Catch2 `TEST_CASE` in the same file to verify correctness (the `asm_bin` target links Catch2).
4. Register the file in `CMakeLists.txt`:
   - Add to `asm_bin`'s source list: `tests/my_assembly.cpp`
   - Add the stem to `ASM_SOURCE_STEMS`: `set(ASM_SOURCE_STEMS window_assembly interpolation_assembly my_assembly)`

**What to look for in the output:**
- `bl` instructions = library function calls (e.g. `cosf`, `fmodf`) — these break vectorization.
- NEON SIMD instructions (`fmul.4s`, `fadd.4s`, `frintm.4s`, `fabs.4s`) = good, fully vectorized.
- Compare instruction counts between reference/graph/manual implementations to verify zero-overhead abstraction.

**Existing assembly test files:**
- `tests/window_assembly.cpp`: Hann (reference, manual SIMD, graph, graph-fast) and triangular (reference, manual SIMD, graph) window functions.
- `tests/interpolation_assembly.cpp`: Naive vs SIMD interpolation at different chunk sizes.

## Key Files for Understanding

- `plugins/ArrayUGens/Workflow.md`: Documents the UGen processing pipeline
- `plugins/ArrayUGens/Scratch.hpp`: Template utilities and type definitions
- `plugins/ArrayUGens/properties.h`: Property system for parameter handling