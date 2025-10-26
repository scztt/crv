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

## Key Files for Understanding

- `plugins/ArrayUGens/Workflow.md`: Documents the UGen processing pipeline
- `plugins/ArrayUGens/Scratch.hpp`: Template utilities and type definitions
- `plugins/ArrayUGens/properties.h`: Property system for parameter handling