#!/bin/sh
# Extracts user-written probe function disassembly from a linked binary.
#
# Filters to global functions only (flag 'g     F' in llvm-objdump -t output).
# This precisely selects extern "C" / extern __attribute__((noinline)) probes,
# excluding all template instantiations, Catch2 internals, and compiler helpers.
#
# Reading from the linked binary (not per-TU .o files) is necessary because
# with -flto the .o files are LLVM bitcode, not native code. The native code
# only exists after linking.
#
# Args:
#   $1 = llvm-objdump path
#   $2 = llvm-cxxfilt path
#   $3 = output file (single .s)
#   $4 = path to linked binary

OBJDUMP="$1"
CXXFILT="$2"
OUTFILE="$3"
BINARY="$4"

if [ ! -f "$BINARY" ]; then
    echo "ERROR: binary not found: $BINARY" >&2
    exit 1
fi

# Global function symbols only. The filter excludes weak template instantiations,
# Catch2 macros' static lambdas, and compiler-generated cxx_global initializers.
# Probes follow the convention of being either `extern "C"` (clean C names) or
# top-level `__attribute__((noinline))` functions in well-known namespaces.
syms=$($OBJDUMP -t "$BINARY" \
    | awk '/g     F / { print $NF }' \
    | grep -v '__GLOBAL__\|___clang\|___cxx_global' \
    | sort -u)

if [ -z "$syms" ]; then
    echo "(no global function symbols found)" > "$OUTFILE"
    echo "  $(basename "$OUTFILE"): 0 functions"
    exit 0
fi

symarg=$(echo $syms | tr ' \n' ',')
symarg=${symarg%,}

$OBJDUMP -d --no-show-raw-insn --no-leading-addr --symbolize-operands \
    --disassemble-symbols="$symarg" "$BINARY" \
    | $CXXFILT \
    > "$OUTFILE"

count=$(echo "$syms" | wc -l | tr -d ' ')
size=$(wc -c < "$OUTFILE" | tr -d ' ')
echo "  $(basename "$OUTFILE"): $count functions, $(( size / 1024 ))K"
