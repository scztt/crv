// ============================================================================
// Examples entrypoint
// ============================================================================
//
// Runs each example in sequence, or just the one you ask for by number/name:
//
//   examples              -- run all
//   examples 1            -- run example 1
//   examples 3            -- run example 3
//   examples cv           -- run by short name
//   examples simd
//
// Each example lives in its own translation unit; this file just dispatches.
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace example_01
{
void run();
}
namespace example_02
{
void run();
}
namespace example_03
{
void run();
}
namespace example_04
{
void run();
}
namespace example_05
{
void run();
}

namespace
{

struct example
{
    int number;
    const char* short_name;
    const char* title;
    void (*run)();
};

const example all[] = {
    { 1, "cv", "compile-time / runtime values", &example_01::run }, { 2, "properties", "properties (key-value bundles)", &example_02::run },
    { 3, "hoist", "hoisting (value + range)", &example_03::run },   { 4, "graphs", "directed graphs", &example_04::run },
    { 5, "simd", "SIMD vectorization", &example_05::run },
};

void print_usage(const char* prog)
{
    std::printf("usage: %s [example...]\n\n", prog);
    std::printf("Run all examples with no arguments, or one or more by number / name:\n\n");
    for (const auto& ex : all)
    {
        std::printf("  %d  %-12s  %s\n", ex.number, ex.short_name, ex.title);
    }
    std::printf("\nExamples:\n");
    std::printf("  %s             # run all\n", prog);
    std::printf("  %s 1           # run #1\n", prog);
    std::printf("  %s simd cv     # run #5 then #1\n", prog);
}

const example* find_example(const char* arg)
{
    // Integer match?
    char* end    = nullptr;
    const long n = std::strtol(arg, &end, 10);
    if (end != arg && *end == '\0')
    {
        for (const auto& ex : all)
        {
            if (ex.number == n)
                return &ex;
        }
        return nullptr;
    }
    // Name match (prefix-insensitive)?
    for (const auto& ex : all)
    {
        if (std::strcmp(ex.short_name, arg) == 0)
            return &ex;
    }
    return nullptr;
}

} // anonymous namespace

int main(int argc, char** argv)
{
    if (argc >= 2 && (std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0))
    {
        print_usage(argv[0]);
        return 0;
    }

    std::vector<const example*> selected;
    if (argc == 1)
    {
        for (const auto& ex : all)
            selected.push_back(&ex);
    }
    else
    {
        for (int i = 1; i < argc; ++i)
        {
            if (auto* ex = find_example(argv[i]); ex)
            {
                selected.push_back(ex);
            }
            else
            {
                std::fprintf(stderr, "unknown example: %s\n", argv[i]);
                print_usage(argv[0]);
                return 1;
            }
        }
    }

    for (const auto* ex : selected)
    {
        std::printf("\n#### example %d: %s ####\n\n", ex->number, ex->title);
        ex->run();
    }

    return 0;
}
