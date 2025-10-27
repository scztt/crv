#include <catch2/catch_test_macros.hpp>
#include <vector>

// Simple test without the complex property system
TEST_CASE("Simple memory access test", "[memory][simple]")
{
    std::vector<float> memory(64, 0.0f);  // 8x8 = 64 elements
    
    // Initialize with known pattern
    for (size_t i = 0; i < memory.size(); ++i) {
        memory[i] = static_cast<float>(i);
    }
    
    SECTION("Basic row-major access")
    {
        // Simple row-major access: memory[y * cols + x]
        const size_t rows = 8, cols = 8;
        
        REQUIRE(memory[0 * cols + 0] == 0.0f);   // (0,0)
        REQUIRE(memory[0 * cols + 1] == 1.0f);   // (1,0)
        REQUIRE(memory[1 * cols + 0] == 8.0f);   // (0,1)
        REQUIRE(memory[2 * cols + 3] == 19.0f);  // (3,2)
    }
    
    SECTION("Basic column-major access")
    {
        // Simple column-major access: memory[x * rows + y]
        const size_t rows = 8, cols = 8;
        
        REQUIRE(memory[0 * rows + 0] == 0.0f);   // (0,0)
        REQUIRE(memory[1 * rows + 0] == 8.0f);   // (1,0)
        REQUIRE(memory[0 * rows + 1] == 1.0f);   // (0,1)
        REQUIRE(memory[2 * rows + 3] == 19.0f);  // (2,3)
    }
}