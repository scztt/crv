# Iterator Adaptation Strategies

This document outlines strategies for adapting between different iterator step sizes in the meta-iterator system, focusing on SIMD-efficient patterns and cache-friendly access.

## Core Concepts

1. **Merge**: Combine multiple parallel iterators along one axis (all called simultaneously)
2. **Grow**: Call one iterator multiple times sequentially to cover larger area along one axis
3. **Shrink**: Use adapter with caching to extract smaller blocks from larger ones
4. **Multi-Step Coordinator**: For complex 2D iterator coordination

### Grow vs Merge Distinction

- **Grow**: One iterator called N times → covers N×step area sequentially
- **Merge**: N iterators called once each → covers N×step area in parallel

Choice depends on iteration order and data layout preferences.

### When to Choose Grow vs Merge

**Use GROW when:**
- You want sequential processing along one axis
- Memory layout favors sequential access
- Simpler implementation (one iterator object)
- Example: Row-by-row processing with 1x4 → 4x4 via vertical grow

**Use MERGE when:**
- You want parallel processing along one axis  
- Multiple data streams need to be combined
- SIMD operations can be parallelized across streams
- Example: Processing 4 parallel audio channels with 4 parallel 1x4 iterators

**Hybrid (Grow + Merge):**
- 1x1 → 4x4: Grow along primary axis, merge along secondary axis
- Balances implementation complexity with performance

## Adaptation Scenarios

### Target: 4x4 (16 elements per block)

```
Input: 1x1 → 4x4
┏━━┳━━┳━━┳━━┓   Strategy: GROW×4 one axis + MERGE×4 other axis
┣━━╋━━╋━━╋━━┫   Option A: Grow vertically (call 4×), merge horizontally (4 parallel)
┣━━╋━━╋━━╋━━┫   Option B: Grow horizontally (call 4×), merge vertically (4 parallel)
┣━━╋━━╋━━╋━━┫   Cost: Medium - choose based on iteration order
┗━━┻━━┻━━┻━━┛ 
                                 
Input: 1x4 → 4x4  
┏━━━━━━━━━━━┓      Strategy A: GROW vertically (sequential)
┣━━━━━━━━━━━┫      - Call 1x4 iterator 4 times to cover 4 rows
┣━━━━━━━━━━━┫      Strategy B: MERGE vertically (parallel)  
┣━━━━━━━━━━━┫      - Use 4 parallel 1x4 iterators, one per row
┗━━━━━━━━━━━┛      Cost: Low - choose based on data access pattern

Input: 4x1 → 4x4
┏━━┳━━┳━━┳━━┓    Strategy A: GROW horizontally (sequential)
┃  ┃  ┃  ┃  ┃    - Call 4x1 iterator 4 times to cover 4 columns
┃  ┃  ┃  ┃  ┃    Strategy B: MERGE horizontally (parallel)
┃  ┃  ┃  ┃  ┃    - Use 4 parallel 4x1 iterators, one per column  
┗━━┻━━┻━━┻━━┛    Cost: Low - choose based on data access pattern

Input: 2x1 → 4x4
┏━━┳━━┳━━┳━━┓   Strategy: 4-way 2D GROW or MERGE
┃  ┃  ┃  ┃  ┃   Option A: Call 2x2 iterator 4 times (2×2 coverage)
┣━━╋━━╋━━╋━━┫   Option B: Use 4 parallel 2x2 iterators (one per quadrant)
┃  ┃  ┃  ┃  ┃   Cost: Medium - manageable
┗━━┻━━┻━━┻━━┛

Input: 1x2 → 4x4
┏━━━━━┳━━━━━┓   Strategy: 2D GROW + MERGE
┣━━━━━╋━━━━━┫   - Call 1x2 iterator 8 times (4 rows × 2 cols)
┣━━━━━╋━━━━━┫   - Or use 4 parallel 1x2 iterators (2 cols each)
┣━━━━━╋━━━━━┫   Cost: Medium - manageable
┗━━━━━┻━━━━━┛

Input: 2x2 → 4x4
┏━━━━━┳━━━━━┓
┃     ┃     ┃   Strategy: 4-way 2D MERGE
┣━━━━━╋━━━━━┫   - Use 4 parallel 2x2 iterators (one per quadrant)
┃     ┃     ┃   Cost: Low-Medium - good cache locality
┗━━━━━┻━━━━━┛   

Input: 4x4 → 4x4
┏━━━━━━━━━━━┓    Strategy: Direct usage
┃           ┃    Cost: Zero
┃           ┃
┃           ┃
┗━━━━━━━━━━━┛
                
```

### Target: 1x4 (4 elements per block)

```
Input: 4x4 → 1x4
┏━━━━━━━━━━━┓   ┏━━━━━━━━━━━┓
┃           ┃ → ┠╌╌╌╌╌╌╌╌╌╌╌┨   Strategy: Vertical SHRINK with caching
┃           ┃   ┠╌╌╌╌╌╌╌╌╌╌╌┨   - Cache 4x4 block, extract 4 rows sequentially  
┃           ┃   ┠╌╌╌╌╌╌╌╌╌╌╌┨   - Each increment yields next 1x4 row
┗━━━━━━━━━━━┛   ┗━━━━━━━━━━━┛   Cost: Low - excellent cache locality

Input: 2x2 → 1x4     
┏━━━━┓   ┏━━━━━╦━━━━━┓     Strategy: Horizontal MERGE + extract
┃    ┃ → ┠╌╌╌╌╌╫╌╌╌╌╌┨     - Merge two 2x2 blocks horizontally  
┗━━━━┛   ┗━━━━━╩━━━━━┛     - Extract rows from merged 2x4 block
                            Cost: Medium - needs merge + extract
    
Input: 4x1 → 1x4
┏━━┓   ┏━━╦━━╦━━╦━━┓        Strategy: TRANSPOSE (DEGENERATE!)
┃  ┃ → ┠╌╌╫╌╌╫╌╌╫╌╌┨        - Requires expensive transpose operation
┃  ┃   ┠╌╌╫╌╌╫╌╌╫╌╌┨        - Violates cache-friendly access patterns  
┃  ┃   ┠╌╌╫╌╌╫╌╌╫╌╌┨          Cost: High - **AVOID THIS CASE**
┗━━┛   ┗━━╩━━╩━━╩━━┛ 

Input: 1x2 → 1x4
┏━━━━━┓   ┏━━━━╦━━━━┓       Strategy: GROW horizontally
┗━━━━━┛ → ┗━━━━╩━━━━┛       - Call 1x2 iterator twice to get 1x4
                              Cost: Low - simple sequential growth

Input: 2x1 → 1x4
┏━━┓   ┏━━╦━━╦━━╦━━┓        Strategy: GROW + extract  
┃  ┃ → ┠╌╌╫╌╌╫╌╌╫╌╌┨        - Call 2x1 iterator 4 times (2 rows)
┗━━┛   ┗━━╩━━╩━━╩━━┛        - Extract top row as 1x4
                            Cost: Medium - wasteful of bottom row

Input: 1x4 → 1x4
┏━━━━━━━━━━━┓               Strategy: Direct usage
┗━━━━━━━━━━━┛               Cost: Zero
```

### Target: 4x1 (4 elements per block)

```
Input: 4x4 → 4x1
┏━━━━━━━━━━━┓   ┏━━┳━━┳━━┳━━┓          Strategy: Horizontal SHRINK with caching
┃           ┃ → ┃  ╎  ╎  ╎  ┃          - Cache 4x4 block, extract 4 columns sequentially
┃           ┃   ┃  ╎  ╎  ╎  ┃          - Each increment yields next 4x1 column  
┃           ┃   ┃  ╎  ╎  ╎  ┃          Cost: Low-Medium - depends on memory layout
┗━━━━━━━━━━━┛   ┗━━┻━━┻━━┻━━┛

Input: 1x4 → 4x1    
┏━━━━━━━━━━━┓   ????          Strategy: TRANSPOSE (DEGENERATE!)
┗━━━━━━━━━━━┛ → ????          - Requires expensive transpose operation
                ????          - Violates cache-friendly access patterns
                ????          Cost: High - **AVOID THIS CASE**
                ????

Input: 2x2 → 4x1
┏━━━━━┳━━━━━┓   ????          Strategy: Vertical MERGE + extract
┃     ┃     ┃ → ????          - Merge two 2x2 blocks vertically
┣━━━━━╋━━━━━┫   ????          - Extract columns from merged 4x2 block  
┃     ┃     ┃   ????          Cost: Medium - needs merge + extract
┗━━━━━┻━━━━━┛   ????

Input: 1x2 → 4x1
┏━━━━━┓   ????                Strategy: GROW vertically + extract
┗━━━━━┛ → ????                 - Call 1x2 iterator 4 times (2 cols)
          ????                - Extract left column as 4x1
          ????                Cost: Medium - wasteful of right column
          ???? 

Input: 2x1 → 4x1
┏━━┓   ┏━━┓                   Strategy: GROW vertically
┃  ┃ → ┃  ┃                   - Call 2x1 iterator twice to get 4x1
┗━━┛   ┣╌╌┫                   Cost: Low - simple sequential growth
       ┃  ┃       
       ┗━━┛

Input: 4x1 → 4x1
┏━━┓                          Strategy: Direct usage
┃  ┃                          Cost: Zero
┃  ┃
┃  ┃
┗━━┛
```

### Target: 2x2 (4 elements per block)

```
Input: 4x4 → 2x2
┏━━━━━━━━━━━┓   ┏━━━━━┳━━━━━┓   Strategy: 2D SHRINK (DEGENERATE!)
┃           ┃ → ┃     ┃     ┃   - Cannot efficiently shrink along both axes
┃           ┃   ┣━━━━━╋━━━━━┫   - Would need complex checkerboard sampling
┃           ┃   ┃     ┃     ┃   - Violates efficient iteration patterns
┗━━━━━━━━━━━┛   ┗━━━━━┻━━━━━┛   Cost: High - **AVOID THIS CASE**

Input: 1x4 → 2x2    
┏━━━━━━━━━━━┓   ┏━━━━━┳━━━━━┓   Strategy: RESHAPE (DEGENERATE!)
┗━━━━━━━━━━━┛ → ┃     ┃     ┃   - Requires reshaping from row to square
                ┗━━━━━┻━━━━━┛   - Memory access pattern mismatch
                                Cost: High - **AVOID THIS CASE**

Input: 4x1 → 2x2
┏━━┓     ┏━━━━━┳━━━━━┓         Strategy: RESHAPE (DEGENERATE!)  
┃  ┃  →  ┃     ┃     ┃         - Requires reshaping from column to square
┃  ┃     ┣━━━━━╋━━━━━┫         - Memory access pattern mismatch
┃  ┃     ┃     ┃     ┃         Cost: High - **AVOID THIS CASE**
┗━━┛     ┗━━━━━┻━━━━━┛

Input: 1x2 → 2x2
┏━━━━━┓     ┏━━━━━┳━━━━━┓      Strategy: GROW vertically  
┗━━━━━┛  →  ┃     ┃     ┃      - Call 1x2 iterator twice to get 2x2
            ┗━━━━━┻━━━━━┛      Cost: Low - simple sequential growth

Input: 2x1 → 2x2  
┏━━┓         ┏━━━━━┳━━━━━┓     Strategy: GROW horizontally
┃  ┃    →    ┃     ┃     ┃     - Call 2x1 iterator twice to get 2x2  
┗━━┛         ┗━━━━━┻━━━━━┛     Cost: Low - simple sequential growth

Input: 1x1 → 2x2
┏━━┓         ┏━━╦━━╦━━╦━━┓     Strategy: 4-way MERGE
┗━━┛    →    ┠══╬══╬══╬══┨     - Use 4 parallel 1x1 iterators
             ┗━━╩━━╩━━╩━━┛     Cost: Medium - manageable complexity

Input: 2x2 → 2x2
┏━━━━━┳━━━━━┓     Strategy: Direct usage
┃     ┃     ┃     Cost: Zero  
┣━━━━━╋━━━━━┫
┃     ┃     ┃
┗━━━━━┻━━━━━┛
```

## Degenerate Cases Summary

**❌ Always Avoid:**
1. **Cross-axis transposes**: 1x4 ↔ 4x1, 1x4 → 2x2, 4x1 → 2x2
2. **2D shrinking**: 4x4 → 2x2 (cannot efficiently shrink both dimensions)
3. **Complex reshaping**: Any case requiring memory layout reorganization

**⚠️ Use Only If Necessary:**
1. **Wasteful extractions**: 2x1 → 1x4 (discards half the data)
2. **Fine-grained merging**: 1x1 → anything (high coordination overhead)


## Recommended Strategy: Axis-Aligned Processing

### Optimal Patterns

```
1x4 Processing (Horizontal SIMD):
┌───────┐ ┌───────┐ ┌───────┐
├───────┤ ├───────┤ ├───────┤  
├───────┤ ├───────┤ ├───────┤  
└───────┘ └───────┘ └───────┘
Row-major friendly, cache-efficient

4x1 Processing (Vertical SIMD):  
┌─┐ ┌─┐ ┌─┐ ┌─┐
├─┤ ├─┤ ├─┤ ├─┤
├─┤ ├─┤ ├─┤ ├─┤  
└─┘ └─┘ └─┘ └─┘
Column-major friendly
```

## Implementation Concepts

### 1. Merge (Existing)
Combine iterators along one axis using `iterator_merger`.

### 2. Grow (New Concept)
Sequential calls to one iterator to cover larger area:

```cpp
template<size_t GrowCount, typename InnerIterator>
class growing_iterator {
    InnerIterator inner_iter;
    
    void increment() {
        // Call inner iterator GrowCount times sequentially
        for (size_t i = 0; i < GrowCount; ++i) {
            inner_iter.increment();
        }
    }
    
    auto get() const {
        // Return accumulated data from GrowCount calls
        // Implementation depends on how data is accumulated
    }
};
```

### 2b. Multi-Merge (Distinguishing from single Merge)
Parallel coordination of multiple iterators:

```cpp
template<size_t Count, typename InnerIterator>
class multi_merge_iterator {
    std::array<InnerIterator, Count> parallel_iters;
    
    void increment() {
        // Call all iterators once in parallel
        for (auto& iter : parallel_iters) {
            iter.increment();
        }
    }
    
    auto get() const {
        // Combine results from all parallel iterators
        // Implementation depends on merge direction
    }
};
```

### 3. Shrink (Existing as Iterator Adapter)
Cache large blocks, extract smaller ones using `iterator_adapter`.

### 4. Multi-Step Coordinator (New Concept)
For complex 2D grows:

```cpp
template<size_t RowCount, size_t ColCount, typename InnerIterator>  
class grid_iterator {
    std::array<std::array<InnerIterator, ColCount>, RowCount> grid;
    // Coordinates RowCount×ColCount iterators
    
    void increment() {
        for (auto& row : grid) {
            for (auto& iter : row) {
                iter.increment();
            }
        }
    }
};
```

## Complexity Analysis

| Adaptation | Cost | Cache Efficiency | SIMD Efficiency | Recommendation |
|------------|------|------------------|-----------------|----------------|
| **Growing Cases (Low Cost)** |
| 1x2 → 1x4  | ✅ Low | ✅ Good | ✅ Good | **Preferred** |
| 2x1 → 4x1  | ✅ Low | ✅ Good | ✅ Good | **Preferred** |
| 1x2 → 2x2  | ✅ Low | ✅ Good | ✅ Good | **Preferred** |
| 2x1 → 2x2  | ✅ Low | ✅ Good | ✅ Good | **Preferred** |
| 1x4 → 4x4  | ✅ Low | ✅ Good | ✅ Excellent | **Preferred** |
| 4x1 → 4x4  | ✅ Low | ⚠️ Medium | ✅ Excellent | **Preferred** |
| **Shrinking Cases (Efficient)** |
| 4x4 → 1x4  | ✅ Low | ✅ Excellent | ✅ Good | **Preferred** |
| 4x4 → 4x1  | ⚠️ Low-Med | ⚠️ Medium | ✅ Good | Acceptable |
| **Merging Cases (Medium Cost)** |
| 2x2 → 4x4  | ⚠️ Medium | ✅ Good | ⚠️ Medium | Use sparingly |
| 2x2 → 1x4  | ⚠️ Medium | ⚠️ Medium | ⚠️ Medium | Use sparingly |
| 2x2 → 4x1  | ⚠️ Medium | ⚠️ Medium | ⚠️ Medium | Use sparingly |
| 1x1 → 2x2  | ⚠️ Medium | ⚠️ Medium | ⚠️ Medium | Use sparingly |
| **Wasteful Cases (Avoid if possible)** |
| 2x1 → 1x4  | ⚠️ Medium | ⚠️ Medium | ⚠️ Medium | Wasteful |
| 1x2 → 4x1  | ⚠️ Medium | ⚠️ Medium | ⚠️ Medium | Wasteful |
| 1x1 → 4x4  | ❌ High | ❌ Poor | ❌ Poor | **Avoid** |
| **Degenerate Cases (Never use)** |
| 1x4 ↔ 4x1  | ❌ High | ❌ Poor | ❌ Poor | **DEGENERATE** |
| 1x4 → 2x2  | ❌ High | ❌ Poor | ❌ Poor | **DEGENERATE** |
| 4x1 → 2x2  | ❌ High | ❌ Poor | ❌ Poor | **DEGENERATE** |
| 4x4 → 2x2  | ❌ High | ❌ Poor | ❌ Poor | **DEGENERATE** |

## Design Guidelines

### ✅ Recommended Patterns

1. **Simple growing**: 1x2 → 1x4, 2x1 → 4x1, 1x2 → 2x2, 2x1 → 2x2
2. **Axis-aligned growing**: 1x4 → 4x4, 4x1 → 4x4 (stick to one axis)  
3. **Efficient shrinking**: 4x4 → 1x4 (excellent cache locality)
4. **Match memory layout**: 1x4 for row-major, 4x1 for column-major data

### ⚠️ Use with Caution

1. **2x2 merging patterns**: 2x2 → 4x4, 2x2 → 1x4, 2x2 → 4x1 (medium complexity)
2. **Cross-axis shrinking**: 4x4 → 4x1 (memory layout concerns)
3. **Wasteful extractions**: 2x1 → 1x4, 1x2 → 4x1 (discard unused data)
4. **Fine-grained merging**: 1x1 → anything (high coordination overhead)

### ❌ Never Use (Degenerate Cases)

1. **Cross-axis transposes**: 1x4 ↔ 4x1 (expensive reshape operations)
2. **2D shrinking**: 4x4 → 2x2 (cannot efficiently shrink both dimensions)
3. **Cross-dimensional reshaping**: 1x4 → 2x2, 4x1 → 2x2 (memory pattern mismatch)
4. **Any case requiring transpose or complex memory reorganization**

## Implementation Priority

1. **Phase 1 (Essential)**: 
   - Implement `growing_iterator` for simple axis-aligned growth: 1x2 → 1x4, 2x1 → 4x1, 1x2 → 2x2, 2x1 → 2x2
   - Implement `growing_iterator` for larger axis-aligned growth: 1x4 → 4x4, 4x1 → 4x4

2. **Phase 2 (High Value)**:
   - Optimize existing `iterator_adapter` for efficient shrinking: 4x4 → 1x4, 4x4 → 4x1
   - Add validation to **reject degenerate cases** at compile time

3. **Phase 3 (Medium Value)**:
   - Add `multi_merge_iterator` for 2x2 coordination patterns: 2x2 → 4x4, 2x2 → 1x4, 2x2 → 4x1
   - Implement wasteful but sometimes necessary extractions: 2x1 → 1x4, 1x2 → 4x1

4. **Phase 4 (Performance Analysis)**:
   - Add performance benchmarks comparing adaptation strategies
   - **Skip degenerate cases entirely** - don't waste time implementing them

## Performance Notes

- **Memory bandwidth**: 1x4 patterns maximize sequential access
- **SIMD utilization**: 4-element vectors are sweet spot for most architectures
- **Cache efficiency**: Larger blocks (4x4) reduce iterator overhead
- **Branch prediction**: Uniform patterns avoid conditional logic in tight loops

## Future Considerations

- **Variable step sizes**: Runtime adaptation between patterns
- **Architecture-specific tuning**: Different optimal sizes for different SIMD widths
- **Memory hierarchy awareness**: L1/L2 cache size considerations for block sizes


