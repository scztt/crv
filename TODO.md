# CRV values

- [ ] Do we still need to inject a unique base type into cv/rv?
- [ ] extract `options` if possible, this is a separable concept
- [ ] finalize naming convention of template vs value operations / values
- [ ] probably: introduce optional `meta_properties` to cv/rv types - essentially, an optiona properties blob that can be used to capture value knowledge in the type (e.g. alignment, greater-than-zero, bounds, etc). 

# Properties
- [ ] fix properties construction / make (this is a mess)
- [ ] abstract sub-property fetch into a lookup lambda
- [ ] separate VALUE STORAGE from `properties` object - properties should be an access layer to the value storage, via composed indexing functions. Storage can mirror currect structure for now.
- [ ] Implement variable storage layout (essentially, this just separates hierachy from key order: objects are STORED `foo[a][10][b]` but ACCESSED `foo[a][b][10])`. Requires a way to DESCRIBE storage - something like choosing axis priority, some sub-blocking options also?
- [ ] Migrate user-facing template functions to argument-only functions (if this looks good). We will TRY to have a version of the public API that does not take <> args at all, will see how it behaves.
- [ ] Implement properties with integer indexed storage. This is probably a different object, but should behave similarly and be "evaporating" like cv properties. Size can be cv or rv! Initial version can implement on top of std::vector / std::array for now. 
- [ ] Ensure mixed key-value and indexed storage works well together.
- [ ] Vector types can now be cv or rv - can our map type (properties) ALSO have a "can be runtime" option? Then our keys are cv-rv, and the rv version falls back on e.g. std::map. 

# Hoisting
- [ ] Introduce variant type for hoist returns. Test code gen (this trades nested lambdas for branching, should compile the same or slightly better)

# Graph
- [ ] proper independent nodes - nodes must request from input based on requested output: double traversal. This makes operator creation harder, sadly - but its required:
    1. Depth first traversal from out nodes.
    2. Each node RECIEVES an output request (e.g. which coordinates of their output do they need to provide). They in turn request transmit dependencies to each INPUT. In 99% of cases, this is either no-op (I want the same in coordinates as out coordinates), or a delay (meaning time axis is offset only in one direction).
    3. Nodes RETURN an execution plan based on their inputs and requested output. This is where e.g. loop fusion can occur.
    4. Graph traverser knows about edges/delay, so it can handle e.g. multi-reader cases. For example, if A is read by two nodes, then the request for A's output is a fustion of both its requests.
    5. Graphs
- [ ] Nodes should be able to return multiple outputs by key. This is mainly needed so they can track internal state via a "self" argument, which they pass back out again. 
- [ ] Reblocking: improve subgraph as an abstraction - every node can have different block structure, so reblocking is just any case with a mismatch between in and our structure.
- [ ] delay line calculation: every edge with offset time becomes a delay line, gathered during the plan phase. 
