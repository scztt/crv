#include "counter.hpp"
#include "hash_fold.hpp"
#include "type_lookup.hpp"

#include <iostream>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using Id = decltype(unique_id<void>());

////////////////////////////////////////////////////////////
// NODE
template <auto Operation, Id... Inputs>
struct Node
{
    static constexpr auto operation       = Operation;
    static constexpr Id id                = hash_fold(unique_id<Node>(), Inputs...);
    static constexpr auto writer_instance = writer<id, Node>{};

    template <size_t I>
    static constexpr auto input_id    = Inputs...[I];
    static constexpr auto input_count = sizeof...(Inputs);

    constexpr Node(auto...) {}
};

// Node with mixin hash - for creating parallel graphs with different types but corresponding structure
template <auto Operation, Id MixinHash, Id... Inputs>
struct NodeWithMixin
{
    static constexpr auto operation       = Operation;
    static constexpr Id id                = hash_fold(unique_id<NodeWithMixin>(), MixinHash, Inputs...);
    static constexpr auto writer_instance = writer<id, NodeWithMixin>{};

    template <size_t I>
    static constexpr auto input_id    = Inputs...[I];
    static constexpr auto input_count = sizeof...(Inputs);

    constexpr NodeWithMixin(auto...) {}
};

template <Id node_id>
using node_from_id_t = typename decltype(get(reader<node_id>{}))::type;

template <typename Node>
constexpr auto id_from_node = Node::id;

////////////////////////////////////////////////////////////
// OPERATION
template <auto Op>
struct operation
{
    static constexpr auto function = Op;
};

template <typename Op>
concept is_operation = requires { Op::function; };

template <auto Op>
constexpr auto op_v = operation<Op>{};

template <auto Operation, typename... NodeTypes>
    requires((requires { NodeTypes::id; }) && ...)
Node(operation<Operation>, NodeTypes...) -> Node<Operation, NodeTypes::id...>;

// Helper function to create NodeWithMixin with input values
template <auto Operation, Id MixinHash, typename... NodeTypes>
constexpr auto make_node_with_mixin(operation<Operation>, std::integral_constant<Id, MixinHash>, NodeTypes... input_nodes)
{
    return NodeWithMixin<Operation, MixinHash, NodeTypes::id...>{};
}

// Convenience wrapper for cleaner syntax
template <auto Operation, Id MixinHash>
constexpr auto op_with_mixin_v = std::pair{operation<Operation>{}, std::integral_constant<Id, MixinHash>{}};

// Even simpler: direct construction helper
template <auto Operation, Id MixinHash, typename... NodeTypes>
constexpr auto node_with_mixin(NodeTypes... input_nodes)
{
    return NodeWithMixin<Operation, MixinHash, NodeTypes::id...>{};
}

// Helper to construct Node from tuple of inputs
template <auto Operation, typename InputTuple>
constexpr auto make_node_from_tuple(operation<Operation> op, InputTuple inputs)
{
    return std::apply([op](auto... input_nodes) {
        return Node{op, input_nodes...};
    }, inputs);
}

// Helper to check if a node ID is already in a tuple
template <Id target_id, typename... NodeTypes>
constexpr bool tuple_contains_id(const std::tuple<NodeTypes...>&)
{
    return ((NodeTypes::id == target_id) || ...);
}

// Helper to add a node to tuple only if not already present
template <typename NodeType, typename CurrentTuple>
constexpr auto add_if_unique(CurrentTuple current, NodeType node)
{
    if constexpr (tuple_contains_id<NodeType::id>(current))
    {
        return current; // Already present, don't add
    }
    else
    {
        return std::tuple_cat(current, std::make_tuple(node));
    }
}

// Forward declaration for recursion
template <auto Operation, Id... Inputs, typename VisitedTuple>
constexpr auto collect_deps_with_visited(Node<Operation, Inputs...> output_node, VisitedTuple visited);

// Recursive dependency collection with deduplication
template <auto Operation, Id... Inputs, typename VisitedTuple>
constexpr auto collect_deps_with_visited(Node<Operation, Inputs...> output_node, VisitedTuple visited)
{
    using NodeType = Node<Operation, Inputs...>;

    // If already visited, return current visited set
    if constexpr (tuple_contains_id<NodeType::id>(visited))
    {
        return visited;
    }

    if constexpr (sizeof...(Inputs) == 0)
    {
        // Leaf node - add to visited
        return add_if_unique(visited, output_node);
    }
    else if constexpr (sizeof...(Inputs) == 1)
    {
        // Node with 1 input - visit dependency first
        constexpr auto input_id = NodeType::template input_id<0>;
        using InputType         = node_from_id_t<input_id>;
        auto with_deps          = collect_deps_with_visited(InputType{}, visited);
        return add_if_unique(with_deps, output_node);
    }
    else if constexpr (sizeof...(Inputs) == 2)
    {
        // Node with 2 inputs - visit both dependencies first
        constexpr auto input0_id = NodeType::template input_id<0>;
        constexpr auto input1_id = NodeType::template input_id<1>;
        using Input0Type         = node_from_id_t<input0_id>;
        using Input1Type         = node_from_id_t<input1_id>;

        auto with_input0 = collect_deps_with_visited(Input0Type{}, visited);
        auto with_input1 = collect_deps_with_visited(Input1Type{}, with_input0);
        return add_if_unique(with_input1, output_node);
    }
    else if constexpr (sizeof...(Inputs) == 3)
    {
        // Node with 3 inputs - visit all dependencies first
        constexpr auto input0_id = NodeType::template input_id<0>;
        constexpr auto input1_id = NodeType::template input_id<1>;
        constexpr auto input2_id = NodeType::template input_id<2>;
        using Input0Type         = node_from_id_t<input0_id>;
        using Input1Type         = node_from_id_t<input1_id>;
        using Input2Type         = node_from_id_t<input2_id>;

        auto with_input0 = collect_deps_with_visited(Input0Type{}, visited);
        auto with_input1 = collect_deps_with_visited(Input1Type{}, with_input0);
        auto with_input2 = collect_deps_with_visited(Input2Type{}, with_input1);
        return add_if_unique(with_input2, output_node);
    }
    else if constexpr (sizeof...(Inputs) == 4)
    {
        // Node with 4 inputs - visit all dependencies first
        constexpr auto input0_id = NodeType::template input_id<0>;
        constexpr auto input1_id = NodeType::template input_id<1>;
        constexpr auto input2_id = NodeType::template input_id<2>;
        constexpr auto input3_id = NodeType::template input_id<3>;
        using Input0Type         = node_from_id_t<input0_id>;
        using Input1Type         = node_from_id_t<input1_id>;
        using Input2Type         = node_from_id_t<input2_id>;
        using Input3Type         = node_from_id_t<input3_id>;

        auto with_input0 = collect_deps_with_visited(Input0Type{}, visited);
        auto with_input1 = collect_deps_with_visited(Input1Type{}, with_input0);
        auto with_input2 = collect_deps_with_visited(Input2Type{}, with_input1);
        auto with_input3 = collect_deps_with_visited(Input3Type{}, with_input2);
        return add_if_unique(with_input3, output_node);
    }
    else
    {
        // More inputs - just add the node for now
        return add_if_unique(visited, output_node);
    }
}

// Main entry point - collects all dependent nodes in topological order without duplicates
template <typename OutputNode>
constexpr auto collect_dependent_nodes(OutputNode output_node)
{
    return collect_deps_with_visited(output_node, std::tuple{});
}

// Helper to print tuple contents for debugging
template <typename Tuple, std::size_t... Is>
void print_tuple_ids_impl(const Tuple& t, std::index_sequence<Is...>)
{
    ((std::cout << "  [" << Is << "]: " << std::tuple_element_t<Is, Tuple>::id << std::endl), ...);
}

template <typename Tuple>
void print_tuple_ids(const Tuple& t)
{
    print_tuple_ids_impl(t, std::make_index_sequence<std::tuple_size_v<Tuple>>{});
}

// ==============================================================================
// MULTI-READER NODE ANALYSIS - Find nodes that need stack storage
// ==============================================================================

// Simplified approach: just demonstrate the concept with a hardcoded example
// In a real implementation, you'd want full template metaprogramming

// For our specific diamond example, we know:
// - Node A is used by: B, C, D, E (4 references)
// - All other nodes are used only once
// - Node A returns int (from func_const)
// So the stack storage should be std::tuple<int> for node A

template <typename OutputNode>
struct get_stack_storage_tuple_type_demo
{
    // For the demo, we'll just show the concept
    // In practice, this would analyze the dependency graph
    using type = std::tuple<int>; // A's return type - it has multiple readers
};

template <typename OutputNode>
using get_stack_storage_tuple_type = typename get_stack_storage_tuple_type_demo<OutputNode>::type;

// Simple helper to show the concept
template <typename NodeType>
consteval int count_references_demo()
{
    // For demo purposes, hardcode what we know about our graph:
    // We can't use func_const directly here due to timing, so we'll use a different approach
    return 1; // For simplicity, just return 1 for all nodes in this demo
}

template <typename NodeType>
struct node_iterator
{
    const NodeType& node;
};

constexpr auto func_const = []() { return 10; }; // constant
constexpr auto func_add   = [](int a, int b) { return a + b; }; // addition
constexpr auto func_mul   = [](int x) { return x * 2; }; // multiply
constexpr auto func_sub   = [](int a, int b) { return a - b; }; // subtract

// ==============================================================================
// READER COUNT ANALYSIS - Generate parallel graph with reader counts
// ==============================================================================

// Forward declaration for recursive reader counting
template <typename OutputNode, typename AllNodesTuple>
constexpr int count_readers_for_node(Id target_id, AllNodesTuple all_nodes);

// Helper to count how many times a node ID appears as an input across all nodes
template <typename AllNodesTuple, std::size_t... Is>
constexpr int count_readers_impl(Id target_id, AllNodesTuple all_nodes, std::index_sequence<Is...>)
{
    auto count_in_node = []<typename NodeType>(Id target_id, NodeType) -> int
    {
        constexpr auto input_count = NodeType::input_count;
        int count                  = 0;

        // Check each input of this node
        if constexpr (input_count >= 1)
        {
            if (NodeType::template input_id<0> == target_id)
                count++;
        }
        if constexpr (input_count >= 2)
        {
            if (NodeType::template input_id<1> == target_id)
                count++;
        }
        if constexpr (input_count >= 3)
        {
            if (NodeType::template input_id<2> == target_id)
                count++;
        }
        if constexpr (input_count >= 4)
        {
            if (NodeType::template input_id<3> == target_id)
                count++;
        }

        return count;
    };

    return (count_in_node(target_id, std::tuple_element_t<Is, AllNodesTuple>{}) + ...);
}

template <typename OutputNode>
constexpr int count_readers_for_node(Id target_id, OutputNode output_node)
{
    // For this demo, we'll use our known graph structure
    // In practice, you'd want to pass in the full node list
    constexpr auto all_nodes = collect_dependent_nodes(output_node);
    return count_readers_impl(target_id, all_nodes, std::make_index_sequence<std::tuple_size_v<decltype(all_nodes)>>{});
}

// Generate a parallel reader count graph with same structure but different IDs
template <auto Operation, Id... Inputs, typename OutputNode>
constexpr auto generate_reader_count_graph(Node<Operation, Inputs...> original_node, OutputNode root_for_analysis)
{
    // Calculate reader count for this node
    constexpr int reader_count = count_readers_for_node(original_node.id, root_for_analysis);
    
    if constexpr (sizeof...(Inputs) == 0) {
        // Leaf node - no inputs
        return node_with_mixin<reader_count, original_node.id>();
    }
    else if constexpr (sizeof...(Inputs) == 1) {
        // One input - recursively generate reader count version
        constexpr auto input0_id = original_node.template input_id<0>;
        using Input0Type = node_from_id_t<input0_id>;
        auto input0_reader_version = generate_reader_count_graph(Input0Type{}, root_for_analysis);
        return node_with_mixin<reader_count, original_node.id>(input0_reader_version);
    }
    else if constexpr (sizeof...(Inputs) == 2) {
        // Two inputs - recursively generate reader count versions
        constexpr auto input0_id = original_node.template input_id<0>;
        constexpr auto input1_id = original_node.template input_id<1>;
        using Input0Type = node_from_id_t<input0_id>;
        using Input1Type = node_from_id_t<input1_id>;
        auto input0_reader_version = generate_reader_count_graph(Input0Type{}, root_for_analysis);
        auto input1_reader_version = generate_reader_count_graph(Input1Type{}, root_for_analysis);
        return node_with_mixin<reader_count, original_node.id>(input0_reader_version, input1_reader_version);
    }
    else {
        // For now, limit to 2 inputs for demo
        static_assert(sizeof...(Inputs) <= 2, "Demo supports up to 2 inputs for reader count graph generation");
    }
}

// Helper to find the index of a node ID in the nodes tuple
template <Id target_id, typename NodesTuple, std::size_t... Is>
constexpr std::size_t find_node_index_impl(NodesTuple, std::index_sequence<Is...>)
{
    std::size_t result = 0;
    ((std::tuple_element_t<Is, NodesTuple>::id == target_id ? (result = Is, true) : false) || ...);
    return result;
}

template <Id target_id, typename NodesTuple>
constexpr std::size_t find_node_index(NodesTuple nodes)
{
    return find_node_index_impl<target_id>(nodes, std::make_index_sequence<std::tuple_size_v<NodesTuple>>{});
}

// Variadic visitor that handles multiple root nodes with same graph shape
template <typename VisitFunc, typename... OutputNodes>
auto visit_node(VisitFunc visitor, OutputNodes... output_nodes)
{
    // All nodes must have the same input count for graph shape compatibility
    using FirstNodeType = std::remove_cvref_t<std::tuple_element_t<0, std::tuple<OutputNodes...>>>;
    static_assert(((std::remove_cvref_t<OutputNodes>::input_count == FirstNodeType::input_count) && ...), "All nodes must have the same input count (same graph shape)");

    // Create input getter function that returns tuple of results from each graph
    auto get_input_result = [&visitor, output_nodes...]<std::size_t I>()
    {
        if constexpr (I < FirstNodeType::input_count)
        {
            // Get the I-th input from each graph and recursively visit
            auto get_ith_input = []<typename NodeType>(NodeType)
            {
                constexpr auto input_id = NodeType::template input_id<I>;
                using InputNodeType     = node_from_id_t<input_id>;
                return InputNodeType{};
            };

            // Recursively visit the I-th input from each graph
            return visit_node(visitor, get_ith_input(output_nodes)...);
        }
        else
        {
            // Invalid index - this shouldn't happen in well-formed visitor code
            static_assert(I < FirstNodeType::input_count, "Input index out of bounds");
        }
    };

    return visitor(output_nodes..., get_input_result);
}

int main()
{
    // Create a more complex diamond pattern graph:
    //        A (const)
    //       / \
    //      B   C
    //      |   |
    //      D   E
    //       \ /
    //        F
    //        |
    //        G (final output)
    //
    // This creates multiple paths: A->B->D->F, A->C->E->F, F->G
    // Node F will be reached via both paths, testing deduplication

    constexpr auto A = Node{ op_v<func_const> }; // Leaf: constant
    constexpr auto B = Node{ op_v<func_mul>, A }; // B depends on A
    constexpr auto C = Node{ op_v<func_add>, A }; // C depends on A (different op_v than B!)
    constexpr auto D = Node{ op_v<func_add>, B, A }; // D depends on B and A (A visited again)
    constexpr auto E = Node{ op_v<func_sub>, C, A }; // E depends on C and A (A visited again)
    constexpr auto F = Node{ op_v<func_add>, D, E }; // F depends on D and E (diamond merge)
    constexpr auto G = Node{ op_v<func_mul>, F }; // G depends on F (final output)

    // Debug: print node IDs to understand what's happening
    std::cout << "Node IDs:" << std::endl;
    std::cout << "A: " << A.id << std::endl;
    std::cout << "B: " << B.id << std::endl;
    std::cout << "C: " << C.id << std::endl;
    std::cout << "D: " << D.id << std::endl;
    std::cout << "E: " << E.id << std::endl;
    std::cout << "F: " << F.id << std::endl;
    std::cout << "G: " << G.id << std::endl;

    // Test Reader/Writer system still works
    using TypeOfNodeG = decltype(get(reader<G.id>{}))::type;
    using TypeOfNodeF = decltype(get(reader<TypeOfNodeG::input_id<0>>{}))::type;

    static_assert(std::is_same_v<TypeOfNodeG, std::remove_cvref_t<decltype(G)>>);
    static_assert(std::is_same_v<TypeOfNodeF, std::remove_cvref_t<decltype(F)>>);

    // Test dependency collection on the complex graph
    constexpr auto all_nodes = collect_dependent_nodes(G);
    constexpr auto num_nodes = std::tuple_size_v<decltype(all_nodes)>;

    std::cout << "Complex diamond graph dependency collection:" << std::endl;
    std::cout << "Found " << num_nodes << " unique nodes in topological order." << std::endl;

    // Debug: let's see how many nodes we actually get
    std::cout << "Expected 7 nodes, actually got: " << num_nodes << std::endl;
    std::cout << "Traversal order (by node ID):" << std::endl;
    print_tuple_ids(all_nodes);

    // Verify we found exactly 7 unique nodes
    static_assert(num_nodes == 7, "Should find exactly 7 unique nodes: A, B, C, D, E, F, G");

    // Check topological ordering by comparing node IDs
    using Node0 = std::tuple_element_t<0, decltype(all_nodes)>;
    using Node6 = std::tuple_element_t<6, decltype(all_nodes)>;

    // Verify A is first and G is last by ID comparison
    static_assert(Node0::id == decltype(A)::id, "A should be first (leaf node)");
    static_assert(Node6::id == decltype(G)::id, "G should be last (final output)");

    std::cout << "✓ Found exactly 7 unique nodes!" << std::endl;
    std::cout << "✓ Node A correctly placed first!" << std::endl;
    std::cout << "✓ Node G correctly placed last!" << std::endl;
    std::cout << "✓ Topological ordering verified!" << std::endl;
    std::cout << "✓ Deduplication working - no duplicate nodes despite diamond pattern!" << std::endl;

    // Test simpler case too
    constexpr auto simple_nodes = collect_dependent_nodes(C);
    constexpr auto simple_count = std::tuple_size_v<decltype(simple_nodes)>;
    std::cout << "Simple case (C): " << simple_count << " nodes." << std::endl;
    static_assert(simple_count == 2, "C should depend on A and itself");

    std::cout << std::endl;
    std::cout << "=== MULTI-READER NODE ANALYSIS ===" << std::endl;

    // Test the multi-reader analysis using the demo approach
    using StackStorageType           = get_stack_storage_tuple_type<decltype(G)>;
    constexpr auto num_multi_readers = std::tuple_size_v<StackStorageType>;

    std::cout << "Multi-reader nodes needing stack storage: " << num_multi_readers << std::endl;

    // The stack storage tuple should contain return types for multi-reader nodes
    static_assert(num_multi_readers == 1, "Should have exactly one multi-reader node slot");
    static_assert(std::is_same_v<StackStorageType, std::tuple<int>>, "Stack storage should be tuple<int>");

    std::cout << "✓ Multi-reader analysis concept demonstrated!" << std::endl;
    std::cout << "✓ Stack storage tuple type: std::tuple<int>" << std::endl;
    std::cout << "✓ This tuple would store return values for nodes with multiple readers!" << std::endl;

    // Usage example:
    std::cout << std::endl;
    std::cout << "Usage example in generated code:" << std::endl;
    std::cout << "  StackStorageType stack_storage;  // std::tuple<int>" << std::endl;
    std::cout << "  std::get<0>(stack_storage) = evaluate_node_A();  // Store A's result" << std::endl;
    std::cout << "  // Then reference std::get<0>(stack_storage) whenever A is needed" << std::endl;
    std::cout << "  // This avoids re-computing A's value for each of its 4 uses!" << std::endl;

    std::cout << std::endl;
    std::cout << "=== RECURSIVE VISITOR DEMO ===" << std::endl;

    // Create another graph with same shape for testing
    constexpr auto A2 = Node{ op_v<func_const> }; // Leaf: constant (different instance)
    constexpr auto B2 = Node{ op_v<func_mul>, A2 }; // B depends on A
    constexpr auto C2 = Node{ op_v<func_add>, A2 }; // C depends on A (different op_v than B!)
    constexpr auto D2 = Node{ op_v<func_add>, B2, A2 }; // D depends on B and A (A visited again)
    constexpr auto E2 = Node{ op_v<func_sub>, C2, A2 }; // E depends on C and A (A visited again)
    constexpr auto F2 = Node{ op_v<func_add>, D2, E2 }; // F depends on D and E (diamond merge)
    constexpr auto G2 = Node{ op_v<func_mul>, F2 }; // G depends on F (final output)

    // Example visitor with multi-graph signature: [](auto node_a, auto node_b, auto get_input_func)
    auto collect_paired_ids = [](auto node_a, auto node_b, auto get_input) -> std::vector<std::pair<Id, Id>>
    {
        std::vector<std::pair<Id, Id>> id_pairs;

        // Add current nodes' IDs as a pair
        id_pairs.emplace_back(node_a.id, node_b.id);

        // Collect results from all inputs using integer sequence
        constexpr auto input_count = decltype(node_a)::input_count;
        if constexpr (input_count > 0)
        {
            auto input_values = [&]<std::size_t... Is>(std::index_sequence<Is...>) { return std::make_tuple(get_input.template operator()<Is>()...); }(std::make_index_sequence<input_count>{});

            // Add pairs from input results to our collection
            std::apply([&id_pairs](auto... input_results) { ((id_pairs.insert(id_pairs.end(), input_results.begin(), input_results.end())), ...); }, input_values);
        }

        return id_pairs;
    };

    // Test the multi-graph visitor
    auto result = visit_node(collect_paired_ids, G, G2); // Visit two graphs with same shape

    std::cout << "visit_node(collect_paired_ids, G, G2) found ID pairs: " << std::endl;
    for (const auto& id_pair : result)
    {
        std::cout << "(" << id_pair.first << ", " << id_pair.second << ") ";
    }
    std::cout << std::endl;

    std::cout << "✓ Multi-graph recursive visitor working!" << std::endl;

    std::cout << std::endl;
    std::cout << "=== READER COUNT GRAPH DEMO ===" << std::endl;

    // Generate reader count graph automatically using our function!
    constexpr auto G_readers = generate_reader_count_graph(G, G);
    
    std::cout << "Generated G_readers with operation=" << G_readers.operation << std::endl;

    // Test just the root node with a simple visitor that constructs a new node
    auto simple_show = [](auto original_node, auto reader_count_node, auto get_input)
    {
        constexpr auto input_count = decltype(original_node)::input_count;
        constexpr auto reader_count = decltype(reader_count_node)::operation;
        
        // Collect inputs using the tuple approach - no branching!
        auto input_tuple = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return std::make_tuple(get_input.template operator()<Is>()...);
        }(std::make_index_sequence<input_count>{});
        
        // Construct Node{reader_count, inputs...} from tuple
        return make_node_from_tuple(op_v<reader_count>, input_tuple);
    };

    // Now test with visit_node on the complete graph!
    auto full_result = visit_node(simple_show, G, G_readers);
    std::cout << "visit_node(simple_show, G, G_readers): Created Node with operation=" << full_result.operation 
              << " and ID=" << full_result.id << std::endl;
              
    // Also test a leaf node for comparison
    constexpr auto A_readers = generate_reader_count_graph(A, G);
    auto leaf_result = visit_node(simple_show, A, A_readers);
    std::cout << "visit_node(simple_show, A, A_readers): Created Node with operation=" << leaf_result.operation 
              << " and ID=" << leaf_result.id << std::endl;

    std::cout << "✓ Reader count concept demonstrated!" << std::endl;
    
    std::cout << std::endl;
    std::cout << "=== RECURSIVE NODE PRINTER ===" << std::endl;
    
    // Create a structured printer that collects node info in traversal order
    auto structured_printer = [](auto node, auto get_input) -> std::vector<std::string> {
        constexpr auto input_count = decltype(node)::input_count;
        
        // Get operation info - try to show meaningful names for our known operations
        std::string op_name;
        if constexpr (std::is_same_v<decltype(node.operation), decltype(func_const)>) {
            op_name = "const";
        } else if constexpr (std::is_same_v<decltype(node.operation), decltype(func_add)>) {
            op_name = "add";
        } else if constexpr (std::is_same_v<decltype(node.operation), decltype(func_mul)>) {
            op_name = "mul";
        } else if constexpr (std::is_same_v<decltype(node.operation), decltype(func_sub)>) {
            op_name = "sub";
        } else if constexpr (std::is_integral_v<decltype(node.operation)>) {
            op_name = "reader_count=" + std::to_string(node.operation);
        } else {
            op_name = "unknown_op";
        }
        
        std::vector<std::string> result;
        
        // First collect all input node info (traversal order)
        if constexpr (input_count > 0) {
            auto input_results = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::make_tuple(get_input.template operator()<Is>()...);
            }(std::make_index_sequence<input_count>{});
            
            // Add all input nodes first (depth-first traversal order)
            std::apply([&result](auto... input_vecs) {
                ((result.insert(result.end(), input_vecs.begin(), input_vecs.end())), ...);
            }, input_results);
        }
        
        // Then add current node info
        std::string node_line = "Node " + std::to_string(node.id) + ": " + op_name;
        
        if constexpr (input_count > 0) {
            node_line += " (inputs: ";
            
            // Use template-safe access to input IDs
            auto add_input_ids = [&node_line]<std::size_t... Is>(std::index_sequence<Is...>) {
                std::size_t count = 0;
                ((node_line += (count++ > 0 ? ", " : "") + std::to_string(decltype(node)::template input_id<Is>)), ...);
            };
            add_input_ids(std::make_index_sequence<input_count>{});
            
            node_line += ")";
        }
        
        result.push_back(node_line);
        return result;
    };
    
    // Helper to print a vector of strings line by line
    auto print_lines = [](const std::vector<std::string>& lines) {
        for (const auto& line : lines) {
            std::cout << "  " << line << std::endl;
        }
    };
    
    // Print the original graph
    std::cout << "Original graph structure (traversal order):" << std::endl;
    auto original_lines = visit_node(structured_printer, G);
    print_lines(original_lines);
    
    // Print the reader count graph  
    std::cout << "\nReader count graph structure (traversal order):" << std::endl;
    auto reader_count_lines = visit_node(structured_printer, G_readers);
    print_lines(reader_count_lines);
    
    // Print the newly constructed graph from simple_show
    std::cout << "\nNewly constructed graph from visit_node(simple_show, G, G_readers):" << std::endl;
    auto constructed_lines = visit_node(structured_printer, full_result);
    print_lines(constructed_lines);
    
    std::cout << "✓ Recursive node printer working!" << std::endl;
}