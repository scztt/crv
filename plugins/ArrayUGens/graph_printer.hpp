#pragma once

#include <digraph.hpp>
#include <compile_time_values.hpp>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace digraph
{

// Helper to get a human-readable name for a node value
template <typename Value>
std::string get_value_name(Value val)
{
    if constexpr (std::is_integral_v<Value>)
    {
        return std::to_string(val);
    }
    else if constexpr (is_constant_value<Value>)
    {
        return std::to_string(unwrap_value(val));
    }
    else
    {
        return "value";
    }
}

// Structured printer that prints a graph in a human-readable format
struct GraphPrinter
{
    template <typename Graph>
    static std::string print(const Graph& graph)
    {
        std::stringstream ss;
        ss << "Graph with " << graph.node_count << " nodes:\n";
        
        // Process each node in the graph
        [&]<size_t... Is>(std::index_sequence<Is...>)
        {
            ((print_node<Is>(graph, ss)), ...);
        }(std::make_index_sequence<graph.node_count>{});
        
        return ss.str();
    }
    
    template <typename Graph>
    static void print_to_cout(const Graph& graph)
    {
        std::cout << print(graph);
    }
    
private:
    template <size_t I, typename Graph>
    static void print_node(const Graph& graph, std::stringstream& ss)
    {
        constexpr auto desc = std::get<I>(graph.node_descriptions);
        constexpr auto node = desc.value;
        
        ss << "  [" << I << "] ";
        
        // Print node type and value
        if constexpr (requires { node.value; })
        {
            ss << "Node(value=" << get_value_name(node.value);
        }
        else
        {
            ss << "Node(";
        }
        
        // Print node ID if available
        if constexpr (requires { node.id; })
        {
            ss << ", id=" << node.id;
        }
        
        // Print inputs
        if constexpr (decltype(desc.input_indices)::index_count > 0)
        {
            ss << ", inputs=[";
            
            [&]<size_t... InIs>(std::index_sequence<InIs...>)
            {
                size_t count = 0;
                ((ss << (count++ > 0 ? ", " : "") << desc.input_indices.template index_at<InIs>()), ...);
            }(std::make_index_sequence<decltype(desc.input_indices)::index_count>{});
            
            ss << "]";
        }
        else
        {
            ss << ", inputs=[]";
        }
        
        ss << ")\n";
    }
};

// Helper to create a structured visitor that collects node information in traversal order
template <typename Graph>
auto make_structured_visitor(const Graph& graph)
{
    return [&graph](auto value, auto... inputs) -> std::vector<std::string>
    {
        std::vector<std::string> result;
        
        // Find which node we're currently processing based on value
        size_t current_node_index = SIZE_MAX;
        
        [&]<size_t... Is>(std::index_sequence<Is...>)
        {
            auto check_node = [&]<size_t I>()
            {
                constexpr auto desc = std::get<I>(graph.node_descriptions);
                if (unwrap_value(desc.value).value == value)
                {
                    current_node_index = I;
                }
            };
            ((check_node.template operator()<Is>()), ...);
        }(std::make_index_sequence<graph.node_count>{});
        
        // Format current node info
        std::stringstream ss;
        ss << "Processing node " << current_node_index << ": value=" << value;
        
        if constexpr (sizeof...(inputs) > 0)
        {
            ss << ", inputs=(" << ((std::to_string(inputs) + ", ") + ...);
            std::string str = ss.str();
            str = str.substr(0, str.length() - 2); // Remove trailing ", "
            str += ")";
            result.push_back(str);
        }
        else
        {
            result.push_back(ss.str() + ", inputs=()");
        }
        
        return result;
    };
}

// Helper function to print graph traversal using visit_flow
template <typename Graph>
void print_graph_traversal(const Graph& graph)
{
    std::cout << "=== Graph Structure ===\n";
    GraphPrinter::print_to_cout(graph);
    
    std::cout << "\n=== Traversal Order ===\n";
    
    // Create a visitor that prints each node as it's visited
    auto print_visitor = [](auto value, auto... inputs) -> int
    {
        std::cout << "  Node(value=" << value;
        
        if constexpr (sizeof...(inputs) > 0)
        {
            std::cout << ", inputs=[";
            size_t count = 0;
            ((std::cout << (count++ > 0 ? ", " : "") << inputs), ...);
            std::cout << "]";
        }
        else
        {
            std::cout << ", inputs=[]";
        }
        
        std::cout << ")\n";
        
        // Return value for next nodes to use
        if constexpr (sizeof...(inputs) == 0)
        {
            return value;
        }
        else
        {
            return (inputs + ... + value);
        }
    };
    
    auto result = visit_flow(print_visitor, graph);
    std::cout << "  Final result: " << result << "\n";
}

} // namespace digraph