#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <crv/basic_types.hpp>
#include <crv/compile_time_values.hpp>
#include <crv/graph/digraph.hpp>
#include <crv/math.hpp>
#include <crv/node_syntax.hpp>
#include <crv/util/property_definitions.hpp>
#include <graph_helpers.hpp>

using namespace crv;

constexpr auto sample_rate = 44100.0;
constexpr auto partials    = 512;

// Input specifications using tag_spec pattern
namespace inputs
{
// Amplitude polynomial coefficients (3 floats)
constexpr auto amp_a0 = tag_spec{ type_code_v<float>, options{ tag_v<struct amp_a0_tag> } };
constexpr auto amp_a1 = tag_spec{ type_code_v<float>, options{ tag_v<struct amp_a1_tag> } };
constexpr auto amp_a2 = tag_spec{ type_code_v<float>, options{ tag_v<struct amp_a2_tag> } };

// Envelope parameters
constexpr auto attack = tag_spec{ type_code_v<float>, options{ tag_v<struct attack_tag> } };
constexpr auto decay  = tag_spec{ type_code_v<float>, options{ tag_v<struct decay_tag> } };

// Fundamental frequency
constexpr auto fundamental = tag_spec{ type_code_v<float>, options{ tag_v<struct fundamental_tag> } };

// Formant 1
constexpr auto formant1_amp    = tag_spec{ type_code_v<float>, options{ tag_v<struct formant1_amp_tag> } };
constexpr auto formant1_freq   = tag_spec{ type_code_v<float>, options{ tag_v<struct formant1_freq_tag> } };
constexpr auto formant1_width  = tag_spec{ type_code_v<float>, options{ tag_v<struct formant1_width_tag> } };
constexpr auto formant1_detune = tag_spec{ type_code_v<float>, options{ tag_v<struct formant1_detune_tag> } };

// Formant 2
constexpr auto formant2_amp    = tag_spec{ type_code_v<float>, options{ tag_v<struct formant2_amp_tag> } };
constexpr auto formant2_freq   = tag_spec{ type_code_v<float>, options{ tag_v<struct formant2_freq_tag> } };
constexpr auto formant2_width  = tag_spec{ type_code_v<float>, options{ tag_v<struct formant2_width_tag> } };
constexpr auto formant2_detune = tag_spec{ type_code_v<float>, options{ tag_v<struct formant2_detune_tag> } };

// Formant 3
constexpr auto formant3_amp    = tag_spec{ type_code_v<float>, options{ tag_v<struct formant3_amp_tag> } };
constexpr auto formant3_freq   = tag_spec{ type_code_v<float>, options{ tag_v<struct formant3_freq_tag> } };
constexpr auto formant3_width  = tag_spec{ type_code_v<float>, options{ tag_v<struct formant3_width_tag> } };
constexpr auto formant3_detune = tag_spec{ type_code_v<float>, options{ tag_v<struct formant3_detune_tag> } };

// Formant 4
constexpr auto formant4_amp    = tag_spec{ type_code_v<float>, options{ tag_v<struct formant4_amp_tag> } };
constexpr auto formant4_freq   = tag_spec{ type_code_v<float>, options{ tag_v<struct formant4_freq_tag> } };
constexpr auto formant4_width  = tag_spec{ type_code_v<float>, options{ tag_v<struct formant4_width_tag> } };
constexpr auto formant4_detune = tag_spec{ type_code_v<float>, options{ tag_v<struct formant4_detune_tag> } };
} // namespace inputs

// Component functions for graph assembly

// Envelope: polynomial ramp in/out
auto make_envelope()
{
    namespace n = nodes;

    auto cursor         = n::cursor();
    auto time_cursor    = n::property(cursor, props::col_offset);
    auto attack_samples = n::input(inputs::attack);
    auto decay_samples  = n::input(inputs::decay);
    auto graph_section  = n::partition(attack_samples, decay_samples)(time_cursor);

    auto attack_phase = make_node(math::clamp, time_cursor / attack_samples, n::constant<0.0>(), n::constant<1.0>());
    auto decay_phase  = make_node(math::clamp, (time_cursor - attack_samples) / decay_samples, n::constant<0.0>(), n::constant<1.0>());

    auto attack_env = n::polynomial(attack_phase, cv<1.0>, cv<0.0>, cv<0.0>);
    auto decay_env  = n::polynomial(decay_phase - n::constant<1>(), cv<1.0>, cv<0.0>, cv<1.0>);

    auto envelope = n::subgraph_switch<double>(graph_section, n::cursor(), attack_env, decay_env)();

    return envelope;
}

// Amplitude curve: 3-degree polynomial over 512 voices (row-wise)
auto make_amp_curve()
{
    namespace n = nodes;

    // Normalize voice index to 0..1 over 512 partials
    auto cursor     = n::set_properties(n::cursor(), props::rows, n::constant<partials>(), props::row_offset, n::constant<0.0>());
    auto voice_pos  = n::property(cursor, props::row_offset) / n::constant<partials>();
    auto voice_pos2 = voice_pos * voice_pos;
    auto voice_pos3 = voice_pos2 * voice_pos;

    auto a0 = n::input(inputs::amp_a0);
    auto a1 = n::input(inputs::amp_a1);
    auto a2 = n::input(inputs::amp_a2);

    return a0 + a1 * voice_pos + a2 * voice_pos2 + a2 * voice_pos3;
}

// Frequency bands: fundamental * (1..512) for each partial
auto make_freq_bands()
{
    namespace n = nodes;

    // Row index represents partial number (1-based)
    auto cursor      = n::cursor();
    auto partial_num = n::steps<float, axis::rows>(cv<1.0>, cv<1.0>, cv<partials>);
    auto fundamental = n::input(inputs::fundamental);
    return fundamental * partial_num;
}

// Formant frequency modulation: polynomial curve around formant center
auto make_formant_freq_curve(auto base_freq, auto formant_freq_input, auto width_input, auto detune_input)
{
    namespace n = nodes;

    auto formant_freq = n::input(formant_freq_input);
    auto width        = n::input(width_input);
    auto detune       = n::input(detune_input);
    auto fundamental  = n::input(inputs::fundamental);

    // Convert formant frequency to partial index space
    auto formant_partial = formant_freq / fundamental;
    auto width_partials  = width / fundamental;

    // Distance from formant center in partial space
    auto cursor           = n::cursor();
    auto partial_num      = n::property(cursor, props::row_offset) + n::constant<1.0>();
    auto dist_from_center = make_node(math::abs, partial_num - formant_partial);
    auto half_width       = width_partials * n::constant<0.5>();

    // Smooth polynomial curve: 0..detune..0 over formant range
    auto normalized_dist = make_node(math::clamp, dist_from_center / half_width, n::constant<0.0>(), n::constant<1.0>());
    auto curve           = (n::constant<1.0>() - normalized_dist) * (n::constant<1.0>() - normalized_dist);
    auto freq_mod        = detune * curve;

    return base_freq + freq_mod;
}

// Formant amplitude modulation: similar curve for amplitude
auto make_formant_amp_curve(auto formant_freq_input, auto width_input, auto formant_amp_input)
{
    namespace n = nodes;

    auto formant_freq = n::input(formant_freq_input);
    auto width        = n::input(width_input);
    auto formant_amp  = n::input(formant_amp_input);
    auto fundamental  = n::input(inputs::fundamental);

    auto formant_partial = formant_freq / fundamental;
    auto width_partials  = width / fundamental;

    auto cursor           = n::cursor();
    auto partial_num      = n::property(cursor, props::row_offset) + n::constant<1.0>();
    auto dist_from_center = make_node(math::abs, partial_num - formant_partial);
    auto half_width       = width_partials * n::constant<0.5>();

    auto normalized_dist = make_node(math::clamp, dist_from_center / half_width, n::constant<0.0>(), n::constant<1.0>());
    auto curve           = (n::constant<1.0>() - normalized_dist) * (n::constant<1.0>() - normalized_dist);

    return formant_amp * curve;
}

// Sine bank: one sine wave per row using modified frequencies
auto make_sine_bank(auto frequencies)
{
    namespace n = nodes;

    // Phase accumulator using time cursor
    auto cursor      = n::cursor();
    auto time_cursor = n::property(cursor, props::col_offset) / n::constant<sample_rate>();
    auto phase       = frequencies * time_cursor * n::constant<2.0 * M_PI>();

    return n::sin(phase);
}

__attribute__((noinline)) auto render_one_frame()
{
    namespace n = nodes;

    // Build the graph components
    auto envelope         = make_envelope();
    auto amp_curve        = make_amp_curve();
    auto base_frequencies = make_freq_bands();

    // Apply all 4 formant frequency modulations
    auto freq_with_formant1 =
        make_formant_freq_curve(base_frequencies, inputs::formant1_freq, inputs::formant1_width, inputs::formant1_detune);
    auto freq_with_formant2 =
        make_formant_freq_curve(freq_with_formant1, inputs::formant2_freq, inputs::formant2_width, inputs::formant2_detune);
    auto freq_with_formant3 =
        make_formant_freq_curve(freq_with_formant2, inputs::formant3_freq, inputs::formant3_width, inputs::formant3_detune);
    auto freq_with_formants =
        make_formant_freq_curve(freq_with_formant3, inputs::formant4_freq, inputs::formant4_width, inputs::formant4_detune);

    // Generate sine bank
    auto sine_bank = make_sine_bank(freq_with_formants);

    // Apply amplitude modulations
    auto output = sine_bank * envelope * amp_curve;

    // Apply all 4 formant amplitude curves
    auto formant1_amp = make_formant_amp_curve(inputs::formant1_freq, inputs::formant1_width, inputs::formant1_amp);
    auto formant2_amp = make_formant_amp_curve(inputs::formant2_freq, inputs::formant2_width, inputs::formant2_amp);
    auto formant3_amp = make_formant_amp_curve(inputs::formant3_freq, inputs::formant3_width, inputs::formant3_amp);
    auto formant4_amp = make_formant_amp_curve(inputs::formant4_freq, inputs::formant4_width, inputs::formant4_amp);

    auto total_formant_amp = formant1_amp + formant2_amp + formant3_amp + formant4_amp;

    auto output_with_gain = output * (n::constant<1.0>() + total_formant_amp);

    // Final graph
    auto graph = with_options<1, 4>(make_graph(output_with_gain));

    using inputs_t = properties<
        inputs::amp_a0, inputs::amp_a1, inputs::amp_a2, inputs::attack, inputs::decay, inputs::fundamental, inputs::formant1_amp,
        inputs::formant1_freq, inputs::formant1_width, inputs::formant1_detune, inputs::formant2_amp, inputs::formant2_freq,
        inputs::formant2_width, inputs::formant2_detune, inputs::formant3_amp, inputs::formant3_freq, inputs::formant3_width,
        inputs::formant3_detune, inputs::formant4_amp, inputs::formant4_freq, inputs::formant4_width, inputs::formant4_detune>;

    auto inputs = inputs_t::make(
        1.0f, 0.0f,
        0.0f, // Amplitude coeffs
        100.0f,
        200.0f, // Envelope attack/decay
        220.0f, // Fundamental frequency
        0.5f, 800.0f, 200.0f,
        50.0f, // Formant 1
        0.3f, 1150.0f, 100.0f,
        50.0f, // Formant 2
        0.2f, 2900.0f, 120.0f,
        50.0f, // Formant 3
        0.1f, 4500.0f, 200.0f,
        50.0f); // Formant 4

    std::array<double, 64> final_output{};
    for (size_t i = 0; i < 64; i += 4)
    {
        auto visitor = graph_visitor<1, 4, decltype(inputs)>{ inputs, 0ll, i };
        auto result  = visit_fold(visitor, graph);
        for (auto c = 0; c < 4; ++c)
        {
            final_output[i + c] = unwrap_value(result)[0, c];
        }
    }

    return final_output;
}

TEST_CASE("Basic additive synth graph compilation", "[additive_synth]")
{
    (void)render_one_frame();
    // Just test that it compiles for now
    REQUIRE(true);
}