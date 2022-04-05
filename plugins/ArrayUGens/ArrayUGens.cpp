// PluginArrayUGens.cpp
// Scott Carver (scott@artificia.org)

#include "ArrayUGens.hpp"
#include "SC_PlugIn.hpp"

#include <cstddef>
#include <cstring>
#include <kfr/base/generators.hpp>
#include <kfr/base/reduce.hpp>
#include <kfr/base/univector.hpp>
#include <kfr/cometa/range.hpp>
#include <kfr/dsp/oscillators.hpp>

#include <boost/mp11/algorithm.hpp>

#include <petra/enum_map.hpp>

#include <array>
#include <tuple>
#include <type_traits>
#include <utility>

static InterfaceTable* ft;

namespace ArrayUGens
{

inline const SndBuf* findBuf(const uint32_t& bufnum, const World* world, const Graph* parent)
{
    constexpr auto NoBuffer = 0;

    if (bufnum > NoBuffer)
    {
        if (bufnum >= world->mNumSndBufs)
        {
            const int localBufNum = bufnum - world->mNumSndBufs;
            if (localBufNum <= parent->localBufNum)
            {
                return parent->mLocalSndBufs + localBufNum;
            }
            else
            {
                return world->mSndBufs + NoBuffer;
            }
        }
        else
        {
            return world->mSndBufs + bufnum;
        }
    }
    else
    {
        return nullptr;
    }
};

template <int size_x, int size_y>
bool BufferParam<size_x, size_y>::setBuffer(const SndBuf* buffer)
{
    if (m_buffer != buffer)
    {
        m_buffer = buffer;
        return true;
    }
    else
    {
        return false;
    }
}

ArrayUGens::~ArrayUGens()
{
    //  RTFree(mWorld, m_phases);
}

template <typename... Values>
struct literal_list
{
};

template <typename T>
struct parameter_options;

template <>
struct parameter_options<ParameterType>
{
    using values =
        literal_list<c<SingleIr>, c<ArrayIr>, c<ArrayKr>, c<SingleAr>, c<ArrayAr>, c<SingleDr>, c<ArrayDr>>;
};

template <typename t, typename values_list>
struct make_enum_map_helper;

template <typename t, typename... values_t>
struct make_enum_map_helper<t, literal_list<values_t...>>
{
    template <typename F>
    static constexpr auto make(F&& f)
    {
        return petra::EnumMap<F, t, (values_t::value)...>(std::forward<F>(f));
    }
};

template <template <typename...> class functor_t, typename... T>
struct multi_switch
{
    using this_t   = multi_switch<functor_t, T...>;
    using arg_type = ParameterType;
    using options  = typename parameter_options<arg_type>::values;

    static constexpr auto make_enum_map() { return make_enum_map_helper<arg_type, options>::make(this_t{}); }

    template <auto M, typename... ArgT>
    constexpr auto operator()(std::integral_constant<decltype(M), M>, ArgT&&... n) const
    {
        auto switch_table = multi_switch<functor_t, T..., constant<decltype(M), M>>::make_enum_map();
        return switch_table(std::forward<ArgT>(n)...);
    }

    template <typename... ArgT>
    constexpr auto operator()(petra::InvalidInputError&&, ArgT&&... n) const
    {
        std::cout << "Received a value that wasn't in the input set\n";
        auto switch_table = multi_switch<functor_t, T..., constant<arg_type, arg_type{}>>::make_enum_map();
        return switch_table(std::forward<ArgT>(n)...);
    }

    template <auto M>
    constexpr auto operator()(std::integral_constant<decltype(M), M>) const -> auto
    {
        return &functor_t<T..., constant<decltype(M), M>>::func;
    }

    constexpr auto operator()(petra::InvalidInputError&&) const -> auto
    {
        std::cout << "Received a value that wasn't in the input set\n";
        return &functor_t<T..., constant<arg_type, arg_type{}>>::func;
    }
};

template <auto Index, auto Storage, auto... Others>
struct make_parameter_ids
{
    using a    = typename make_parameter_ids<Index, Storage>::type;
    using b    = typename make_parameter_ids<Others...>::type;
    using type = decltype(std::tuple_cat(a{}, b{}));
};

template <auto Index, auto Storage>
struct make_parameter_ids<Index, Storage>
{
    using type = std::tuple<Parameter<Index, Storage>>;
};

// template <int index, typename parameter_id_tuple, auto next_parameter_type, auto... other_parameter_types>
// struct make_parameter_specs
// {
//     using a =
//         std::tuple<typename std::tuple_element<index, parameter_id_tuple>::type::template
//         Spec<next_parameter_type>>;
//     using b    = typename make_parameter_specs<index + 1, parameter_id_tuple,
//     other_parameter_types...>::type; using type = decltype(std::tuple_cat(a{}, a{}));
// };

// template <int index, typename parameter_id_tuple, auto next_parameter_type>
// struct make_parameter_specs<index, parameter_id_tuple, next_parameter_type>
// {
//     using a = typename std::tuple_element<index, parameter_id_tuple>::type;
//     using type = std::tuple<a::template Spec<next_parameter_type>>;
// };

template <typename Base, typename Type>
using get_spec = typename Base::template Spec<Type>;

template <typename parameter_id_tuple, typename... other_parameter_types>
struct make_parameter_specs
{
    using types = std::tuple<other_parameter_types...>;

    void test()
    {
        auto testit = [](int i) { return i; };
        types t;
        testit(t);
    }
    // using result_t = boost::mp11::mp_transform<get_spec, parameter_id_tuple, other_parameter_types>;
};

template <auto... parameter_details>
struct next_wrapper_factory
{
    using parameter_ids = typename make_parameter_ids<parameter_details...>::type;

    template <typename... args>
    struct next_wrapper
    {
        using parameters = boost::mp11::mp_transform<get_spec, parameter_ids, std::tuple<args...>>;

        static void func(struct Unit* unit, int samples)
        {

            auto* aug = static_cast<ArrayUGens*>(unit);
            aug->next<parameters>(samples);
        }
    };
};

ParameterType RateToParamType(int rate)
{
    switch (rate)
    {
    case calc_ScalarRate:
        return ArrayIr;
    case calc_DemandRate:
        return ArrayIr;
    case calc_BufRate:
        return ArrayIr;
    case calc_FullRate:
        return ArrayIr;
    }
}

template <typename T, typename... Args>
auto make_rt_alloc(auto* world, Args&&... args)
{
    using result_t = typename std::remove_pointer<T>::type;

    constexpr auto size = sizeof(result_t);
    return new (RTAlloc(world, size)) result_t(std::forward<Args>(args)...);
}

ArrayUGens::ArrayUGens()
{
    const auto numInputs = this->numInputs();

    // @TODO correct size?
    constexpr auto m_phases_size = sizeof(decltype(*m_phases));

    m_phases = make_rt_alloc<kfr::univector<float, 512>>(this->mWorld);
    m_phases->fill(0);

    updateBuffers();
    // updateLastValues();
    resetCalcFunc();

    mCalcFunc(this, 1);
}

void ArrayUGens::resetCalcFunc()
{
    const auto freqRate =
        m_freq->hasBuffer() ? RateToParamType(inRate(FreqBuffer)) : RateToParamType(inRate(FreqValue));
    const auto phaseRate =
        m_phase->hasBuffer() ? RateToParamType(inRate(PhaseBuffer)) : RateToParamType(inRate(PhaseBuffer));
    const auto ampRate =
        m_mul->hasBuffer() ? RateToParamType(inRate(MulBuffer)) : RateToParamType(inRate(MulBuffer));

    using factory = next_wrapper_factory<FreqBuffer, &ArrayUGens::m_freq, PhaseBuffer, &ArrayUGens::m_phase,
                                         MulBuffer, &ArrayUGens::m_mul>;

    auto switch_table = multi_switch<factory::next_wrapper>::make_enum_map();
    mCalcFunc         = switch_table(freqRate, phaseRate, ampRate);
}

// clang-format off
template <typename ParameterSpecs> 
void ArrayUGens::next(int numSamples) {
    if (updateBuffers()) {
        resetCalcFunc();
        return mCalcFunc(this, numSamples);
    }

    switch (numSamples) {
        case 2: return next<2, ChunkSize, ParameterSpecs>(0, 0);
        case 4: return next<4, ChunkSize, ParameterSpecs>(0, 0);
        case 8: return next<8, ChunkSize, ParameterSpecs>(0, 0);
        case 16: return next<16, ChunkSize, ParameterSpecs>(0, 0);
        case 32: return next<32, ChunkSize, ParameterSpecs>(0, 0);
        case 64: return next<64, ChunkSize, ParameterSpecs>(0, 0);
    }
}
// clang-format on

constexpr bool hasData(auto b) { return (b->data != nullptr); }

bool ArrayUGens::updateBuffers()
{
    bool updateNextFunc = false;

    m_freqBufferNum  = this->in0(FreqBuffer);
    m_phaseBufferNum = this->in0(PhaseBuffer);
    m_mulBufferNum   = this->in0(MulBuffer);

    if (auto* freqBuf = findBuf(m_freqBufferNum, mWorld, mParent))
    {
        if (hasData(freqBuf))
        {
            if (!m_freq)
            {
                m_freq         = make_rt_alloc<decltype(m_freq)>(this->mWorld, freqBuf);
                updateNextFunc = true;
            }
            else
            {
                updateNextFunc = updateNextFunc || m_freq->setBuffer(freqBuf);
            }
        }
    }

    if (auto* phaseBuf = findBuf(m_phaseBufferNum, mWorld, mParent))
    {
        if (hasData(phaseBuf))
        {
            if (!m_phase)
            {
                m_phase        = make_rt_alloc<decltype(m_phase)>(this->mWorld, phaseBuf);
                updateNextFunc = true;
            }
            else
            {
                updateNextFunc = updateNextFunc || m_phase->setBuffer(phaseBuf);
            }
        }
    }

    if (auto* mulBuf = findBuf(m_mulBufferNum, mWorld, mParent))
    {
        if (hasData(mulBuf))
        {
            if (!m_mul)
            {
                m_mul          = make_rt_alloc<decltype(m_mul)>(this->mWorld, mulBuf);
                updateNextFunc = true;
            }
            else
            {
                updateNextFunc = updateNextFunc || m_mul->setBuffer(mulBuf);
            }
        }
    }

    m_bufferSize = std::min(m_mul->hasBuffer() ? m_mul->m_buffer->samples : 0,
                            std::min(m_freq->hasBuffer() ? m_freq->m_buffer->samples : 0,
                                     m_phase->hasBuffer() ? m_phase->m_buffer->samples : 0));

    return updateNextFunc;
}

template <typename Tuple>
void advance_x(Tuple const& args_tuple)
{
    std::apply([](auto... args) { (args.advance_x(), ...); }, args_tuple);
}

template <typename... Args>
void advance_y(std::tuple<Args...> const& args_tuple)
{
    std::apply([](auto... args) { (args.advance_y(), ...); }, args_tuple);
}

template <typename V>
auto add(V&& v)
{
    return kfr::hadd(std::forward<V>(v));
}

template <>
auto add<float>(float&& v)
{
    return v;
}

void process_chunk(auto sampleDur, float& out, auto& freqCursor, auto& phaseOffsetCursor, auto& mulCursor,
                   auto& phaseCursor)
{
    __asm__("// next: getting");

    const auto freqs         = freqCursor.get();
    const auto phases        = phaseOffsetCursor.get();
    auto sin                 = mulCursor.get();
    const auto currentPhases = phaseCursor.get();

    __asm__("// next: writing to output");

    out += add(kfr::sinenorm(currentPhases + phases) * sin);

    __asm__("// next: setting phase");
    phaseCursor.set(kfr::fract(currentPhases + (freqs * sampleDur)));
};

auto read(int i) { return i; }

template <typename ParameterSpecT, int chunk_size_x, int chunk_size_y>
constexpr auto makeCursor(auto* self, const int offsetX, const int offsetY)
{
    // @TODO use spec.type to make the right kind of cursor
    return ParameterSpecT::type::storage(self)->template cursor<chunk_size_x, chunk_size_y>(offsetX, offsetY);
}

template <typename ParameterSpecsTuple, int chunk_size_x, int chunk_size_y, size_t... I>
constexpr auto makeCursors(auto* self, const int offsetX, const int offsetY, std::index_sequence<I...>)
{
    return std::make_tuple(
        (makeCursor<std::tuple_element<I, ParameterSpecsTuple>, chunk_size_x, chunk_size_y>(self, offsetX,
                                                                                            offsetY))...);
}

template <int SampleCount, int ChunkSize, typename ParameterSpecs>
void ArrayUGens::next(const int offsetX, const int offsetY)
{
    __asm__("// next: enter");
    float* outF = this->out(0);

    auto out = kfr::make_univector(outF, SampleCount);

    constexpr auto indices = std::make_index_sequence<std::tuple_size<ParameterSpecs>::value>();

    auto param_cursors = makeCursors<ParameterSpecs, ChunkSize, 1>(this, offsetX, offsetY, indices);
    // auto freqCursor        = m_freq->cursor<ChunkSize, 1>(offsetX, offsetY);
    // auto phaseOffsetCursor = m_phase->cursor<ChunkSize, 1>(offsetX, offsetY);
    // auto mulCursor         = m_mul->cursor<ChunkSize, 1>(offsetX, offsetY);

    auto cursors = std::tuple_cat(param_cursors,
                                  std::make_tuple(hold_value<ChunkSize, 1, decltype(*m_phases)&>(*m_phases)));

    const auto chunks = m_bufferSize / ChunkSize;

    for (auto chunk = 0; chunk < chunks; ++chunk)
    {
        for (auto sample = 0; sample < SampleCount; ++sample)
        {
            std::apply([this, &out, &sample](auto&... cursors)
                       { process_chunk(this->sampleDur(), out[sample], cursors...); },
                       cursors);

            advance_y(cursors);
        }

        advance_x(cursors);
    }
}

} // namespace ArrayUGens

PluginLoad(ArrayUGensUGens)
{
    // Plugin magic
    ft = inTable;
    registerUnit<ArrayUGens::ArrayUGens>(ft, "ArrayUGens", true);
}
