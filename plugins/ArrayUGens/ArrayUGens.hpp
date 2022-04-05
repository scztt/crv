// PluginArrayUGens.hpp
// Scott Carver (scott@artificia.org)

#pragma once

#include "SC_PlugIn.hpp"

#include <cstddef>
#include <kfr/base/univector.hpp>
#include <kfr/simd.hpp>

#include <array>
#include <span>

namespace ArrayUGens
{

template <typename T, T Value>
struct constant
{
    using type = T;
    constexpr static auto value{ Value };
};

template <auto Value>
struct constant<decltype(Value), Value>
{
    using type = decltype(Value);
    constexpr static auto value{ Value };
};

template <auto T>
using c = constant<decltype(T), T>;

enum ParameterType
{
    SingleIr = 0,
    ArrayIr,
    SingleKr,
    ArrayKr,
    SingleAr,
    ArrayAr,
    SingleDr,
    ArrayDr
};

enum Arguments
{
    FreqBuffer,
    PhaseBuffer,
    MulBuffer,
    FreqValue,
    PhaseValue,
    MulValue
};

constexpr auto ChunkSize{ 32 };
using ChunkT     = kfr::vec<float, ChunkSize>;
using ValueArray = std::array<ChunkT, 512 / ChunkSize>;

template <int chunk_size_x, int chunk_size_y, typename value_t>
struct constant_value
{
    constant_value(value_t value) : m_value(value) {}

    void advance_x() {}
    void advance_y() {}
    constexpr const value_t& get() { return m_value; }
    constexpr void set(const auto& value) { m_value = value; }

    value_t m_value;
};

template <int size, typename value_t>
auto read(const value_t& storage, const int& offset) 
{
    if constexpr(size == 1) {
        return storage[offset];
    } else {
        return kfr::read<size, true>(&storage[offset]);
    }
}

template <int size, typename value_t>
void write(const value_t* storage, const int& offset, auto value)
{
    if constexpr (size == 1)
    {
        storage[offset] = value;
    }
    else
    {
        const auto* currentValue = &storage[offset];
        return kfr::write<size, true, value_t>(currentValue, value);
    }
}

template <int size, typename value_t, int vector_size>
auto read(const kfr::univector<value_t, vector_size>& storage, const int offset)
{
    if constexpr (size == 1)
    {
        return storage[offset];
    }
    else
    {
        return kfr::get_elements(storage, kfr::cinput, offset, kfr::vec_shape<float, size>());
    }
}

template <int size, typename value_t, auto vector_size>
void write(kfr::univector<value_t, vector_size>& storage, const int offset, auto value)
{
    if constexpr (size == 1)
    {
        storage[offset] = value;
    }
    else
    {
        storage(kfr::coutput, offset, value);
    }
}

template <int chunk_size_x, int chunk_size_y, typename storage_t>
struct hold_value
{
    hold_value(storage_t data) : m_buffer(data) {}

    void advance_x() { m_offset += chunk_size_x; };
    void advance_y(){ /* noop */ };

    constexpr const auto get() { return read<chunk_size_x>(m_buffer, m_offset); }
    constexpr void set(auto value) { write<chunk_size_x>(m_buffer, m_offset, value); }

    int m_offset{ 0 };
    storage_t m_buffer;
};

// x: one sample, many channels
// y: many samples, one channel
template <int size_x, int size_y>
struct BufferParam
{
    BufferParam(const SndBuf* buffer) : m_buffer(buffer) { 
        // @TODO more sizes...
        m_lastValue[0] = kfr::make_univector(buffer->data, size_x);
    }

    // void initialize();
    bool setBuffer(const SndBuf*);
    bool hasBuffer() const { return m_buffer != nullptr; }

    template <int chunk_size_x, int chunk_size_y>
    auto cursor(const int offset_x=0, const int offset_y=0)
    {
        return hold_value<chunk_size_x, chunk_size_y, float*>(m_buffer->data + offset_x + (offset_y * size_x));
    }

    kfr::univector2d<float, size_y, size_x> m_lastValue;
    const SndBuf* m_buffer;
};

template <int Index, auto Storage>
struct Parameter
{
    template <typename ParameterTypeValue>
    struct Spec 
    {
        static constexpr int index{ Index };
        static constexpr auto storage{ std::mem_fn(Storage) };
        static constexpr auto type { ParameterTypeValue::value };
    };
};

template <int Index, auto Storage, typename Type>
using ParameterSpec = typename Parameter<Index, Storage>::template Spec<Type>;

class ArrayUGens : public SCUnit
{
public:
    ArrayUGens();
    ~ArrayUGens();

    template <typename ParameterSpecs>
    void next(int nSamples);
    template <int SampleCount, int ChunkSize, typename ParameterSpecs>
    void next(int offsetX, int offsetY);

    BufferParam<512, 1>* m_freq{};


private:
    void resetCalcFunc();

    bool updateBuffers();
    void updateLastValues();

    // Member variables
    using BufferIndex              = uint32_t;
    constexpr static auto NoBuffer = -1;

    BufferIndex m_freqBufferNum;
    BufferIndex m_phaseBufferNum;
    BufferIndex m_mulBufferNum;

    std::size_t m_bufferSize{ 0 };

    kfr::univector<float, 512>* m_phases {};

    BufferParam<512, 1>* m_phase {};
    BufferParam<512, 1>* m_mul {};

    double m_cpstoinc, m_radtoinc;
    float m_phasein;
};

} // namespace ArrayUGens
