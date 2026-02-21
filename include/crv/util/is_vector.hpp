#include <type_traits>

template <class T>
struct is_vector
{
    static std::false_type test(...);

    template <class B>
    static auto test(B) -> decltype(__builtin_convertvector(std::declval<B>(), B), std::true_type{});

    static constexpr bool value = decltype(test(std::declval<T>()))::value;
};

template <class T>
concept is_vector_v = is_vector<std::remove_cvref_t<T>>::value;
