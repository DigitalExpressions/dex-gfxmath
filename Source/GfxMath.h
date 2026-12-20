/*
 * Copyright 2025 DigitalExpressions Sweden
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

 /*
  * --------------------------
  * VCL2 SIMD wrapper classes.
  * Preprocessor definitions.
  * --------------------------
  * GFXMATH_ALL
  * GFXMATH_VECN
  * GFXMATH_VEC2
  * GFXMATH_VEC3
  * GFXMATH_VEC4
  * GFXMATH_RGBA
  * GFXMATH_ARGB
  * GFXMATH_MAP2D
  * --------------------------
  */

/// @brief Header-only scalar, SIMD, spatial-vector, transform, color, and utility mathematics.
/// @file GfxMath.h
/// @details Enable the required GFXMATH_* macros before inclusion. C++20 and VCL are required.
/// Spatial coordinates and independent SIMD lanes are different dimensions; see each vector class.
/// @see ../docs/gfxmath-api.md
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>

// 4127=conditional expression is constant, 4702=Unreachable code, 4201=anonymous struct
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4127 4702 4201)
#endif

#ifndef forcedinline
#if _MSC_VER
#define forcedinline __forceinline
#else
#define forcedinline inline __attribute__((always_inline))
#endif
#endif

#include <vcl2_xa64.h>

// RGB and RGBA aliases use the corresponding three- and four-component vectors.
#if defined(GFXMATH_RGBA)
#ifndef GFXMATH_VEC3
#define GFXMATH_VEC3
#endif
#ifndef GFXMATH_VEC4
#define GFXMATH_VEC4
#endif
#endif

/// @brief Math types and algorithms over scalar values and native VCL SIMD lanes.
namespace dex
{

    /// @brief Dependent false value for compile-time diagnostics in template branches.
    template <typename> constexpr bool always_false = false;

    // Returns true when every selected lane is set in the mask.
    /// @brief Test whether every lane selected by mask is true.
    /// @param value Native Boolean SIMD mask.
    /// @param mask Bit i selects lane i; an empty selection returns true.
    /// @return False if any selected lane is false; unselected lanes are ignored.
    template <typename Mask> static inline bool horizontal_and(const Mask value, int mask)
    {
        return (to_bits(value) & mask) == mask;
    }

    // Returns true when any selected lane is set in the mask.
    /// @brief Test whether any lane selected by mask is true.
    /// @param value Native Boolean SIMD mask.
    /// @param mask Bit i selects lane i; an empty selection returns false.
    template <typename Mask> static inline bool horizontal_or(const Mask value, int mask)
    {
        return (to_bits(value) & mask) != 0;
    }

#if defined(GFXMATH_VECN) || defined(GFXMATH_ALL)
    // Some sequence code inspired by The Art of C++ / Sequences
    // https://github.com/taocpp/sequences

    /// @brief Compile-time indexing, slicing, transformation, and reduction of integer sequences.
    namespace seq
    {
        namespace impl
        {
            template <size_t, typename T> struct indexed
            {
                using type = T;
            };

            template <typename, typename... Ts> struct indexer;

            template <size_t... Is, typename... Ts>
			struct indexer<std::index_sequence<Is...>, Ts...> : indexed<Is, Ts>... {};
			template <size_t I, typename T>
			indexed<I, T> select(const indexed< I, T >&);
        }

        /// @brief Select the Ith type wrapper from a type pack; I must be a valid zero-based index.
        template <size_t I, typename... Ts>
		using at_index = decltype(impl::select<I>(impl::indexer<std::index_sequence_for<Ts... >, Ts...>()));

		// At index
        /// @brief Select the Ith type itself from a type pack; I must be a valid zero-based index.
		template <size_t I, typename... Ts>
		using at_index_t = typename at_index<I, Ts...>::type;

		// Select
        /// @brief Expose the Ith integer-sequence value as an integral_constant.
		template <std::size_t I, typename T, T... Ns>
		struct select : at_index_t<I, std::integral_constant<T, Ns>...> {};
		template <std::size_t I, typename T, T... Ns>
		struct select<I, std::integer_sequence<T, Ns...>> : select<I, T, Ns...> {};

		namespace impl // First
		{
			template <typename I, typename T, T... Ns>
			struct first;

			template <size_t... Is, typename T, T... Ns>
			struct first<std::index_sequence<Is...>, T, Ns...>
			{
				template <size_t I> using element = seq::select<I, T, Ns...>;
				using type = std::integer_sequence<T, element<Is>::value...>;
			};
		}
        /// @brief Build the first I sequence elements; I must not exceed the input length.
		template <size_t I, typename T, T... Ns>
		struct first : impl::first<std::make_index_sequence<I>, T, Ns...> {};
		template <size_t I, typename T, T... Ns>
		struct first <I, std::integer_sequence<T, Ns...>> : first <I, T, Ns...> {};

		// Get the I first elements of a sequence
        /// @brief Type alias for the first I elements of an integer sequence.
		template <size_t I, typename T, T... Ns>
		using first_t = typename first<I, T, Ns...>::type;

		namespace impl // Concatenate
		{
			template <typename T>
			struct wrap_concat {};

			template <typename TA, TA... As, typename TB, TB... Bs>
			constexpr auto operator+(std::integer_sequence<TA, As...>, wrap_concat<std::integer_sequence<TB, Bs...>>) noexcept
			{
				return std::integer_sequence<typename std::common_type<TA, TB>::type, As..., Bs...>();
			}

			template <typename T, typename... Ts>
			constexpr auto concat() noexcept
			{
				return (T() + ... + wrap_concat<Ts>());
			}

			template <typename... Ts>
			struct concatenate
			{
				using type = decltype(concat<Ts...>());
			};
		}

		// Concatenate two sequences
        /// @brief Concatenate integer sequences into one sequence, using their common integer type.
		template <typename... Ts>
		using concatenate_t = typename impl::concatenate<Ts...>::type;

		namespace impl // Modify
		{
            template <size_t F(size_t), typename Seq> struct modify;
            template <size_t F(size_t), size_t... Ints> struct modify<F, std::index_sequence<Ints...>>
            {
                using type = std::index_sequence<F(Ints)...>;
            };
        }

        // Modify the sequence by applying a constexpr function F on every element of the sequence
        /// @brief Apply compile-time function F to every element of an index sequence.
        template <size_t F(size_t), typename Seq> using modify_t = typename impl::modify<F, Seq>::type;

        namespace impl // Sum
        {
            template <typename T, T... Ns> struct sum : std::integral_constant<T, (T(0) + ... + Ns)>
            {
            };
            template <typename T, T... Ns> struct sum<std::integer_sequence<T, Ns...>> : sum<T, Ns...>
            {
            };
        }

        // Sum elements of a sequence
        /// @brief Sum an integer pack or integer sequence; an empty sequence sums to zero.
        template <typename T, T... Ns> constexpr auto sum_v = impl::sum<T, Ns...>::value;

        namespace impl // Partial sum
        {
			template <size_t, typename S, typename = std::make_index_sequence<S::size()>>
			struct partial_sum;
			template <size_t I, typename T, T... Ns, size_t... Is>
			struct partial_sum<I, std::integer_sequence<T, Ns...>, std::index_sequence<Is...>> :
				sum<T, ((Is < I) ? Ns : 0)...>
			{
				static_assert(I <= sizeof...(Is), "seq::partial_sum<I, S>: I is out of range");
			};

		}
        /// @brief Expose the sum of the first I integer-sequence elements.
		template <size_t I, typename T, T... Ns>
		struct partial_sum;
		template <size_t I, typename T, T... Ns>
		struct partial_sum<I, std::integer_sequence<T, Ns...>> : impl::partial_sum<I, std::integer_sequence<T, Ns...>> {};

		// Partially sum all elements up to I
        /// @brief Value of the sum of the first I integer-sequence elements.
		template <size_t I, typename Seq>
		constexpr auto partial_sum_v = partial_sum<I, Seq>::value;

		namespace impl
		{
			template <typename Seq>
			struct seq_to_array;
			template <size_t... Ints>
			struct seq_to_array<std::index_sequence<Ints...>>
			{
				static constexpr auto ar = std::array<size_t, sizeof...(Ints)>{ Ints... };
			};
		}
        /// @brief Materialize an index sequence as a constexpr std::array of size_t values.
		template <typename Seq>
		constexpr auto seqToArray = impl::seq_to_array<Seq>::ar;
    }

    /// @brief Extract the first type from a nonempty template type pack.
    template <typename First, typename... Tail>
	struct FirstType { using type = First; };
    /// @brief Alias for the first type in a nonempty template type pack.
	template <typename First, typename... Tail>
	using FirstType_t = typename FirstType<First, Tail...>::type;
#endif //GFXMATH_VECN

    /// @brief Euler's number rounded to scalar type T.
	template <typename T = float> constexpr auto E = T(2.71828182845904523536);
    /// @brief One quarter turn in radians, pi / 2, rounded to T.
	template <typename T = float> constexpr auto HalfPi = T(1.57079632679489661923);
    /// @brief One half turn in radians, rounded to T.
	template <typename T = float> constexpr auto Pi = T(3.14159265358979323846);
    /// @brief One full turn in radians, rounded to T.
	template <typename T = float> constexpr auto TwoPi = T(6.28318530717958647692);
    /// @brief Two full turns in radians, rounded to T.
	template <typename T = float> constexpr auto FourPi = T(12.56637061435917295385);
    /// @brief Reciprocal of pi rounded to T.
	template <typename T = float> constexpr auto InvPi = T(0.31830988618379067154);
    /// @brief Reciprocal of two pi rounded to T.
	template <typename T = float> constexpr auto InvTwoPi = T(0.15915494309189533577);
    /// @brief Reciprocal of four pi rounded to T.
	template <typename T = float> constexpr auto InvFourPi = T(0.07957747154594766788);
    /// @brief Square root of pi rounded to T.
	template <typename T = float> constexpr auto SqrtPi = T(1.77245385090551602793);
    /// @brief Reciprocal square root of pi rounded to T.
	template <typename T = float> constexpr auto InvSqrtPi = T(0.56418958354775628695);
    /// @brief Square root of two rounded to T.
	template <typename T = float> constexpr auto SqrtTwo = T(1.41421356237309504880);
    /// @brief Reciprocal square root of two rounded to T.
	template <typename T = float> constexpr auto InvSqrtTwo = T(0.70710678118654752440);
    /// @brief Square root of two pi rounded to T.
	template <typename T = float> constexpr auto SqrtTwoPi = T(2.50662827463100050242);
    /// @brief Reciprocal square root of two pi rounded to T.
	template <typename T = float> constexpr auto InvSqrtTwoPi = T(0.39894228040143267794);
    /// @brief Square root of three rounded to T.
	template <typename T = float> constexpr auto SqrtThree = T(1.73205080756887729353);
    /// @brief Reciprocal square root of three rounded to T.
	template <typename T = float> constexpr auto InvSqrtThree = T(0.57735026918962576451);
    /// @brief Positive infinity for scalar type T, when supported by numeric_limits.
	template <typename T = float> constexpr auto Infinity = std::numeric_limits<T>::infinity();
    /// @brief Smallest positive normal value for floating T; this is not the most negative value.
	template <typename T = float> constexpr auto Min = std::numeric_limits<T>::min();
    /// @brief Largest finite representable value for scalar type T.
	template <typename T = float> constexpr auto Max = std::numeric_limits<T>::max();
    /// @brief Difference between one and the next representable value for scalar type T.
	template <typename T = float> constexpr auto Epsilon = std::numeric_limits<T>::epsilon();

    /// @brief Native VCL Vec4f storage for 4 independent scalar lanes; not a spatial vector.
	using float4 = Vec4f;
    /// @brief Native VCL Vec8f storage for 8 independent scalar lanes; not a spatial vector.
	using float8 = Vec8f;
    /// @brief Native VCL Vec16f storage for 16 independent scalar lanes; not a spatial vector.
	using float16 = Vec16f;
    /// @brief Native VCL Vec2d storage for 2 independent scalar lanes; not a spatial vector.
	using double2 = Vec2d;
    /// @brief Native VCL Vec4d storage for 4 independent scalar lanes; not a spatial vector.
	using double4 = Vec4d;
    /// @brief Native VCL Vec8d storage for 8 independent scalar lanes; not a spatial vector.
	using double8 = Vec8d;

    /// @brief Select float or a native float SIMD type by supported lane count; unsupported widths resolve to void.
	template <int Size> struct Float { using type = void; };
	template <> struct Float<1> { using type = float; };
	template <> struct Float<4> { using type = float4; };
	template <> struct Float<8> { using type = float8; };
	template <> struct Float<16> { using type = float16; };
    /// @brief Resolved float/native float type for the selected lane count.
	template <int Size> using Float_t = typename Float<Size>::type;

    /// @brief Select double or a native double SIMD type by supported lane count; unsupported widths resolve to void.
	template <int Size> struct Double { using type = void; };
	template <> struct Double<1> { using type = double; };
    template <> struct Double<2>
    {
        using type = double2;
    };
    template <> struct Double<4> { using type = double4; };
	template <> struct Double<8> { using type = double8; };
    /// @brief Resolved double/native double type for the selected lane count.
	template <int Size> using Double_t = typename Double<Size>::type;

    /// @brief Select scalar/native storage for T and a lane count; native input types retain their existing width.
	template <typename T, int Size> struct Vector { using type = void; };
	template <int Size> struct Vector<float, Size> { using type = Float_t<Size>; };
	template <int Size> struct Vector<double, Size> { using type = Double_t<Size>; };
	template <int Size> struct Vector<Vec4f, Size> { using type = Vec4f; };
    template <int Size> struct Vector<Vec8f, Size>
    {
        using type = Vec8f;
    };
    template <int Size> struct Vector<Vec16f, Size>
    {
        using type = Vec16f;
    };
    template <int Size> struct Vector<Vec2d, Size>
    {
        using type = Vec2d;
    };
    template <int Size> struct Vector<Vec4d, Size>
    {
        using type = Vec4d;
    };
    template <int Size> struct Vector<Vec8d, Size>
    {
        using type = Vec8d;
    };
    /// @brief Resolved scalar or native storage type for T and Size.
    template <typename T, int Size> using Vector_t = typename Vector<T, Size>::type;

    /// @brief Map a VCL element-type code to its scalar C++ element type.
	template <int ElementType> struct ScalarElement { using type = void; };
	template <> struct ScalarElement<2> { using type = bool; };
	template <> struct ScalarElement<3> { using type = bool; };
	template <> struct ScalarElement<4> { using type = int8_t; };
	template <> struct ScalarElement<5> { using type = uint8_t; };
	template <> struct ScalarElement<6> { using type = int16_t; };
	template <> struct ScalarElement<7> { using type = uint16_t; };
	template <> struct ScalarElement<8> { using type = int32_t; };
	template <> struct ScalarElement<9> { using type = uint32_t; };
	template <> struct ScalarElement<10> { using type = int64_t; };
	template <> struct ScalarElement<11> { using type = uint64_t; };
	template <> struct ScalarElement<16> { using type = float; };
	template <> struct ScalarElement<17> { using type = double; };
    /// @brief Scalar element type corresponding to a VCL type element code.
	template <typename T> using ScalarElement_t = typename ScalarElement<T::elementtype()>::type;

    /// @brief Resolve the underlying scalar element type of arithmetic, native, or supported spatial types.
	template <typename T> struct Scalar { using type = ScalarElement_t<T>; };
	template <> struct Scalar<bool> { using type = bool; };
	template <> struct Scalar<int8_t> { using type = int8_t; };
	template <> struct Scalar<uint8_t> { using type = uint8_t; };
	template <> struct Scalar<int16_t> { using type = int16_t; };
	template <> struct Scalar<uint16_t> { using type = uint16_t; };
	template <> struct Scalar<int32_t> { using type = int32_t; };
	template <> struct Scalar<uint32_t> { using type = uint32_t; };
	template <> struct Scalar<int64_t> { using type = int64_t; };
	template <> struct Scalar<uint64_t> { using type = uint64_t; };
	template <> struct Scalar<float> { using type = float; };
	template <> struct Scalar<double> { using type = double; };
    /// @brief Underlying arithmetic scalar element of a scalar, native, or supported spatial type.
	template <typename T> using Scalar_t = typename Scalar<T>::type;

    /// @brief Map scalar/native types to the associated signed integer representation.
	template <typename T> struct IntVector { using type = void; };
	template <> struct IntVector<float> { using type = int32_t; };
	template <> struct IntVector<double> { using type = int64_t; };
	template <> struct IntVector<Vec4f> { using type = Vec4i; };
	template <> struct IntVector<Vec8f> { using type = Vec8i; };
    template <> struct IntVector<Vec16f>
    {
        using type = Vec16i;
    };
    template <> struct IntVector<Vec2d> { using type = Vec2q; };
	template <> struct IntVector<Vec4d> { using type = Vec4q; };
    template <> struct IntVector<Vec8d>
    {
        using type = Vec8q;
    };
    template <> struct IntVector<Vec4fb> { using type = int32_t; };
	template <> struct IntVector<Vec8fb> { using type = int32_t; };
    template <> struct IntVector<Vec16fb>
    {
        using type = int32_t;
    };
    template <> struct IntVector<Vec2db> { using type = int64_t; };
// Compact AVX512 masks share the float mask specializations above.
#if VCL_ARCH_ARM64 || INSTRSET < 10
    template <> struct IntVector<Vec4db>
    {
        using type = int64_t;
    };
    template <> struct IntVector<Vec8db>
    {
        using type = int64_t;
    };
#endif
    /// @brief Signed integer representation associated with T.
    template <typename T> using IntType = typename IntVector<T>::type;

    /// @brief Map scalar/native floating types to unsigned integer types with corresponding lane widths.
    template <typename T> struct UIntVector
    {
        using type = void;
    };
    template <> struct UIntVector<float>
    {
        using type = uint32_t;
    };
    template <> struct UIntVector<double>
    {
        using type = uint64_t;
    };
    template <> struct UIntVector<Vec4f>
    {
        using type = Vec4ui;
    };
    template <> struct UIntVector<Vec8f>
    {
        using type = Vec8ui;
    };
    template <> struct UIntVector<Vec16f>
    {
        using type = Vec16ui;
    };
    template <> struct UIntVector<Vec2d>
    {
        using type = Vec2uq;
    };
    template <> struct UIntVector<Vec4d>
    {
        using type = Vec4uq;
    };
    template <> struct UIntVector<Vec8d>
    {
        using type = Vec8uq;
    };
    /// @brief Unsigned integer representation associated with T.
    template <typename T> using UIntType = typename UIntVector<T>::type;

    /// @brief Map supported integer storage types to corresponding native floating-point storage.
    template <typename T> struct FloatVector { using type = void; };
	template <> struct FloatVector<uint32_t> { using type = float; };
	template <> struct FloatVector<uint64_t> { using type = double; };
	template <> struct FloatVector<Vec4i> { using type = Vec4f; };
	template <> struct FloatVector<Vec8i> { using type = Vec8f; };
    template <> struct FloatVector<Vec16i>
    {
        using type = Vec16f;
    };
    template <> struct FloatVector<Vec2q> { using type = Vec2d; };
	template <> struct FloatVector<Vec4q> { using type = Vec4d; };
    template <> struct FloatVector<Vec8q>
    {
        using type = Vec8d;
    };
    template <> struct FloatVector<Vec4ui> { using type = Vec4f; };
	template <> struct FloatVector<Vec8ui> { using type = Vec8f; };
    template <> struct FloatVector<Vec16ui>
    {
        using type = Vec16f;
    };
    template <> struct FloatVector<Vec2uq> { using type = Vec2d; };
	template <> struct FloatVector<Vec4uq> { using type = Vec4d; };
    template <> struct FloatVector<Vec8uq>
    {
        using type = Vec8d;
    };
    /// @brief Floating-point native representation associated with supported integer storage T.
    template <typename T> using FloatType = typename FloatVector<T>::type;

    /// @brief Map a native value type to its Boolean mask and per-lane unsigned storage pointer type.
	template <typename T> struct BoolVector { using type = void; using ARRAY = void; };
	template <> struct BoolVector<float> { using type = bool; using ARRAY = bool*; };
	template <> struct BoolVector<double> { using type = bool; using ARRAY = bool*; };
	template <> struct BoolVector<Vec16c> { using type = Vec16cb; using ARRAY = uint8_t*; };
	template <> struct BoolVector<Vec16uc> { using type = Vec16cb; using ARRAY = uint8_t*; };
	template <> struct BoolVector<Vec8s> { using type = Vec8sb; using ARRAY = uint16_t*; };
	template <> struct BoolVector<Vec8us> { using type = Vec8sb; using ARRAY = uint16_t*; };
	template <> struct BoolVector<Vec4i> { using type = Vec4ib; using ARRAY = uint32_t*; };
	template <> struct BoolVector<Vec4ui> { using type = Vec4ib; using ARRAY = uint32_t*; };
	template <> struct BoolVector<Vec2q> { using type = Vec2qb; using ARRAY = uint64_t*; };
	template <> struct BoolVector<Vec2uq> { using type = Vec2qb; using ARRAY = uint64_t*; };
	template <> struct BoolVector<Vec32c> { using type = Vec32cb; using ARRAY = uint8_t*; };
	template <> struct BoolVector<Vec32uc> { using type = Vec32cb; using ARRAY = uint8_t*; };
	template <> struct BoolVector<Vec16s> { using type = Vec16sb; using ARRAY = uint16_t*; };
	template <> struct BoolVector<Vec16us> { using type = Vec16sb; using ARRAY = uint16_t*; };
	template <> struct BoolVector<Vec8i> { using type = Vec8ib; using ARRAY = uint32_t*; };
	template <> struct BoolVector<Vec8ui> { using type = Vec8ib; using ARRAY = uint32_t*; };
	template <> struct BoolVector<Vec4q> { using type = Vec4qb; using ARRAY = uint64_t*; };
	template <> struct BoolVector<Vec4uq> { using type = Vec4qb; using ARRAY = uint64_t*; };
	template <> struct BoolVector<Vec64c> { using type = Vec64cb; using ARRAY = uint8_t*; };
	template <> struct BoolVector<Vec64uc> { using type = Vec64cb; using ARRAY = uint8_t*; };
	template <> struct BoolVector<Vec32s> { using type = Vec32sb; using ARRAY = uint16_t*; };
	template <> struct BoolVector<Vec32us> { using type = Vec32sb; using ARRAY = uint16_t*; };
	template <> struct BoolVector<Vec16i> { using type = Vec16ib; using ARRAY = uint32_t*; };
	template <> struct BoolVector<Vec16ui> { using type = Vec16ib; using ARRAY = uint32_t*; };
	template <> struct BoolVector<Vec8q> { using type = Vec8qb; using ARRAY = uint64_t*; };
	template <> struct BoolVector<Vec8uq> { using type = Vec8qb; using ARRAY = uint64_t*; };
	template <> struct BoolVector<Vec4f> { using type = Vec4fb; using ARRAY = uint32_t*; };
	template <> struct BoolVector<Vec2d> { using type = Vec2db; using ARRAY = uint64_t*; };
	template <> struct BoolVector<Vec8f> { using type = Vec8fb; using ARRAY = uint32_t*; };
	template <> struct BoolVector<Vec4d> { using type = Vec4db; using ARRAY = uint64_t*; };
	template <> struct BoolVector<Vec16f> { using type = Vec16fb; using ARRAY = uint32_t*; };
	template <> struct BoolVector<Vec8d> { using type = Vec8db; using ARRAY = uint64_t*; };
	template <> struct BoolVector<Vec4fb> { using type = Vec4ib; using ARRAY = uint32_t*; };
	template <> struct BoolVector<Vec2db> { using type = Vec2qb; using ARRAY = uint64_t*; };
	template <> struct BoolVector<Vec8fb> { using type = Vec8ib; using ARRAY = uint32_t*; };
    template <> struct BoolVector<Vec16fb>
    {
        using type = Vec16ib;
        using ARRAY = uint32_t*;
    };
// Compact AVX512 masks share the float mask specializations above.
#if VCL_ARCH_ARM64 || INSTRSET < 10
    template <> struct BoolVector<Vec4db>
    {
        using type = Vec4qb;
        using ARRAY = uint64_t*;
    };
    template <> struct BoolVector<Vec8db>
    {
        using type = Vec8qb;
        using ARRAY = uint64_t*;
    };
#endif
    /// @brief Boolean comparison-mask type associated with T.
    template <typename T> using BoolType = typename BoolVector<T>::type;
    /// @brief Pointer type for per-lane mask storage; this alias does not allocate or own an array.
    template <typename T> using BoolArray = typename BoolVector<T>::ARRAY;

    /// @brief Boolean mask associated with the selected supported float lane count.
    template <int Size> using Bool_t = BoolType<Float_t<Size>>;

    /// @brief Report the native lane count, or one for supported scalar values; member name is elements.
    template <typename T> struct NumElements
    {
        static constexpr size_t elements = T::size();
    };
    template <> struct NumElements<float>
    {
        static constexpr size_t elements = 1;
    };
    template <> struct NumElements<double>
    {
        static constexpr size_t elements = 1;
    };
    template <> struct NumElements<bool>
    {
        static constexpr size_t elements = 1;
    };
    /// @brief Number of native lanes in T; supported scalar types have one lane.
    template <typename T>
	constexpr size_t elements_v = NumElements<T>::elements;

	// ----------------------------------------------------------------------------

    /// @brief Return a when condition is true, otherwise b; scalar arithmetic selection.
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0> static forcedinline T select(bool condition, T a, T b)
    {
        return condition ? a : b;
    }

    /// @brief Double scalar selection: return a when condition is true, otherwise b.
    static forcedinline double selectd(bool condition, double a, double b)
    {
        return select(condition, a, b);
    }

    /// @brief Return the minimum of the supplied values, independently in each native SIMD lane.
    template <typename T> constexpr forcedinline T min(T a, T b)
    {
        if constexpr (std::is_arithmetic_v<T>)
        {
            return std::min(a, b);
        }
        else
        {
            return select(b < a, b, a);
        }
    }
    /// @brief Return the minimum of the supplied values, independently in each native SIMD lane.
    template <typename T> constexpr forcedinline T min(T a, T b, T c)
    {
        return min(a, min(b, c));
    }
    /// @brief Return the minimum of the supplied values, independently in each native SIMD lane.
    template <typename T> constexpr forcedinline T min(T a, T b, T c, T d)
    {
        return min(a, min(b, c, d));
    }
    /// @brief Return the maximum of the supplied values, independently in each native SIMD lane.
    template <typename T> constexpr forcedinline T max(T a, T b)
    {
        if constexpr (std::is_arithmetic_v<T>)
        {
            return std::max(a, b);
        }
        else
        {
            return select(a < b, b, a);
        }
    }
    /// @brief Return the maximum of the supplied values, independently in each native SIMD lane.
    template <typename T> constexpr forcedinline T max(T a, T b, T c)
    {
        return max(a, max(b, c));
    }
    /// @brief Return the maximum of the supplied values, independently in each native SIMD lane.
    template <typename T> constexpr forcedinline T max(T a, T b, T c, T d)
    {
        return max(a, max(b, c, d));
    }

    /// @brief Clamp each value or native lane to the inclusive interval [lo, hi].
    /// @pre lo <= hi in every participating lane.
    template <typename T> constexpr forcedinline T clamp(T value, T lo, T hi)
    {
        return max(lo, min(hi, value));
    }
    namespace detail
    {
        template <typename T> struct Vec3Saturate
        {
            static constexpr bool use = false;
        };
        template <typename T> struct Vec4Saturate
        {
            static constexpr bool use = false;
        };
    }

    /// @brief Clamp each value or native lane to the inclusive interval [0, 1].
    template <typename T> constexpr forcedinline T saturate(T v)
    {
        if constexpr (detail::Vec3Saturate<T>::use)
        {
            if (!std::is_constant_evaluated())
                return detail::Vec3Saturate<T>::apply(v);
            return clamp(v, T(0), T(1));
        }
        else if constexpr (detail::Vec4Saturate<T>::use)
            return detail::Vec4Saturate<T>::apply(v);
        else
            return clamp(v, T(0), T(1));
    }
    /// @brief Remove the fractional part by rounding toward zero, independently in each native lane.
    template <typename T> constexpr forcedinline T trunc(T a)
    {
        if constexpr (std::is_arithmetic_v<T>)
        {
            return std::trunc(a);
        }
        else
        {
            return truncate(a);
        }
    }
    /// @brief Return a - trunc(a), retaining a negative fractional part for negative nonintegral inputs.
    template <typename T> constexpr forcedinline T fract(T a)
    {
        return a - trunc(a);
    }
    namespace detail
    {
        template <typename T> struct Vec3Remainder
        {
            static constexpr bool use = false;
        };
    }

    /// @brief Return a - N * trunc(a / N), a truncating rather than floor-based remainder.
    /// @pre N is nonzero and intermediate arithmetic remains representable.
    template <typename T> constexpr forcedinline T mod(T a, T N)
    {
        if constexpr (detail::Vec3Remainder<T>::use)
            return detail::Vec3Remainder<T>::mod(a, N);
        else
            return a - N * trunc(a / N);
    }
    /// @brief Return floor(i / align) * align with signed integer quotient correction.
    /// @pre align is nonzero and the quotient/product are representable.
    template <typename T> constexpr forcedinline T roundDownAligned(T i, T align)
    {
        if constexpr (std::is_integral_v<T>)
        {
            T quotient = i / align;
            const T remainder = i % align;

            if (remainder != 0 && (remainder < 0) != (align < 0))
            {
                --quotient;
            }

            return quotient * align;
        }
        else
        {
            return floor(i / align) * align;
        }
    }
    /// @brief Return ceil(i / align) * align with signed integer quotient correction.
    /// @pre align is nonzero and the quotient/product are representable.
    template <typename T> constexpr forcedinline T roundUpAligned(T i, T align)
    {
        if constexpr (std::is_integral_v<T>)
        {
            T quotient = i / align;
            const T remainder = i % align;

            if (remainder != 0 && (remainder < 0) == (align < 0))
            {
                ++quotient;
            }

            return quotient * align;
        }
        else
        {
            return ceil(i / align) * align;
        }
    }
    namespace detail
    {
        template <typename T> struct Vec3Blend
        {
            template <typename L> static constexpr bool use_lerp = false;
            static constexpr bool use_mix = false;
        };
        template <typename T> struct Vec4Blend
        {
            template <typename L> static constexpr bool use_lerp = false;
            static constexpr bool use_mix = false;
        };
    }

    /// @brief Return a + t * (b - a); interpolation also permits extrapolation outside [0, 1].
    template <typename T, typename L> constexpr forcedinline T lerp(T a, T b, L t) noexcept
    {
        if constexpr (detail::Vec3Blend<T>::template use_lerp<L>)
            return detail::Vec3Blend<T>::lerp(a, b, t);
        else if constexpr (detail::Vec4Blend<T>::template use_lerp<L>)
            return detail::Vec4Blend<T>::lerp(a, b, t);
        else
            return a + t * (b - a);
    }
    /// @brief Return cubic smoothstep after mapping t from [a, b] into [0, 1].
    /// @pre a and b differ in every participating lane.
    template <typename T, typename L> constexpr forcedinline T smoothstep(T a, T b, L t) noexcept
    {
        auto k = clamp<T>((t - a) / (b - a), 0, 1);
        return k * k * (3 - 2 * k);
    }
    /// @brief Linearly blend a and b using mix as the weight of b; the weight is not clamped.
    template <typename T> constexpr forcedinline T mix(T a, T b, T mix) noexcept
    {
        if constexpr (detail::Vec3Blend<T>::use_mix)
            return detail::Vec3Blend<T>::mix(a, b, mix);
        else if constexpr (detail::Vec4Blend<T>::use_mix)
            return detail::Vec4Blend<T>::mix(a, b, mix);
        else
            return b * mix + a * (1.0f - mix);
    }
    /// @brief Sum the lanes of a native SIMD value; a scalar input is returned unchanged.
    template <typename T> constexpr forcedinline auto hadd(T v)
    {
        if constexpr (std::is_arithmetic_v<T>)
        {
            return v;
        }
        else
        {
            return horizontal_add(v);
        }
    }
    namespace detail
    {
        template <typename T> struct Vec4Dot
        {
            static constexpr bool use = false;
        };
    }

    /// @brief Multiply scalar/native inputs and sum the native lanes into one scalar result.
    template <typename T> constexpr forcedinline auto dot(T a, T b)
    {
        if constexpr (detail::Vec4Dot<T>::use)
            return detail::Vec4Dot<T>::apply(a, b);
        else
            return hadd(a * b);
    }

    /// @brief Copy selected source array elements to destination while preserving unselected elements.
    /// @param mask Boolean scalar or native lane mask.
    /// @param src Scalar value or readable array/pointer with at least the mask lane count.
    /// @param dest Scalar destination or writable indexable storage with at least the mask lane count.
    template <typename B, typename S, typename D> static forcedinline void copyArrayMasked(B mask, const S src, D& dest)
    {
        if constexpr (elements_v<B> == 1)
        {
            if (mask)
            {
                dest = src;
            }
        }
        else
        {
            for (size_t index = 0; index < elements_v<B>; ++index)
            {
                if (mask.extract(static_cast<int>(index)))
                {
                    dest[index] = src[index];
                }
            }
        }
    }

    /// @brief Write the same source value into each selected destination array element.
    /// @param mask Boolean scalar or native lane mask.
    /// @param src Value to copy.
    /// @param dest Scalar destination or writable indexable storage with at least the mask lane count.
    template <typename B, typename S, typename D> static forcedinline void copyValueMasked(B mask, const S src, D& dest)
    {
        if constexpr (elements_v<B> == 1)
        {
            if (mask)
            {
                dest = src;
            }
        }
        else
        {
            for (size_t index = 0; index < elements_v<B>; ++index)
            {
                if (mask.extract(static_cast<int>(index)))
                {
                    dest[index] = src;
                }
            }
        }
    }

    /// @brief Approximate the angle of (x, y) in radians, independently in each native lane.
    /// @param y Vertical coordinate; parameter order matches atan2.
    /// @param x Horizontal coordinate.
    /// @note A small absolute-y bias avoids a zero denominator; this is not an IEEE atan2 contract.
    template <typename T> forcedinline T fast_atan2(T y, T x)
    {
        auto abs_y = abs(y) + 1e-10f; // kludge to prevent 0/0 condition
        auto xay = x + abs_y;
        auto ayx = abs_y - x;
        T r = select(x < 0, xay / ayx, -ayx / xay);
        T angle = select(x < 0, T(Pi<Scalar_t<T>> * 0.75f), T(Pi<Scalar_t<T>> * 0.25f)) +
                  (0.1963f * r * r - 0.9817f) * r;
        return select(y < 0, -angle, angle); // negate if in quad III or IV
    }

    /// @brief Approximate arcsine in radians for scalar or native floating-point inputs.
    /// @pre Every x lies in [-1, 1].
    template <typename T> forcedinline T fast_asin(T x)
    {
        static constexpr Scalar_t<T> k1 = -0.0187293f;
        static constexpr Scalar_t<T> k2 = 0.0742610f;
        static constexpr Scalar_t<T> k3 = -0.2121144f;
        static constexpr Scalar_t<T> k4 = 1.5707288f;

        auto negate = x < 0;
        T ret = k1;
        x = abs(x);
        ret *= x;
        ret += k2;
        ret *= x;
        ret += k3;
        ret *= x;
        ret += k4;
        ret = Pi<Scalar_t<T>> * Scalar_t<T>(0.5) - sqrt(1 - x) * ret;

        if constexpr (std::is_floating_point_v<T>)
        {
            return ret * T(1 - 2 * (int)negate);
        }
        else
        {
            return select(negate, -ret, ret);
        }
    }

    /// @brief Approximate arccosine in radians for scalar or native floating-point inputs.
    /// @pre Every x lies in [-1, 1].
    template <typename T> forcedinline T fast_acos(T x)
    {
        static constexpr Scalar_t<T> k1 = -0.0187293f;
        static constexpr Scalar_t<T> k2 = 0.0742610f;
        static constexpr Scalar_t<T> k3 = -0.2121144f;
        static constexpr Scalar_t<T> k4 = 1.5707288f;

        auto negate = x < 0.0f;
        T ret = k1;
        x = abs(x);
        ret *= x;
        ret += k2;
        ret *= x;
        ret += k3;
        ret *= x;
        ret += k4;
        ret *= sqrt(1 - x);

        if constexpr (std::is_floating_point_v<T>)
        {
            return T(negate) * (Pi<T> - 2 * ret) + ret;
        }
        else
        {
            return select(negate, Pi<Scalar_t<T>> - ret, ret);
        }
    }

    /// @brief Advance the seed and return deterministic floating draws in [0, 1).
    /// @param[in,out] seed Valid pointer to the 32-bit recurrence state; zero remains a degenerate sequence.
    /// @note Native lanes consume consecutive draws. Double output retains float resolution; not cryptographic.
    template <typename T> forcedinline T fast_rand(int* seed)
    {
        if constexpr (std::is_same_v<T, float>)
        {
            uint32_t state = std::bit_cast<uint32_t>(*seed);
            state *= UINT32_C(16807);
            *seed = std::bit_cast<int>(state);
            return std::bit_cast<float>((state >> 9) | UINT32_C(0x3f800000)) - 1.0f;
        }
        else if constexpr (std::is_same_v<T, double>)
        {
            return static_cast<double>(fast_rand<float>(seed));
        }
        else
        {
            std::array<Scalar_t<T>, elements_v<T>> values{};

            for (auto& value : values)
            {
                value = fast_rand<Scalar_t<T>>(seed);
            }

            T result;
            result.load(values.data());
            return result;
        }
    }

    /// @brief Advance the seed and return deterministic centered floating draws in [-1, 1).
    /// @param[in,out] seed Valid pointer to the 32-bit recurrence state.
    template <typename T> forcedinline T fast_randc(int* seed)
    {
        return fast_rand<T>(seed) * T(2) - T(1);
    }

    /// @brief Approximate 1 / sqrt(number) using a bit estimate and up to three Newton refinements.
    /// @tparam Iterations Number of refinements; zero skips refinement and values above three are capped.
    /// @pre Positive finite normal inputs within the qualified approximation domain.
    /// @note Packed inputs apply the scalar algorithm independently to each lane; no conservative bound is promised.
    template <typename T, int Iterations = 1> forcedinline T approx_rsqrt(T number)
    {
        if constexpr (std::is_floating_point_v<T>)
        {
            T estimate;

            if constexpr (std::is_same_v<T, float>)
            {
                const uint32_t bits = UINT32_C(0x5f3759df) - (std::bit_cast<uint32_t>(number) >> 1);
                estimate = std::bit_cast<float>(bits);
            }
            else
            {
                const uint64_t bits = UINT64_C(0x5fe6eb50c7b537a9) - (std::bit_cast<uint64_t>(number) >> 1);
                estimate = std::bit_cast<double>(bits);
            }

            const T half = number * T(0.5);

            for (int iteration = 0; iteration < std::min(Iterations, 3); ++iteration)
            {
                estimate *= T(1.5) - half * estimate * estimate;
            }

            return estimate;
        }
        else
        {
            std::array<Scalar_t<T>, elements_v<T>> values{};
            number.store(values.data());

            for (auto& value : values)
            {
                value = approx_rsqrt<Scalar_t<T>, Iterations>(value);
            }

            T result;
            result.load(values.data());
            return result;
        }
    }

    /// @brief Return number * approx_rsqrt(number) with the selected refinement count.
    /// @pre Positive finite normal inputs within the qualified approximation domain; zero is separately supported.
    template <typename T, int Iterations = 1> forcedinline T approx_sqrt(T number)
    {
        return approx_rsqrt<T, Iterations>(number) * number;
    }

    /// @brief Shuffle a random-access range in place using the fast seeded recurrence.
    /// @param first Beginning of the valid range.
    /// @param last One past the last element.
    /// @param[in,out] seed Valid recurrence-state pointer; draws update it.
    /// @note A zero seed is degenerate; this is not a cryptographic or distribution-quality guarantee.
    template <class RandomIt> static void fast_shuffle(RandomIt first, RandomIt last, int* seed)
    {
        const auto count = last - first;

        if (count <= 1)
        {
            return;
        }

        using std::swap;

        for (auto index = count - 1; index > 0; --index)
        {
            const auto other = static_cast<decltype(count)>(fast_rand<float>(seed) * (index + 1));
            swap(first[index], first[other]);
        }
    }

    /// @brief Shuffle each consecutive partition independently, including a partial final partition.
    /// @param psize Partition length; values at most one instead shuffle the whole range.
    /// @param[in,out] seed Valid recurrence-state pointer; draws update it.
    template <class RandomIt> static void fast_partition_shuffle(RandomIt first, RandomIt last, int* seed, const int psize)
    {
        if (psize <= 1)
        {
            return fast_shuffle(first, last, seed);
        }

        using std::swap;

        while (first != last)
        {
            const int block_size = std::min<int>(psize, static_cast<int>(last - first));

            // Fisher-Yates shuffle within this partition
            for (int i = block_size; --i > 0;)
            {
                // Uniformly map to [0, i]
                const int j = static_cast<int>(fast_rand<float>(seed) * (i + 1));
                swap(first[i], first[j]);
            }

            first += block_size;
        }
    }

    /// @brief Shuffle a random-access range using a local mt19937 engine initialized from seed.
    /// @param seed Initial state value; this implementation does not modify the supplied reference.
    template <class RandomIt> static void mt19937_shuffle(RandomIt first, RandomIt last, int& seed)
    {
        const auto count = last - first;

        if (count <= 1)
        {
            return;
        }

        std::mt19937 engine(static_cast<uint32_t>(seed));
        using Difference = typename std::iterator_traits<RandomIt>::difference_type;
        using std::swap;

        for (Difference index = count - 1; index > 0; --index)
        {
            std::uniform_int_distribution<Difference> distribution(0, index);
            swap(first[index], first[distribution(engine)]);
        }
    }

    // Forward template declarations
    /// @brief Deterministic noncryptographic hash from 1 input component(s) to 1 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T> static forcedinline T hash11(T p);

#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)
	template <typename T> class vec2;
    /// @brief Deterministic noncryptographic hash from 2 input component(s) to 1 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T> static forcedinline T hash12(const vec2<T> p);
    /// @brief Deterministic noncryptographic hash from 1 input component(s) to 2 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T> static forcedinline vec2<T> hash21(T p);
    /// @brief Deterministic noncryptographic hash from 2 input component(s) to 2 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T> static forcedinline vec2<T> hash22(const vec2<T> p);
#endif

#if defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
    enum class vec3_layout { legacy, packed, padded };
    template <typename T, vec3_layout Layout = vec3_layout::legacy> class vec3;
#define VEC3ZERO {0,0,0}
#define VEC3POSX {1,0,0}
#define VEC3POSY {0,1,0}
#define VEC3POSZ {0,0,1}
#define VEC3NEGX {-1,0,0}
#define VEC3NEGY {0,-1,0}
#define VEC3NEGZ {0,0,-1}
    /// @brief Zero XYZ coordinates in scalar/native component type T.
	template <typename T = float, vec3_layout Layout = vec3_layout::legacy> const vec3<T, Layout> Vec3Zero VEC3ZERO;
    /// @brief Positive X unit direction in scalar/native component type T.
	template <typename T = float, vec3_layout Layout = vec3_layout::legacy> const vec3<T, Layout> Vec3PosX VEC3POSX;
    /// @brief Positive Y unit direction in scalar/native component type T.
	template <typename T = float, vec3_layout Layout = vec3_layout::legacy> const vec3<T, Layout> Vec3PosY VEC3POSY;
    /// @brief Positive Z unit direction in scalar/native component type T.
	template <typename T = float, vec3_layout Layout = vec3_layout::legacy> const vec3<T, Layout> Vec3PosZ VEC3POSZ;
    /// @brief Negative X unit direction in scalar/native component type T.
	template <typename T = float, vec3_layout Layout = vec3_layout::legacy> const vec3<T, Layout> Vec3NegX VEC3NEGX;
    /// @brief Negative Y unit direction in scalar/native component type T.
	template <typename T = float, vec3_layout Layout = vec3_layout::legacy> const vec3<T, Layout> Vec3NegY VEC3NEGY;
    /// @brief Negative Z unit direction in scalar/native component type T.
	template <typename T = float, vec3_layout Layout = vec3_layout::legacy> const vec3<T, Layout> Vec3NegZ VEC3NEGZ;
    /// @brief Deterministic noncryptographic hash from 3 input component(s) to 1 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T, vec3_layout Layout> static forcedinline T hash13(const vec3<T, Layout> p);
    /// @brief Deterministic noncryptographic hash from 1 input component(s) to 3 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T, vec3_layout Layout = vec3_layout::legacy> static forcedinline vec3<T, Layout> hash31(T p);
    /// @brief Deterministic noncryptographic hash from 3 input component(s) to 3 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T, vec3_layout Layout> static forcedinline vec3<T, Layout> hash33(const vec3<T, Layout> p);
#endif

#if defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
	template <typename T> class vec4;
    namespace detail
    {
        template <int Coordinate, int Sign, typename T>
        forcedinline vec4<T> vec4_axis_double_pair(T w) noexcept;
    }

	//#define VEC4ZERO {0,0,0,0}
	//#define VEC4POSX {1,0,0,1}
	//#define VEC4POSY {0,1,0,1}
	//#define VEC4POSZ {0,0,1,1}
	//#define VEC4POSW {0,0,0,1}
	//#define VEC4NEGX {-1,0,0,1}
	//#define VEC4NEGY {0,-1,0,1}
	//#define VEC4NEGZ {0,0,-1,1}
	//template <typename T = float> const vec4<T> Vec4Zero VEC4ZERO;
	//template <typename T = float> const vec4<T> Vec4PosX VEC4POSX;
	//template <typename T = float> const vec4<T> Vec4PosY VEC4POSY;
	//template <typename T = float> const vec4<T> Vec4PosZ VEC4POSZ;
	//template <typename T = float> const vec4<T> Vec4PosW VEC4POSW;
	//template <typename T = float> const vec4<T> Vec4NegX VEC4NEGX;
	//template <typename T = float> const vec4<T> Vec4NegY VEC4NEGY;
	//template <typename T = float> const vec4<T> Vec4NegZ VEC4NEGZ;

    /// @brief Return zero XYZ with the supplied W component.
    /// @param w Value assigned to W; XYZ components are fixed by this factory.
	template <typename T = float> forcedinline const vec4<T> vec4Zero(T(w) = T(0)) { return vec4<T>{0, 0, 0, w}; };
    /// @brief Return positive X direction with the supplied W component.
    /// @param w Value assigned to W; XYZ components are fixed by this factory.
	template <typename T = float> forcedinline const vec4<T> vec4PosX(T(w) = T(0))
    {
        if constexpr (INSTRSET < 5 && std::is_same_v<T, double2>)
            return detail::vec4_axis_double_pair<0, 1>(w);
        else
            return vec4<T>{1, 0, 0, w};
    };
    /// @brief Return positive Y direction with the supplied W component.
    /// @param w Value assigned to W; XYZ components are fixed by this factory.
	template <typename T = float> forcedinline const vec4<T> vec4PosY(T(w) = T(0))
    {
        if constexpr (INSTRSET < 5 && std::is_same_v<T, double2>)
            return detail::vec4_axis_double_pair<1, 1>(w);
        else
            return vec4<T>{0, 1, 0, w};
    };
    /// @brief Return positive Z direction with the supplied W component.
    /// @param w Value assigned to W; XYZ components are fixed by this factory.
	template <typename T = float> forcedinline const vec4<T> vec4PosZ(T(w) = T(0))
    {
        if constexpr (INSTRSET < 5 && std::is_same_v<T, double2>)
            return detail::vec4_axis_double_pair<2, 1>(w);
        else
            return vec4<T>{0, 0, 1, w};
    };
    /// @brief Return zero XYZ and W, defaulting to positive one.
    /// @param w Value assigned to W; XYZ components are fixed by this factory.
	template <typename T = float> forcedinline const vec4<T> vec4PosW(T(w) = T(1)) { return vec4<T>{0, 0, 0, w}; };
    /// @brief Return negative X direction with the supplied W component.
    /// @param w Value assigned to W; XYZ components are fixed by this factory.
	template <typename T = float> forcedinline const vec4<T> vec4NegX(T(w) = T(0))
    {
        if constexpr (INSTRSET < 5 && std::is_same_v<T, double2>)
            return detail::vec4_axis_double_pair<0, -1>(w);
        else
            return vec4<T>{-1, 0, 0, w};
    };
    /// @brief Return negative Y direction with the supplied W component.
    /// @param w Value assigned to W; XYZ components are fixed by this factory.
	template <typename T = float> forcedinline const vec4<T> vec4NegY(T(w) = T(0))
    {
        if constexpr (INSTRSET < 5 && std::is_same_v<T, double2>)
            return detail::vec4_axis_double_pair<1, -1>(w);
        else
            return vec4<T>{0, -1, 0, w};
    };
    /// @brief Return negative Z direction with the supplied W component.
    /// @param w Value assigned to W; XYZ components are fixed by this factory.
	template <typename T = float> forcedinline const vec4<T> vec4NegZ(T(w) = T(0))
    {
        if constexpr (INSTRSET < 5 && std::is_same_v<T, double2>)
            return detail::vec4_axis_double_pair<2, -1>(w);
        else
            return vec4<T>{0, 0, -1, w};
    };
    /// @brief Return zero XYZ and W, defaulting to negative one.
    /// @param w Value assigned to W; XYZ components are fixed by this factory.
	template <typename T = float> forcedinline const vec4<T> vec4NegW(T(w) = T(-1)) { return vec4<T>{0, 0, 0, w}; };

    /// @brief Deterministic noncryptographic hash from 1 input component(s) to 4 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T> static forcedinline vec4<T> hash41(T p);
    /// @brief Deterministic noncryptographic hash from 4 input component(s) to 4 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T> static forcedinline vec4<T> hash44(const vec4<T> p);
#endif

#if defined(GFXMATH_VEC2) && defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
    /// @brief Deterministic noncryptographic hash from 3 input component(s) to 2 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T, vec3_layout Layout> static forcedinline vec2<T> hash23(const vec3<T, Layout> p);
    /// @brief Deterministic noncryptographic hash from 2 input component(s) to 3 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T, vec3_layout Layout = vec3_layout::legacy> static forcedinline vec3<T, Layout> hash32(const vec2<T> p);
#endif

#if defined(GFXMATH_VEC2) && defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
    /// @brief Deterministic noncryptographic hash from 2 input component(s) to 4 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T> static forcedinline vec4<T> hash42(const vec2<T> p);
#endif

#if defined(GFXMATH_VEC3) && defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
    /// @brief Deterministic noncryptographic hash from 3 input component(s) to 4 output component(s).
    /// @note Native component lanes are independent; truncation-based fractions may be negative.
	template <typename T, vec3_layout Layout> static forcedinline vec4<T> hash43(const vec3<T, Layout> p);
#endif

#if defined(GFXMATH_ARGB) || defined(GFXMATH_ALL)
    /// @brief Forward-declared color type; the class implementation must be supplied separately.
	template <typename T> class ARGB;
#endif

} // namespace dex

#include "GfxMathDetail.h"

namespace dex
{
	/*
	* ----------------------------------------------------------------
	* vec2 class
	* ----------------------------------------------------------------
	*/
#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)
    /// @brief A 2-coordinate spatial vector, or independent spatial vectors batched by coordinate.
    /// @tparam T Scalar float/double or a supported native SIMD component type.
    /// @details Each coordinate stores one T; packed T lanes represent independent vectors.
    /// Geometry reduces coordinates within each lane. size() is the coordinate count, not the lane count.
    /// Comparisons return numeric coordinate vectors; named predicates return Boolean/mask results.
    /// @see docs/gfxmath-api.md
    template <typename T> class vec2
    {
    public:
        /// @brief Scalar float/double type of one coordinate lane.
        using Scalar = Scalar_t<T>;
        /// @brief Aggregate containing exactly 2 coordinate objects of type T.
        struct Value
        {
            /// @brief Coordinate objects in spatial coordinate order; packed coordinates retain their own SIMD
            /// lanes.
            T _[2];
        };
        /// @brief Return the fixed coordinate count (2), not the number of SIMD lanes.
        static constexpr int size() { return 2; }
        union
        {
            struct
            {
                /// @brief Spatial X/Y coordinates, one independent value per component lane.
                T x, y;
            };
            struct
            {
                /// @brief Texture-coordinate aliases for X/Y.
                T u, v;
            };
            struct
            {
                /// @brief Left/right aliases for X/Y.
                T left, right;
            };
            /// @brief Legacy coordinate-array overlay; prefer coordinate and transfer methods for ordinary access.
            Value value;
        };

        /// @brief Construct a zero vector in every coordinate and independent lane.
        constexpr vec2() : x(0), y(0) {}
        /// @brief Broadcast the supplied value to every coordinate and, for a scalar input, every SIMD lane.
        constexpr forcedinline vec2(T v) : x(detail::copy_component(v)), y(detail::copy_component(v))
        {
            if constexpr (detail::vec2_native_wide_pair_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec2_store_wide_splat(*this);
        }
        /// @brief Broadcast the supplied value to every coordinate and, for a scalar input, every SIMD lane.
        template <typename Q = T, typename std::enable_if_t<!std::is_arithmetic_v<Q>, bool> = true> constexpr forcedinline vec2(Scalar v) : x(v), y(v)
        {
            if constexpr (detail::vec2_native_wide_pair_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec2_store_wide_splat(*this);
        }
        /// @brief Assemble coordinates in argument order; omitted trailing coordinates are zero.
        constexpr forcedinline vec2(T x, T y) : x(detail::copy_component(x)), y(detail::copy_component(y)) {}
        /// @brief Copy compatible coordinates, converting scalar precision or broadcasting scalar coordinates when
        /// needed.
        constexpr vec2(const vec2&) = default;
        constexpr vec2(const vec2& v) requires std::is_same_v<T, Scalar> : x(v.x), y(v.y) {}
        template <typename Q = T>
            requires (!std::is_same_v<Q, Scalar>)
        constexpr vec2(const vec2<Scalar>& v) : x(v.x), y(v.y)
        {
            if constexpr (detail::vec2_native_wide_pair_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec2_store_point_broadcast(*this, v);
        }
        constexpr vec2& operator=(const vec2&) = default;
        /// @brief Construct from the coordinate-array storage wrapper.
        constexpr vec2(const Value& v) : value(v) {}
        /// @brief Copy compatible coordinates, converting scalar precision or broadcasting scalar coordinates when
        /// needed.
        template <typename FP,
            typename std::enable_if_t<!std::is_same_v<T, FP> && std::is_floating_point_v<T> && std::is_floating_point_v<FP>, bool> = true>
        constexpr vec2(const vec2<FP>& v) : x(T(v.x)), y(T(v.y))
        {
        }

        /// @brief Return a vector whose coordinates are explicitly converted to AS.
        template <typename AS> forcedinline operator vec2<AS>() const noexcept { return vec2<AS>{AS(x), AS(y)}; }

        /// @brief Replace one independent spatial SIMD lane; scalar-component vectors replace the whole value.
        /// @pre index is a valid zero-based independent lane index; use zero for a scalar-component vector.
        forcedinline void insert(int index, const vec2<Scalar> point)
        {
            if constexpr (elements_v<T> > 1)
            {
                x.insert(index, point.x);
                y.insert(index, point.y);
            }
            else
                *this = point;
        }

        /// @brief Copy one independent spatial SIMD lane; scalar-component vectors return the whole value.
        /// @pre index is a valid zero-based independent lane index; use zero for a scalar-component vector.
        forcedinline vec2<Scalar> extract(int index) const
        {
            if constexpr (std::is_same_v<T, float4> && (INSTRSET < 5 || (INSTRSET >= 7 && INSTRSET < 9)))
                return detail::vec2_extract_float4(*this, index);
            else if constexpr (std::is_same_v<T, float16> && (INSTRSET < 5 || (INSTRSET >= 7 && INSTRSET < 9)))
                return {detail::vec2_extract_selected_half(x, index), detail::vec2_extract_selected_half(y, index)};
            else if constexpr (elements_v<T> > 1)
                return {x.extract(index), y.extract(index)};
            else
                return *this;
        }

        /// @brief Copy one independent spatial lane, as extract(index) does; this is not coordinate indexing.
        /// @pre index is a valid zero-based lane index.
        forcedinline vec2<Scalar> operator[](int index) const { return extract(index); }

        /// @brief Append the argument's independent lanes after this vector's lanes in every coordinate.
        template <typename Q = T,
            typename std::enable_if_t<!std::is_arithmetic_v<Q> && !std::is_void_v<Vector_t<Scalar_t<Q>, elements_v<Q> * 2>>, bool> = true>
        forcedinline const auto concatenate2(const vec2 a) const noexcept
        {
            using CT = Vector_t<Scalar, elements_v<T> * 2>;
            return vec2<CT>(CT(x, a.x), CT(y, a.y));
        }

        /// @brief Copy the lower half of the independent lanes in every coordinate, when the half-width exists.
        template <typename Q = T,
            typename std::enable_if_t<!std::is_arithmetic_v<Q> && !std::is_void_v<Vector_t<Scalar_t<Q>, elements_v<Q> / 2>>, bool> = true>
        forcedinline const auto get_low() const noexcept
        {
            using CT = Vector_t<Scalar, elements_v<T> / 2>;
            if constexpr (elements_v<T> == 2)
            {
                return vec2<CT>(x.extract(0), y.extract(0));
            }
            else
            {
                return vec2<CT>(x.get_low(), y.get_low());
            }
        }

        /// @brief Copy the upper half of the independent lanes in every coordinate, when the half-width exists.
        template <typename Q = T,
            typename std::enable_if_t<!std::is_arithmetic_v<Q> && !std::is_void_v<Vector_t<Scalar_t<Q>, elements_v<Q> / 2>>, bool> = true>
        forcedinline const auto get_high() const noexcept
        {
            using CT = Vector_t<Scalar, elements_v<T> / 2>;
            if constexpr (elements_v<T> == 2)
            {
                return vec2<CT>(x.extract(1), y.extract(1));
            }
            else
            {
                return vec2<CT>(x.get_high(), y.get_high());
            }
        }

        /// @brief Add corresponding coordinates in place, independently in every SIMD lane.
        /// @return A value copy of the updated vector.
        forcedinline vec2 operator+=(const vec2 a) noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
                *this = *this + a;
            else
            {
                x += a.x;
                y += a.y;
            }
            return *this;
        }
        /// @brief Subtract corresponding coordinates in place, independently in every SIMD lane.
        /// @return A value copy of the updated vector.
        forcedinline vec2 operator-=(const vec2 a) noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
                *this = *this - a;
            else
            {
                x -= a.x;
                y -= a.y;
            }
            return *this;
        }
        /// @brief Multiply corresponding coordinates in place, independently in every SIMD lane.
        /// @return A value copy of the updated vector.
        forcedinline vec2 operator*=(const vec2 a) noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
                *this = *this * a;
            else
            {
                x *= a.x;
                y *= a.y;
            }
            return *this;
        }
        /// @brief Divide corresponding coordinates in place, independently in every SIMD lane.
        /// @return A value copy of the updated vector.
        forcedinline vec2 operator/=(const vec2 a) noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T>)
                *this = detail::vec2_wide_divide(*this, a);
            else
            {
                x /= a.x;
                y /= a.y;
            }
            return *this;
        }

        /// @brief Add corresponding coordinates independently in every SIMD lane.
        forcedinline vec2 operator+(const vec2 a) const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
                return detail::vec2_wide_apply(*this, [](auto lhs, auto rhs) { return lhs + rhs; }, a);
            else
                return {x + a.x, y + a.y};
        }
        /// @brief Subtract corresponding coordinates independently in every SIMD lane.
        forcedinline vec2 operator-(const vec2 a) const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
                return detail::vec2_wide_apply(*this, [](auto lhs, auto rhs) { return lhs - rhs; }, a);
            else
                return {x - a.x, y - a.y};
        }
        /// @brief Negate every coordinate in every independent lane.
        forcedinline vec2 operator-() const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T>)
                return detail::vec2_wide_apply(*this, [](auto value) { return -value; });
            else
                return {-x, -y};
        }
        /// @brief Multiply corresponding coordinates independently in every SIMD lane.
        forcedinline vec2 operator*(const vec2 a) const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
                return detail::vec2_wide_apply(*this, [](auto lhs, auto rhs) { return lhs * rhs; }, a);
            else
                return {x * a.x, y * a.y};
        }
        /// @brief Divide corresponding coordinates independently in every SIMD lane.
        forcedinline vec2 operator/(const vec2 a) const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T>)
                return detail::vec2_wide_divide(*this, a);
            else
                return {x / a.x, y / a.y};
        }

        /// @brief Return numeric one where each coordinate is equal to its counterpart, otherwise zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec2 operator==(const vec2 a) const noexcept { return {select(x == a.x, T(1), T(0)), select(y == a.y, T(1), T(0))}; }
        /// @brief Return numeric one where each coordinate is greater than its counterpart, otherwise zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec2 operator>(const vec2 a) const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
                return detail::vec2_wide_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs > rhs; });
            else if constexpr (std::is_same_v<T, float>)
                return detail::vec2_scalar_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs > rhs; });
            else
                return {select(x > a.x, T(1), T(0)), select(y > a.y, T(1), T(0))};
        }
        /// @brief Return numeric one where each coordinate is greater than or equal to its counterpart, otherwise
        /// zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec2 operator>=(const vec2 a) const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
                return detail::vec2_wide_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs >= rhs; });
            else if constexpr (std::is_same_v<T, float>)
                return detail::vec2_scalar_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs >= rhs; });
            else
                return {select(x >= a.x, T(1), T(0)), select(y >= a.y, T(1), T(0))};
        }
        /// @brief Return numeric one where each coordinate is less than its counterpart, otherwise zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec2 operator<(const vec2 a) const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
                return detail::vec2_wide_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs < rhs; });
            else if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
                return detail::vec2_scalar_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs < rhs; });
            else
                return {select(x < a.x, T(1), T(0)), select(y < a.y, T(1), T(0))};
        }
        /// @brief Return numeric one where each coordinate is less than or equal to its counterpart, otherwise
        /// zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec2 operator<=(const vec2 a) const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
                return detail::vec2_wide_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs <= rhs; });
            else if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
                return detail::vec2_scalar_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs <= rhs; });
            else
                return {select(x <= a.x, T(1), T(0)), select(y <= a.y, T(1), T(0))};
        }

        /// @brief Test whether all coordinates are equal to their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> equals(const vec2 a) const noexcept { return x == a.x && y == a.y; }
        /// @brief Test whether all coordinates are greater than their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> greaterThan(const vec2 a) const noexcept { return x > a.x && y > a.y; }
        /// @brief Test whether all coordinates are greater than or equal to their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> greaterThanOrEquals(const vec2 a) const noexcept { return x >= a.x && y >= a.y; }
        /// @brief Test whether all coordinates are less than their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> lessThan(const vec2 a) const noexcept { return x < a.x && y < a.y; }
        /// @brief Test whether all coordinates are less than or equal to their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> lessThanOrEquals(const vec2 a) const noexcept { return x <= a.x && y <= a.y; }

        /// @brief Sum all spatial coordinates separately within each independent lane.
        forcedinline T sum() const noexcept { return x + y; }
        /// @brief Multiply all spatial coordinates separately within each independent lane.
        forcedinline T prod() const noexcept { return x * y; }
        /// @brief Compute the coordinate dot product separately within each independent lane.
        forcedinline T dot(vec2 a) const noexcept
        {
            if constexpr (INSTRSET < 5 && (std::is_same_v<T, float> || std::is_same_v<T, double>))
                return detail::vec2_scalar_dot(*this, a);
            else
                return x * a.x + y * a.y;
        }
        /// @brief Return the Euclidean norm separately within each independent lane.
        forcedinline T length() const noexcept { return sqrt(lengthSquared()); }
        /// @brief Return the squared coordinate norm separately within each independent lane.
        forcedinline T lengthSquared() const noexcept { return x * x + y * y; }
        /// @brief Divide in place by length plus scalar epsilon; return this vector by reference. Zero remains
        /// zero.
        forcedinline vec2& normalize() noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, double2>)
                *this = detail::vec2_normalized_scalar_array(*this);
            else
            {
                auto l = 1 / (length() + Epsilon<Scalar>);
                *this *= l;
            }
            return *this;
        }
        /// @brief Return a copy divided by length plus scalar epsilon; nonzero results are slightly shorter than
        /// unit length.
        forcedinline vec2 normalized() const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, double2>)
                return detail::vec2_normalized_scalar_array(*this);
            else
            {
                auto l = 1 / (length() + Epsilon<Scalar>);
                return *this * l;
            }
        }
        /// @brief Scale all coordinates if their largest value exceeds lim; this does not limit absolute values or
        /// Euclidean length.
        /// @pre lim is positive; negative-only coordinates are not magnitude-clamped.
        forcedinline vec2 limit(float lim = 1.0f) const noexcept
        {
            T m = max(x, y);
            if constexpr (std::is_floating_point_v<T>)
            {
                auto lm = lim / m;
                return select(m > lim, operator*(lm), *this);
            }
            else
            {
                auto tm = m > lim;
                auto lm = lim / m;
                return {select(tm, x * lm, x), select(tm, y * lm, y)};
            }
        }
        /// @brief Draw from a centered coordinate cube and normalize; the distribution is not uniform on the
        /// sphere.
        /// @note Calls to the same instantiation share mutable clock-seeded RNG state and require external
        /// synchronization.
        static forcedinline vec2 fast_unit_random() // Currently for float only
        {
            static int seed =
                (int)(fract(std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count()) * INT_MAX);
            auto u = fast_rand<T>(&seed), v = fast_rand<T>(&seed);
            return (vec2{u, v} - 0.5f).normalized();
        }

        /// @brief Return the (x, y) swizzle as a copy, preserving every independent SIMD lane.
    forcedinline vec2<T> xy() const noexcept { return { x, y }; }
        /// @brief Return the (x, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> uu() const noexcept { return xx(); }
        /// @brief Return the (x, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> xx() const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T>) return vec2<T>(x);
            else return {x, x};
        }
        /// @brief Return the (x, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> uv() const noexcept { return { x, y }; }
        /// @brief Return the (y, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> yx() const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T>) return detail::vec2_wide_swap(*this);
            else return {y, x};
        }
        /// @brief Return the (y, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> vu() const noexcept { return yx(); }
        /// @brief Return the (y, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> yy() const noexcept
        {
            if constexpr (detail::vec2_native_wide_pair_v<T>) return vec2<T>(y);
            else return {y, y};
        }
        /// @brief Return the (y, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> vv() const noexcept { return yy(); }

        /// @brief Return the template-selected coordinate or coordinate swizzle; indices select coordinates, not
        /// SIMD lanes.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0> forcedinline T get() const noexcept
        {
            assert(A0 < size());
            return value._[A0];
        }
        /// @brief Assign the template-selected coordinates in argument order; repeated indices are overwritten by
        /// later arguments.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0> forcedinline void set(T a0) noexcept
        {
            assert(A0 >= 0 && A0 < size());
            value._[A0] = detail::copy_component(a0);
        }
        /// @brief Return the template-selected coordinate or coordinate swizzle; indices select coordinates, not
        /// SIMD lanes.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1> forcedinline vec2<T> get() const noexcept
        {
            assert(A0 >= 0 && A1 >= 0 && max(A0, A1) < size());
            if constexpr (detail::vec2_native_wide_pair_v<T>)
            {
                if constexpr (A0 == 0 && A1 == 0) return xx();
                else if constexpr (A0 == 1 && A1 == 1) return yy();
                else if constexpr (A0 == 1) return yx();
                else return xy();
            }
            else
                return {value._[A0], value._[A1]};
        }
        /// @brief Assign the template-selected coordinates in argument order; repeated indices are overwritten by
        /// later arguments.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1> forcedinline void set(T a0, T a1) noexcept
        {
            assert(A0 >= 0 && A1 >= 0 && max(A0, A1) < size());
            value._[A0] = detail::copy_component(a0);
            value._[A1] = detail::copy_component(a1);
        }

        /// @brief Return the scalar/VCL floating element-type code for this coordinate type.
        static constexpr int elementtype()
        {
            if constexpr (std::is_same_v<T, float>)
                return 16;
            else if constexpr (std::is_same_v<T, double>)
                return 17;
            else
                return T::elementtype();
        }
    };
#endif //GFXMATH_VEC2

	/*
	* ----------------------------------------------------------------
	* vec3 class
	* ----------------------------------------------------------------
	*/
#if defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
    namespace detail
    {
        template <typename T> struct Vec3Value
        {
            T _[3];
        };

        template <typename T, vec3_layout Layout> struct Vec3Storage;

        template <typename T> struct Vec3Storage<T, vec3_layout::legacy>
        {
            union
            {
                struct { T x, y, z; };
                struct { T u, v, w; };
                struct { T r, g, b; };
                Vec3Value<T> value;
                T array[3];
                Vector_t<T, 4> vcl;
            };

            constexpr Vec3Storage(T a, T b, T c) : x(a), y(b), z(c) {}
        };

        template <typename T> struct Vec3Storage<T, vec3_layout::packed>
        {
            static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
            T x, y, z;
        };

        template <typename T> struct Vec3Storage<T, vec3_layout::padded>
        {
            static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
            T x, y, z;
            T padding{};
        };
    }

    /// @brief A 3-coordinate spatial vector, or independent spatial vectors batched by coordinate.
    /// @tparam T Scalar float/double or a supported native SIMD component type.
    /// @tparam Layout Legacy storage, three contiguous scalars, or three scalars followed by a reserved scalar.
    /// @details Each coordinate stores one T; packed T lanes represent independent vectors.
    /// Geometry reduces coordinates within each lane. size() is the coordinate count, not the lane count.
    /// Comparisons return numeric coordinate vectors; named predicates return Boolean/mask results.
    /// @see docs/gfxmath-api.md
    template <typename T, vec3_layout Layout> class vec3 : public detail::Vec3Storage<T, Layout>
    {
        using Storage = detail::Vec3Storage<T, Layout>;

    public:
        /// @brief Scalar float/double type of one coordinate lane.
        using Scalar = Scalar_t<T>;
        /// @brief Aggregate containing exactly 3 coordinate objects of type T.
        using Value = detail::Vec3Value<T>;
        using Storage::x;
        using Storage::y;
        using Storage::z;

        /// @brief Return the fixed coordinate count (3), not the number of SIMD lanes.
        static constexpr int size() { return 3; }

        /// @brief Construct a zero vector in every coordinate and independent lane.
        constexpr vec3() : vec3(T(Scalar(0))) {}
        /// @brief Broadcast the supplied value to every coordinate and, for a scalar input, every SIMD lane.
        constexpr forcedinline vec3(T v) : vec3(v, v, v)
        {
            if constexpr (INSTRSET >= 8 && std::is_same_v<T, float4>)
                if (!std::is_constant_evaluated())
                    detail::vec3_store_pair(*this, v, v, v);
        }
        /// @brief Broadcast the supplied value to every coordinate and, for a scalar input, every SIMD lane.
        template <typename Q = T, typename std::enable_if_t<!std::is_arithmetic_v<Q>, bool> = true>
        constexpr forcedinline vec3(Scalar v) : vec3(T(v))
        {
            if constexpr (detail::vec3_native_narrow_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec3_store_point_broadcast(*this, v, v, v);
        }
        /// @brief Assemble coordinates in argument order.
        constexpr forcedinline vec3(T x, T y, T z)
            : Storage{detail::copy_component(x), detail::copy_component(y), detail::copy_component(z)} {}
#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)
        /// @brief Assemble coordinates in argument order; omitted trailing coordinates are zero.
        constexpr forcedinline vec3(T x, const vec2<T> v2) : vec3(x, v2.x, v2.y)
        {
            if constexpr (Layout == vec3_layout::padded && INSTRSET < 5)
                if (!std::is_constant_evaluated())
                    detail::vec3_store_padded_result(*this, x, v2.x, v2.y);
        }
        /// @brief Assemble coordinates in argument order; omitted trailing coordinates are zero.
        constexpr forcedinline vec3(const vec2<T> v2, T z = {}) : vec3(v2.x, v2.y, z)
        {
            if constexpr (Layout == vec3_layout::padded &&
                          (INSTRSET < 5 || (INSTRSET >= 8 && std::is_same_v<T, double>)))
                if (!std::is_constant_evaluated())
                    detail::vec3_store_padded_result(*this, v2.x, v2.y, z);
        }
#endif
        constexpr vec3(const vec3&) = default;
        constexpr vec3(const vec3& v) requires (Layout == vec3_layout::legacy && std::is_same_v<T, Scalar>)
            : vec3(v.x, v.y, v.z) {}
        constexpr vec3& operator=(const vec3&) = default;

        /// @brief Copy XYZ across layouts, converting scalar precision or broadcasting scalar coordinates as needed.
        template <typename U, vec3_layout Other>
            requires ((Layout != Other && std::is_same_v<T, U>) ||
                      (!std::is_same_v<T, U> && (std::is_same_v<Scalar, U> ||
                          (std::is_floating_point_v<T> && std::is_floating_point_v<U>))))
        constexpr forcedinline vec3(const vec3<U, Other>& v) : vec3(T(v.x), T(v.y), T(v.z))
        {
            if (!std::is_constant_evaluated())
            {
                if constexpr (detail::vec3_native_narrow_v<T> && std::is_same_v<U, Scalar>)
                    detail::vec3_store_point_broadcast(*this, v.x, v.y, v.z);
                else if constexpr (Layout == vec3_layout::padded)
                {
                    if constexpr (std::is_same_v<T, U> && INSTRSET < 5)
                        detail::vec3_store_padded_result(*this, v.x, v.y, v.z);
                    else if constexpr (INSTRSET >= 8 && std::is_same_v<T, float> && std::is_same_v<U, double>)
                        detail::vec3_store_padded_result(*this, x, y, z);
                    else if constexpr (!std::is_same_v<T, U> &&
                        (INSTRSET < 5 || (INSTRSET >= 8 &&
                        (std::is_same_v<T, double> || Other == vec3_layout::legacy))))
                        detail::vec3_store_padded_conversion(*this, v);
                }
            }
        }
#if defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
        /// @brief Copy the leading 3 coordinates of a compatible spatial vector.
        constexpr forcedinline vec3(const vec4<Scalar>& v) : vec3(T(v.x), T(v.y), T(v.z))
        {
            if (!std::is_constant_evaluated())
            {
                if constexpr (detail::vec3_native_narrow_v<T>)
                    detail::vec3_store_point_broadcast(*this, v.x, v.y, v.z);
                else if constexpr (Layout == vec3_layout::padded && INSTRSET < 5)
                    detail::vec3_store_padded_result(*this, v.x, v.y, v.z);
            }
        }
        /// @brief Copy the leading 3 coordinates of a compatible spatial vector.
        template <typename Q = T, typename std::enable_if_t<!std::is_arithmetic_v<Q>, bool> = true>
        constexpr forcedinline vec3(const vec4<T>& v) : vec3(v.x, v.y, v.z) {}
#endif
        /// @brief Construct from the coordinate-array storage wrapper.
        constexpr forcedinline vec3(const Value& v) : vec3(v._[0], v._[1], v._[2])
        {
            if constexpr (Layout == vec3_layout::padded && INSTRSET < 5)
                if (!std::is_constant_evaluated())
                    detail::vec3_store_padded_result(*this, v._[0], v._[1], v._[2]);
        }

        /// @brief Replace one independent spatial SIMD lane; scalar-component vectors replace the whole value.
        /// @pre index is a valid zero-based independent lane index; use zero for a scalar-component vector.
        forcedinline void insert(int index, const vec3<Scalar, Layout>& point)
        {
            if constexpr (elements_v<T> > 1)
            {
                x.insert(index, point.x);
                y.insert(index, point.y);
                z.insert(index, point.z);
            }
            else
            {
                x = point.x;
                y = point.y;
                z = point.z;
            }
        }

        /// @brief Copy one independent spatial SIMD lane; scalar-component vectors return the whole value.
        /// @pre index is a valid zero-based independent lane index; use zero for a scalar-component vector.
        forcedinline vec3<Scalar, Layout> extract(int index) const
        {
            if constexpr (elements_v<T> > 1)
                return {x.extract(index), y.extract(index), z.extract(index)};
            else
                return {x, y, z};
        }

        /// @brief Copy one independent spatial lane, as extract(index) does; this is not coordinate indexing.
        /// @pre index is a valid zero-based lane index.
        forcedinline vec3<Scalar, Layout> operator[](int index) const { return extract(index); }

        /// @brief Append the argument's independent lanes after this vector's lanes in every coordinate.
        template <typename Q = T,
            typename std::enable_if_t<!std::is_arithmetic_v<Q> && !std::is_void_v<Vector_t<Scalar_t<Q>, elements_v<Q> * 2>>, bool> = true>
        forcedinline const auto concatenate2(const vec3 a) const noexcept
        {
            using CT = Vector_t<Scalar, elements_v<T> * 2>;
            return vec3<CT>(CT(x, a.x), CT(y, a.y), CT(z, a.z));
        }

        /// @brief Copy the lower half of the independent lanes in every coordinate, when the half-width exists.
        template <typename Q = T,
            typename std::enable_if_t<!std::is_arithmetic_v<Q> && !std::is_void_v<Vector_t<Scalar_t<Q>, elements_v<Q> / 2>>, bool> = true>
        forcedinline const auto get_low() const noexcept
        {
            using CT = Vector_t<Scalar, elements_v<T> / 2>;
            if constexpr (elements_v<T> == 2)
            {
                return vec3<CT>(x.extract(0), y.extract(0), z.extract(0));
            }
            else
            {
                return vec3<CT>(x.get_low(), y.get_low(), z.get_low());
            }
        }

        /// @brief Copy the upper half of the independent lanes in every coordinate, when the half-width exists.
        template <typename Q = T,
            typename std::enable_if_t<!std::is_arithmetic_v<Q> && !std::is_void_v<Vector_t<Scalar_t<Q>, elements_v<Q> / 2>>, bool> = true>
        forcedinline const auto get_high() const noexcept
        {
            using CT = Vector_t<Scalar, elements_v<T> / 2>;
            if constexpr (elements_v<T> == 2)
            {
                return vec3<CT>(x.extract(1), y.extract(1), z.extract(1));
            }
            else
            {
                return vec3<CT>(x.get_high(), y.get_high(), z.get_high());
            }
        }

        /// @brief Add corresponding coordinates in place, independently in every SIMD lane.
        /// @return A reference to the updated vector.
        forcedinline vec3& operator+=(const vec3& a) noexcept
        {
            if constexpr (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, double>)
                detail::vec3_padded_arithmetic_assign(*this, a, [](auto lhs, auto rhs) { return lhs + rhs; });
            else if constexpr (detail::vec3_arithmetic_assign_v<T, Layout>)
                detail::vec3_arithmetic_assign(*this, a, [](auto lhs, auto rhs) { return lhs + rhs; });
            else
            {
                x += a.x;
                y += a.y;
                z += a.z;
            }
            return *this;
        }
        /// @brief Subtract corresponding coordinates in place, independently in every SIMD lane.
        /// @return A reference to the updated vector.
        forcedinline vec3& operator-=(const vec3& a) noexcept
        {
            if constexpr (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, double>)
                detail::vec3_padded_arithmetic_assign(*this, a, [](auto lhs, auto rhs) { return lhs - rhs; });
            else if constexpr (detail::vec3_arithmetic_assign_v<T, Layout>)
                detail::vec3_arithmetic_assign(*this, a, [](auto lhs, auto rhs) { return lhs - rhs; });
            else
            {
                x -= a.x;
                y -= a.y;
                z -= a.z;
            }
            return *this;
        }
        /// @brief Multiply corresponding coordinates in place, independently in every SIMD lane.
        /// @return A reference to the updated vector.
        forcedinline vec3& operator*=(const vec3& a) noexcept
        {
            if constexpr (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, double>)
                detail::vec3_padded_arithmetic_assign(*this, a, [](auto lhs, auto rhs) { return lhs * rhs; });
            else if constexpr (detail::vec3_arithmetic_assign_v<T, Layout>)
                detail::vec3_arithmetic_assign(*this, a, [](auto lhs, auto rhs) { return lhs * rhs; });
            else
            {
                x *= a.x;
                y *= a.y;
                z *= a.z;
            }
            return *this;
        }
        /// @brief Divide corresponding coordinates in place, independently in every SIMD lane.
        /// @return A reference to the updated vector.
        forcedinline vec3& operator/=(const vec3& a) noexcept
        {
            if constexpr (detail::vec3_flat_divide_v<T>)
                *this = detail::vec3_flat_divide(*this, a);
            else if constexpr (detail::vec3_native_narrow_v<T>)
                *this = detail::vec3_wide_divide(*this, a);
            else if constexpr (INSTRSET >= 8 && Layout == vec3_layout::legacy && std::is_same_v<T, double>)
                *this = detail::vec3_spatial_divide(*this, a);
            else
            {
                x /= a.x;
                y /= a.y;
                z /= a.z;
            }
            return *this;
        }

        /// @brief Add corresponding coordinates independently in every SIMD lane.
        forcedinline vec3 operator+(const vec3& a) const noexcept
        {
            if constexpr (detail::vec3_arithmetic_v<T, Layout>)
                return detail::vec3_arithmetic(*this, a, [](auto lhs, auto rhs) { return lhs + rhs; });
            else
                return {x + a.x, y + a.y, z + a.z};
        }
        /// @brief Subtract corresponding coordinates independently in every SIMD lane.
        forcedinline vec3 operator-(const vec3& a) const noexcept
        {
            if constexpr (detail::vec3_arithmetic_v<T, Layout>)
                return detail::vec3_arithmetic(*this, a, [](auto lhs, auto rhs) { return lhs - rhs; });
            else
                return {x - a.x, y - a.y, z - a.z};
        }
        /// @brief Negate every coordinate in every independent lane.
        forcedinline vec3 operator-() const noexcept
        {
            if constexpr ((INSTRSET >= 8 && std::is_same_v<T, float4>) || detail::vec3_spatial_reduction_v<T, Layout>)
                return detail::vec3_arithmetic_unary<false>(*this);
            else
                return {-x, -y, -z};
        }
        /// @brief Multiply corresponding coordinates independently in every SIMD lane.
        forcedinline vec3 operator*(const vec3& a) const noexcept
        {
            if constexpr (detail::vec3_arithmetic_v<T, Layout>)
                return detail::vec3_arithmetic(*this, a, [](auto lhs, auto rhs) { return lhs * rhs; });
            else
                return {x * a.x, y * a.y, z * a.z};
        }
        /// @brief Divide corresponding coordinates independently in every SIMD lane.
        forcedinline vec3 operator/(const vec3& a) const noexcept
        {
            if constexpr (detail::vec3_flat_divide_v<T>)
                return detail::vec3_flat_divide(*this, a);
            else if constexpr (detail::vec3_native_narrow_v<T>)
                return detail::vec3_wide_divide(*this, a);
            else if constexpr (detail::vec3_spatial_divide_v<T, Layout>)
                return detail::vec3_spatial_divide(*this, a);
            else
                return {x / a.x, y / a.y, z / a.z};
        }

        /// @brief Return numeric one where each coordinate is equal to its counterpart, otherwise zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec3 operator==(const vec3& a) const noexcept
        {
            return {select(x == a.x, T(1), T(0)), select(y == a.y, T(1), T(0)), select(z == a.z, T(1), T(0))};
        }
        /// @brief Compare XYZ across layouts and return the left operand's layout.
        template <typename U, vec3_layout Other>
            requires (!std::is_same_v<vec3, vec3<U, Other>> && std::is_convertible_v<const vec3<U, Other>&, vec3>)
        forcedinline vec3 operator==(const vec3<U, Other>& a) const noexcept
        {
            return operator==(vec3(a));
        }
        /// @brief Return numeric one where each coordinate is greater than its counterpart, otherwise zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec3 operator>(const vec3& a) const noexcept
        {
            if constexpr (detail::vec3_numeric_compare_v<T, Layout>)
                return detail::vec3_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs > rhs; });
            else
                return {select(x > a.x, T(1), T(0)), select(y > a.y, T(1), T(0)), select(z > a.z, T(1), T(0))};
        }
        /// @brief Return numeric one where each coordinate is greater than or equal to its counterpart, otherwise
        /// zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec3 operator>=(const vec3& a) const noexcept
        {
            if constexpr (detail::vec3_numeric_compare_v<T, Layout>)
                return detail::vec3_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs >= rhs; });
            else
                return {select(x >= a.x, T(1), T(0)), select(y >= a.y, T(1), T(0)), select(z >= a.z, T(1), T(0))};
        }
        /// @brief Return numeric one where each coordinate is less than its counterpart, otherwise zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec3 operator<(const vec3& a) const noexcept
        {
            if constexpr (detail::vec3_numeric_compare_v<T, Layout>)
                return detail::vec3_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs < rhs; });
            else
                return {select(x < a.x, T(1), T(0)), select(y < a.y, T(1), T(0)), select(z < a.z, T(1), T(0))};
        }
        /// @brief Return numeric one where each coordinate is less than or equal to its counterpart, otherwise
        /// zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec3 operator<=(const vec3& a) const noexcept
        {
            if constexpr (detail::vec3_numeric_compare_v<T, Layout>)
                return detail::vec3_numeric_compare(*this, a, [](auto lhs, auto rhs) { return lhs <= rhs; });
            else
                return {select(x <= a.x, T(1), T(0)), select(y <= a.y, T(1), T(0)), select(z <= a.z, T(1), T(0))};
        }

        /// @brief Test whether all coordinates are equal to their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> equals(const vec3& a) const noexcept { return x == a.x && y == a.y && z == a.z; }
        /// @brief Test whether all coordinates are greater than their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> greaterThan(const vec3& a) const noexcept
        {
            if constexpr (Layout == vec3_layout::padded && std::is_floating_point_v<T>)
                return detail::vec3_greater_coordinates_spatial(*this, a);
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, float> && Layout == vec3_layout::packed)
                return detail::vec3_greater_coordinates_bounded(*this, a);
            else if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
                return detail::vec3_packed_predicate(*this, a, [](auto lhs,auto rhs) { return lhs > rhs; });
            else
                return x > a.x && y > a.y && z > a.z;
        }
        /// @brief Test whether all coordinates are greater than or equal to their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> greaterThanOrEquals(const vec3& a) const noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
                return detail::vec3_packed_predicate(*this, a, [](auto lhs,auto rhs) { return lhs >= rhs; });
            else if constexpr ((INSTRSET < 5 && std::is_same_v<T, double>) ||
                               (INSTRSET >= 8 && Layout == vec3_layout::packed && std::is_same_v<T, float>))
                return (x >= a.x) & (y >= a.y) & (z >= a.z);
            else
                return x >= a.x && y >= a.y && z >= a.z;
        }
        /// @brief Test whether all coordinates are less than their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> lessThan(const vec3& a) const noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
                return detail::vec3_packed_predicate(*this, a, [](auto lhs,auto rhs) { return lhs < rhs; });
            else if constexpr (INSTRSET >= 8 && Layout == vec3_layout::packed && std::is_same_v<T, float>)
                return (x < a.x) & (y < a.y) & (z < a.z);
            else
                return x < a.x && y < a.y && z < a.z;
        }
        /// @brief Test whether all coordinates are less than or equal to their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> lessThanOrEquals(const vec3& a) const noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
                return detail::vec3_packed_predicate(*this, a, [](auto lhs,auto rhs) { return lhs <= rhs; });
            else if constexpr (INSTRSET >= 8 && Layout == vec3_layout::packed && std::is_same_v<T, float>)
                return (x <= a.x) & (y <= a.y) & (z <= a.z);
            else
                return x <= a.x && y <= a.y && z <= a.z;
        }

        /// @brief Compute the coordinate dot product separately within each independent lane.
        forcedinline T dot(const vec3& a) const noexcept
        {
            if constexpr (detail::vec3_scalar_dot_v<T, Layout>)
                return detail::vec3_scalar_dot(*this, a);
            else
                return x * a.x + y * a.y + z * a.z;
        }
        /// @brief Compute the XYZ cross product separately within each independent lane.
        forcedinline vec3 cross(const vec3& a) const noexcept
        {
            if constexpr (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, double>)
                return detail::vec3_cross_coordinates(*this, a);
            else if constexpr (INSTRSET < 5 && std::is_same_v<T, float16>)
                return detail::vec3_lane_cross(*this, a);
            else if constexpr (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, float>)
                return detail::vec3_paired_cross(*this, a);
            else
                return {y * a.z - z * a.y, z * a.x - x * a.z, x * a.y - y * a.x};
        }

        /// @brief Sum all spatial coordinates separately within each independent lane.
        forcedinline T sum() const noexcept
        {
            if constexpr (detail::vec3_spatial_reduction_v<T, Layout>)
                return detail::vec3_spatial_reduction(*this, [](auto lhs, auto rhs) { return lhs + rhs; });
            else
                return x + y + z;
        }
        /// @brief Multiply all spatial coordinates separately within each independent lane.
        forcedinline T prod() const noexcept
        {
            if constexpr (detail::vec3_spatial_reduction_v<T, Layout>)
                return detail::vec3_spatial_reduction(*this, [](auto lhs, auto rhs) { return lhs * rhs; });
            else
                return x * y * z;
        }
        /// @brief Return the Euclidean norm separately within each independent lane.
        forcedinline T length() const noexcept { return sqrt(lengthSquared()); }
        /// @brief Return the squared coordinate norm separately within each independent lane.
        forcedinline T lengthSquared() const noexcept { return x * x + y * y + z * z; }
        /// @brief Return the norm of the coordinate difference to v, separately in every independent lane.
        forcedinline T distance(const vec3 v) const noexcept
        {
            if constexpr (std::is_floating_point_v<T> && detail::vec3_arithmetic_v<T, Layout>)
                return vec3(x - v.x, y - v.y, z - v.z).length();
            else
                return (*this - v).length();
        }
        /// @brief Return the squared norm of the coordinate difference to v, separately in every independent lane.
        forcedinline T distanceSquared(const vec3 v) const noexcept
        {
            if constexpr (detail::vec3_tail_distance_squared_v<T, Layout> ||
                          (std::is_same_v<T, double> &&
                           (Layout == vec3_layout::padded || (INSTRSET < 5 && Layout == vec3_layout::packed))))
                return detail::vec3_scalar_distance_squared(*this, v);
            else
                return (*this - v).lengthSquared();
        }
        /// @brief Divide in place by length plus scalar epsilon; return this vector by reference. Zero remains
        /// zero.
        forcedinline vec3& normalize() noexcept
        {
            if constexpr (detail::vec3_native_wide_double_v<T>)
                *this = detail::vec3_flat_normalized<false>(*this);
            else if constexpr (detail::vec3_spatial_divide_v<T, Layout>)
            {
                const T denominator = length() + Epsilon<Scalar>;
                x /= denominator;
                y /= denominator;
                z /= denominator;
            }
            else
                *this /= (length() + Epsilon<Scalar>);
            return *this;
        }
        /// @brief Return a copy divided by length plus scalar epsilon; nonzero results are slightly shorter than
        /// unit length.
        forcedinline vec3 normalized() const noexcept
        {
            if constexpr (detail::vec3_native_wide_double_v<T>)
                return detail::vec3_flat_normalized<false>(*this);
            else if constexpr (detail::vec3_spatial_divide_v<T, Layout>)
                return detail::vec3_normalized_scalar_result(*this, length() + Epsilon<Scalar>);
            else
                return *this / (length() + Epsilon<Scalar>);
        }
        /// @brief Normalize in place using the actual length, replacing only zero length with epsilon; return this
        /// vector by reference.
        forcedinline vec3& normalizex() noexcept
        {
            auto len = length();
            auto lr = 1.0f / select(len == T(0), T(Epsilon<Scalar>), len);
            if constexpr (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, double>)
            {
                // Keep the coordinate scaling exposed to the loop vectorizer.
                x *= lr;
                y *= lr;
                z *= lr;
            }
            else
                *this *= lr;
            return *this;
        }
        /// @brief Return a normalized copy using the actual length, replacing only zero length with epsilon.
        forcedinline vec3 normalizedx() const noexcept
        {
            if constexpr (detail::vec3_native_wide_double_v<T>)
                return detail::vec3_flat_normalized<true>(*this);
            else
            {
                auto len = length();
                const T denominator = select(len == T(0), T(Epsilon<Scalar>), len);
                if constexpr (detail::vec3_spatial_divide_v<T, Layout>)
                    return detail::vec3_normalized_scalar_result(*this, denominator);
                else
                    return *this / denominator;
            }
        }
        /// @brief Scale all coordinates if their largest value exceeds lim; this does not limit absolute values or
        /// Euclidean length.
        /// @pre lim is positive; negative-only coordinates are not magnitude-clamped.
        forcedinline vec3 limit(float lim = 1.0f) const noexcept
        {
            T m = max(x, y, z);
            if constexpr (std::is_floating_point_v<T>)
            {
                auto lm = lim / m;
                return select(m > lim, operator*(lm), *this);
            }
            else
            {
                auto tm = m > lim;
                auto lm = lim / m;
                return {select(tm, x * lm, x), select(tm, y * lm, y), select(tm, z * lm, z)};
            }
        }
        /// @brief Draw from a centered coordinate cube and normalize; the distribution is not uniform on the
        /// sphere.
        /// @note Calls to the same instantiation share mutable clock-seeded RNG state and require external
        /// synchronization.
        static forcedinline vec3 fast_unit_random() noexcept
        {
            static int seed =
                (int)(fract(std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count()) * INT_MAX);
            auto x = fast_rand<T>(&seed), y = fast_rand<T>(&seed), z = fast_rand<T>(&seed);
            return (vec3{x, y, z} - 0.5f).normalized();
        }

        /// @brief Draw independent XYZ batches from the caller-owned seed, add offset, and return them.
        /// @param seed Valid mutable RNG state; draws advance this state, including discarded coordinates.
        static forcedinline vec3 xyz_rand(int* seed, const float& offset = -0.5f)
        {
            const T randomX = fast_rand<T>(seed) + offset;
            const T randomY = fast_rand<T>(seed) + offset;
            const T randomZ = fast_rand<T>(seed) + offset;
            return {randomX, randomY, randomZ};
        }

        /// @brief Draw XYZ as xyz_rand does, then set Y to zero.
        /// @param seed Valid mutable RNG state; draws advance this state, including discarded coordinates.
        static forcedinline vec3 xz_rand(int* seed, const float& offset = -0.5f)
        {
            auto result = xyz_rand(seed, offset);
            result.y = T(0);
            return result;
        }

        /// @brief Multiply centered random XYZ by mult.
        /// @param seed Valid mutable RNG state; draws advance this state, including discarded coordinates.
        static forcedinline vec3 xyzmult_rand(int* seed, const vec3 mult) { return xyz_rand(seed) * mult; }

#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)
        /// @brief Return the (x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> xx() const noexcept { return get<0, 0>(); }
        /// @brief Return the (x, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> rr() const noexcept { return get<0, 0>(); }
        /// @brief Return the (x, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> uu() const noexcept { return get<0, 0>(); }
        /// @brief Return the (x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> xy() const noexcept { return get<0, 1>(); }
        /// @brief Return the (x, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> rg() const noexcept { return get<0, 1>(); }
        /// @brief Return the (x, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> uv() const noexcept { return get<0, 1>(); }
        /// @brief Return the (x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> xz() const noexcept { return get<0, 2>(); }
        /// @brief Return the (x, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> rb() const noexcept { return get<0, 2>(); }
        /// @brief Return the (x, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> uw() const noexcept { return get<0, 2>(); }
        /// @brief Return the (y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> yx() const noexcept { return get<1, 0>(); }
        /// @brief Return the (y, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> gr() const noexcept { return get<1, 0>(); }
        /// @brief Return the (y, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> vu() const noexcept { return get<1, 0>(); }
        /// @brief Return the (y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> yy() const noexcept { return get<1, 1>(); }
        /// @brief Return the (y, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> gg() const noexcept { return get<1, 1>(); }
        /// @brief Return the (y, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> vv() const noexcept { return get<1, 1>(); }
        /// @brief Return the (y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> yz() const noexcept { return get<1, 2>(); }
        /// @brief Return the (y, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> gb() const noexcept { return get<1, 2>(); }
        /// @brief Return the (y, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> vw() const noexcept { return get<1, 2>(); }
        /// @brief Return the (z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> zx() const noexcept { return get<2, 0>(); }
        /// @brief Return the (z, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> br() const noexcept { return get<2, 0>(); }
        /// @brief Return the (z, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> wu() const noexcept { return get<2, 0>(); }
        /// @brief Return the (z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> zy() const noexcept { return get<2, 1>(); }
        /// @brief Return the (z, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> bg() const noexcept { return get<2, 1>(); }
        /// @brief Return the (z, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> wv() const noexcept { return get<2, 1>(); }
        /// @brief Return the (z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> zz() const noexcept { return get<2, 2>(); }
        /// @brief Return the (z, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> bb() const noexcept { return get<2, 2>(); }
        /// @brief Return the (z, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> ww() const noexcept { return get<2, 2>(); }
#endif

        /// @brief Return the (x, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 xxx() const noexcept { return get<0, 0, 0>(); }
        /// @brief Return the (x, x, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 rrr() const noexcept { return get<0, 0, 0>(); }
        /// @brief Return the (x, x, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 uuu() const noexcept { return get<0, 0, 0>(); }
        /// @brief Return the (x, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 xxy() const noexcept { return get<0, 0, 1>(); }
        /// @brief Return the (x, x, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 rrg() const noexcept { return get<0, 0, 1>(); }
        /// @brief Return the (x, x, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 uuv() const noexcept { return get<0, 0, 1>(); }
        /// @brief Return the (x, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 xxz() const noexcept { return get<0, 0, 2>(); }
        /// @brief Return the (x, x, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 rrb() const noexcept { return get<0, 0, 2>(); }
        /// @brief Return the (x, x, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 uuw() const noexcept { return get<0, 0, 2>(); }
        /// @brief Return the (x, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 xyx() const noexcept { return get<0, 1, 0>(); }
        /// @brief Return the (x, y, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 rgr() const noexcept { return get<0, 1, 0>(); }
        /// @brief Return the (x, y, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 uvu() const noexcept { return get<0, 1, 0>(); }
        /// @brief Return the (x, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 xyy() const noexcept { return get<0, 1, 1>(); }
        /// @brief Return the (x, y, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 rgg() const noexcept { return get<0, 1, 1>(); }
        /// @brief Return the (x, y, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 uvv() const noexcept { return get<0, 1, 1>(); }
        /// @brief Return the (x, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 xyz() const noexcept { return get<0, 1, 2>(); }
        /// @brief Return the (x, y, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 rgb() const noexcept { return get<0, 1, 2>(); }
        /// @brief Return the (x, y, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 uvw() const noexcept { return get<0, 1, 2>(); }
        /// @brief Return the (x, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 xzx() const noexcept { return get<0, 2, 0>(); }
        /// @brief Return the (x, z, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 rbr() const noexcept { return get<0, 2, 0>(); }
        /// @brief Return the (x, z, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 uwu() const noexcept { return get<0, 2, 0>(); }
        /// @brief Return the (x, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 xzy() const noexcept { return get<0, 2, 1>(); }
        /// @brief Return the (x, z, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 rbg() const noexcept { return get<0, 2, 1>(); }
        /// @brief Return the (x, z, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 uwv() const noexcept { return get<0, 2, 1>(); }
        /// @brief Return the (x, z, z) swizzle as a copy, preserving every independent SIMD lane.
    forcedinline vec3 xzz() const noexcept { return get<0, 2, 2>(); }
        /// @brief Return the (x, z, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 rbb() const noexcept { return get<0, 2, 2>(); }
        /// @brief Return the (x, z, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 uww() const noexcept { return get<0, 2, 2>(); }
        /// @brief Return the (y, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 yxx() const noexcept { return get<1, 0, 0>(); }
        /// @brief Return the (y, x, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 grr() const noexcept { return get<1, 0, 0>(); }
        /// @brief Return the (y, x, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 vuu() const noexcept { return get<1, 0, 0>(); }
        /// @brief Return the (y, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 yxy() const noexcept { return get<1, 0, 1>(); }
        /// @brief Return the (y, x, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 grg() const noexcept { return get<1, 0, 1>(); }
        /// @brief Return the (y, x, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 vuv() const noexcept { return get<1, 0, 1>(); }
        /// @brief Return the (y, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 yxz() const noexcept { return get<1, 0, 2>(); }
        /// @brief Return the (y, x, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 grb() const noexcept { return get<1, 0, 2>(); }
        /// @brief Return the (y, x, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 vuw() const noexcept { return get<1, 0, 2>(); }
        /// @brief Return the (y, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 yyx() const noexcept { return get<1, 1, 0>(); }
        /// @brief Return the (y, y, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 ggr() const noexcept { return get<1, 1, 0>(); }
        /// @brief Return the (y, y, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 vvu() const noexcept { return get<1, 1, 0>(); }
        /// @brief Return the (y, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 yyy() const noexcept { return get<1, 1, 1>(); }
        /// @brief Return the (y, y, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 ggg() const noexcept { return get<1, 1, 1>(); }
        /// @brief Return the (y, y, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 vvv() const noexcept { return get<1, 1, 1>(); }
        /// @brief Return the (y, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 yyz() const noexcept { return get<1, 1, 2>(); }
        /// @brief Return the (y, y, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 ggb() const noexcept { return get<1, 1, 2>(); }
        /// @brief Return the (y, y, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 vvw() const noexcept { return get<1, 1, 2>(); }
        /// @brief Return the (y, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 yzx() const noexcept { return get<1, 2, 0>(); }
        /// @brief Return the (y, z, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 gbr() const noexcept { return get<1, 2, 0>(); }
        /// @brief Return the (y, z, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 vwu() const noexcept { return get<1, 2, 0>(); }
        /// @brief Return the (y, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 yzy() const noexcept { return get<1, 2, 1>(); }
        /// @brief Return the (y, z, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 gbg() const noexcept { return get<1, 2, 1>(); }
        /// @brief Return the (y, z, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 vwv() const noexcept { return get<1, 2, 1>(); }
        /// @brief Return the (y, z, z) swizzle as a copy, preserving every independent SIMD lane.
    forcedinline vec3 yzz() const noexcept { return get<1, 2, 2>(); }
        /// @brief Return the (y, z, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 gbb() const noexcept { return get<1, 2, 2>(); }
        /// @brief Return the (y, z, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 vww() const noexcept { return get<1, 2, 2>(); }
        /// @brief Return the (z, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 zxx() const noexcept { return get<2, 0, 0>(); }
        /// @brief Return the (z, x, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 brr() const noexcept { return get<2, 0, 0>(); }
        /// @brief Return the (z, x, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 wuu() const noexcept { return get<2, 0, 0>(); }
        /// @brief Return the (z, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 zxy() const noexcept { return get<2, 0, 1>(); }
        /// @brief Return the (z, x, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 brg() const noexcept { return get<2, 0, 1>(); }
        /// @brief Return the (z, x, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 wuv() const noexcept { return get<2, 0, 1>(); }
        /// @brief Return the (z, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 zxz() const noexcept { return get<2, 0, 2>(); }
        /// @brief Return the (z, x, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 brb() const noexcept { return get<2, 0, 2>(); }
        /// @brief Return the (z, x, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 wuw() const noexcept { return get<2, 0, 2>(); }
        /// @brief Return the (z, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 zyx() const noexcept { return get<2, 1, 0>(); }
        /// @brief Return the (z, y, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 bgr() const noexcept { return get<2, 1, 0>(); }
        /// @brief Return the (z, y, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 wvu() const noexcept { return get<2, 1, 0>(); }
        /// @brief Return the (z, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 zyy() const noexcept { return get<2, 1, 1>(); }
        /// @brief Return the (z, y, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 bgg() const noexcept { return get<2, 1, 1>(); }
        /// @brief Return the (z, y, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 wvv() const noexcept { return get<2, 1, 1>(); }
        /// @brief Return the (z, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 zyz() const noexcept { return get<2, 1, 2>(); }
        /// @brief Return the (z, y, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 bgb() const noexcept { return get<2, 1, 2>(); }
        /// @brief Return the (z, y, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 wvw() const noexcept { return get<2, 1, 2>(); }
        /// @brief Return the (z, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 zzx() const noexcept { return get<2, 2, 0>(); }
        /// @brief Return the (z, z, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 bbr() const noexcept { return get<2, 2, 0>(); }
        /// @brief Return the (z, z, x) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 wwu() const noexcept { return get<2, 2, 0>(); }
        /// @brief Return the (z, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 zzy() const noexcept { return get<2, 2, 1>(); }
        /// @brief Return the (z, z, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 bbg() const noexcept { return get<2, 2, 1>(); }
        /// @brief Return the (z, z, y) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 wwv() const noexcept { return get<2, 2, 1>(); }
        /// @brief Return the (z, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3 zzz() const noexcept { return get<2, 2, 2>(); }
        /// @brief Return the (z, z, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 bbb() const noexcept { return get<2, 2, 2>(); }
        /// @brief Return the (z, z, z) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3 www() const noexcept { return get<2, 2, 2>(); }

        /// @brief Return the template-selected coordinate or coordinate swizzle; indices select coordinates, not
        /// SIMD lanes.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0> forcedinline T get() const noexcept
        {
            return coordinate<A0>();
        }
        /// @brief Assign the template-selected coordinates in argument order; repeated indices are overwritten by
        /// later arguments.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0> forcedinline void set(T a0) noexcept
        {
            if constexpr (detail::vec3_set_padded_blend_v<T, Layout, A0>)
                detail::vec3_set_padded_full<A0>(*this, a0);
            else if constexpr (detail::emulated_component_v<T>)
                detail::vec3_set_emulated<A0>(*this, a0);
            else if constexpr (detail::vec3_set_scalar_copy_v<T, Layout, A0>)
                detail::vec3_set_scalar_copy<A0>(*this, a0);
            else
            {
                coordinate<A0>() = a0;
            }
        }
#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)
        /// @brief Return the template-selected coordinate or coordinate swizzle; indices select coordinates, not
        /// SIMD lanes.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1> forcedinline vec2<T> get() const noexcept
        {
            if constexpr (Layout == vec3_layout::padded && INSTRSET < 5 &&
                          ((A0 == 0 && A1 == 2) || (A0 == 2 && A1 == 0) ||
                           (std::is_same_v<T, double> && A0 == A1 && A0 != 1)))
            {
                static_assert(A0 >= 0 && A0 < 3 && A1 >= 0 && A1 < 3);
                using V = Vector_t<T, 4>;
                const V coordinates = permute4<A0, A1, -1, -1>(std::bit_cast<V>(*this));
                return vec2<T>(coordinates.extract(0), coordinates.extract(1));
            }
            else if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4> && A0 == A1)
                return vec2<T>(coordinate<A0>());
            else
                return {coordinate<A0>(), coordinate<A1>()};
        }
#endif
        /// @brief Assign the template-selected coordinates in argument order; repeated indices are overwritten by
        /// later arguments.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1> forcedinline void set(T a0, T a1) noexcept
        {
            if constexpr (detail::vec3_set_padded_blend_v<T, Layout, A0, A1>)
                detail::vec3_set_padded_full<A0, A1>(*this, a0, a1);
            else if constexpr (detail::emulated_component_v<T>)
                detail::vec3_set_emulated<A0, A1>(*this, a0, a1);
            else if constexpr (detail::vec3_set_scalar_copy_v<T, Layout, A0, A1>)
                detail::vec3_set_scalar_copy<A0, A1>(*this, a0, a1);
            else
            {
                coordinate<A0>() = a0;
                coordinate<A1>() = a1;
            }
        }
        /// @brief Return the template-selected coordinate or coordinate swizzle; indices select coordinates, not
        /// SIMD lanes.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1, int A2> forcedinline vec3 get() const noexcept
        {
            if constexpr (Layout == vec3_layout::padded && INSTRSET < 5)
                return detail::vec3_padded_swizzle<A0, A1, A2>(*this);
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, float4> && (A0 == A1 || A0 == A2))
            {
                vec3 result;
                detail::vec3_store_pair(result, coordinate<A0>(), coordinate<A1>(), coordinate<A2>());
                return result;
            }
            else
                return {coordinate<A0>(), coordinate<A1>(), coordinate<A2>()};
        }
        /// @brief Assign the template-selected coordinates in argument order; repeated indices are overwritten by
        /// later arguments.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1, int A2> forcedinline void set(T a0, T a1, T a2) noexcept
        {
            if constexpr (detail::vec3_set_padded_blend_v<T, Layout, A0, A1, A2>)
                detail::vec3_set_padded_full<A0, A1, A2>(*this, a0, a1, a2);
            else if constexpr (detail::emulated_component_v<T>)
                detail::vec3_set_emulated<A0, A1, A2>(*this, a0, a1, a2);
            else if constexpr (detail::vec3_set_scalar_copy_v<T, Layout, A0, A1, A2>)
                detail::vec3_set_scalar_copy<A0, A1, A2>(*this, a0, a1, a2);
            else
            {
                coordinate<A0>() = a0;
                coordinate<A1>() = a1;
                coordinate<A2>() = a2;
            }
        }

        /**
		 * Stores vec3 into arr
		 */
        /// @brief Write exactly 3 coordinate objects of type T to arr.
        /// @pre arr supplies at least 3 valid T objects; these are coordinate batches, not interleaved scalar
        /// points.
        forcedinline void store(T* arr) const noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_floating_point_v<T>)
                detail::vec3_store_coordinates(*this, arr);
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, float4>)
                detail::vec3_store_pair(*this, arr);
            else
            {
                arr[0] = x;
                arr[1] = y;
                arr[2] = z;
            }
        }
        /// @brief Write exactly 3 coordinate objects of type T to arr.
        /// @pre arr supplies at least 3 valid T objects; these are coordinate batches, not interleaved scalar
        /// points.
        /// @pre Storage meets T object alignment; this vec3 form performs ordinary coordinate assignments.
        forcedinline void store_a(T* arr) const noexcept
        {
            store(arr);
        }

        /**
		 * Loads arr into vec3
		 */
        /// @brief Read exactly 3 coordinate objects of type T from arr.
        /// @pre arr supplies at least 3 valid T objects; these are coordinate batches, not interleaved scalar
        /// points.
        forcedinline void load(const T* arr) noexcept
        {
            if constexpr (std::is_floating_point_v<T> &&
                          (INSTRSET < 5 || (INSTRSET >= 8 && Layout != vec3_layout::packed)))
                detail::vec3_load_coordinates(*this, arr);
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, float4>)
                detail::vec3_store_pair(*this, arr[0], arr[1], arr[2]);
            else
            {
                x = arr[0];
                y = arr[1];
                z = arr[2];
            }
        }
        /// @brief Read exactly 3 coordinate objects of type T from arr.
        /// @pre arr supplies at least 3 valid T objects; these are coordinate batches, not interleaved scalar
        /// points.
        /// @pre Storage meets T object alignment; this vec3 form performs ordinary coordinate assignments.
        forcedinline void load_a(const T* arr) noexcept
        {
            load(arr);
        }

        /**
		 * Loads double arr[3] into vec3f
		 */
        /// @brief Read 3 doubles from arr and convert them to the float coordinates.
        /// @pre arr supplies at least 3 readable double objects.
        template <typename F = float> forcedinline void load(typename std::enable_if_t<std::is_same_v<T, F>, const double*> arr) noexcept
        {
            if constexpr (INSTRSET < 5 || (INSTRSET >= 8 && Layout != vec3_layout::packed))
            {
                const auto coordinates = to_float(double4().load_partial(3, arr));
                x = coordinates.extract(0);
                y = coordinates.extract(1);
                z = coordinates.extract(2);
            }
            else
            {
                x = T(arr[0]);
                y = T(arr[1]);
                z = T(arr[2]);
            }
        }

        /// @brief Return the scalar/VCL floating element-type code for this coordinate type.
        static constexpr int elementtype()
        {
            if constexpr (std::is_same_v<T, float>)
                return 16;
            else if constexpr (std::is_same_v<T, double>)
                return 17;
            else
                return T::elementtype();
        }

    private:
        template <int Index, typename Self> static constexpr auto& coordinateOf(Self& self) noexcept
        {
            static_assert(Index >= 0 && Index < size(), "vec3 coordinate index out of range");
            if constexpr (Index == 0)
                return self.x;
            else if constexpr (Index == 1)
                return self.y;
            else
                return self.z;
        }

        template <int Index> constexpr T& coordinate() noexcept { return coordinateOf<Index>(*this); }
        template <int Index> constexpr const T& coordinate() const noexcept { return coordinateOf<Index>(*this); }
    };
#endif //GFXMATH_VEC3

	/*
	* ----------------------------------------------------------------
	* vec4 class
	* ----------------------------------------------------------------
	*/
#if defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
    /// @brief A 4-coordinate spatial vector, or independent spatial vectors batched by coordinate.
    /// @tparam T Scalar float/double or a supported native SIMD component type.
    /// @details Each coordinate stores one T; packed T lanes represent independent vectors.
    /// Geometry reduces coordinates within each lane. size() is the coordinate count, not the lane count.
    /// Comparisons return numeric coordinate vectors; named predicates return Boolean/mask results.
    /// @see docs/gfxmath-api.md
    template <typename T> class vec4
    {
    public:
        /// @brief Scalar float/double type of one coordinate lane.
        using Scalar = Scalar_t<T>;
        /// @brief Aggregate containing exactly 4 coordinate objects of type T.
        struct Value
        {
            /// @brief Coordinate objects in spatial coordinate order; packed coordinates retain their own SIMD
            /// lanes.
            T _[4];
        };
        /// @brief Return the fixed coordinate count (4), not the number of SIMD lanes.
        static constexpr int size() { return 4; }
        union
        {
            struct
            {
                /// @brief Spatial X/Y/Z/W coordinates; norms and dot products include W.
                T x, y, z, w;
            };
            struct
            {
                /// @brief Color-channel aliases R/G/B/A for X/Y/Z/W.
                T r, g, b, a;
            };
            /// @brief Legacy coordinate-array overlay; prefer coordinate and transfer methods for ordinary access.
            Value value;
            /// @brief Legacy coordinate-array overlay; this is not an array of interleaved scalar points for packed
            /// T.
            T array[4];
            /// @brief Legacy native storage overlay; it represents the whole spatial vector only for compatible
            /// scalar layouts.
            /// @note For packed component types, use X/Y/Z/W rather than treating this as the complete vector.
            Vector_t<T, 4> vcl;
            struct
            {
                T _dummy[3];
                struct
                {
                    /// @brief Auxiliary ten-bit red code overlaid at W storage; use getR10/setR10.
                    uint32_t r10 : 10;
                    /// @brief Auxiliary ten-bit green code overlaid at W storage; use getG10/setG10.
                    uint32_t g10 : 10;
                    /// @brief Auxiliary ten-bit blue code overlaid at W storage; use getB10/setB10.
                    uint32_t b10 : 10;
                };
            };
        };

        /// @brief Decode the auxiliary R10 field as its ten-bit unsigned fraction (code / 1024).
        constexpr float getR10() const { return std::bit_cast<float>(0x3f800000u | (r10 << 13)) - 1; }
        /// @brief Decode the auxiliary G10 field as its ten-bit unsigned fraction (code / 1024).
        constexpr float getG10() const { return std::bit_cast<float>(0x3f800000u | (g10 << 13)) - 1; }
        /// @brief Decode the auxiliary B10 field as its ten-bit unsigned fraction (code / 1024).
        constexpr float getB10() const { return std::bit_cast<float>(0x3f800000u | (b10 << 13)) - 1; }
        /// @brief Store a fraction in the auxiliary R10 field without replacing the numeric RGB coordinates.
        /// @pre The input is finite and lies in [0, 1).
        forcedinline void setR10(float channel) { r10 = (std::bit_cast<uint32_t>(channel + 1) & 0x007fe000u) >> 13; }
        /// @brief Store a fraction in the auxiliary G10 field without replacing the numeric RGB coordinates.
        /// @pre The input is finite and lies in [0, 1).
        forcedinline void setG10(float channel) { g10 = (std::bit_cast<uint32_t>(channel + 1) & 0x007fe000u) >> 13; }
        /// @brief Store a fraction in the auxiliary B10 field without replacing the numeric RGB coordinates.
        /// @pre The input is finite and lies in [0, 1).
        forcedinline void setB10(float channel) { b10 = (std::bit_cast<uint32_t>(channel + 1) & 0x007fe000u) >> 13; }

        /// @brief Construct a zero vector in every coordinate and independent lane.
        constexpr forcedinline vec4() : x(0), y(0), z(0), w(0)
        {
            if constexpr (detail::vec4_component_pair_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec4_store_component_pairs(*this);
        }
        /// @brief Broadcast the supplied value to every coordinate and, for a scalar input, every SIMD lane.
        constexpr forcedinline vec4(T v)
            : x(detail::copy_component(v)), y(detail::copy_component(v)),
              z(detail::copy_component(v)), w(detail::copy_component(v))
        {
            if constexpr (detail::vec4_component_pair_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec4_store_component_pairs(*this);
        }
        /// @brief Broadcast the supplied value to every coordinate and, for a scalar input, every SIMD lane.
        template <typename Q = T, typename std::enable_if_t<!std::is_arithmetic_v<Q>, bool> = true>
        constexpr forcedinline vec4(Scalar v) : x(v), y(v), z(v), w(v)
        {
            if constexpr (INSTRSET >= 8 && std::is_same_v<T, double2>)
                if (!std::is_constant_evaluated())
                {
                    detail::vec4_check_coordinate_storage<T>();
                    const T lane(v);
                    const double4 pair(lane, lane);
                    std::memcpy(static_cast<void*>(&x), &pair, sizeof(pair));
                    std::memcpy(static_cast<void*>(&z), &pair, sizeof(pair));
                }
        }
        /// @brief Assemble coordinates in argument order; omitted trailing coordinates are zero.
        constexpr forcedinline vec4(T x, T y, T z, T w = {})
            : x(detail::copy_component(x)), y(detail::copy_component(y)),
              z(detail::copy_component(z)), w(detail::copy_component(w))
        {
            if constexpr (detail::vec4_component_pair_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec4_store_component_pairs(*this);
        }
#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)
        /// @brief Assemble coordinates in argument order; omitted trailing coordinates are zero.
        constexpr forcedinline vec4(T x, T y, const vec2<T> v2)
            : x(detail::copy_component(x)), y(detail::copy_component(y)),
              z(detail::copy_component(v2.x)), w(detail::copy_component(v2.y))
        {
            if constexpr (detail::vec4_native_pair_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec4_store_component_pairs(*this);
        }
        /// @brief Assemble coordinates in argument order; omitted trailing coordinates are zero.
        constexpr forcedinline vec4(T x, const vec2<T> v2, T w)
            : x(detail::copy_component(x)), y(detail::copy_component(v2.x)),
              z(detail::copy_component(v2.y)), w(detail::copy_component(w))
        {
            if constexpr (detail::vec4_native_pair_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec4_store_component_pairs(*this);
        }
        /// @brief Assemble coordinates in argument order; omitted trailing coordinates are zero.
        constexpr forcedinline vec4(const vec2<T> v2, T z = {}, T w = {}) : vec4(v2.x, v2.y, z, w) {}
        /// @brief Assemble coordinates in argument order; omitted trailing coordinates are zero.
        constexpr forcedinline vec4(const vec2<T> v1, const vec2<T> v2) : vec4(v1.x, v1.y, v2.x, v2.y) {}
#endif
#if defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
        /// @brief Assemble coordinates in argument order; omitted trailing coordinates are zero.
        constexpr forcedinline vec4(T x, const vec3<T> v3) : vec4(x, v3.x, v3.y, v3.z) {}
        /// @brief Assemble coordinates in argument order; omitted trailing coordinates are zero.
        constexpr forcedinline vec4(const vec3<T> v3, T w = {})
            : x(detail::copy_component(v3.x)), y(detail::copy_component(v3.y)),
              z(detail::copy_component(v3.z)), w(detail::copy_component(w))
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
                if (!std::is_constant_evaluated())
                {
                    auto coordinates = detail::vec3_bounded_spatial(v3);
                    coordinates.insert(3, w);
                    vcl = coordinates;
                }

            if constexpr (detail::vec4_native_pair_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec4_store_component_pairs(*this);
            if constexpr (detail::vec4_emulated_pair_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec4_copy_subvector<3>(this->x, v3);
        }
        /// @brief Append W to a packed or padded XYZ vector.
        template <vec3_layout Layout>
            requires (Layout != vec3_layout::legacy)
        constexpr explicit vec4(const vec3<T, Layout>& v3, T w = {}) : x(v3.x), y(v3.y), z(v3.z), w(w)
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double> && Layout == vec3_layout::padded)
                if (!std::is_constant_evaluated())
                {
                    auto coordinates = std::bit_cast<Vector_t<T, 4>>(v3);
                    coordinates.insert(3, w);
                    vcl = coordinates;
                }
        }
#endif
        /// @brief Construct a scalar-component spatial vector from its native four-coordinate VCL representation.
        template <typename Q = T, typename std::enable_if_t<std::is_arithmetic_v<Q>, bool> = true>
        constexpr forcedinline vec4(const Vector_t<Q, 4> v) : vcl(v)
        {
        }
        /// @brief Copy compatible coordinates, converting scalar precision or broadcasting scalar coordinates when
        /// needed.
        constexpr forcedinline vec4(const vec4& v)
            : x(detail::copy_component(v.x)), y(detail::copy_component(v.y)),
              z(detail::copy_component(v.z)), w(detail::copy_component(v.w))
        {
            if constexpr ((INSTRSET < 5 && std::is_same_v<T, float>) || detail::vec4_component_pair_v<T> || detail::emulated_component_v<T>)
                if (!std::is_constant_evaluated())
                {
                    detail::vec4_check_coordinate_storage<T>();
                    std::memcpy(static_cast<void*>(&x), &v.x, 4 * sizeof(T));
                }
        }
        constexpr forcedinline vec4& operator=(const vec4&) = default;
        /// @brief Copy compatible coordinates, converting scalar precision or broadcasting scalar coordinates when
        /// needed.
        template <typename Q = T, typename std::enable_if_t<!std::is_arithmetic_v<Q>, bool> = true>
        constexpr forcedinline vec4(const vec4<Scalar>& v) : x(v.x), y(v.y), z(v.z), w(v.w)
        {
        }
        /// @brief Construct from the coordinate-array storage wrapper.
        constexpr forcedinline vec4(const Value& v) : value(v)
        {
            if constexpr (detail::vec4_component_pair_v<T> || detail::emulated_component_v<T>)
                if (!std::is_constant_evaluated())
                    std::memcpy(value._, v._, 4 * sizeof(T));
        }
        /// @brief Copy compatible coordinates, converting scalar precision or broadcasting scalar coordinates when
        /// needed.
        template <typename FP,
            typename std::enable_if_t<!std::is_same_v<T, FP> && std::is_floating_point_v<T> && std::is_floating_point_v<FP>, bool> = true>
        constexpr forcedinline vec4(const vec4<FP>& v) : x(T(v.x)), y(T(v.y)), z(T(v.z)), w(T(v.w))
        {
        }
        /// @brief Construct from exactly 4 coordinate objects in memory.
        /// @pre v points to at least 4 readable T objects.
        template <typename Q, typename std::enable_if_t<std::is_same_v<Q, T>, bool> = true>
        constexpr forcedinline vec4(const Q* v)
            : x(detail::copy_component(v[0])), y(detail::copy_component(v[1])),
              z(detail::copy_component(v[2])), w(detail::copy_component(v[3]))
        {
            if constexpr (detail::vec4_native_pair_v<T>)
                if (!std::is_constant_evaluated())
                    detail::vec4_store_component_pairs(*this);
            if constexpr (detail::vec4_emulated_pair_v<T>)
                if (!std::is_constant_evaluated())
                {
                    detail::vec4_check_coordinate_storage<T>();
                    std::memcpy(static_cast<void*>(&x), v, 4 * sizeof(T));
                }
        }

        /// @brief Return a copy of XYZ with W replaced by ww in every independent lane.
        forcedinline vec4 withW(T ww) const noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
            {
                auto coordinates = vcl;
                coordinates.insert(3, ww);
                return vec4(coordinates);
            }
            else return {x, y, z, ww};
        }

        /// @brief Replace one independent spatial SIMD lane; scalar-component vectors replace the whole value.
        /// @pre index is a valid zero-based independent lane index; use zero for a scalar-component vector.
        forcedinline void insert(int index, const vec4<Scalar>& point)
        {
            if constexpr (elements_v<T> > 1)
            {
                x.insert(index, point.x);
                y.insert(index, point.y);
                z.insert(index, point.z);
                w.insert(index, point.w);
            }
            else
                *this = point;
        }

        /// @brief Copy one independent spatial SIMD lane; scalar-component vectors return the whole value.
        /// @pre index is a valid zero-based independent lane index; use zero for a scalar-component vector.
        forcedinline vec4<Scalar> extract(int index) const
        {
            if constexpr (detail::vec4_lane_bytes_v<T>)
                return {detail::vec4_extract_lane(x, index), detail::vec4_extract_lane(y, index),
                        detail::vec4_extract_lane(z, index), detail::vec4_extract_lane(w, index)};
            else if constexpr (elements_v<T> > 1)
                return {x.extract(index), y.extract(index), z.extract(index), w.extract(index)};
            else
                return *this;
        }

        /// @brief Copy one independent spatial lane, as extract(index) does; this is not coordinate indexing.
        /// @pre index is a valid zero-based lane index.
        forcedinline vec4<Scalar> operator[](int index) const
        {
            // The component extraction path avoids additional temporary copies
            // when indexing these emulated 256-bit components.
            if constexpr (INSTRSET < 5 && (std::is_same_v<T, float8> || std::is_same_v<T, double4>))
                return {x.extract(index), y.extract(index), z.extract(index), w.extract(index)};
            else
                return extract(index);
        }

        /// @brief Append the argument's independent lanes after this vector's lanes in every coordinate.
        template <typename Q = T,
            typename std::enable_if_t<!std::is_arithmetic_v<Q> && !std::is_void_v<Vector_t<Scalar_t<Q>, elements_v<Q> * 2>>, bool> = true>
        forcedinline const auto concatenate2(const vec4 a) const noexcept
        {
            using CT = Vector_t<Scalar, elements_v<T> * 2>;
            return vec4<CT>(CT(x, a.x), CT(y, a.y), CT(z, a.z), CT(w, a.w));
        }

        /// @brief Copy the lower half of the independent lanes in every coordinate, when the half-width exists.
        template <typename Q = T,
            typename std::enable_if_t<!std::is_arithmetic_v<Q> && !std::is_void_v<Vector_t<Scalar_t<Q>, elements_v<Q> / 2>>, bool> = true>
        forcedinline const auto get_low() const noexcept
        {
            using CT = Vector_t<Scalar, elements_v<T> / 2>;
            if constexpr (elements_v<T> == 2)
            {
                return vec4<CT>(x.extract(0), y.extract(0), z.extract(0), w.extract(0));
            }
            else
            {
                return vec4<CT>(x.get_low(), y.get_low(), z.get_low(), w.get_low());
            }
        }

        /// @brief Copy the upper half of the independent lanes in every coordinate, when the half-width exists.
        template <typename Q = T,
            typename std::enable_if_t<!std::is_arithmetic_v<Q> && !std::is_void_v<Vector_t<Scalar_t<Q>, elements_v<Q> / 2>>, bool> = true>
        forcedinline const auto get_high() const noexcept
        {
            using CT = Vector_t<Scalar, elements_v<T> / 2>;
            if constexpr (elements_v<T> == 2)
            {
                return vec4<CT>(x.extract(1), y.extract(1), z.extract(1), w.extract(1));
            }
            else
            {
                return vec4<CT>(x.get_high(), y.get_high(), z.get_high(), w.get_high());
            }
        }

        /// @brief Add corresponding coordinates in place, independently in every SIMD lane.
        /// @return A reference to the updated vector.
        forcedinline vec4& operator+=(const vec4 v) noexcept
        {
            if constexpr (detail::vec4_scalar_tail_arithmetic_v<T>)
            {
                *this = detail::vec4_spatial_arithmetic_tail(*this, v, [](auto lhs, auto rhs) { return lhs + rhs; });
            }
            else if constexpr (detail::vec4_pair_arithmetic_v<T>)
            {
                *this = detail::vec4_pair_arithmetic(*this, v, [](auto lhs, auto rhs) { return lhs + rhs; });
            }
            else if constexpr (elements_v<T> == 1 && !std::is_same_v<T, double>)
            {
                vcl += v.vcl;
            }
            else
            {
                x += v.x;
                y += v.y;
                z += v.z;
                w += v.w;
            }

            return *this;
        }
        /// @brief Subtract corresponding coordinates in place, independently in every SIMD lane.
        /// @return A reference to the updated vector.
        forcedinline vec4& operator-=(const vec4 v) noexcept
        {
            if constexpr (detail::vec4_scalar_tail_arithmetic_v<T>)
            {
                *this = detail::vec4_spatial_arithmetic_tail(*this, v, [](auto lhs, auto rhs) { return lhs - rhs; });
            }
            else if constexpr (detail::vec4_pair_arithmetic_v<T>)
            {
                *this = detail::vec4_pair_arithmetic(*this, v, [](auto lhs, auto rhs) { return lhs - rhs; });
            }
            else if constexpr (elements_v<T> == 1 && !std::is_same_v<T, double>)
            {
                vcl -= v.vcl;
            }
            else
            {
                x -= v.x;
                y -= v.y;
                z -= v.z;
                w -= v.w;
            }

            return *this;
        }
        /// @brief Multiply corresponding coordinates in place, independently in every SIMD lane.
        /// @return A reference to the updated vector.
        forcedinline vec4& operator*=(const vec4 v) noexcept
        {
            if constexpr (detail::vec4_scalar_tail_arithmetic_v<T>)
            {
                *this = detail::vec4_spatial_arithmetic_tail(*this, v, [](auto lhs, auto rhs) { return lhs * rhs; });
            }
            else if constexpr (detail::vec4_pair_arithmetic_v<T>)
            {
                *this = detail::vec4_pair_arithmetic(*this, v, [](auto lhs, auto rhs) { return lhs * rhs; });
            }
            else if constexpr (elements_v<T> == 1 && !std::is_same_v<T, double>)
            {
                vcl *= v.vcl;
            }
            else
            {
                x *= v.x;
                y *= v.y;
                z *= v.z;
                w *= v.w;
            }

            return *this;
        }
        /// @brief Divide corresponding coordinates in place, independently in every SIMD lane.
        /// @return A reference to the updated vector.
        forcedinline vec4& operator/=(const vec4 v) noexcept
        {
            if constexpr (detail::vec4_native_pair_v<T>)
            {
                *this = detail::vec4_wide_divide(*this, v);
            }
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, double>)
            {
                vcl = Vector_t<T, 4>(double2(x, y) / double2(v.x, v.y),
                                     double2(z, w) / double2(v.z, v.w));
            }
            else if constexpr (elements_v<T> == 1)
            {
                vcl /= v.vcl;
            }
            else
            {
                x /= v.x;
                y /= v.y;
                z /= v.z;
                w /= v.w;
            }

            return *this;
        }
        /// @brief Add corresponding coordinates independently in every SIMD lane.
        forcedinline vec4 operator+(const vec4 v) const noexcept
        {
            if constexpr (detail::vec4_scalar_tail_arithmetic_v<T>)
            {
                return detail::vec4_spatial_arithmetic_tail(*this, v, [](auto lhs, auto rhs) { return lhs + rhs; });
            }
            else if constexpr (std::is_same_v<T, double>)
            {
                return detail::vec4_geometry_fields(x + v.x, y + v.y, z + v.z, w + v.w);
            }
            else if constexpr (detail::vec4_pair_arithmetic_v<T>)
            {
                return detail::vec4_pair_arithmetic(*this, v, [](auto lhs, auto rhs) { return lhs + rhs; });
            }
            else if constexpr (elements_v<T> == 1)
            {
                return vcl + v.vcl;
            }
            else
            {
                return {x + v.x, y + v.y, z + v.z, w + v.w};
            }
        }
        /// @brief Subtract corresponding coordinates independently in every SIMD lane.
        forcedinline vec4 operator-(const vec4 v) const noexcept
        {
            if constexpr (detail::vec4_scalar_tail_arithmetic_v<T>)
            {
                return detail::vec4_spatial_arithmetic_tail(*this, v, [](auto lhs, auto rhs) { return lhs - rhs; });
            }
            else if constexpr (std::is_same_v<T, double>)
            {
                return detail::vec4_geometry_fields(x - v.x, y - v.y, z - v.z, w - v.w);
            }
            else if constexpr (detail::vec4_pair_arithmetic_v<T>)
            {
                return detail::vec4_pair_arithmetic(*this, v, [](auto lhs, auto rhs) { return lhs - rhs; });
            }
            else if constexpr (elements_v<T> == 1)
            {
                return vcl - v.vcl;
            }
            else
            {
                return {x - v.x, y - v.y, z - v.z, w - v.w};
            }
        }
        /// @brief Negate every coordinate in every independent lane.
        forcedinline vec4 operator-() const noexcept
        {
            if constexpr (detail::vec4_scalar_geometry_v<T>)
            {
                return detail::vec4_geometry_fields(-x, -y, -z, -w);
            }
            else if constexpr (elements_v<T> == 1)
            {
                return -vcl;
            }
            else
            {
                return {-x, -y, -z, -w};
            }
        }
        /// @brief Multiply corresponding coordinates independently in every SIMD lane.
        forcedinline vec4 operator*(const vec4 v) const noexcept
        {
            if constexpr (detail::vec4_scalar_tail_arithmetic_v<T>)
            {
                return detail::vec4_spatial_arithmetic_tail(*this, v, [](auto lhs, auto rhs) { return lhs * rhs; });
            }
            else if constexpr (std::is_same_v<T, double>)
            {
                return detail::vec4_geometry_fields(x * v.x, y * v.y, z * v.z, w * v.w);
            }
            else if constexpr (detail::vec4_pair_arithmetic_v<T>)
            {
                return detail::vec4_pair_arithmetic(*this, v, [](auto lhs, auto rhs) { return lhs * rhs; });
            }
            else if constexpr (elements_v<T> == 1)
            {
                return vcl * v.vcl;
            }
            else
            {
                return {x * v.x, y * v.y, z * v.z, w * v.w};
            }
        }
        /// @brief Divide corresponding coordinates independently in every SIMD lane.
        forcedinline vec4 operator/(const vec4 v) const noexcept
        {
            if constexpr (detail::vec4_native_pair_v<T>)
            {
                return detail::vec4_wide_divide(*this, v);
            }
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, double>)
            {
                return vec4(Vector_t<T, 4>(double2(x, y) / double2(v.x, v.y),
                                           double2(z, w) / double2(v.z, v.w)));
            }
            else if constexpr (elements_v<T> == 1)
            {
                return vcl / v.vcl;
            }
            else
            {
                return {x / v.x, y / v.y, z / v.z, w / v.w};
            }
        }

        /// @brief Return numeric one where each coordinate is equal to its counterpart, otherwise zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec4 operator==(const vec4 v) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                return select(vcl == v.vcl, Vector_t<T, 4>(T(1)), Vector_t<T, 4>(T(0)));
            }
            else
            {
                return {
                    select(x == v.x, T(1), T(0)), select(y == v.y, T(1), T(0)), select(z == v.z, T(1), T(0)), select(w == v.w, T(1), T(0))};
            }
        }
        /// @brief Return numeric one where each coordinate is greater than its counterpart, otherwise zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec4 operator>(const vec4 v) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                return select(vcl > v.vcl, Vector_t<T, 4>(T(1)), Vector_t<T, 4>(T(0)));
            }
            else
            {
                return {select(x > v.x, T(1), T(0)), select(y > v.y, T(1), T(0)), select(z > v.z, T(1), T(0)), select(w > v.w, T(1), T(0))};
            }
        }
        /// @brief Return numeric one where each coordinate is greater than or equal to its counterpart, otherwise
        /// zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec4 operator>=(const vec4 v) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                return select(vcl >= v.vcl, Vector_t<T, 4>(T(1)), Vector_t<T, 4>(T(0)));
            }
            else
            {
                return {
                    select(x >= v.x, T(1), T(0)), select(y >= v.y, T(1), T(0)), select(z >= v.z, T(1), T(0)), select(w >= v.w, T(1), T(0))};
            }
        }
        /// @brief Return numeric one where each coordinate is less than its counterpart, otherwise zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec4 operator<(const vec4 v) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                return select(vcl < v.vcl, Vector_t<T, 4>(T(1)), Vector_t<T, 4>(T(0)));
            }
            else
            {
                return {select(x < v.x, T(1), T(0)), select(y < v.y, T(1), T(0)), select(z < v.z, T(1), T(0)), select(w < v.w, T(1), T(0))};
            }
        }
        /// @brief Return numeric one where each coordinate is less than or equal to its counterpart, otherwise
        /// zero.
        /// @return A spatial zero/one vector per independent lane, not a Boolean mask.
        forcedinline vec4 operator<=(const vec4 v) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                return select(vcl <= v.vcl, Vector_t<T, 4>(T(1)), Vector_t<T, 4>(T(0)));
            }
            else
            {
                return {
                    select(x <= v.x, T(1), T(0)), select(y <= v.y, T(1), T(0)), select(z <= v.z, T(1), T(0)), select(w <= v.w, T(1), T(0))};
            }
        }

        /// @brief Test whether all coordinates are equal to their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> equals(const vec4 v) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                return horizontal_and(vcl == v.vcl);
            }
            else
            {
                return x == v.x && y == v.y && z == v.z && w == v.w;
            }
        }
        /// @brief Test whether all coordinates are greater than their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> greaterThan(const vec4 v) const noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
                return to_bits(vcl > v.vcl) == 15;
            else if constexpr (elements_v<T> == 1)
            {
                return horizontal_and(vcl > v.vcl);
            }
            else
            {
                return x > v.x && y > v.y && z > v.z && w > v.w;
            }
        }
        /// @brief Test whether all coordinates are greater than or equal to their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> greaterThanOrEquals(const vec4 v) const noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
                return to_bits(vcl >= v.vcl) == 15;
            else if constexpr (elements_v<T> == 1)
            {
                return horizontal_and(vcl >= v.vcl);
            }
            else
            {
                return x >= v.x && y >= v.y && z >= v.z && w >= v.w;
            }
        }
        /// @brief Test whether all coordinates are less than their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> lessThan(const vec4 v) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                return horizontal_and(vcl < v.vcl);
            }
            else
            {
                return x < v.x && y < v.y && z < v.z && w < v.w;
            }
        }
        /// @brief Test whether all coordinates are less than or equal to their counterparts.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        forcedinline BoolType<T> lessThanOrEquals(const vec4 v) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                return horizontal_and(vcl <= v.vcl);
            }
            else
            {
                return x <= v.x && y <= v.y && z <= v.z && w <= v.w;
            }
        }

        /// @brief Test whether all coordinates are equal to their counterparts, ignoring coordinates not selected
        /// by mask.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        /// @param mask Coordinate bits 1, 2, 4, and 8 select X, Y, Z, and W; an empty selection returns true.
        forcedinline BoolType<T> equals(const vec4 v, int mask) const noexcept
        {
            BoolType<T> result(true);
            if ((mask & 1) != 0)
            {
                result = result && (x == v.x);
            }
            if ((mask & 2) != 0)
            {
                result = result && (y == v.y);
            }
            if ((mask & 4) != 0)
            {
                result = result && (z == v.z);
            }
            if ((mask & 8) != 0)
            {
                result = result && (w == v.w);
            }
            return result;
        }
        /// @brief Test whether all coordinates are greater than their counterparts, ignoring coordinates not
        /// selected by mask.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        /// @param mask Coordinate bits 1, 2, 4, and 8 select X, Y, Z, and W; an empty selection returns true.
        forcedinline BoolType<T> greaterThan(const vec4 v, int mask) const noexcept
        {
            if constexpr (detail::vec4_scalar_geometry_v<T>)
                return detail::vec4_masked_predicate(*this, v, mask, [](auto lhs, auto rhs) { return lhs > rhs; });

            BoolType<T> result(true);
            if ((mask & 1) != 0)
            {
                result = result && (x > v.x);
            }
            if ((mask & 2) != 0)
            {
                result = result && (y > v.y);
            }
            if ((mask & 4) != 0)
            {
                result = result && (z > v.z);
            }
            if ((mask & 8) != 0)
            {
                result = result && (w > v.w);
            }
            return result;
        }
        /// @brief Test whether all coordinates are greater than or equal to their counterparts, ignoring
        /// coordinates not selected by mask.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        /// @param mask Coordinate bits 1, 2, 4, and 8 select X, Y, Z, and W; an empty selection returns true.
        forcedinline BoolType<T> greaterThanOrEquals(const vec4 v, int mask) const noexcept
        {
            if constexpr (detail::vec4_scalar_geometry_v<T>)
                return detail::vec4_masked_predicate(*this, v, mask, [](auto lhs, auto rhs) { return lhs >= rhs; });

            BoolType<T> result(true);
            if ((mask & 1) != 0)
            {
                result = result && (x >= v.x);
            }
            if ((mask & 2) != 0)
            {
                result = result && (y >= v.y);
            }
            if ((mask & 4) != 0)
            {
                result = result && (z >= v.z);
            }
            if ((mask & 8) != 0)
            {
                result = result && (w >= v.w);
            }
            return result;
        }
        /// @brief Test whether all coordinates are less than their counterparts, ignoring coordinates not selected
        /// by mask.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        /// @param mask Coordinate bits 1, 2, 4, and 8 select X, Y, Z, and W; an empty selection returns true.
        forcedinline BoolType<T> lessThan(const vec4 v, int mask) const noexcept
        {
            if constexpr (detail::vec4_scalar_geometry_v<T>)
                return detail::vec4_masked_predicate(*this, v, mask, [](auto lhs, auto rhs) { return lhs < rhs; });

            BoolType<T> result(true);
            if ((mask & 1) != 0)
            {
                result = result && (x < v.x);
            }
            if ((mask & 2) != 0)
            {
                result = result && (y < v.y);
            }
            if ((mask & 4) != 0)
            {
                result = result && (z < v.z);
            }
            if ((mask & 8) != 0)
            {
                result = result && (w < v.w);
            }
            return result;
        }
        /// @brief Test whether all coordinates are less than or equal to their counterparts, ignoring coordinates
        /// not selected by mask.
        /// @return One Boolean for scalar components or one mask bit per independent SIMD lane.
        /// @param mask Coordinate bits 1, 2, 4, and 8 select X, Y, Z, and W; an empty selection returns true.
        forcedinline BoolType<T> lessThanOrEquals(const vec4 v, int mask) const noexcept
        {
            if constexpr (detail::vec4_scalar_geometry_v<T>)
                return detail::vec4_masked_predicate(*this, v, mask, [](auto lhs, auto rhs) { return lhs <= rhs; });

            BoolType<T> result(true);
            if ((mask & 1) != 0)
            {
                result = result && (x <= v.x);
            }
            if ((mask & 2) != 0)
            {
                result = result && (y <= v.y);
            }
            if ((mask & 4) != 0)
            {
                result = result && (z <= v.z);
            }
            if ((mask & 8) != 0)
            {
                result = result && (w <= v.w);
            }
            return result;
        }

        /// @brief Compute the coordinate dot product separately within each independent lane; W participates.
        forcedinline T dot(const vec4 v) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                return horizontal_add(vcl * v.vcl);
            }
            else
            {
                return x * v.x + y * v.y + z * v.z + w * v.w;
            }
        }
        /// @brief Compute the XYZ cross product separately within each independent lane; W is not a meaningful
        /// output coordinate.
        forcedinline vec4 cross(const vec4 v) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
                {
                    return detail::vec4_geometry_fields(y * v.z - z * v.y, z * v.x - x * v.z, x * v.y - y * v.x, T(0));
                }
                else
                {
                    const auto av = vcl, bv = v.vcl;
                    const auto ar = permute4<1, 2, 0, V_DC>(av);
                    const auto br = permute4<1, 2, 0, V_DC>(bv);
                    return vec4(permute4<1, 2, 0, V_DC>(av * br - ar * bv));
                }
            }
            else
            {
                return {y * v.z - z * v.y, z * v.x - x * v.z, x * v.y - y * v.x, T(0)};
            }
        }

        /// @brief Sum all spatial coordinates separately within each independent lane.
        forcedinline T sum() const noexcept
        {
            if constexpr (detail::vec4_scalar_geometry_v<T> && INSTRSET >= 8)
            {
                return (x + z) + (y + w);
            }
            else if constexpr (elements_v<T> == 1)
            {
                return horizontal_add(vcl);
            }
            else
            {
                return x + y + z + w;
            }
        }
        /// @brief Multiply all spatial coordinates separately within each independent lane.
        forcedinline T prod() const noexcept { return x * y * z * w; }
        /// @brief Return the Euclidean norm separately within each independent lane; W participates.
        forcedinline T length() const noexcept
        {
            if constexpr (detail::vec4_scalar_geometry_v<T>)
                return sqrt(detail::vec4_scalar_squared(x, y, z, w));
            else
                return sqrt(dot(*this));
        }
        /// @brief Return the squared coordinate norm separately within each independent lane; W participates.
        forcedinline T lengthSquared() const noexcept
        {
            if constexpr (detail::vec4_scalar_geometry_v<T> && INSTRSET >= 8)
                return detail::vec4_scalar_squared(x, y, z, w);
            else
                return dot(*this);
        }
        /// @brief Return the norm of the coordinate difference to v, separately in every independent lane.
        forcedinline T distance(const vec4<T> v) const noexcept
        {
            if constexpr (detail::vec4_scalar_geometry_v<T>)
                return sqrt(detail::vec4_scalar_squared(x - v.x, y - v.y, z - v.z, w - v.w));
            else
                return (*this - v).length();
        }
        /// @brief Return the squared norm of the coordinate difference to v, separately in every independent lane.
        forcedinline T distanceSquared(const vec4<T> v) const noexcept
        {
            if constexpr (std::is_same_v<T, double>)
                return vec4<T>(vcl - v.vcl).lengthSquared();
            else
                return (*this - v).lengthSquared();
        }
        /// @brief Divide in place by length plus scalar epsilon; return this vector by reference. Zero remains
        /// zero.
        forcedinline vec4& normalize() noexcept
        {
            if constexpr (detail::vec4_scalar_geometry_v<T> || detail::vec4_lane_normalize_v<T>)
                *this = normalized();
            else
            {
                auto lr = 1.0f / (length() + Epsilon<Scalar>);
                *this *= lr;
            }
            return *this;
        }
        /// @brief Return a copy divided by length plus scalar epsilon; nonzero results are slightly shorter than
        /// unit length.
        forcedinline vec4 normalized() const noexcept
        {
            if constexpr (detail::vec4_lane_normalize_v<T>)
                return detail::vec4_lane_normalized<false, true>(*this);
            else
            {
                auto lr = 1.0f / (length() + Epsilon<Scalar>);
                if constexpr (detail::vec4_scalar_geometry_v<T>)
                    return detail::vec4_geometry_fields(x * lr, y * lr, z * lr, w * lr);
                else
                    return *this * lr;
            }
        }
        /// @brief Normalize in place using the actual length, replacing only zero length with epsilon; return this
        /// vector by reference.
        forcedinline vec4& normalizex() noexcept
        {
            auto len = length();
            const auto denominator = [&] {
                if constexpr (INSTRSET < 5 && (std::is_same_v<T, float8> || std::is_same_v<T, float16>))
                    return len | select(len == T(0), T(Epsilon<Scalar>), T(0));
                else
                    return select(len == T(0), T(Epsilon<Scalar>), len);
            }();
            auto lr = 1.0f / denominator;
            if constexpr (detail::vec4_scalar_geometry_v<T>)
                *this = detail::vec4_geometry_fields(x * lr, y * lr, z * lr, w * lr);
            else
                *this *= lr;
            return *this;
        }
        /// @brief Return a normalized copy using the actual length, replacing only zero length with epsilon.
        forcedinline vec4 normalizedx() const noexcept
        {
            if constexpr (detail::vec4_lane_normalize_v<T>)
                return detail::vec4_lane_normalized<true, false>(*this);
            else
            {
                const auto len = length();
                const auto denominator = select(len == T(0), T(Epsilon<Scalar>), len);
                if constexpr (detail::vec4_scalar_geometry_v<T>)
                    return detail::vec4_geometry_fields(x / denominator, y / denominator, z / denominator, w / denominator);
                else
                    return *this / denominator;
            }
        }
        /// @brief Return linear interpolation toward targetvec; val is not clamped and this vector is not modified.
        forcedinline vec4<T> lerp(const vec4<T> targetvec, T val) noexcept
        {
            if constexpr (detail::Vec4Blend<vec4>::template use_lerp<T>)
                return detail::Vec4Blend<vec4>::lerp(*this, targetvec, val);
            else
                return *this + val * (targetvec - *this);
        }
        /// @brief Return linear interpolation toward targetvec followed by normalization without nonzero-length
        /// epsilon bias.
        forcedinline vec4<T> nlerp(const vec4<T> targetvec, T val) noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
            {
                const T ax = x + val * (targetvec.x - x);
                const T ay = y + val * (targetvec.y - y);
                const T az = z + val * (targetvec.z - z);
                const T aw = w + val * (targetvec.w - w);
                const T len = sqrt((ax * ax + az * az) + (ay * ay + aw * aw));
                // The norm is nonnegative, so only zero needs the epsilon bits.
                const uint64_t mask = uint64_t(0) - uint64_t(len == T(0));
                const T denominator = std::bit_cast<T>(std::bit_cast<uint64_t>(len) |
                    (mask & std::bit_cast<uint64_t>(T(Epsilon<Scalar>))));
                const T inverse = T(1) / denominator;
                return vec4<T>(ax * inverse, ay * inverse, az * inverse, aw * inverse);
            }
            else
            {
                vec4<T> vec = [&] {
                    if constexpr (std::is_same_v<T, double> || (INSTRSET >= 8 && std::is_same_v<T, float>))
                        return detail::vec4_blend_fields<false>(*this, targetvec, vec4<T>(val));
                    else if constexpr (std::is_same_v<T, float>)
                        return detail::Vec4Blend<vec4>::lerp(*this, targetvec, val);
                    else
                        return *this + val * (targetvec - *this);
                }();
                vec.normalizex();
                return vec;
            }
        }
        /// @brief Interpolate spatial directions on a sphere per lane, with source W forced to zero before the
        /// angle calculation.
        /// @pre Supply normalized direction inputs; no robust antipodal-direction policy is defined. Use quaternion
        /// slerp for orientations.
        forcedinline vec4<T> slerp(const vec4<T> targetvec, T val) noexcept
        {
            if constexpr (elements_v<T> > 1)
            {
                vec4 result;
                for (int index = 0; index < static_cast<int>(elements_v<T>); ++index)
                {
                    auto lane = extract(index);
                    result.insert(index, lane.slerp(targetvec.extract(index), val.extract(index)));
                }

                return result;
            }
            else
            {
                vec4<T> from = *this;
                from.w = T(0);
                T dot = clamp(from.dot(targetvec), T(-1), T(1));
                T theta = std::acos(dot) * val;
                vec4<T> relative = targetvec - from * dot;
                relative.normalizex();
                return from * std::cos(theta) + relative * std::sin(theta);
            }
        }
        /// @brief Scale all coordinates if their largest value exceeds lim; this does not limit absolute values or
        /// Euclidean length.
        /// @pre lim is positive; negative-only coordinates are not magnitude-clamped.
        forcedinline vec4 limit(float lim = 1.0f) const noexcept
        {
            auto maximum = max(x, y, z, w);
            auto scale = lim / maximum;
            return select(maximum > lim, *this * scale, *this);
        }

        /// @brief Scale RGB if its largest coordinate exceeds lim, while preserving alpha/W.
        /// @pre lim is positive; negative-only coordinates are not magnitude-clamped.
        forcedinline vec4 limitRGB(float lim = 1.0f) const noexcept
        {
            auto maximum = max(r, g, b);
            auto scale = lim / maximum;
            return select(maximum > lim, vec4{r * scale, g * scale, b * scale, a}, *this);
        }
        /// @brief Draw from a centered coordinate cube and normalize; the distribution is not uniform on the
        /// sphere.
        /// @note Calls to the same instantiation share mutable clock-seeded RNG state and require external
        /// synchronization.
        static forcedinline vec4 fast_unit_random() noexcept
        {
            static int seed =
                (int)(fract(std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count()) * INT_MAX);
            if constexpr (elements_v<T> == 1)
            {
                return vec4{fast_rand<Vector_t<T, 4>>(&seed) - 0.5f}.normalized();
            }
            else
            {
                const T randomX = fast_rand<T>(&seed) - 0.5f;
                const T randomY = fast_rand<T>(&seed) - 0.5f;
                const T randomZ = fast_rand<T>(&seed) - 0.5f;
                const T randomW = fast_rand<T>(&seed) - 0.5f;
                return vec4{randomX, randomY, randomZ, randomW}.normalized();
            }
        }

        /// @brief Draw independent XYZ batches from the caller-owned seed, then set W to a4.
        /// @param seed Valid mutable RNG state; draws advance this state, including discarded coordinates.
        static forcedinline vec4 xyz_rand(int* seed, T a4 = 1.0f)
        {
            auto result = xyzmult_rand(seed, vec4(T(1)));
            result.w = a4;
            return result;
        }

        /// @brief Draw XYZ as xyz_rand does, then set Y to zero and W to a4.
        /// @param seed Valid mutable RNG state; draws advance this state, including discarded coordinates.
        static forcedinline vec4 xz_rand(int* seed, T a4 = 1.0f)
        {
            auto result = xyz_rand(seed, a4);
            result.y = T(0);
            return result;
        }

        /// @brief Multiply centered random XYZ by mult and copy mult.w into W.
        /// @param seed Valid mutable RNG state; draws advance this state, including discarded coordinates.
        static forcedinline vec4 xyzmult_rand(int* seed, const vec4<T> mult)
        {
            vec4 result;
            if constexpr (elements_v<T> == 1)
            {
                result = vec4(fast_rand<Vector_t<T, 4>>(seed) - 0.5f) * mult;
            }
            else
            {
                result.x = (fast_rand<T>(seed) - 0.5f) * mult.x;
                result.y = (fast_rand<T>(seed) - 0.5f) * mult.y;
                result.z = (fast_rand<T>(seed) - 0.5f) * mult.z;
                result.w = (fast_rand<T>(seed) - 0.5f) * mult.w;
            }

            result.w = mult.w;
            return result;
        }
        /// @brief Pack clamped RGB as a numeric 16/8/8-bit integer in T; this is not a floating bit cast.
        /// @note Float numeric storage can lose low packed bits; this is not lossless color serialization.
        forcedinline T rgbGetT() noexcept
        {
            if constexpr (elements_v<T> > 1)
            {
                T result;
                for (int index = 0; index < static_cast<int>(elements_v<T>); ++index)
                {
                    auto lane = extract(index);
                    result.insert(index, lane.rgbGetT());
                }

                return result;
            }
            else
            {
                unsigned int uValue;
                uValue = ((unsigned int)(clamp(x, T(0.0), T(0.998)) * 65535.0f + 0.5f));
                uValue |= ((unsigned int)(clamp(y, T(0.0), T(0.998)) * 255.0f + 0.5f)) << 16;
                uValue |= ((unsigned int)(clamp(z, T(0.0), T(0.998)) * 253.0f + 1.5f)) << 24;

                return (T)(uValue);
            }
        }
        /// @brief Pack one-minus-RGB as a numeric 16/8/8-bit integer in T, using the same clamping as rgbGetT.
        /// @note Float numeric storage can lose low packed bits; this is not lossless color serialization.
        forcedinline T rgbInvGetT() noexcept
        {
            if constexpr (elements_v<T> > 1)
            {
                T result;
                for (int index = 0; index < static_cast<int>(elements_v<T>); ++index)
                {
                    auto lane = extract(index);
                    result.insert(index, lane.rgbInvGetT());
                }

                return result;
            }
            else
            {
                unsigned int uValue;
                uValue = ((unsigned int)(clamp(T(1.0) - x, T(0.0), T(0.998)) * 65535.0f + 0.5f));
                uValue |= ((unsigned int)(clamp(T(1.0) - y, T(0.0), T(0.998)) * 255.0f + 0.5f)) << 16;
                uValue |= ((unsigned int)(clamp(T(1.0) - z, T(0.0), T(0.998)) * 253.0f + 1.5f)) << 24;

                return (T)(uValue);
            }
        }
        /// @brief Assign the numeric RGB packing to W and return a value copy of the updated vector.
        /// @note Float numeric storage can lose low packed bits; this is not lossless color serialization.
        forcedinline vec4<T> rgbSetW() noexcept
        {
            w = rgbGetT();
            return *this;
        }
        /// @brief Assign the numeric one-minus-RGB packing to W and return a value copy of the updated vector.
        /// @note Float numeric storage can lose low packed bits; this is not lossless color serialization.
        forcedinline vec4<T> rgbInvSetW() noexcept
        {
            w = rgbInvGetT();
            return *this;
        }
#if defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
        /// @brief Decode the numeric packed integer in W into RGB, independently in every lane.
        /// @note Float numeric storage can lose low packed bits; this is not lossless color serialization.
        forcedinline vec3<T> rgbFromW() const noexcept
        {
            if constexpr (elements_v<T> > 1)
            {
                vec3<T> result;
                for (int index = 0; index < static_cast<int>(elements_v<T>); ++index)
                {
                    result.insert(index, extract(index).rgbFromW());
                }

                return result;
            }
            else
            {
                vec3<T> rgb;
                unsigned int uValue = (unsigned int)(w);
                rgb.r = ((uValue) & 0xFFFF) / 65535.0f;
                rgb.g = ((uValue >> 16) & 0xFF) / 255.0f;
                rgb.b = (((uValue >> 24) & 0xFF) - 1.0f) / 253.0f;
                return rgb;
            }
        }

#endif
#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)
        /// @brief Return the (x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> xx() const noexcept { return get<0, 0>(); }
        /// @brief Return the (a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> aa() const noexcept { return get<3, 3>(); }
        /// @brief Return the (x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> xy() const noexcept { return get<0, 1>(); }
        /// @brief Return the (a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> ar() const noexcept { return get<3, 0>(); }
        /// @brief Return the (x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> xz() const noexcept { return get<0, 2>(); }
        /// @brief Return the (a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> ag() const noexcept { return get<3, 1>(); }
        /// @brief Return the (x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> xw() const noexcept { return get<0, 3>(); }
        /// @brief Return the (a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> ab() const noexcept { return get<3, 2>(); }
        /// @brief Return the (y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> yx() const noexcept { return get<1, 0>(); }
        /// @brief Return the (r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> ra() const noexcept { return get<0, 3>(); }
        /// @brief Return the (y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> yy() const noexcept { return get<1, 1>(); }
        /// @brief Return the (r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> rr() const noexcept { return get<0, 0>(); }
        /// @brief Return the (y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> yz() const noexcept { return get<1, 2>(); }
        /// @brief Return the (r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> rg() const noexcept { return get<0, 1>(); }
        /// @brief Return the (y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> yw() const noexcept { return get<1, 3>(); }
        /// @brief Return the (r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> rb() const noexcept { return get<0, 2>(); }
        /// @brief Return the (z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> zx() const noexcept { return get<2, 0>(); }
        /// @brief Return the (g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> ga() const noexcept { return get<1, 3>(); }
        /// @brief Return the (z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> zy() const noexcept { return get<2, 1>(); }
        /// @brief Return the (g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> gr() const noexcept { return get<1, 0>(); }
        /// @brief Return the (z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> zz() const noexcept { return get<2, 2>(); }
        /// @brief Return the (g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> gg() const noexcept { return get<1, 1>(); }
        /// @brief Return the (z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> zw() const noexcept { return get<2, 3>(); }
        /// @brief Return the (g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> gb() const noexcept { return get<1, 2>(); }
        /// @brief Return the (w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> wx() const noexcept { return get<3, 0>(); }
        /// @brief Return the (b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> ba() const noexcept { return get<2, 3>(); }
        /// @brief Return the (w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> wy() const noexcept { return get<3, 1>(); }
        /// @brief Return the (b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> br() const noexcept { return get<2, 0>(); }
        /// @brief Return the (w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> wz() const noexcept { return get<3, 2>(); }
        /// @brief Return the (b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> bg() const noexcept { return get<2, 1>(); }
        /// @brief Return the (w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec2<T> ww() const noexcept { return get<3, 3>(); }
        /// @brief Return the (b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec2<T> bb() const noexcept { return get<2, 2>(); }
#endif
#if defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
        /// @brief Return the (x, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xxx() const noexcept { return get<0, 0, 0>(); }
        /// @brief Return the (a, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> aaa() const noexcept { return get<3, 3, 3>(); }
        /// @brief Return the (x, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xxy() const noexcept { return get<0, 0, 1>(); }
        /// @brief Return the (a, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> aar() const noexcept { return get<3, 3, 0>(); }
        /// @brief Return the (x, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xxz() const noexcept { return get<0, 0, 2>(); }
        /// @brief Return the (a, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> aag() const noexcept { return get<3, 3, 1>(); }
        /// @brief Return the (x, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xxw() const noexcept { return get<0, 0, 3>(); }
        /// @brief Return the (a, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> aab() const noexcept { return get<3, 3, 2>(); }
        /// @brief Return the (x, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xyx() const noexcept { return get<0, 1, 0>(); }
        /// @brief Return the (a, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> ara() const noexcept { return get<3, 0, 3>(); }
        /// @brief Return the (x, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xyy() const noexcept { return get<0, 1, 1>(); }
        /// @brief Return the (a, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> arr() const noexcept { return get<3, 0, 0>(); }
        /// @brief Return the (x, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xyz() const noexcept { return get<0, 1, 2>(); }
        /// @brief Return the (a, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> arg() const noexcept { return get<3, 0, 1>(); }
        /// @brief Return the (x, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xyw() const noexcept { return get<0, 1, 3>(); }
        /// @brief Return the (a, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> arb() const noexcept { return get<3, 0, 2>(); }
        /// @brief Return the (x, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xzx() const noexcept { return get<0, 2, 0>(); }
        /// @brief Return the (a, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> aga() const noexcept { return get<3, 1, 3>(); }
        /// @brief Return the (x, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xzy() const noexcept { return get<0, 2, 1>(); }
        /// @brief Return the (a, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> agr() const noexcept { return get<3, 1, 0>(); }
        /// @brief Return the (x, z, z) swizzle as a copy, preserving every independent SIMD lane.
    forcedinline vec3<T> xzz() const noexcept { return get<0, 2, 2>(); }
        /// @brief Return the (a, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> agg() const noexcept { return get<3, 1, 1>(); }
        /// @brief Return the (x, z, w) swizzle as a copy, preserving every independent SIMD lane.
    forcedinline vec3<T> xzw() const noexcept { return get<0, 2, 3>(); }
        /// @brief Return the (a, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> agb() const noexcept { return get<3, 1, 2>(); }
        /// @brief Return the (x, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xwx() const noexcept { return get<0, 3, 0>(); }
        /// @brief Return the (a, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> aba() const noexcept { return get<3, 2, 3>(); }
        /// @brief Return the (x, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> xwy() const noexcept { return get<0, 3, 1>(); }
        /// @brief Return the (a, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> abr() const noexcept { return get<3, 2, 0>(); }
        /// @brief Return the (x, w, z) swizzle as a copy, preserving every independent SIMD lane.
    forcedinline vec3<T> xwz() const noexcept { return get<0, 3, 2>(); }
        /// @brief Return the (a, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> abg() const noexcept { return get<3, 2, 1>(); }
        /// @brief Return the (x, w, w) swizzle as a copy, preserving every independent SIMD lane.
    forcedinline vec3<T> xww() const noexcept { return get<0, 3, 3>(); }
        /// @brief Return the (a, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> abb() const noexcept { return get<3, 2, 2>(); }
        /// @brief Return the (y, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> yxx() const noexcept { return get<1, 0, 0>(); }
        /// @brief Return the (r, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> raa() const noexcept { return get<0, 3, 3>(); }
        /// @brief Return the (y, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> yxy() const noexcept { return get<1, 0, 1>(); }
        /// @brief Return the (r, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rar() const noexcept { return get<0, 3, 0>(); }
        /// @brief Return the (y, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> yxz() const noexcept { return get<1, 0, 2>(); }
        /// @brief Return the (r, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rag() const noexcept { return get<0, 3, 1>(); }
        /// @brief Return the (y, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> yxw() const noexcept { return get<1, 0, 3>(); }
        /// @brief Return the (r, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rab() const noexcept { return get<0, 3, 2>(); }
        /// @brief Return the (y, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> yyx() const noexcept { return get<1, 1, 0>(); }
        /// @brief Return the (r, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rra() const noexcept { return get<0, 0, 3>(); }
        /// @brief Return the (y, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> yyy() const noexcept { return get<1, 1, 1>(); }
        /// @brief Return the (r, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rrr() const noexcept { return get<0, 0, 0>(); }
        /// @brief Return the (y, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> yyz() const noexcept { return get<1, 1, 2>(); }
        /// @brief Return the (r, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rrg() const noexcept { return get<0, 0, 1>(); }
        /// @brief Return the (y, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> yyw() const noexcept { return get<1, 1, 3>(); }
        /// @brief Return the (r, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rrb() const noexcept { return get<0, 0, 2>(); }
        /// @brief Return the (y, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> yzx() const noexcept { return get<1, 2, 0>(); }
        /// @brief Return the (r, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rga() const noexcept { return get<0, 1, 3>(); }
        /// @brief Return the (y, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> yzy() const noexcept { return get<1, 2, 1>(); }
        /// @brief Return the (r, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rgr() const noexcept { return get<0, 1, 0>(); }
        /// @brief Return the (y, z, z) swizzle as a copy, preserving every independent SIMD lane.
    forcedinline vec3<T> yzz() const noexcept { return get<1, 2, 2>(); }
        /// @brief Return the (r, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rgg() const noexcept { return get<0, 1, 1>(); }
        /// @brief Return the (y, z, w) swizzle as a copy, preserving every independent SIMD lane.
    forcedinline vec3<T> yzw() const noexcept { return get<1, 2, 3>(); }
        /// @brief Return the (r, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rgb() const noexcept { return get<0, 1, 2>(); }
        /// @brief Return the (y, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> ywx() const noexcept { return get<1, 3, 0>(); }
        /// @brief Return the (r, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rba() const noexcept { return get<0, 2, 3>(); }
        /// @brief Return the (y, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> ywy() const noexcept { return get<1, 3, 1>(); }
        /// @brief Return the (r, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rbr() const noexcept { return get<0, 2, 0>(); }
        /// @brief Return the (y, w, z) swizzle as a copy, preserving every independent SIMD lane.
    forcedinline vec3<T> ywz() const noexcept { return get<1, 3, 2>(); }
        /// @brief Return the (r, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rbg() const noexcept { return get<0, 2, 1>(); }
        /// @brief Return the (y, w, w) swizzle as a copy, preserving every independent SIMD lane.
    forcedinline vec3<T> yww() const noexcept { return get<1, 3, 3>(); }
        /// @brief Return the (r, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> rbb() const noexcept { return get<0, 2, 2>(); }
        /// @brief Return the (z, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zxx() const noexcept { return get<2, 0, 0>(); }
        /// @brief Return the (g, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> gaa() const noexcept { return get<1, 3, 3>(); }
        /// @brief Return the (z, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zxy() const noexcept { return get<2, 0, 1>(); }
        /// @brief Return the (g, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> gar() const noexcept { return get<1, 3, 0>(); }
        /// @brief Return the (z, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zxz() const noexcept { return get<2, 0, 2>(); }
        /// @brief Return the (g, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> gag() const noexcept { return get<1, 3, 1>(); }
        /// @brief Return the (z, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zxw() const noexcept { return get<2, 0, 3>(); }
        /// @brief Return the (g, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> gab() const noexcept { return get<1, 3, 2>(); }
        /// @brief Return the (z, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zyx() const noexcept { return get<2, 1, 0>(); }
        /// @brief Return the (g, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> gra() const noexcept { return get<1, 0, 3>(); }
        /// @brief Return the (z, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zyy() const noexcept { return get<2, 1, 1>(); }
        /// @brief Return the (g, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> grr() const noexcept { return get<1, 0, 0>(); }
        /// @brief Return the (z, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zyz() const noexcept { return get<2, 1, 2>(); }
        /// @brief Return the (g, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> grg() const noexcept { return get<1, 0, 1>(); }
        /// @brief Return the (z, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zyw() const noexcept { return get<2, 1, 3>(); }
        /// @brief Return the (g, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> grb() const noexcept { return get<1, 0, 2>(); }
        /// @brief Return the (z, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zzx() const noexcept { return get<2, 2, 0>(); }
        /// @brief Return the (g, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> gga() const noexcept { return get<1, 1, 3>(); }
        /// @brief Return the (z, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zzy() const noexcept { return get<2, 2, 1>(); }
        /// @brief Return the (g, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> ggr() const noexcept { return get<1, 1, 0>(); }
        /// @brief Return the (z, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zzz() const noexcept { return get<2, 2, 2>(); }
        /// @brief Return the (g, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> ggg() const noexcept { return get<1, 1, 1>(); }
        /// @brief Return the (z, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> zzw() const noexcept { return get<2, 2, 3>(); }
        /// @brief Return the (g, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> ggb() const noexcept { return get<1, 1, 2>(); }
        /// @brief Return the (w, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wxx() const noexcept { return get<3, 0, 0>(); }
        /// @brief Return the (b, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> baa() const noexcept { return get<2, 3, 3>(); }
        /// @brief Return the (w, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wxy() const noexcept { return get<3, 0, 1>(); }
        /// @brief Return the (b, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> bar() const noexcept { return get<2, 3, 0>(); }
        /// @brief Return the (w, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wxz() const noexcept { return get<3, 0, 2>(); }
        /// @brief Return the (b, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> bag() const noexcept { return get<2, 3, 1>(); }
        /// @brief Return the (w, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wxw() const noexcept { return get<3, 0, 3>(); }
        /// @brief Return the (b, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> bab() const noexcept { return get<2, 3, 2>(); }
        /// @brief Return the (w, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wyx() const noexcept { return get<3, 1, 0>(); }
        /// @brief Return the (b, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> bra() const noexcept { return get<2, 0, 3>(); }
        /// @brief Return the (w, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wyy() const noexcept { return get<3, 1, 1>(); }
        /// @brief Return the (b, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> brr() const noexcept { return get<2, 0, 0>(); }
        /// @brief Return the (w, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wyz() const noexcept { return get<3, 1, 2>(); }
        /// @brief Return the (b, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> brg() const noexcept { return get<2, 0, 1>(); }
        /// @brief Return the (w, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wyw() const noexcept { return get<3, 1, 3>(); }
        /// @brief Return the (b, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> brb() const noexcept { return get<2, 0, 2>(); }
        /// @brief Return the (w, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wzx() const noexcept { return get<3, 2, 0>(); }
        /// @brief Return the (b, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> bga() const noexcept { return get<2, 1, 3>(); }
        /// @brief Return the (w, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wzy() const noexcept { return get<3, 2, 1>(); }
        /// @brief Return the (b, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> bgr() const noexcept { return get<2, 1, 0>(); }
        /// @brief Return the (w, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wzz() const noexcept { return get<3, 2, 2>(); }
        /// @brief Return the (b, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> bgg() const noexcept { return get<2, 1, 1>(); }
        /// @brief Return the (w, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec3<T> wzw() const noexcept { return get<3, 2, 3>(); }
        /// @brief Return the (b, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec3<T> bgb() const noexcept { return get<2, 1, 2>(); }
#endif
        /// @brief Return the (x, x, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxxx() const noexcept { return get<0, 0, 0, 0>(); }
        /// @brief Return the (a, a, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aaaa() const noexcept { return get<3, 3, 3, 3>(); }
        /// @brief Return the (x, x, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxxy() const noexcept { return get<0, 0, 0, 1>(); }
        /// @brief Return the (a, a, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aaar() const noexcept { return get<3, 3, 3, 0>(); }
        /// @brief Return the (x, x, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxxz() const noexcept { return get<0, 0, 0, 2>(); }
        /// @brief Return the (a, a, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aaag() const noexcept { return get<3, 3, 3, 1>(); }
        /// @brief Return the (x, x, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxxw() const noexcept { return get<0, 0, 0, 3>(); }
        /// @brief Return the (a, a, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aaab() const noexcept { return get<3, 3, 3, 2>(); }
        /// @brief Return the (x, x, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxyx() const noexcept { return get<0, 0, 1, 0>(); }
        /// @brief Return the (a, a, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aara() const noexcept { return get<3, 3, 0, 3>(); }
        /// @brief Return the (x, x, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxyy() const noexcept { return get<0, 0, 1, 1>(); }
        /// @brief Return the (a, a, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aarr() const noexcept { return get<3, 3, 0, 0>(); }
        /// @brief Return the (x, x, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxyz() const noexcept { return get<0, 0, 1, 2>(); }
        /// @brief Return the (a, a, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aarg() const noexcept { return get<3, 3, 0, 1>(); }
        /// @brief Return the (x, x, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxyw() const noexcept { return get<0, 0, 1, 3>(); }
        /// @brief Return the (a, a, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aarb() const noexcept { return get<3, 3, 0, 2>(); }
        /// @brief Return the (x, x, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxzx() const noexcept { return get<0, 0, 2, 0>(); }
        /// @brief Return the (a, a, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aaga() const noexcept { return get<3, 3, 1, 3>(); }
        /// @brief Return the (x, x, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxzy() const noexcept { return get<0, 0, 2, 1>(); }
        /// @brief Return the (a, a, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aagr() const noexcept { return get<3, 3, 1, 0>(); }
        /// @brief Return the (x, x, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxzz() const noexcept { return get<0, 0, 2, 2>(); }
        /// @brief Return the (a, a, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aagg() const noexcept { return get<3, 3, 1, 1>(); }
        /// @brief Return the (x, x, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxzw() const noexcept { return get<0, 0, 2, 3>(); }
        /// @brief Return the (a, a, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aagb() const noexcept { return get<3, 3, 1, 2>(); }
        /// @brief Return the (x, x, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxwx() const noexcept { return get<0, 0, 3, 0>(); }
        /// @brief Return the (a, a, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aaba() const noexcept { return get<3, 3, 2, 3>(); }
        /// @brief Return the (x, x, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxwy() const noexcept { return get<0, 0, 3, 1>(); }
        /// @brief Return the (a, a, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aabr() const noexcept { return get<3, 3, 2, 0>(); }
        /// @brief Return the (x, x, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxwz() const noexcept { return get<0, 0, 3, 2>(); }
        /// @brief Return the (a, a, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aabg() const noexcept { return get<3, 3, 2, 1>(); }
        /// @brief Return the (x, x, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xxww() const noexcept { return get<0, 0, 3, 3>(); }
        /// @brief Return the (a, a, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aabb() const noexcept { return get<3, 3, 2, 2>(); }
        /// @brief Return the (x, y, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyxx() const noexcept { return get<0, 1, 0, 0>(); }
        /// @brief Return the (a, r, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> araa() const noexcept { return get<3, 0, 3, 3>(); }
        /// @brief Return the (x, y, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyxy() const noexcept { return get<0, 1, 0, 1>(); }
        /// @brief Return the (a, r, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arar() const noexcept { return get<3, 0, 3, 0>(); }
        /// @brief Return the (x, y, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyxz() const noexcept { return get<0, 1, 0, 2>(); }
        /// @brief Return the (a, r, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arag() const noexcept { return get<3, 0, 3, 1>(); }
        /// @brief Return the (x, y, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyxw() const noexcept { return get<0, 1, 0, 3>(); }
        /// @brief Return the (a, r, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arab() const noexcept { return get<3, 0, 3, 2>(); }
        /// @brief Return the (x, y, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyyx() const noexcept { return get<0, 1, 1, 0>(); }
        /// @brief Return the (a, r, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arra() const noexcept { return get<3, 0, 0, 3>(); }
        /// @brief Return the (x, y, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyyy() const noexcept { return get<0, 1, 1, 1>(); }
        /// @brief Return the (a, r, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arrr() const noexcept { return get<3, 0, 0, 0>(); }
        /// @brief Return the (x, y, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyyz() const noexcept { return get<0, 1, 1, 2>(); }
        /// @brief Return the (a, r, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arrg() const noexcept { return get<3, 0, 0, 1>(); }
        /// @brief Return the (x, y, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyyw() const noexcept { return get<0, 1, 1, 3>(); }
        /// @brief Return the (a, r, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arrb() const noexcept { return get<3, 0, 0, 2>(); }
        /// @brief Return the (x, y, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyzx() const noexcept { return get<0, 1, 2, 0>(); }
        /// @brief Return the (a, r, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arga() const noexcept { return get<3, 0, 1, 3>(); }
        /// @brief Return the (x, y, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyzy() const noexcept { return get<0, 1, 2, 1>(); }
        /// @brief Return the (a, r, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> argr() const noexcept { return get<3, 0, 1, 0>(); }
        /// @brief Return the (x, y, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyzz() const noexcept { return get<0, 1, 2, 2>(); }
        /// @brief Return the (a, r, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> argg() const noexcept { return get<3, 0, 1, 1>(); }
        /// @brief Return the (x, y, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyzw() const noexcept { return get<0, 1, 2, 3>(); }
        /// @brief Return the (a, r, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> argb() const noexcept { return get<3, 0, 1, 2>(); }
        /// @brief Return the (x, y, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xywx() const noexcept { return get<0, 1, 3, 0>(); }
        /// @brief Return the (a, r, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arba() const noexcept { return get<3, 0, 2, 3>(); }
        /// @brief Return the (x, y, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xywy() const noexcept { return get<0, 1, 3, 1>(); }
        /// @brief Return the (a, r, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arbr() const noexcept { return get<3, 0, 2, 0>(); }
        /// @brief Return the (x, y, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xywz() const noexcept { return get<0, 1, 3, 2>(); }
        /// @brief Return the (a, r, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arbg() const noexcept { return get<3, 0, 2, 1>(); }
        /// @brief Return the (x, y, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xyww() const noexcept { return get<0, 1, 3, 3>(); }
        /// @brief Return the (a, r, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> arbb() const noexcept { return get<3, 0, 2, 2>(); }
        /// @brief Return the (x, z, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzxx() const noexcept { return get<0, 2, 0, 0>(); }
        /// @brief Return the (a, g, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agaa() const noexcept { return get<3, 1, 3, 3>(); }
        /// @brief Return the (x, z, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzxy() const noexcept { return get<0, 2, 0, 1>(); }
        /// @brief Return the (a, g, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agar() const noexcept { return get<3, 1, 3, 0>(); }
        /// @brief Return the (x, z, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzxz() const noexcept { return get<0, 2, 0, 2>(); }
        /// @brief Return the (a, g, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agag() const noexcept { return get<3, 1, 3, 1>(); }
        /// @brief Return the (x, z, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzxw() const noexcept { return get<0, 2, 0, 3>(); }
        /// @brief Return the (a, g, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agab() const noexcept { return get<3, 1, 3, 2>(); }
        /// @brief Return the (x, z, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzyx() const noexcept { return get<0, 2, 1, 0>(); }
        /// @brief Return the (a, g, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agra() const noexcept { return get<3, 1, 0, 3>(); }
        /// @brief Return the (x, z, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzyy() const noexcept { return get<0, 2, 1, 1>(); }
        /// @brief Return the (a, g, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agrr() const noexcept { return get<3, 1, 0, 0>(); }
        /// @brief Return the (x, z, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzyz() const noexcept { return get<0, 2, 1, 2>(); }
        /// @brief Return the (a, g, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agrg() const noexcept { return get<3, 1, 0, 1>(); }
        /// @brief Return the (x, z, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzyw() const noexcept { return get<0, 2, 1, 3>(); }
        /// @brief Return the (a, g, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agrb() const noexcept { return get<3, 1, 0, 2>(); }
        /// @brief Return the (x, z, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzzx() const noexcept { return get<0, 2, 2, 0>(); }
        /// @brief Return the (a, g, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agga() const noexcept { return get<3, 1, 1, 3>(); }
        /// @brief Return the (x, z, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzzy() const noexcept { return get<0, 2, 2, 1>(); }
        /// @brief Return the (a, g, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aggr() const noexcept { return get<3, 1, 1, 0>(); }
        /// @brief Return the (x, z, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzzz() const noexcept { return get<0, 2, 2, 2>(); }
        /// @brief Return the (a, g, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aggg() const noexcept { return get<3, 1, 1, 1>(); }
        /// @brief Return the (x, z, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzzw() const noexcept { return get<0, 2, 2, 3>(); }
        /// @brief Return the (a, g, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> aggb() const noexcept { return get<3, 1, 1, 2>(); }
        /// @brief Return the (x, z, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzwx() const noexcept { return get<0, 2, 3, 0>(); }
        /// @brief Return the (a, g, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agba() const noexcept { return get<3, 1, 2, 3>(); }
        /// @brief Return the (x, z, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzwy() const noexcept { return get<0, 2, 3, 1>(); }
        /// @brief Return the (a, g, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agbr() const noexcept { return get<3, 1, 2, 0>(); }
        /// @brief Return the (x, z, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzwz() const noexcept { return get<0, 2, 3, 2>(); }
        /// @brief Return the (a, g, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agbg() const noexcept { return get<3, 1, 2, 1>(); }
        /// @brief Return the (x, z, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xzww() const noexcept { return get<0, 2, 3, 3>(); }
        /// @brief Return the (a, g, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> agbb() const noexcept { return get<3, 1, 2, 2>(); }
        /// @brief Return the (x, w, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwxx() const noexcept { return get<0, 3, 0, 0>(); }
        /// @brief Return the (a, b, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abaa() const noexcept { return get<3, 2, 3, 3>(); }
        /// @brief Return the (x, w, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwxy() const noexcept { return get<0, 3, 0, 1>(); }
        /// @brief Return the (a, b, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abar() const noexcept { return get<3, 2, 3, 0>(); }
        /// @brief Return the (x, w, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwxz() const noexcept { return get<0, 3, 0, 2>(); }
        /// @brief Return the (a, b, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abag() const noexcept { return get<3, 2, 3, 1>(); }
        /// @brief Return the (x, w, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwxw() const noexcept { return get<0, 3, 0, 3>(); }
        /// @brief Return the (a, b, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abab() const noexcept { return get<3, 2, 3, 2>(); }
        /// @brief Return the (x, w, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwyx() const noexcept { return get<0, 3, 1, 0>(); }
        /// @brief Return the (a, b, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abra() const noexcept { return get<3, 2, 0, 3>(); }
        /// @brief Return the (x, w, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwyy() const noexcept { return get<0, 3, 1, 1>(); }
        /// @brief Return the (a, b, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abrr() const noexcept { return get<3, 2, 0, 0>(); }
        /// @brief Return the (x, w, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwyz() const noexcept { return get<0, 3, 1, 2>(); }
        /// @brief Return the (a, b, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abrg() const noexcept { return get<3, 2, 0, 1>(); }
        /// @brief Return the (x, w, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwyw() const noexcept { return get<0, 3, 1, 3>(); }
        /// @brief Return the (a, b, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abrb() const noexcept { return get<3, 2, 0, 2>(); }
        /// @brief Return the (x, w, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwzx() const noexcept { return get<0, 3, 2, 0>(); }
        /// @brief Return the (a, b, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abga() const noexcept { return get<3, 2, 1, 3>(); }
        /// @brief Return the (x, w, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwzy() const noexcept { return get<0, 3, 2, 1>(); }
        /// @brief Return the (a, b, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abgr() const noexcept { return get<3, 2, 1, 0>(); }
        /// @brief Return the (x, w, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwzz() const noexcept { return get<0, 3, 2, 2>(); }
        /// @brief Return the (a, b, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abgg() const noexcept { return get<3, 2, 1, 1>(); }
        /// @brief Return the (x, w, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwzw() const noexcept { return get<0, 3, 2, 3>(); }
        /// @brief Return the (a, b, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abgb() const noexcept { return get<3, 2, 1, 2>(); }
        /// @brief Return the (x, w, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwwx() const noexcept { return get<0, 3, 3, 0>(); }
        /// @brief Return the (a, b, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abba() const noexcept { return get<3, 2, 2, 3>(); }
        /// @brief Return the (x, w, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwwy() const noexcept { return get<0, 3, 3, 1>(); }
        /// @brief Return the (a, b, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abbr() const noexcept { return get<3, 2, 2, 0>(); }
        /// @brief Return the (x, w, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwwz() const noexcept { return get<0, 3, 3, 2>(); }
        /// @brief Return the (a, b, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abbg() const noexcept { return get<3, 2, 2, 1>(); }
        /// @brief Return the (x, w, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> xwww() const noexcept { return get<0, 3, 3, 3>(); }
        /// @brief Return the (a, b, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> abbb() const noexcept { return get<3, 2, 2, 2>(); }

        /// @brief Return the (y, x, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxxx() const noexcept { return get<1, 0, 0, 0>(); }
        /// @brief Return the (r, a, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> raaa() const noexcept { return get<0, 3, 3, 3>(); }
        /// @brief Return the (y, x, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxxy() const noexcept { return get<1, 0, 0, 1>(); }
        /// @brief Return the (r, a, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> raar() const noexcept { return get<0, 3, 3, 0>(); }
        /// @brief Return the (y, x, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxxz() const noexcept { return get<1, 0, 0, 2>(); }
        /// @brief Return the (r, a, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> raag() const noexcept { return get<0, 3, 3, 1>(); }
        /// @brief Return the (y, x, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxxw() const noexcept { return get<1, 0, 0, 3>(); }
        /// @brief Return the (r, a, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> raab() const noexcept { return get<0, 3, 3, 2>(); }
        /// @brief Return the (y, x, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxyx() const noexcept { return get<1, 0, 1, 0>(); }
        /// @brief Return the (r, a, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rara() const noexcept { return get<0, 3, 0, 3>(); }
        /// @brief Return the (y, x, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxyy() const noexcept { return get<1, 0, 1, 1>(); }
        /// @brief Return the (r, a, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rarr() const noexcept { return get<0, 3, 0, 0>(); }
        /// @brief Return the (y, x, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxyz() const noexcept { return get<1, 0, 1, 2>(); }
        /// @brief Return the (r, a, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rarg() const noexcept { return get<0, 3, 0, 1>(); }
        /// @brief Return the (y, x, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxyw() const noexcept { return get<1, 0, 1, 3>(); }
        /// @brief Return the (r, a, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rarb() const noexcept { return get<0, 3, 0, 2>(); }
        /// @brief Return the (y, x, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxzx() const noexcept { return get<1, 0, 2, 0>(); }
        /// @brief Return the (r, a, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> raga() const noexcept { return get<0, 3, 1, 3>(); }
        /// @brief Return the (y, x, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxzy() const noexcept { return get<1, 0, 2, 1>(); }
        /// @brief Return the (r, a, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ragr() const noexcept { return get<0, 3, 1, 0>(); }
        /// @brief Return the (y, x, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxzz() const noexcept { return get<1, 0, 2, 2>(); }
        /// @brief Return the (r, a, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ragg() const noexcept { return get<0, 3, 1, 1>(); }
        /// @brief Return the (y, x, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxzw() const noexcept { return get<1, 0, 2, 3>(); }
        /// @brief Return the (r, a, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ragb() const noexcept { return get<0, 3, 1, 2>(); }
        /// @brief Return the (y, x, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxwx() const noexcept { return get<1, 0, 3, 0>(); }
        /// @brief Return the (r, a, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> raba() const noexcept { return get<0, 3, 2, 3>(); }
        /// @brief Return the (y, x, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxwy() const noexcept { return get<1, 0, 3, 1>(); }
        /// @brief Return the (r, a, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rabr() const noexcept { return get<0, 3, 2, 0>(); }
        /// @brief Return the (y, x, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxwz() const noexcept { return get<1, 0, 3, 2>(); }
        /// @brief Return the (r, a, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rabg() const noexcept { return get<0, 3, 2, 1>(); }
        /// @brief Return the (y, x, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yxww() const noexcept { return get<1, 0, 3, 3>(); }
        /// @brief Return the (r, a, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rabb() const noexcept { return get<0, 3, 2, 2>(); }
        /// @brief Return the (y, y, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyxx() const noexcept { return get<1, 1, 0, 0>(); }
        /// @brief Return the (r, r, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rraa() const noexcept { return get<0, 0, 3, 3>(); }
        /// @brief Return the (y, y, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyxy() const noexcept { return get<1, 1, 0, 1>(); }
        /// @brief Return the (r, r, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrar() const noexcept { return get<0, 0, 3, 0>(); }
        /// @brief Return the (y, y, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyxz() const noexcept { return get<1, 1, 0, 2>(); }
        /// @brief Return the (r, r, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrag() const noexcept { return get<0, 0, 3, 1>(); }
        /// @brief Return the (y, y, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyxw() const noexcept { return get<1, 1, 0, 3>(); }
        /// @brief Return the (r, r, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrab() const noexcept { return get<0, 0, 3, 2>(); }
        /// @brief Return the (y, y, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyyx() const noexcept { return get<1, 1, 1, 0>(); }
        /// @brief Return the (r, r, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrra() const noexcept { return get<0, 0, 0, 3>(); }
        /// @brief Return the (y, y, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyyy() const noexcept { return get<1, 1, 1, 1>(); }
        /// @brief Return the (r, r, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrrr() const noexcept { return get<0, 0, 0, 0>(); }
        /// @brief Return the (y, y, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyyz() const noexcept { return get<1, 1, 1, 2>(); }
        /// @brief Return the (r, r, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrrg() const noexcept { return get<0, 0, 0, 1>(); }
        /// @brief Return the (y, y, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyyw() const noexcept { return get<1, 1, 1, 3>(); }
        /// @brief Return the (r, r, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrrb() const noexcept { return get<0, 0, 0, 2>(); }
        /// @brief Return the (y, y, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyzx() const noexcept { return get<1, 1, 2, 0>(); }
        /// @brief Return the (r, r, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrga() const noexcept { return get<0, 0, 1, 3>(); }
        /// @brief Return the (y, y, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyzy() const noexcept { return get<1, 1, 2, 1>(); }
        /// @brief Return the (r, r, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrgr() const noexcept { return get<0, 0, 1, 0>(); }
        /// @brief Return the (y, y, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyzz() const noexcept { return get<1, 1, 2, 2>(); }
        /// @brief Return the (r, r, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrgg() const noexcept { return get<0, 0, 1, 1>(); }
        /// @brief Return the (y, y, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyzw() const noexcept { return get<1, 1, 2, 3>(); }
        /// @brief Return the (r, r, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrgb() const noexcept { return get<0, 0, 1, 2>(); }
        /// @brief Return the (y, y, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yywx() const noexcept { return get<1, 1, 3, 0>(); }
        /// @brief Return the (r, r, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrba() const noexcept { return get<0, 0, 2, 3>(); }
        /// @brief Return the (y, y, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yywy() const noexcept { return get<1, 1, 3, 1>(); }
        /// @brief Return the (r, r, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrbr() const noexcept { return get<0, 0, 2, 0>(); }
        /// @brief Return the (y, y, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yywz() const noexcept { return get<1, 1, 3, 2>(); }
        /// @brief Return the (r, r, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrbg() const noexcept { return get<0, 0, 2, 1>(); }
        /// @brief Return the (y, y, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yyww() const noexcept { return get<1, 1, 3, 3>(); }
        /// @brief Return the (r, r, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rrbb() const noexcept { return get<0, 0, 2, 2>(); }
        /// @brief Return the (y, z, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzxx() const noexcept { return get<1, 2, 0, 0>(); }
        /// @brief Return the (r, g, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgaa() const noexcept { return get<0, 1, 3, 3>(); }
        /// @brief Return the (y, z, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzxy() const noexcept { return get<1, 2, 0, 1>(); }
        /// @brief Return the (r, g, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgar() const noexcept { return get<0, 1, 3, 0>(); }
        /// @brief Return the (y, z, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzxz() const noexcept { return get<1, 2, 0, 2>(); }
        /// @brief Return the (r, g, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgag() const noexcept { return get<0, 1, 3, 1>(); }
        /// @brief Return the (y, z, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzxw() const noexcept { return get<1, 2, 0, 3>(); }
        /// @brief Return the (r, g, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgab() const noexcept { return get<0, 1, 3, 2>(); }
        /// @brief Return the (y, z, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzyx() const noexcept { return get<1, 2, 1, 0>(); }
        /// @brief Return the (r, g, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgra() const noexcept { return get<0, 1, 0, 3>(); }
        /// @brief Return the (y, z, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzyy() const noexcept { return get<1, 2, 1, 1>(); }
        /// @brief Return the (r, g, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgrr() const noexcept { return get<0, 1, 0, 0>(); }
        /// @brief Return the (y, z, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzyz() const noexcept { return get<1, 2, 1, 2>(); }
        /// @brief Return the (r, g, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgrg() const noexcept { return get<0, 1, 0, 1>(); }
        /// @brief Return the (y, z, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzyw() const noexcept { return get<1, 2, 1, 3>(); }
        /// @brief Return the (r, g, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgrb() const noexcept { return get<0, 1, 0, 2>(); }
        /// @brief Return the (y, z, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzzx() const noexcept { return get<1, 2, 2, 0>(); }
        /// @brief Return the (r, g, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgga() const noexcept { return get<0, 1, 1, 3>(); }
        /// @brief Return the (y, z, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzzy() const noexcept { return get<1, 2, 2, 1>(); }
        /// @brief Return the (r, g, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rggr() const noexcept { return get<0, 1, 1, 0>(); }
        /// @brief Return the (y, z, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzzz() const noexcept { return get<1, 2, 2, 2>(); }
        /// @brief Return the (r, g, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rggg() const noexcept { return get<0, 1, 1, 1>(); }
        /// @brief Return the (y, z, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzzw() const noexcept { return get<1, 2, 2, 3>(); }
        /// @brief Return the (r, g, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rggb() const noexcept { return get<0, 1, 1, 2>(); }
        /// @brief Return the (y, z, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzwx() const noexcept { return get<1, 2, 3, 0>(); }
        /// @brief Return the (r, g, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgba() const noexcept { return get<0, 1, 2, 3>(); }
        /// @brief Return the (y, z, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzwy() const noexcept { return get<1, 2, 3, 1>(); }
        /// @brief Return the (r, g, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgbr() const noexcept { return get<0, 1, 2, 0>(); }
        /// @brief Return the (y, z, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzwz() const noexcept { return get<1, 2, 3, 2>(); }
        /// @brief Return the (r, g, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgbg() const noexcept { return get<0, 1, 2, 1>(); }
        /// @brief Return the (y, z, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> yzww() const noexcept { return get<1, 2, 3, 3>(); }
        /// @brief Return the (r, g, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rgbb() const noexcept { return get<0, 1, 2, 2>(); }
        /// @brief Return the (y, w, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywxx() const noexcept { return get<1, 3, 0, 0>(); }
        /// @brief Return the (r, b, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbaa() const noexcept { return get<0, 2, 3, 3>(); }
        /// @brief Return the (y, w, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywxy() const noexcept { return get<1, 3, 0, 1>(); }
        /// @brief Return the (r, b, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbar() const noexcept { return get<0, 2, 3, 0>(); }
        /// @brief Return the (y, w, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywxz() const noexcept { return get<1, 3, 0, 2>(); }
        /// @brief Return the (r, b, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbag() const noexcept { return get<0, 2, 3, 1>(); }
        /// @brief Return the (y, w, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywxw() const noexcept { return get<1, 3, 0, 3>(); }
        /// @brief Return the (r, b, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbab() const noexcept { return get<0, 2, 3, 2>(); }
        /// @brief Return the (y, w, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywyx() const noexcept { return get<1, 3, 1, 0>(); }
        /// @brief Return the (r, b, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbra() const noexcept { return get<0, 2, 0, 3>(); }
        /// @brief Return the (y, w, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywyy() const noexcept { return get<1, 3, 1, 1>(); }
        /// @brief Return the (r, b, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbrr() const noexcept { return get<0, 2, 0, 0>(); }
        /// @brief Return the (y, w, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywyz() const noexcept { return get<1, 3, 1, 2>(); }
        /// @brief Return the (r, b, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbrg() const noexcept { return get<0, 2, 0, 1>(); }
        /// @brief Return the (y, w, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywyw() const noexcept { return get<1, 3, 1, 3>(); }
        /// @brief Return the (r, b, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbrb() const noexcept { return get<0, 2, 0, 2>(); }
        /// @brief Return the (y, w, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywzx() const noexcept { return get<1, 3, 2, 0>(); }
        /// @brief Return the (r, b, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbga() const noexcept { return get<0, 2, 1, 3>(); }
        /// @brief Return the (y, w, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywzy() const noexcept { return get<1, 3, 2, 1>(); }
        /// @brief Return the (r, b, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbgr() const noexcept { return get<0, 2, 1, 0>(); }
        /// @brief Return the (y, w, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywzz() const noexcept { return get<1, 3, 2, 2>(); }
        /// @brief Return the (r, b, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbgg() const noexcept { return get<0, 2, 1, 1>(); }
        /// @brief Return the (y, w, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywzw() const noexcept { return get<1, 3, 2, 3>(); }
        /// @brief Return the (r, b, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbgb() const noexcept { return get<0, 2, 1, 2>(); }
        /// @brief Return the (y, w, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywwx() const noexcept { return get<1, 3, 3, 0>(); }
        /// @brief Return the (r, b, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbba() const noexcept { return get<0, 2, 2, 3>(); }
        /// @brief Return the (y, w, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywwy() const noexcept { return get<1, 3, 3, 1>(); }
        /// @brief Return the (r, b, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbbr() const noexcept { return get<0, 2, 2, 0>(); }
        /// @brief Return the (y, w, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywwz() const noexcept { return get<1, 3, 3, 2>(); }
        /// @brief Return the (r, b, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbbg() const noexcept { return get<0, 2, 2, 1>(); }
        /// @brief Return the (y, w, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> ywww() const noexcept { return get<1, 3, 3, 3>(); }
        /// @brief Return the (r, b, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> rbbb() const noexcept { return get<0, 2, 2, 2>(); }

        /// @brief Return the (z, x, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxxx() const noexcept { return get<2, 0, 0, 0>(); }
        /// @brief Return the (g, a, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gaaa() const noexcept { return get<1, 3, 3, 3>(); }
        /// @brief Return the (z, x, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxxy() const noexcept { return get<2, 0, 0, 1>(); }
        /// @brief Return the (g, a, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gaar() const noexcept { return get<1, 3, 3, 0>(); }
        /// @brief Return the (z, x, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxxz() const noexcept { return get<2, 0, 0, 2>(); }
        /// @brief Return the (g, a, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gaag() const noexcept { return get<1, 3, 3, 1>(); }
        /// @brief Return the (z, x, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxxw() const noexcept { return get<2, 0, 0, 3>(); }
        /// @brief Return the (g, a, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gaab() const noexcept { return get<1, 3, 3, 2>(); }
        /// @brief Return the (z, x, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxyx() const noexcept { return get<2, 0, 1, 0>(); }
        /// @brief Return the (g, a, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gara() const noexcept { return get<1, 3, 0, 3>(); }
        /// @brief Return the (z, x, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxyy() const noexcept { return get<2, 0, 1, 1>(); }
        /// @brief Return the (g, a, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> garr() const noexcept { return get<1, 3, 0, 0>(); }
        /// @brief Return the (z, x, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxyz() const noexcept { return get<2, 0, 1, 2>(); }
        /// @brief Return the (g, a, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> garg() const noexcept { return get<1, 3, 0, 1>(); }
        /// @brief Return the (z, x, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxyw() const noexcept { return get<2, 0, 1, 3>(); }
        /// @brief Return the (g, a, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> garb() const noexcept { return get<1, 3, 0, 2>(); }
        /// @brief Return the (z, x, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxzx() const noexcept { return get<2, 0, 2, 0>(); }
        /// @brief Return the (g, a, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gaga() const noexcept { return get<1, 3, 1, 3>(); }
        /// @brief Return the (z, x, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxzy() const noexcept { return get<2, 0, 2, 1>(); }
        /// @brief Return the (g, a, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gagr() const noexcept { return get<1, 3, 1, 0>(); }
        /// @brief Return the (z, x, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxzz() const noexcept { return get<2, 0, 2, 2>(); }
        /// @brief Return the (g, a, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gagg() const noexcept { return get<1, 3, 1, 1>(); }
        /// @brief Return the (z, x, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxzw() const noexcept { return get<2, 0, 2, 3>(); }
        /// @brief Return the (g, a, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gagb() const noexcept { return get<1, 3, 1, 2>(); }
        /// @brief Return the (z, x, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxwx() const noexcept { return get<2, 0, 3, 0>(); }
        /// @brief Return the (g, a, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gaba() const noexcept { return get<1, 3, 2, 3>(); }
        /// @brief Return the (z, x, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxwy() const noexcept { return get<2, 0, 3, 1>(); }
        /// @brief Return the (g, a, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gabr() const noexcept { return get<1, 3, 2, 0>(); }
        /// @brief Return the (z, x, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxwz() const noexcept { return get<2, 0, 3, 2>(); }
        /// @brief Return the (g, a, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gabg() const noexcept { return get<1, 3, 2, 1>(); }
        /// @brief Return the (z, x, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zxww() const noexcept { return get<2, 0, 3, 3>(); }
        /// @brief Return the (g, a, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gabb() const noexcept { return get<1, 3, 2, 2>(); }
        /// @brief Return the (z, y, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyxx() const noexcept { return get<2, 1, 0, 0>(); }
        /// @brief Return the (g, r, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> graa() const noexcept { return get<1, 0, 3, 3>(); }
        /// @brief Return the (z, y, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyxy() const noexcept { return get<2, 1, 0, 1>(); }
        /// @brief Return the (g, r, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grar() const noexcept { return get<1, 0, 3, 0>(); }
        /// @brief Return the (z, y, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyxz() const noexcept { return get<2, 1, 0, 2>(); }
        /// @brief Return the (g, r, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grag() const noexcept { return get<1, 0, 3, 1>(); }
        /// @brief Return the (z, y, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyxw() const noexcept { return get<2, 1, 0, 3>(); }
        /// @brief Return the (g, r, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grab() const noexcept { return get<1, 0, 3, 2>(); }
        /// @brief Return the (z, y, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyyx() const noexcept { return get<2, 1, 1, 0>(); }
        /// @brief Return the (g, r, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grra() const noexcept { return get<1, 0, 0, 3>(); }
        /// @brief Return the (z, y, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyyy() const noexcept { return get<2, 1, 1, 1>(); }
        /// @brief Return the (g, r, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grrr() const noexcept { return get<1, 0, 0, 0>(); }
        /// @brief Return the (z, y, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyyz() const noexcept { return get<2, 1, 1, 2>(); }
        /// @brief Return the (g, r, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grrg() const noexcept { return get<1, 0, 0, 1>(); }
        /// @brief Return the (z, y, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyyw() const noexcept { return get<2, 1, 1, 3>(); }
        /// @brief Return the (g, r, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grrb() const noexcept { return get<1, 0, 0, 2>(); }
        /// @brief Return the (z, y, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyzx() const noexcept { return get<2, 1, 2, 0>(); }
        /// @brief Return the (g, r, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grga() const noexcept { return get<1, 0, 1, 3>(); }
        /// @brief Return the (z, y, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyzy() const noexcept { return get<2, 1, 2, 1>(); }
        /// @brief Return the (g, r, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grgr() const noexcept { return get<1, 0, 1, 0>(); }
        /// @brief Return the (z, y, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyzz() const noexcept { return get<2, 1, 2, 2>(); }
        /// @brief Return the (g, r, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grgg() const noexcept { return get<1, 0, 1, 1>(); }
        /// @brief Return the (z, y, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyzw() const noexcept { return get<2, 1, 2, 3>(); }
        /// @brief Return the (g, r, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grgb() const noexcept { return get<1, 0, 1, 2>(); }
        /// @brief Return the (z, y, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zywx() const noexcept { return get<2, 1, 3, 0>(); }
        /// @brief Return the (g, r, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grba() const noexcept { return get<1, 0, 2, 3>(); }
        /// @brief Return the (z, y, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zywy() const noexcept { return get<2, 1, 3, 1>(); }
        /// @brief Return the (g, r, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grbr() const noexcept { return get<1, 0, 2, 0>(); }
        /// @brief Return the (z, y, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zywz() const noexcept { return get<2, 1, 3, 2>(); }
        /// @brief Return the (g, r, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grbg() const noexcept { return get<1, 0, 2, 1>(); }
        /// @brief Return the (z, y, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zyww() const noexcept { return get<2, 1, 3, 3>(); }
        /// @brief Return the (g, r, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> grbb() const noexcept { return get<1, 0, 2, 2>(); }
        /// @brief Return the (z, z, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzxx() const noexcept { return get<2, 2, 0, 0>(); }
        /// @brief Return the (g, g, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggaa() const noexcept { return get<1, 1, 3, 3>(); }
        /// @brief Return the (z, z, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzxy() const noexcept { return get<2, 2, 0, 1>(); }
        /// @brief Return the (g, g, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggar() const noexcept { return get<1, 1, 3, 0>(); }
        /// @brief Return the (z, z, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzxz() const noexcept { return get<2, 2, 0, 2>(); }
        /// @brief Return the (g, g, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggag() const noexcept { return get<1, 1, 3, 1>(); }
        /// @brief Return the (z, z, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzxw() const noexcept { return get<2, 2, 0, 3>(); }
        /// @brief Return the (g, g, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggab() const noexcept { return get<1, 1, 3, 2>(); }
        /// @brief Return the (z, z, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzyx() const noexcept { return get<2, 2, 1, 0>(); }
        /// @brief Return the (g, g, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggra() const noexcept { return get<1, 1, 0, 3>(); }
        /// @brief Return the (z, z, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzyy() const noexcept { return get<2, 2, 1, 1>(); }
        /// @brief Return the (g, g, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggrr() const noexcept { return get<1, 1, 0, 0>(); }
        /// @brief Return the (z, z, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzyz() const noexcept { return get<2, 2, 1, 2>(); }
        /// @brief Return the (g, g, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggrg() const noexcept { return get<1, 1, 0, 1>(); }
        /// @brief Return the (z, z, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzyw() const noexcept { return get<2, 2, 1, 3>(); }
        /// @brief Return the (g, g, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggrb() const noexcept { return get<1, 1, 0, 2>(); }
        /// @brief Return the (z, z, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzzx() const noexcept { return get<2, 2, 2, 0>(); }
        /// @brief Return the (g, g, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggga() const noexcept { return get<1, 1, 1, 3>(); }
        /// @brief Return the (z, z, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzzy() const noexcept { return get<2, 2, 2, 1>(); }
        /// @brief Return the (g, g, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gggr() const noexcept { return get<1, 1, 1, 0>(); }
        /// @brief Return the (z, z, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzzz() const noexcept { return get<2, 2, 2, 2>(); }
        /// @brief Return the (g, g, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gggg() const noexcept { return get<1, 1, 1, 1>(); }
        /// @brief Return the (z, z, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzzw() const noexcept { return get<2, 2, 2, 3>(); }
        /// @brief Return the (g, g, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gggb() const noexcept { return get<1, 1, 1, 2>(); }
        /// @brief Return the (z, z, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzwx() const noexcept { return get<2, 2, 3, 0>(); }
        /// @brief Return the (g, g, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggba() const noexcept { return get<1, 1, 2, 3>(); }
        /// @brief Return the (z, z, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzwy() const noexcept { return get<2, 2, 3, 1>(); }
        /// @brief Return the (g, g, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggbr() const noexcept { return get<1, 1, 2, 0>(); }
        /// @brief Return the (z, z, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzwz() const noexcept { return get<2, 2, 3, 2>(); }
        /// @brief Return the (g, g, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggbg() const noexcept { return get<1, 1, 2, 1>(); }
        /// @brief Return the (z, z, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zzww() const noexcept { return get<2, 2, 3, 3>(); }
        /// @brief Return the (g, g, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> ggbb() const noexcept { return get<1, 1, 2, 2>(); }
        /// @brief Return the (z, w, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwxx() const noexcept { return get<2, 3, 0, 0>(); }
        /// @brief Return the (g, b, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbaa() const noexcept { return get<1, 2, 3, 3>(); }
        /// @brief Return the (z, w, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwxy() const noexcept { return get<2, 3, 0, 1>(); }
        /// @brief Return the (g, b, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbar() const noexcept { return get<1, 2, 3, 0>(); }
        /// @brief Return the (z, w, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwxz() const noexcept { return get<2, 3, 0, 2>(); }
        /// @brief Return the (g, b, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbag() const noexcept { return get<1, 2, 3, 1>(); }
        /// @brief Return the (z, w, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwxw() const noexcept { return get<2, 3, 0, 3>(); }
        /// @brief Return the (g, b, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbab() const noexcept { return get<1, 2, 3, 2>(); }
        /// @brief Return the (z, w, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwyx() const noexcept { return get<2, 3, 1, 0>(); }
        /// @brief Return the (g, b, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbra() const noexcept { return get<1, 2, 0, 3>(); }
        /// @brief Return the (z, w, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwyy() const noexcept { return get<2, 3, 1, 1>(); }
        /// @brief Return the (g, b, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbrr() const noexcept { return get<1, 2, 0, 0>(); }
        /// @brief Return the (z, w, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwyz() const noexcept { return get<2, 3, 1, 2>(); }
        /// @brief Return the (g, b, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbrg() const noexcept { return get<1, 2, 0, 1>(); }
        /// @brief Return the (z, w, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwyw() const noexcept { return get<2, 3, 1, 3>(); }
        /// @brief Return the (g, b, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbrb() const noexcept { return get<1, 2, 0, 2>(); }
        /// @brief Return the (z, w, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwzx() const noexcept { return get<2, 3, 2, 0>(); }
        /// @brief Return the (g, b, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbga() const noexcept { return get<1, 2, 1, 3>(); }
        /// @brief Return the (z, w, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwzy() const noexcept { return get<2, 3, 2, 1>(); }
        /// @brief Return the (g, b, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbgr() const noexcept { return get<1, 2, 1, 0>(); }
        /// @brief Return the (z, w, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwzz() const noexcept { return get<2, 3, 2, 2>(); }
        /// @brief Return the (g, b, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbgg() const noexcept { return get<1, 2, 1, 1>(); }
        /// @brief Return the (z, w, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwzw() const noexcept { return get<2, 3, 2, 3>(); }
        /// @brief Return the (g, b, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbgb() const noexcept { return get<1, 2, 1, 2>(); }
        /// @brief Return the (z, w, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwwx() const noexcept { return get<2, 3, 3, 0>(); }
        /// @brief Return the (g, b, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbba() const noexcept { return get<1, 2, 2, 3>(); }
        /// @brief Return the (z, w, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwwy() const noexcept { return get<2, 3, 3, 1>(); }
        /// @brief Return the (g, b, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbbr() const noexcept { return get<1, 2, 2, 0>(); }
        /// @brief Return the (z, w, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwwz() const noexcept { return get<2, 3, 3, 2>(); }
        /// @brief Return the (g, b, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbbg() const noexcept { return get<1, 2, 2, 1>(); }
        /// @brief Return the (z, w, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> zwww() const noexcept { return get<2, 3, 3, 3>(); }
        /// @brief Return the (g, b, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> gbbb() const noexcept { return get<1, 2, 2, 2>(); }

        /// @brief Return the (w, x, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxxx() const noexcept { return get<3, 0, 0, 0>(); }
        /// @brief Return the (b, a, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> baaa() const noexcept { return get<2, 3, 3, 3>(); }
        /// @brief Return the (w, x, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxxy() const noexcept { return get<3, 0, 0, 1>(); }
        /// @brief Return the (b, a, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> baar() const noexcept { return get<2, 3, 3, 0>(); }
        /// @brief Return the (w, x, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxxz() const noexcept { return get<3, 0, 0, 2>(); }
        /// @brief Return the (b, a, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> baag() const noexcept { return get<2, 3, 3, 1>(); }
        /// @brief Return the (w, x, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxxw() const noexcept { return get<3, 0, 0, 3>(); }
        /// @brief Return the (b, a, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> baab() const noexcept { return get<2, 3, 3, 2>(); }
        /// @brief Return the (w, x, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxyx() const noexcept { return get<3, 0, 1, 0>(); }
        /// @brief Return the (b, a, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bara() const noexcept { return get<2, 3, 0, 3>(); }
        /// @brief Return the (w, x, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxyy() const noexcept { return get<3, 0, 1, 1>(); }
        /// @brief Return the (b, a, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> barr() const noexcept { return get<2, 3, 0, 0>(); }
        /// @brief Return the (w, x, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxyz() const noexcept { return get<3, 0, 1, 2>(); }
        /// @brief Return the (b, a, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> barg() const noexcept { return get<2, 3, 0, 1>(); }
        /// @brief Return the (w, x, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxyw() const noexcept { return get<3, 0, 1, 3>(); }
        /// @brief Return the (b, a, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> barb() const noexcept { return get<2, 3, 0, 2>(); }
        /// @brief Return the (w, x, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxzx() const noexcept { return get<3, 0, 2, 0>(); }
        /// @brief Return the (b, a, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> baga() const noexcept { return get<2, 3, 1, 3>(); }
        /// @brief Return the (w, x, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxzy() const noexcept { return get<3, 0, 2, 1>(); }
        /// @brief Return the (b, a, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bagr() const noexcept { return get<2, 3, 1, 0>(); }
        /// @brief Return the (w, x, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxzz() const noexcept { return get<3, 0, 2, 2>(); }
        /// @brief Return the (b, a, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bagg() const noexcept { return get<2, 3, 1, 1>(); }
        /// @brief Return the (w, x, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxzw() const noexcept { return get<3, 0, 2, 3>(); }
        /// @brief Return the (b, a, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bagb() const noexcept { return get<2, 3, 1, 2>(); }
        /// @brief Return the (w, x, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxwx() const noexcept { return get<3, 0, 3, 0>(); }
        /// @brief Return the (b, a, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> baba() const noexcept { return get<2, 3, 2, 3>(); }
        /// @brief Return the (w, x, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxwy() const noexcept { return get<3, 0, 3, 1>(); }
        /// @brief Return the (b, a, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> babr() const noexcept { return get<2, 3, 2, 0>(); }
        /// @brief Return the (w, x, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxwz() const noexcept { return get<3, 0, 3, 2>(); }
        /// @brief Return the (b, a, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> babg() const noexcept { return get<2, 3, 2, 1>(); }
        /// @brief Return the (w, x, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wxww() const noexcept { return get<3, 0, 3, 3>(); }
        /// @brief Return the (b, a, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> babb() const noexcept { return get<2, 3, 2, 2>(); }
        /// @brief Return the (w, y, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyxx() const noexcept { return get<3, 1, 0, 0>(); }
        /// @brief Return the (b, r, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> braa() const noexcept { return get<2, 0, 3, 3>(); }
        /// @brief Return the (w, y, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyxy() const noexcept { return get<3, 1, 0, 1>(); }
        /// @brief Return the (b, r, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brar() const noexcept { return get<2, 0, 3, 0>(); }
        /// @brief Return the (w, y, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyxz() const noexcept { return get<3, 1, 0, 2>(); }
        /// @brief Return the (b, r, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brag() const noexcept { return get<2, 0, 3, 1>(); }
        /// @brief Return the (w, y, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyxw() const noexcept { return get<3, 1, 0, 3>(); }
        /// @brief Return the (b, r, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brab() const noexcept { return get<2, 0, 3, 2>(); }
        /// @brief Return the (w, y, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyyx() const noexcept { return get<3, 1, 1, 0>(); }
        /// @brief Return the (b, r, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brra() const noexcept { return get<2, 0, 0, 3>(); }
        /// @brief Return the (w, y, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyyy() const noexcept { return get<3, 1, 1, 1>(); }
        /// @brief Return the (b, r, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brrr() const noexcept { return get<2, 0, 0, 0>(); }
        /// @brief Return the (w, y, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyyz() const noexcept { return get<3, 1, 1, 2>(); }
        /// @brief Return the (b, r, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brrg() const noexcept { return get<2, 0, 0, 1>(); }
        /// @brief Return the (w, y, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyyw() const noexcept { return get<3, 1, 1, 3>(); }
        /// @brief Return the (b, r, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brrb() const noexcept { return get<2, 0, 0, 2>(); }
        /// @brief Return the (w, y, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyzx() const noexcept { return get<3, 1, 2, 0>(); }
        /// @brief Return the (b, r, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brga() const noexcept { return get<2, 0, 1, 3>(); }
        /// @brief Return the (w, y, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyzy() const noexcept { return get<3, 1, 2, 1>(); }
        /// @brief Return the (b, r, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brgr() const noexcept { return get<2, 0, 1, 0>(); }
        /// @brief Return the (w, y, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyzz() const noexcept { return get<3, 1, 2, 2>(); }
        /// @brief Return the (b, r, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brgg() const noexcept { return get<2, 0, 1, 1>(); }
        /// @brief Return the (w, y, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyzw() const noexcept { return get<3, 1, 2, 3>(); }
        /// @brief Return the (b, r, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brgb() const noexcept { return get<2, 0, 1, 2>(); }
        /// @brief Return the (w, y, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wywx() const noexcept { return get<3, 1, 3, 0>(); }
        /// @brief Return the (b, r, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brba() const noexcept { return get<2, 0, 2, 3>(); }
        /// @brief Return the (w, y, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wywy() const noexcept { return get<3, 1, 3, 1>(); }
        /// @brief Return the (b, r, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brbr() const noexcept { return get<2, 0, 2, 0>(); }
        /// @brief Return the (w, y, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wywz() const noexcept { return get<3, 1, 3, 2>(); }
        /// @brief Return the (b, r, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brbg() const noexcept { return get<2, 0, 2, 1>(); }
        /// @brief Return the (w, y, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wyww() const noexcept { return get<3, 1, 3, 3>(); }
        /// @brief Return the (b, r, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> brbb() const noexcept { return get<2, 0, 2, 2>(); }
        /// @brief Return the (w, z, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzxx() const noexcept { return get<3, 2, 0, 0>(); }
        /// @brief Return the (b, g, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgaa() const noexcept { return get<2, 1, 3, 3>(); }
        /// @brief Return the (w, z, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzxy() const noexcept { return get<3, 2, 0, 1>(); }
        /// @brief Return the (b, g, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgar() const noexcept { return get<2, 1, 3, 0>(); }
        /// @brief Return the (w, z, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzxz() const noexcept { return get<3, 2, 0, 2>(); }
        /// @brief Return the (b, g, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgag() const noexcept { return get<2, 1, 3, 1>(); }
        /// @brief Return the (w, z, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzxw() const noexcept { return get<3, 2, 0, 3>(); }
        /// @brief Return the (b, g, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgab() const noexcept { return get<2, 1, 3, 2>(); }
        /// @brief Return the (w, z, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzyx() const noexcept { return get<3, 2, 1, 0>(); }
        /// @brief Return the (b, g, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgra() const noexcept { return get<2, 1, 0, 3>(); }
        /// @brief Return the (w, z, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzyy() const noexcept { return get<3, 2, 1, 1>(); }
        /// @brief Return the (b, g, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgrr() const noexcept { return get<2, 1, 0, 0>(); }
        /// @brief Return the (w, z, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzyz() const noexcept { return get<3, 2, 1, 2>(); }
        /// @brief Return the (b, g, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgrg() const noexcept { return get<2, 1, 0, 1>(); }
        /// @brief Return the (w, z, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzyw() const noexcept { return get<3, 2, 1, 3>(); }
        /// @brief Return the (b, g, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgrb() const noexcept { return get<2, 1, 0, 2>(); }
        /// @brief Return the (w, z, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzzx() const noexcept { return get<3, 2, 2, 0>(); }
        /// @brief Return the (b, g, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgga() const noexcept { return get<2, 1, 1, 3>(); }
        /// @brief Return the (w, z, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzzy() const noexcept { return get<3, 2, 2, 1>(); }
        /// @brief Return the (b, g, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bggr() const noexcept { return get<2, 1, 1, 0>(); }
        /// @brief Return the (w, z, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzzz() const noexcept { return get<3, 2, 2, 2>(); }
        /// @brief Return the (b, g, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bggg() const noexcept { return get<2, 1, 1, 1>(); }
        /// @brief Return the (w, z, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzzw() const noexcept { return get<3, 2, 2, 3>(); }
        /// @brief Return the (b, g, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bggb() const noexcept { return get<2, 1, 1, 2>(); }
        /// @brief Return the (w, z, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzwx() const noexcept { return get<3, 2, 3, 0>(); }
        /// @brief Return the (b, g, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgba() const noexcept { return get<2, 1, 2, 3>(); }
        /// @brief Return the (w, z, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzwy() const noexcept { return get<3, 2, 3, 1>(); }
        /// @brief Return the (b, g, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgbr() const noexcept { return get<2, 1, 2, 0>(); }
        /// @brief Return the (w, z, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzwz() const noexcept { return get<3, 2, 3, 2>(); }
        /// @brief Return the (b, g, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgbg() const noexcept { return get<2, 1, 2, 1>(); }
        /// @brief Return the (w, z, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wzww() const noexcept { return get<3, 2, 3, 3>(); }
        /// @brief Return the (b, g, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bgbb() const noexcept { return get<2, 1, 2, 2>(); }
        /// @brief Return the (w, w, x, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwxx() const noexcept { return get<3, 3, 0, 0>(); }
        /// @brief Return the (b, b, a, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbaa() const noexcept { return get<2, 2, 3, 3>(); }
        /// @brief Return the (w, w, x, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwxy() const noexcept { return get<3, 3, 0, 1>(); }
        /// @brief Return the (b, b, a, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbar() const noexcept { return get<2, 2, 3, 0>(); }
        /// @brief Return the (w, w, x, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwxz() const noexcept { return get<3, 3, 0, 2>(); }
        /// @brief Return the (b, b, a, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbag() const noexcept { return get<2, 2, 3, 1>(); }
        /// @brief Return the (w, w, x, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwxw() const noexcept { return get<3, 3, 0, 3>(); }
        /// @brief Return the (b, b, a, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbab() const noexcept { return get<2, 2, 3, 2>(); }
        /// @brief Return the (w, w, y, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwyx() const noexcept { return get<3, 3, 1, 0>(); }
        /// @brief Return the (b, b, r, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbra() const noexcept { return get<2, 2, 0, 3>(); }
        /// @brief Return the (w, w, y, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwyy() const noexcept { return get<3, 3, 1, 1>(); }
        /// @brief Return the (b, b, r, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbrr() const noexcept { return get<2, 2, 0, 0>(); }
        /// @brief Return the (w, w, y, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwyz() const noexcept { return get<3, 3, 1, 2>(); }
        /// @brief Return the (b, b, r, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbrg() const noexcept { return get<2, 2, 0, 1>(); }
        /// @brief Return the (w, w, y, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwyw() const noexcept { return get<3, 3, 1, 3>(); }
        /// @brief Return the (b, b, r, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbrb() const noexcept { return get<2, 2, 0, 2>(); }
        /// @brief Return the (w, w, z, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwzx() const noexcept { return get<3, 3, 2, 0>(); }
        /// @brief Return the (b, b, g, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbga() const noexcept { return get<2, 2, 1, 3>(); }
        /// @brief Return the (w, w, z, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwzy() const noexcept { return get<3, 3, 2, 1>(); }
        /// @brief Return the (b, b, g, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbgr() const noexcept { return get<2, 2, 1, 0>(); }
        /// @brief Return the (w, w, z, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwzz() const noexcept { return get<3, 3, 2, 2>(); }
        /// @brief Return the (b, b, g, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbgg() const noexcept { return get<2, 2, 1, 1>(); }
        /// @brief Return the (w, w, z, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwzw() const noexcept { return get<3, 3, 2, 3>(); }
        /// @brief Return the (b, b, g, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbgb() const noexcept { return get<2, 2, 1, 2>(); }
        /// @brief Return the (w, w, w, x) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwwx() const noexcept { return get<3, 3, 3, 0>(); }
        /// @brief Return the (b, b, b, a) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbba() const noexcept { return get<2, 2, 2, 3>(); }
        /// @brief Return the (w, w, w, y) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwwy() const noexcept { return get<3, 3, 3, 1>(); }
        /// @brief Return the (b, b, b, r) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbbr() const noexcept { return get<2, 2, 2, 0>(); }
        /// @brief Return the (w, w, w, z) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwwz() const noexcept { return get<3, 3, 3, 2>(); }
        /// @brief Return the (b, b, b, g) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbbg() const noexcept { return get<2, 2, 2, 1>(); }
        /// @brief Return the (w, w, w, w) swizzle as a copy, preserving every independent SIMD lane.
		forcedinline vec4<T> wwww() const noexcept { return get<3, 3, 3, 3>(); }
        /// @brief Return the (b, b, b, b) swizzle as a copy, preserving every independent SIMD lane.
        forcedinline vec4<T> bbbb() const noexcept { return get<2, 2, 2, 2>(); }

        /// @brief Return the template-selected coordinate or coordinate swizzle; indices select coordinates, not
        /// SIMD lanes.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0> forcedinline T get() const noexcept
        {
            assert(A0 < size());
            return detail::vec4_coordinate<A0>(*this);
        }
        /// @brief Assign the template-selected coordinates in argument order; repeated indices are overwritten by
        /// later arguments.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0> forcedinline void set(T a0) noexcept
        {
            assert(A0 < size());
            if constexpr (INSTRSET < 5 && std::is_same_v<T, float> && A0 == 3)
                detail::vec4_set_spatial_blend<A0>(*this, a0);
            else
                value._[A0] = a0;
        }
#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)
        /// @brief Return the template-selected coordinate or coordinate swizzle; indices select coordinates, not
        /// SIMD lanes.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1> forcedinline vec2<T> get() const noexcept
        {
            assert(max(A0, A1) < size());
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double> && A0 == 1 && A1 == 1)
                return detail::vec4_gather_double_pair<vec2<T>, A0, A1>(*this);
            else if constexpr (detail::vec4_spatial_gather2_v<T, A0, A1>)
                return detail::vec4_spatial_gather<vec2<T>, A0, A1>(*this);
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, float4> && A0 == A1)
                return vec2<T>(detail::vec4_coordinate<A0>(*this));
            else
                return {detail::vec4_coordinate<A0>(*this), detail::vec4_coordinate<A1>(*this)};
        }
#endif
        /// @brief Assign the template-selected coordinates in argument order; repeated indices are overwritten by
        /// later arguments.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1> forcedinline void set(T a0, T a1) noexcept
        {
            assert(max(A0, A1) < size());
            if constexpr (INSTRSET >= 8 && std::is_same_v<T, float> &&
                          A0 == 3 && A1 == 2)
                vcl = blend4<0, 1, 6, 7>(vcl, Vector_t<T, 4>(T(0), T(0), a1, a0));
            else if constexpr (INSTRSET < 5 && std::is_same_v<T, float> && A0 == A1 + 2)
                detail::vec4_set_spatial_blend<A0, A1>(*this, a0, a1);
            else
            {
                value._[A0] = a0;
                value._[A1] = a1;
            }
        }
#if defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
        /// @brief Return the template-selected coordinate or coordinate swizzle; indices select coordinates, not
        /// SIMD lanes.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1, int A2> forcedinline vec3<T> get() const noexcept
        {
            assert(max(A0, A1, A2) < size());
            if constexpr (std::is_same_v<T, double> &&
                          ((INSTRSET < 5 && A0 == 1 && A1 == 1 && A2 == 3) ||
                           (INSTRSET >= 8 && A0 == 2 && A1 == 2 && A2 == 1)))
                return detail::vec4_gather_double_pair<vec3<T>, A0, A1, A2>(*this);
            else if constexpr (detail::vec4_spatial_gather3_v<T, A0, A1, A2>)
                return detail::vec4_spatial_gather<vec3<T>, A0, A1, A2>(*this);
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, float4> && (A0 == A1 || A0 == A2))
            {
                vec3<T> result;
                detail::vec3_store_pair(result, detail::vec4_coordinate<A0>(*this),
                    detail::vec4_coordinate<A1>(*this), detail::vec4_coordinate<A2>(*this));
                return result;
            }
            else
                return {detail::vec4_coordinate<A0>(*this), detail::vec4_coordinate<A1>(*this),
                        detail::vec4_coordinate<A2>(*this)};
        }
#endif
        /// @brief Assign the template-selected coordinates in argument order; repeated indices are overwritten by
        /// later arguments.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1, int A2> forcedinline void set(T a0, T a1, T a2) noexcept
        {
            assert(max(A0, A1, A2) < size());
            // The mixed X/W-only patterns retain the faster component stores.
            if constexpr (INSTRSET < 5 && std::is_same_v<T, float> &&
                          !((A0 == 0 || A0 == 3) && (A1 == 0 || A1 == 3) && (A2 == 0 || A2 == 3)))
                detail::vec4_set_spatial_blend<A0, A1, A2>(*this, a0, a1, a2);
            else
            {
                value._[A0] = a0;
                value._[A1] = a1;
                value._[A2] = a2;
            }
        }
        /// @brief Return the template-selected coordinate or coordinate swizzle; indices select coordinates, not
        /// SIMD lanes.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1, int A2, int A3> forcedinline vec4<T> get() const noexcept
        {
            assert(max(A0, A1, A2, A3) < size());
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double> &&
                          A0 == 1 && A1 == 2 && A2 == 3 && A3 == 0)
                return vec4<T>(permute4<A0, A1, A2, A3>(vcl));
            else
                return {detail::vec4_coordinate<A0>(*this), detail::vec4_coordinate<A1>(*this),
                        detail::vec4_coordinate<A2>(*this), detail::vec4_coordinate<A3>(*this)};
        }
        /// @brief Assign the template-selected coordinates in argument order; repeated indices are overwritten by
        /// later arguments.
        /// @pre Every template coordinate index is nonnegative and less than size().
        template <int A0, int A1, int A2, int A3> forcedinline void set(T a0, T a1, T a2, T a3) noexcept
        {
            assert(max(A0, A1, A2, A3) < size());
            value._[A0] = a0;
            value._[A1] = a1;
            value._[A2] = a2;
            value._[A3] = a3;
        }

        /**
		 * Stores vec4 into arr
		 */
        /// @brief Write exactly 4 coordinate objects of type T to arr.
        /// @pre arr supplies at least 4 valid T objects; these are coordinate batches, not interleaved scalar
        /// points.
        forcedinline void store(T* arr) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                vcl.store(arr);
            }
            else if constexpr (detail::vec4_byte_transfer_v<T>)
            {
                detail::vec4_store_components(*this, arr);
            }
            else
            {
                arr[0] = x;
                arr[1] = y;
                arr[2] = z;
                arr[3] = w;
            }
        }
        /// @brief Write exactly 4 coordinate objects of type T to arr.
        /// @pre arr supplies at least 4 valid T objects; these are coordinate batches, not interleaved scalar
        /// points.
        /// @pre Storage meets T object alignment and the native VCL aligned-transfer requirement for
        /// scalar-component vec4.
        forcedinline void store_a(T* arr) const noexcept
        {
            if constexpr (elements_v<T> == 1)
            {
                vcl.store_a(arr);
            }
            else if constexpr (INSTRSET >= 8 && detail::vec4_byte_transfer_v<T>)
            {
                detail::vec4_store_components(*this, arr);
            }
            else
            {
                arr[0] = x;
                arr[1] = y;
                arr[2] = z;
                arr[3] = w;
            }
        }
        /// @brief Write the first n coordinate objects, leaving later destination elements untouched.
        /// @pre 0 <= n <= 4; arr supplies at least n valid coordinate objects.
        forcedinline void store_partial(int n, T* arr) const noexcept
        {
            assert(n >= 0 && n <= size());
            if constexpr (elements_v<T> == 1)
            {
                vcl.store_partial(n, arr);
            }
            else
            {
                for (int index = 0; index < n; ++index)
                {
                    arr[index] = array[index];
                }
            }
        }

        /**
		 * Loads arr into vec4
		 */
        /// @brief Read exactly 4 coordinate objects of type T from arr.
        /// @pre arr supplies at least 4 valid T objects; these are coordinate batches, not interleaved scalar
        /// points.
        forcedinline void load(const T* arr) noexcept
        {
            if constexpr (INSTRSET >= 8 && std::is_same_v<T, float>)
            {
                // Snapshot the input first, including overlapping transfers.
                const T a = arr[0], b = arr[1], c = arr[2], d = arr[3];
                *this = vec4(a, b, c, d);
            }
            else if constexpr (elements_v<T> == 1)
            {
                vcl.load(arr);
            }
            else if constexpr (detail::vec4_byte_transfer_v<T>)
            {
                detail::vec4_load_components(*this, arr);
            }
            else
            {
                x = arr[0];
                y = arr[1];
                z = arr[2];
                w = arr[3];
            }
        }
        /// @brief Read exactly 4 coordinate objects of type T from arr.
        /// @pre arr supplies at least 4 valid T objects; these are coordinate batches, not interleaved scalar
        /// points.
        /// @pre Storage meets T object alignment and the native VCL aligned-transfer requirement for
        /// scalar-component vec4.
        forcedinline void load_a(const T* arr) noexcept
        {
            if constexpr (INSTRSET >= 8 && std::is_same_v<T, float>)
            {
                // Snapshot the input first, including overlapping transfers.
                const T a = arr[0], b = arr[1], c = arr[2], d = arr[3];
                *this = vec4(a, b, c, d);
            }
            else if constexpr (elements_v<T> == 1)
            {
                vcl.load_a(arr);
            }
            else if constexpr (detail::vec4_byte_transfer_v<T>)
            {
                detail::vec4_load_components(*this, arr);
            }
            else
            {
                x = arr[0];
                y = arr[1];
                z = arr[2];
                w = arr[3];
            }
        }
        /// @brief Read the first n coordinate objects and zero the remaining coordinates; return this vector by
        /// reference.
        /// @pre 0 <= n <= 4; arr supplies at least n valid coordinate objects.
        forcedinline vec4<T>& load_partial(int n, const T* arr)
        {
            assert(n >= 0 && n <= size());
            if constexpr (elements_v<T> == 1)
            {
                vcl.load_partial(n, arr);
            }
            else
            {
                for (int index = 0; index < size(); ++index)
                {
                    array[index] = index < n ? arr[index] : T(0);
                }
            }

            return *this;
        }

        /**
		 * Loads double arr[4] into vec4f
		 */
        /// @brief Read 4 doubles from arr and convert them to the float coordinates.
        /// @pre arr supplies at least 4 readable double objects.
        template <typename F = float> forcedinline void load(typename std::enable_if_t<std::is_same_v<T, F>, const double*> arr) noexcept
        {
            if constexpr (std::is_same_v<T, float>)
            {
                const auto values = to_float(double4().load(arr));
                x = values.extract(0);
                y = values.extract(1);
                z = values.extract(2);
                w = values.extract(3);
            }
            else
            {
                x = T(arr[0]);
                y = T(arr[1]);
                z = T(arr[2]);
                w = T(arr[3]);
            }
        }

        /// @brief Return the scalar/VCL floating element-type code for this coordinate type.
        static constexpr int elementtype()
        {
            if constexpr (std::is_same_v<T, float>)
                return 16;
            else if constexpr (std::is_same_v<T, double>)
                return 17;
            else
                return T::elementtype();
        }
    };
#endif //GFXMATH_VEC4

#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)
    /// @brief Select all coordinates from a when the mask is true, otherwise from b, independently in each member
    /// lane.
    template <typename T> forcedinline vec2<T> select(const BoolType<T> s, const vec2<T>& a, const vec2<T>& b)
    {
        if constexpr (std::is_same_v<T, float>)
            return detail::vec2_select_scalar_float(s, a, b);
        else if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
            return detail::vec2_select_wide(s, a, b);
        else
        {
            vec2<T> r;
            r.x = select(s, a.x, b.x);
            r.y = select(s, a.y, b.y);
            return r;
        }
    }

    /// @brief Negate all coordinates in selected independent member lanes, preserving unselected lanes.
    template <typename T> forcedinline vec2<T> if_changeSign(const BoolType<T> s, const vec2<T>& a)
    {
        if constexpr (std::is_same_v<T, float>)
            return detail::vec2_change_sign_scalar(s, a);
        else if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
            return detail::vec2_change_sign_wide(s, a);
        else if constexpr (detail::vec2_native_wide_pair_v<T>)
            return {select(s, -a.x, a.x), select(s, -a.y, a.y)};
        else
            return select(s, -a, a);
    }

    /// @brief Apply left-hand + to each coordinate of b, independently in every member lane.
    template <typename T> forcedinline const vec2<T> operator+(std::type_identity_t<T> a, const vec2<T>& b) noexcept
    {
        if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
            return vec2<T>(a) + b;
        else
            return {a + b.x, a + b.y};
    }
    /// @brief Apply left-hand - to each coordinate of b, independently in every member lane.
    template <typename T> forcedinline const vec2<T> operator-(std::type_identity_t<T> a, const vec2<T>& b) noexcept
    {
        if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
            return vec2<T>(a) - b;
        else
            return {a - b.x, a - b.y};
    }
    /// @brief Apply left-hand * to each coordinate of b, independently in every member lane.
    template <typename T> forcedinline const vec2<T> operator*(std::type_identity_t<T> a, const vec2<T>& b) noexcept
    {
        if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
            return vec2<T>(a) * b;
        else
            return {a * b.x, a * b.y};
    }
    /// @brief Apply left-hand / to each coordinate of b, independently in every member lane.
    /// @note A zero denominator coordinate produces 1/Epsilon<Scalar>, rather than infinity.
    template <typename T> forcedinline const vec2<T> operator/(std::type_identity_t<T> a, const vec2<T>& b) noexcept
    {
        if constexpr (detail::vec2_native_wide_pair_v<T>)
            return detail::vec2_wide_left_divide(a, b);
        else
        {
            auto m = T(1) / std::numeric_limits<Scalar_t<T>>::epsilon();
            return {select(b.x != 0, a / b.x, m), select(b.y != 0, a / b.y, m)};
        }
    }

    /// @brief Return coordinate-wise minima, separately in each independent member lane.
    template <typename T> forcedinline const vec2<T> min(const vec2<T>& a, const vec2<T>& b) noexcept
    {
        return {min(a.x, b.x), min(a.y, b.y)};
    }
    /// @brief Return coordinate-wise minima, separately in each independent member lane.
    template <typename T> forcedinline const vec2<T> min(const vec2<T>& a, T b) noexcept
    {
        return {min(a.x, b), min(a.y, b)};
    }
    /// @brief Reduce spatial coordinates to their minimum in each independent member lane.
    template <typename T> forcedinline const T horizontal_min(const vec2<T> a) noexcept
    {
        return min(a.x, a.y);
    }

    /// @brief Return coordinate-wise maxima, separately in each independent member lane.
    template <typename T> forcedinline const vec2<T> max(const vec2<T>& a, const vec2<T>& b) noexcept
    {
        return {max(a.x, b.x), max(a.y, b.y)};
    }
    /// @brief Return coordinate-wise maxima, separately in each independent member lane.
    template <typename T> forcedinline const vec2<T> max(const vec2<T>& a, T b) noexcept
    {
        return {max(a.x, b), max(a.y, b)};
    }
    /// @brief Reduce spatial coordinates to their maximum in each independent member lane.
    template <typename T> forcedinline const T horizontal_max(const vec2<T>& a) noexcept
    {
        return max(a.x, a.y);
    }

    /// @brief Sum spatial coordinates separately within each independent member lane.
    template <typename T> forcedinline const T add(const vec2<T>& a) noexcept
    {
        return a.x + a.y;
    }

    /// @brief Return numeric one at the first largest coordinate in each lane and zero elsewhere; ties prefer
    /// earlier coordinates.
    template <typename T> forcedinline const vec2<T> max1(const vec2<T>& a) noexcept
    {
        return {select(a.x >= a.y, T(1), T(0)), select(a.y > a.x, T(1), T(0))};
    }
#endif //GFXMATH_VEC2

#if defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
    /// @brief Select all coordinates from a when the mask is true, otherwise from b, independently in each member
    /// lane.
    template <typename T, vec3_layout Layout, vec3_layout Other>
    forcedinline vec3<T, Layout> select(const BoolType<T> s, const vec3<T, Layout>& a, const vec3<T, Other>& b)
    {
        vec3<T, Layout> r;
        r.x = select(s, a.x, b.x);
        r.y = select(s, a.y, b.y);
        r.z = select(s, a.z, b.z);
        return r;
    }

    /// @brief Negate all coordinates in selected independent member lanes, preserving unselected lanes.
    template <typename T, vec3_layout Layout> forcedinline vec3<T, Layout> if_changeSign(const BoolType<T> s, const vec3<T, Layout>& a)
    {
        if constexpr (std::is_floating_point_v<T> &&
                      (INSTRSET < 5 || Layout != vec3_layout::legacy || std::is_same_v<T,float>))
            return detail::vec3_scalar_change_sign(s,a);
        else if constexpr (INSTRSET >= 8 && std::is_same_v<T,float4>)
            return detail::vec3_wide_change_sign(s,a);
        else
            return select(s, -a, a);
    }

    /// @brief Apply left-hand + to each coordinate of b, independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> operator+(std::type_identity_t<T> a, const vec3<T, Layout>& b) noexcept
    {
        if constexpr ((INSTRSET >= 8 && std::is_same_v<T, float4>) || detail::vec3_spatial_reduction_v<T, Layout>)
            return detail::vec3_arithmetic(vec3<T, Layout>(a), b, [](auto lhs, auto rhs) { return lhs + rhs; });
        else
            return {a + b.x, a + b.y, a + b.z};
    }
    /// @brief Apply left-hand - to each coordinate of b, independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> operator-(std::type_identity_t<T> a, const vec3<T, Layout>& b) noexcept
    {
        if constexpr ((INSTRSET >= 8 && std::is_same_v<T, float4>) || detail::vec3_spatial_reduction_v<T, Layout>)
            return detail::vec3_arithmetic(vec3<T, Layout>(a), b, [](auto lhs, auto rhs) { return lhs - rhs; });
        else
            return {a - b.x, a - b.y, a - b.z};
    }
    /// @brief Apply left-hand * to each coordinate of b, independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> operator*(std::type_identity_t<T> a, const vec3<T, Layout>& b) noexcept
    {
        if constexpr ((INSTRSET >= 8 && std::is_same_v<T, float4>) || detail::vec3_spatial_reduction_v<T, Layout>)
            return detail::vec3_arithmetic(vec3<T, Layout>(a), b, [](auto lhs, auto rhs) { return lhs * rhs; });
        else
            return {a * b.x, a * b.y, a * b.z};
    }
    /// @brief Apply left-hand / to each coordinate of b, independently in every member lane.
    /// @note A zero denominator coordinate produces 1/Epsilon<Scalar>, rather than infinity.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> operator/(std::type_identity_t<T> a, const vec3<T, Layout>& b) noexcept
    {
        if constexpr (detail::vec3_native_narrow_v<T>)
            return detail::vec3_wide_left_divide(a, b);
        else
        {
            auto m = T(1) / std::numeric_limits<Scalar_t<T>>::epsilon();
            if constexpr (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, float>)
                return detail::vec3_computed_components<T, Layout>(select(b.x != 0, a / b.x, m),
                                                                   select(b.y != 0, a / b.y, m),
                                                                   select(b.z != 0, a / b.z, m));
            else
                return {select(b.x != 0, a / b.x, m), select(b.y != 0, a / b.y, m), select(b.z != 0, a / b.z, m)};
        }
    }

    /// @brief Return coordinate-wise minima, separately in each independent member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> min(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        return detail::vec3_minmax<true>(a,b);
    }
    /// @brief Apply min to corresponding XYZ coordinates and return the first operand's layout.
    template <typename T, vec3_layout Layout, vec3_layout Other>
        requires (Other != Layout)
    forcedinline const vec3<T, Layout> min(const vec3<T, Layout>& a, const vec3<T, Other>& b) noexcept
    {
        return detail::vec3_minmax<true>(a,b);
    }
    /// @brief Return coordinate-wise minima, separately in each independent member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> min(const vec3<T, Layout>& a, T b) noexcept
    {
        if constexpr (INSTRSET >= 8 && std::is_same_v<T, double> && Layout == vec3_layout::padded)
            return detail::vec3_extreme_scalar_components<true>(a, b);
        else if constexpr (detail::vec3_minmax_optimized_v<T, Layout>)
            return detail::vec3_minmax<true>(a,vec3<T,Layout>(b));
        else
            return {min(a.x, b), min(a.y, b), min(a.z, b)};
    }
    /// @brief Reduce spatial coordinates to their minimum in each independent member lane.
    template <typename T, vec3_layout Layout> forcedinline const T horizontal_min(const vec3<T, Layout>& a) noexcept
    {
        return min(a.x, a.y, a.z);
    }

    /// @brief Return coordinate-wise maxima, separately in each independent member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> max(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        return detail::vec3_minmax<false>(a,b);
    }
    /// @brief Apply max to corresponding XYZ coordinates and return the first operand's layout.
    template <typename T, vec3_layout Layout, vec3_layout Other>
        requires (Other != Layout)
    forcedinline const vec3<T, Layout> max(const vec3<T, Layout>& a, const vec3<T, Other>& b) noexcept
    {
        return detail::vec3_minmax<false>(a,b);
    }
    /// @brief Return coordinate-wise maxima, separately in each independent member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> max(const vec3<T, Layout>& a, T b) noexcept
    {
        if constexpr (INSTRSET >= 8 && std::is_same_v<T, float> && Layout == vec3_layout::padded)
            return detail::vec3_extreme_scalar_spatial_x<false>(a, b);
        else if constexpr (INSTRSET >= 8 && std::is_same_v<T, double> && Layout == vec3_layout::padded)
            return detail::vec3_extreme_scalar_components<false>(a, b);
        else if constexpr (detail::vec3_minmax_optimized_v<T, Layout>)
            return detail::vec3_minmax<false>(a,vec3<T,Layout>(b));
        else
            return {max(a.x, b), max(a.y, b), max(a.z, b)};
    }
    /// @brief Reduce spatial coordinates to their maximum in each independent member lane.
    template <typename T, vec3_layout Layout> forcedinline const T horizontal_max(const vec3<T, Layout>& a) noexcept
    {
        return max(a.x, a.y, a.z);
    }

    /// @brief Sum spatial coordinates separately within each independent member lane.
    template <typename T, vec3_layout Layout> forcedinline const T add(const vec3<T, Layout>& a) noexcept
    {
        return a.sum();
    }

    /// @brief Return numeric one at the first largest coordinate in each lane and zero elsewhere; ties prefer
    /// earlier coordinates.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> max1(const vec3<T, Layout>& a) noexcept
    {
        auto m = horizontal_max(a);
        auto bx = a.x == m, by = a.y == m, bz = a.z == m;
        return {select(bx, T(1), T(0)), select(by && !bx, T(1), T(0)), select(bz && !(bx || by), T(1), T(0))};
    }
#endif //GFXMATH_VEC3

#if defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
    /// @brief Select all coordinates from a when the mask is true, otherwise from b, independently in each member
    /// lane.
    template <typename T> forcedinline vec4<T> select(const BoolType<T> s, const vec4<T>& a, const vec4<T>& b)
    {
        if constexpr (detail::vec4_scalar_geometry_v<T>)
            return s ? a : b;

        vec4<T> r;
        r.x = select(s, a.x, b.x);
        r.y = select(s, a.y, b.y);
        r.z = select(s, a.z, b.z);
        r.w = select(s, a.w, b.w);
        return r;
    }

    /// @brief Negate all coordinates in selected independent member lanes, preserving unselected lanes.
    template <typename T> forcedinline vec4<T> if_changeSign(const BoolType<T> s, const vec4<T>& a)
    {
        if constexpr ((INSTRSET < 5 &&
                       (std::is_same_v<T, float4> || std::is_same_v<T, float8> || std::is_same_v<T, float16> ||
                        std::is_same_v<T, double2> || std::is_same_v<T, double4> || std::is_same_v<T, double8>)) ||
                      (INSTRSET >= 8 && std::is_same_v<T, float4>))
        {
            const T sign = select(s, T(-Scalar_t<T>(0)), T(0));
            return vec4<T>(sign_combine(a.x, sign), sign_combine(a.y, sign),
                           sign_combine(a.z, sign), sign_combine(a.w, sign));
        }
        else if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
            return vec4<T>(s ? -a.vcl : a.vcl);
        else if constexpr (std::is_same_v<T, float>)
            return select(s, vec4<T>(-a.vcl), a);
        else
            return select(s, -a, a);
    }

    /// @brief Apply left-hand + to each coordinate of b, independently in every member lane.
    template <typename T> forcedinline const vec4<T> operator+(std::type_identity_t<T> a, const vec4<T>& b) noexcept
    {
        if constexpr (std::is_same_v<T, float> || detail::vec4_scalar_tail_arithmetic_v<T>)
            return detail::vec4_spatial_arithmetic_tail(vec4<T>(a), b, [](auto lhs, auto rhs) { return lhs + rhs; });
        else if constexpr (detail::vec4_pair_arithmetic_v<T>)
            return detail::vec4_pair_arithmetic(vec4<T>(a), b, [](auto lhs, auto rhs) { return lhs + rhs; });
        else
            return {a + b.x, a + b.y, a + b.z, a + b.w};
    }
    /// @brief Apply left-hand - to each coordinate of b, independently in every member lane.
    template <typename T> forcedinline const vec4<T> operator-(std::type_identity_t<T> a, const vec4<T>& b) noexcept
    {
        if constexpr (std::is_same_v<T, float> || detail::vec4_scalar_tail_arithmetic_v<T>)
            return detail::vec4_spatial_arithmetic_tail(vec4<T>(a), b, [](auto lhs, auto rhs) { return lhs - rhs; });
        else if constexpr (detail::vec4_pair_arithmetic_v<T>)
            return detail::vec4_pair_arithmetic(vec4<T>(a), b, [](auto lhs, auto rhs) { return lhs - rhs; });
        else
            return {a - b.x, a - b.y, a - b.z, a - b.w};
    }
    /// @brief Apply left-hand * to each coordinate of b, independently in every member lane.
    template <typename T> forcedinline const vec4<T> operator*(std::type_identity_t<T> a, const vec4<T>& b) noexcept
    {
        if constexpr (std::is_same_v<T, float> || detail::vec4_scalar_tail_arithmetic_v<T>)
            return detail::vec4_spatial_arithmetic_tail(vec4<T>(a), b, [](auto lhs, auto rhs) { return lhs * rhs; });
        else
            return {a * b.x, a * b.y, a * b.z, a * b.w};
    }
    /// @brief Apply left-hand / to each coordinate of b, independently in every member lane.
    /// @note A zero denominator coordinate produces 1/Epsilon<Scalar>, rather than infinity.
    template <typename T> forcedinline const vec4<T> operator/(std::type_identity_t<T> a, const vec4<T>& b) noexcept
    {
        if constexpr (detail::vec4_native_pair_v<T>)
            return detail::vec4_wide_left_divide(a, b);
        auto m = T(1) / std::numeric_limits<Scalar_t<T>>::epsilon();
        return {select(b.x != 0, a / b.x, m), select(b.y != 0, a / b.y, m), select(b.z != 0, a / b.z, m), select(b.w != 0, a / b.w, m)};
    }

    /// @brief Return coordinate-wise minima, separately in each independent member lane.
    template <typename T> forcedinline const vec4<T> min(const vec4<T>& a, const vec4<T>& b) noexcept
    {
        return {min(a.x, b.x), min(a.y, b.y), min(a.z, b.z), min(a.w, b.w)};
    }
    /// @brief Return coordinate-wise minima, separately in each independent member lane.
    template <typename T> forcedinline const vec4<T> min(const vec4<T>& a, T b) noexcept
    {
        if constexpr (std::is_same_v<T, float>)
        {
            vec4<T> result(min(Vector_t<T, 4>(b), a.vcl));
            result.x = std::min(a.x, b);
            return result;
        }
        else if constexpr (detail::vec4_native_pair_v<T> && std::is_same_v<T, float4>)
        {
            using W = detail::vec4_geometry_wide_t<T>;
            const W bound(b, b);
            return detail::vec4_geometry_from_pairs<T>(min(W(a.x, a.y), bound), min(W(a.z, a.w), bound));
        }
        else
            return {min(a.x, b), min(a.y, b), min(a.z, b), min(a.w, b)};
    }
    /// @brief Reduce spatial coordinates to their minimum in each independent member lane.
    template <typename T> forcedinline const T horizontal_min(const vec4<T>& a) noexcept
    {
        return min(a.x, a.y, a.z, a.w);
    }
    /// @brief Return the minimum of XYZ in each independent member lane, ignoring W.
    template <typename T> forcedinline const T horizontal_min3(const vec4<T>& a) noexcept
    {
        return min(a.x, a.y, a.z);
    }

    /// @brief Return coordinate-wise maxima, separately in each independent member lane.
    template <typename T> forcedinline const vec4<T> max(const vec4<T>& a, const vec4<T>& b) noexcept
    {
        return {max(a.x, b.x), max(a.y, b.y), max(a.z, b.z), max(a.w, b.w)};
    }
    /// @brief Return coordinate-wise maxima, separately in each independent member lane.
    template <typename T> forcedinline const vec4<T> max(const vec4<T>& a, T b) noexcept
    {
        if constexpr (std::is_same_v<T, float>)
        {
            vec4<T> result(max(Vector_t<T, 4>(b), a.vcl));
            result.x = std::max(a.x, b);
            return result;
        }
        else if constexpr (detail::vec4_native_pair_v<T> && std::is_same_v<T, float4>)
        {
            using W = detail::vec4_geometry_wide_t<T>;
            const W bound(b, b);
            return detail::vec4_geometry_from_pairs<T>(max(W(a.x, a.y), bound), max(W(a.z, a.w), bound));
        }
        else
            return {max(a.x, b), max(a.y, b), max(a.z, b), max(a.w, b)};
    }
    /// @brief Reduce spatial coordinates to their maximum in each independent member lane.
    template <typename T> forcedinline const T horizontal_max(const vec4<T>& a) noexcept
    {
        return max(a.x, a.y, a.z, a.w);
    }
    /// @brief Return the maximum of XYZ in each independent member lane, ignoring W.
    template <typename T> forcedinline const T horizontal_max3(const vec4<T>& a) noexcept
    {
        return max(a.x, a.y, a.z);
    }

    /// @brief Sum all spatial coordinates in each independent member lane, including W.
    template <typename T> forcedinline const T horizontal_add(const vec4<T>& a) noexcept
    {
        return a.x + a.y + a.z + a.w;
    }
    /// @brief Sum XYZ in each independent member lane, ignoring W.
    template <typename T> forcedinline const T horizontal_add3(const vec4<T>& a) noexcept
    {
        return a.x + a.y + a.z;
    }

    /// @brief Return numeric one at the first largest coordinate in each lane and zero elsewhere; ties prefer
    /// earlier coordinates.
    template <typename T> forcedinline const vec4<T> max1(const vec4<T>& a) noexcept
    {
        auto m = horizontal_max(a);
        auto bx = a.x == m, by = a.y == m, bz = a.z == m, bw = a.w == m;
        return {select(bx, T(1), T(0)), select(by && !bx, T(1), T(0)), select(bz && !(bx || by), T(1), T(0)),
            select(bw && !(bx || by || bz), T(1), T(0))};
    }
#endif //GFXMATH_VEC4

#if defined(GFXMATH_ARGB) || defined(GFXMATH_ALL)
    /// @brief Dependent ARGB helper for select; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline ARGB<T> select(const BoolType<Vector_t<T, 4>> s, const ARGB<T>& a, const ARGB<T>& b)
    {
        return select(s, a.vcl, b.vcl);
    }

    /// @brief Dependent ARGB helper for if_changeSign; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline ARGB<T> if_changeSign(const BoolType<T> s, const ARGB<T>& a)
    {
        return s ? -a : a;
    }

    /// @brief Apply left-hand + to each coordinate of b, independently in every member lane.
    template <typename T> forcedinline const ARGB<T> operator+(T a, const ARGB<T>& b) noexcept
    {
        return a + b.vcl;
    }
    /// @brief Apply left-hand - to each coordinate of b, independently in every member lane.
    template <typename T> forcedinline const ARGB<T> operator-(T a, const ARGB<T>& b) noexcept
    {
        return a - b.vcl;
    }
    /// @brief Apply left-hand * to each coordinate of b, independently in every member lane.
    template <typename T> forcedinline const ARGB<T> operator*(T a, const ARGB<T>& b) noexcept
    {
        return a * b.vcl;
    }
    /// @brief Apply left-hand / to each coordinate of b, independently in every member lane.
    /// @note A zero denominator coordinate produces 1/Epsilon<Scalar>, rather than infinity.
    template <typename T> forcedinline const ARGB<T> operator/(T a, const ARGB<T>& b) noexcept
    {
        auto m = T(1) / std::numeric_limits<Scalar_t<T>>::epsilon();
        return select(b.vcl != 0, a / b.vcl, Vector_t<T, 4>(m));
    }

    /// @brief Dependent ARGB helper for min; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> min(const ARGB<T>& a, const ARGB<T>& b) noexcept
    {
        return min(a.vcl, b.vcl);
    }
    /// @brief Dependent ARGB helper for min; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> min(const ARGB<T>& a, T b) noexcept
    {
        return min(a.vcl, b);
    }
    /// @brief Dependent ARGB helper for horizontal_min; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const T horizontal_min(const ARGB<T>& a) noexcept
    {
        return horizontal_min(a.vcl);
    }

    /// @brief Dependent ARGB helper for max; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> max(const ARGB<T>& a, const ARGB<T>& b) noexcept
    {
        return max(a.vcl, b.vcl);
    }
    /// @brief Dependent ARGB helper for max; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> max(const ARGB<T>& a, T b) noexcept
    {
        return max(a.vcl, b);
    }
    /// @brief Dependent ARGB helper for horizontal_max; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const T horizontal_max(const ARGB<T>& a) noexcept
    {
        return horizontal_max(a.vcl);
    }
#endif //GFXMATH_ARGB

    /// @brief Return the arithmetic scalar unchanged.
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0> forcedinline const T add(const T a) noexcept
    {
        return a;
    }

    /// @brief Return numeric -1 for negative inputs and +1 otherwise, including zero, coordinate-wise and
    /// lane-wise.
    template <typename T> forcedinline const T sign(const T& v) noexcept
    {
        return select(v < 0, T(-1), T(1));
    }

#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)

    /// @brief Return the absolute value of each coordinate independently in every member lane.
    template <typename T> forcedinline const vec2<T> abs(const vec2<T>& a) noexcept
    {
        using std::abs;
        if constexpr (detail::vec2_native_wide_pair_v<T>)
            return detail::vec2_wide_apply(a, [](auto value) { using std::abs; return abs(value); });
        else if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
        {
            static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == sizeof(uint32_t));
            constexpr uint32_t mask = 0x7FFFFFFFu;
            return {std::bit_cast<float>(std::bit_cast<uint32_t>(a.x) & mask),
                    std::bit_cast<float>(std::bit_cast<uint32_t>(a.y) & mask)};
        }
        else
            return {abs(a.x), abs(a.y)};
    }
    /// @brief Return the natural exponential of each coordinate independently in every member lane.
    template <typename T> forcedinline const vec2<T> exp(const vec2<T>& a) noexcept
    {
        using std::exp;
        if constexpr (detail::component_emulated_double_rounding_v<T> || detail::vec2_native_wide_double_v<T>)
            return detail::vec2_transcendental(a, [](auto x) { using std::exp; return exp(x); });
        return {exp(a.x), exp(a.y)};
    }
    /// @brief Return the square root of each coordinate independently in every member lane.
    template <typename T> forcedinline const vec2<T> sqrt(const vec2<T>& a) noexcept
    {
        using std::sqrt;
        if constexpr (detail::vec2_native_wide_pair_v<T>)
            return detail::vec2_wide_sqrt(a);
        else
            return {sqrt(a.x), sqrt(a.y)};
    }
    /// @brief Return the sine of each coordinate, interpreted in radians, independently in every member lane.
    template <typename T> forcedinline const vec2<T> sin(const vec2<T>& a) noexcept
    {
        using std::sin;
        if constexpr (detail::component_emulated_double_rounding_v<T> || detail::vec2_native_wide_double_v<T>)
            return detail::vec2_transcendental(a, [](auto x) { using std::sin; return sin(x); });
        return {sin(a.x), sin(a.y)};
    }
    /// @brief Return the cosine of each coordinate, interpreted in radians, independently in every member lane.
    template <typename T> forcedinline const vec2<T> cos(const vec2<T>& a) noexcept
    {
        using std::cos;
        if constexpr (detail::component_emulated_double_rounding_v<T> || detail::vec2_native_wide_double_v<T>)
            return detail::vec2_transcendental(a, [](auto x) { using std::cos; return cos(x); });
        return {cos(a.x), cos(a.y)};
    }
    /// @brief Apply the default reciprocal-root-based square-root approximation to each coordinate and member lane.
    /// @pre Coordinates are positive finite normal values within the approximation's useful domain.
    template <typename T> forcedinline const vec2<T> approx_sqrt(const vec2<T>& a) noexcept
    {
        return {approx_sqrt(a.x), approx_sqrt(a.y)};
    }

    /// @brief Return numeric -1 for negative inputs and +1 otherwise, including zero, coordinate-wise and
    /// lane-wise.
    template <typename T> forcedinline const vec2<T> sign(const vec2<T>& a) noexcept
    {
        if constexpr (detail::vec2_native_wide_pair_v<T>)
            return detail::vec2_sign_wide(a);
        else if constexpr (INSTRSET < 5 && std::is_same_v<T, float4>)
            return {sign_combine(T(1), min(a.x, T(0))), sign_combine(T(1), min(a.y, T(0)))};
        else
            return {select(a.x < T(0), T(-1), T(1)), select(a.y < T(0), T(-1), T(1))};
    }
    /// @brief Return numeric -1 for negative inputs and +1 otherwise, including zero, coordinate-wise and
    /// lane-wise.
    template <> forcedinline const vec2<float> sign(const vec2<float>& a) noexcept
    {
        if constexpr (INSTRSET < 5)
            return {std::copysign(1.0f, std::min(0.0f, a.x)), std::copysign(1.0f, std::min(0.0f, a.y))};
        else
            return vec2<float>{sign(a.x), sign(a.y)};
    }
    /// @brief Return numeric -1 for negative inputs and +1 otherwise, including zero, coordinate-wise and
    /// lane-wise.
    template <> forcedinline const vec2<double> sign(const vec2<double>& a) noexcept
    {
        if constexpr (INSTRSET < 5)
            return {std::copysign(1.0, std::min(0.0, a.x)), std::copysign(1.0, std::min(0.0, a.y))};
        else
            return vec2<double>{sign(a.x), sign(a.y)};
    }

    /// @brief Return numeric one where b >= a and zero otherwise, coordinate-wise and lane-wise.
    template <typename T> forcedinline const vec2<T> step(const vec2<T>& a, const vec2<T>& b) noexcept
    {
        if constexpr (detail::vec2_native_wide_pair_v<T> && std::is_same_v<T, float4>)
            return detail::vec2_wide_numeric_compare(a, b, [](auto lhs, auto rhs) { return !(rhs < lhs); });
        else
            return {select(b.x < a.x, T(0), T(1)), select(b.y < a.y, T(0), T(1))};
    }
    /// @brief Return numeric one where b >= a and zero otherwise, coordinate-wise and lane-wise.
    template <> forcedinline const vec2<float> step(const vec2<float>& a, const vec2<float>& b) noexcept
    {
        return detail::vec2_scalar_numeric_compare(b, a, [](auto lhs, auto rhs) { return lhs >= rhs; });
    }
    /// @brief Return numeric one where b >= a and zero otherwise, coordinate-wise and lane-wise.
    template <> forcedinline const vec2<double> step(const vec2<double>& a, const vec2<double>& b) noexcept
    {
        return detail::vec2_scalar_numeric_compare(b, a, [](auto lhs, auto rhs) { return lhs >= rhs; });
    }

    /// @brief Raise each coordinate of a to the corresponding exponent in b, independently in every member lane.
    template <typename T> forcedinline const vec2<T> pow(const vec2<T>& a, const vec2<T>& b) noexcept
    {
        using std::pow;
        if constexpr (detail::component_emulated_double_rounding_v<T> || detail::vec2_native_wide_double_v<T>)
            return detail::vec2_transcendental(a, [](auto x, auto y) { using std::pow; return pow(x, y); }, b);
        return {pow(a.x, b.x), pow(a.y, b.y)};
    }
    /// @brief Raise each coordinate of a to exponent b, independently in every member lane.
    template <typename T> forcedinline const vec2<T> pow(const vec2<T>& a, T b) noexcept
    {
        using std::pow;
        if constexpr (detail::component_emulated_double_rounding_v<T> || detail::vec2_native_wide_double_v<T>)
            return dex::pow(a, vec2<T>(b));
        return {pow(a.x, b), pow(a.y, b)};
    }

    /// @brief Truncate every coordinate toward zero, independently in every member lane.
    template <typename T> forcedinline const vec2<T> trunc(const vec2<T>& a) noexcept
    {
        if constexpr (detail::component_emulated_double_rounding_v<T> || detail::vec2_native_wide_double_v<T>)
            return detail::vec2_rounding<detail::rounding_direction::toward_zero>(a);
        return {dex::trunc(a.x), dex::trunc(a.y)};
    }
    /// @brief Round every coordinate downward, independently in every member lane.
    template <typename T> forcedinline const vec2<T> floor(const vec2<T>& a) noexcept
    {
        using std::floor;
        if constexpr (detail::component_emulated_double_rounding_v<T> || detail::vec2_native_wide_double_v<T>)
            return detail::vec2_rounding<detail::rounding_direction::down>(a);
        return {floor(a.x), floor(a.y)};
    }
    /// @brief Round every coordinate upward, independently in every member lane.
    template <typename T> forcedinline const vec2<T> ceil(const vec2<T>& a) noexcept
    {
        using std::ceil;
        if constexpr (detail::component_emulated_double_rounding_v<T> || detail::vec2_native_wide_double_v<T>)
            return detail::vec2_rounding<detail::rounding_direction::up>(a);
        return {ceil(a.x), ceil(a.y)};
    }
#endif //GFXMATH_VEC2

#if defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
    /// @brief Return the absolute value of each coordinate independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> abs(const vec3<T, Layout>& a) noexcept
    {
        if constexpr ((INSTRSET < 5 && Layout == vec3_layout::padded) ||
                      (INSTRSET >= 8 && (std::is_same_v<T, float4> || (Layout == vec3_layout::legacy && std::is_floating_point_v<T>))))
            return detail::vec3_arithmetic_unary<true>(a);
        else
        {
            using std::abs;
            return {abs(a.x), abs(a.y), abs(a.z)};
        }
    }
    /// @brief Return the natural exponential of each coordinate independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> exp(const vec3<T, Layout>& a) noexcept
    {
        if constexpr (detail::vec3_scalar_transcendental_v<T> || detail::vec3_native_wide_double_v<T>)
            return detail::vec3_transcendental<false>(a, [](auto x) { using std::exp; return exp(x); });
        using std::exp;
        return {exp(a.x), exp(a.y), exp(a.z)};
    }
    /// @brief Return the square root of each coordinate independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> sqrt(const vec3<T, Layout>& a) noexcept
    {
        if constexpr (detail::vec3_native_narrow_v<T>)
            return detail::vec3_wide_sqrt(a);
        else if constexpr (std::is_floating_point_v<T>)
            return detail::vec3_scalar_sqrt(a);
        else
        {
            using std::sqrt;
            return {sqrt(a.x), sqrt(a.y), sqrt(a.z)};
        }
    }
    /// @brief Return the sine of each coordinate, interpreted in radians, independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> sin(const vec3<T, Layout>& a) noexcept
    {
        if constexpr (detail::vec3_scalar_transcendental_v<T> || detail::vec3_native_wide_double_v<T>)
            return detail::vec3_transcendental<false>(a, [](auto x) { using std::sin; return sin(x); });
        using std::sin;
        return {sin(a.x), sin(a.y), sin(a.z)};
    }
    /// @brief Return the cosine of each coordinate, interpreted in radians, independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> cos(const vec3<T, Layout>& a) noexcept
    {
        if constexpr (detail::vec3_scalar_transcendental_v<T> || detail::vec3_native_wide_double_v<T>)
            return detail::vec3_transcendental<false>(a, [](auto x) { using std::cos; return cos(x); });
        using std::cos;
        return {cos(a.x), cos(a.y), cos(a.z)};
    }
    /// @brief Apply the default reciprocal-root-based square-root approximation to each coordinate and member lane.
    /// @pre Coordinates are positive finite normal values within the approximation's useful domain.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> approx_sqrt(const vec3<T, Layout>& a) noexcept
    {
        return {approx_sqrt(a.x), approx_sqrt(a.y), approx_sqrt(a.z)};
    }

    /// @brief Return numeric -1 for negative inputs and +1 otherwise, including zero, coordinate-wise and
    /// lane-wise.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> sign(const vec3<T, Layout>& a) noexcept
    {
        if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
            return detail::vec3_sign_coordinates_yz(a);
        else if constexpr (INSTRSET < 5 && std::is_same_v<T, double> && Layout == vec3_layout::padded)
            return detail::vec3_sign_coordinates_bounded(a);
        else if constexpr (std::is_floating_point_v<T> && (INSTRSET < 5 || Layout == vec3_layout::legacy))
            return detail::vec3_scalar_sign_point(a);
        else if constexpr (INSTRSET >= 8 && std::is_same_v<T,float4>)
            return detail::vec3_wide_sign(a);
        else if constexpr (std::is_floating_point_v<T>)
            return {sign(a.x), sign(a.y), sign(a.z)};
        else
            return {select(a.x < T(0), T(-1), T(1)), select(a.y < T(0), T(-1), T(1)), select(a.z < T(0), T(-1), T(1))};
    }

    /// @brief Return numeric one where b >= a and zero otherwise, coordinate-wise and lane-wise.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> step(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        if constexpr (std::is_floating_point_v<T> && (INSTRSET < 5 || std::is_same_v<T,float> || Layout == vec3_layout::packed))
            return detail::vec3_scalar_step(a,b);
        else if constexpr (INSTRSET >= 8 && std::is_same_v<T,float4>)
            return detail::vec3_numeric_compare(b,a,[](auto x,auto y){return !(x<y);});
        else if constexpr (std::is_floating_point_v<T>)
            return {T(b.x >= a.x), T(b.y >= a.y), T(b.z >= a.z)};
        else
            return {select(b.x < a.x, T(0), T(1)), select(b.y < a.y, T(0), T(1)), select(b.z < a.z, T(0), T(1))};
    }
    /// @brief Apply step to corresponding XYZ coordinates and return the first operand's layout.
    template <typename T, vec3_layout Layout, vec3_layout Other>
        requires (Other != Layout)
    forcedinline const vec3<T, Layout> step(const vec3<T, Layout>& a, const vec3<T, Other>& b) noexcept
    {
        if constexpr (std::is_floating_point_v<T> && (INSTRSET < 5 || std::is_same_v<T,float> || Layout == vec3_layout::packed))
            return detail::vec3_scalar_step(a,b);
        else
            return step(a, vec3<T, Layout>(b));
    }

    /// @brief Raise each coordinate of a to the corresponding exponent in b, independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> pow(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        if constexpr (detail::vec3_scalar_transcendental_v<T> || detail::vec3_native_wide_double_v<T>)
            return detail::vec3_transcendental<true>(a, [](auto x, auto y) { using std::pow; return pow(x, y); }, b);
        using std::pow;
        return {pow(a.x, b.x), pow(a.y, b.y), pow(a.z, b.z)};
    }
    /// @brief Apply pow to corresponding XYZ coordinates and return the first operand's layout.
    template <typename T, vec3_layout Layout, vec3_layout Other>
        requires (Other != Layout)
    forcedinline const vec3<T, Layout> pow(const vec3<T, Layout>& a, const vec3<T, Other>& b) noexcept
    {
        return pow(a, vec3<T, Layout>(b));
    }
    /// @brief Raise each coordinate of a to exponent b, independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> pow(const vec3<T, Layout>& a, T b) noexcept
    {
        if constexpr (detail::vec3_scalar_transcendental_v<T> || detail::vec3_native_wide_double_v<T>)
            return dex::pow(a, vec3<T, Layout>(b));
        using std::pow;
        return {pow(a.x, b), pow(a.y, b), pow(a.z, b)};
    }

    /// @brief Truncate every coordinate toward zero, independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> trunc(const vec3<T, Layout>& a) noexcept
    {
        if constexpr (detail::component_emulated_double_rounding_v<T> || detail::vec3_native_wide_float_v<T> || detail::vec3_native_wide_double_v<T>)
            return detail::vec3_rounding<detail::rounding_direction::toward_zero>(a);
        return {dex::trunc(a.x), dex::trunc(a.y), dex::trunc(a.z)};
    }
    /// @brief Round every coordinate downward, independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> floor(const vec3<T, Layout>& a) noexcept
    {
        if constexpr (INSTRSET >= 8 && std::is_same_v<T, float> && Layout == vec3_layout::padded)
            return detail::vec3_round_padded_float<detail::rounding_direction::down>(a);
        if constexpr (detail::component_emulated_double_rounding_v<T> || detail::vec3_native_wide_float_v<T>)
            return detail::vec3_rounding<detail::rounding_direction::down>(a);
        using std::floor;
        return {floor(a.x), floor(a.y), floor(a.z)};
    }
    /// @brief Round every coordinate upward, independently in every member lane.
    template <typename T, vec3_layout Layout> forcedinline const vec3<T, Layout> ceil(const vec3<T, Layout>& a) noexcept
    {
        if constexpr (INSTRSET >= 8 && std::is_same_v<T, float> && Layout == vec3_layout::padded)
            return detail::vec3_round_padded_float<detail::rounding_direction::up>(a);
        if constexpr (detail::component_emulated_double_rounding_v<T> || detail::vec3_native_wide_float_v<T>)
            return detail::vec3_rounding<detail::rounding_direction::up>(a);
        using std::ceil;
        return {ceil(a.x), ceil(a.y), ceil(a.z)};
    }
#endif //GFXMATH_VEC3

#if defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
    /// @brief Return the absolute value of each coordinate independently in every member lane.
    template <typename T> forcedinline const vec4<T> abs(const vec4<T>& a) noexcept
    {
        using std::abs;
        return {abs(a.x), abs(a.y), abs(a.z), abs(a.w)};
    }
    /// @brief Return the natural exponential of each coordinate independently in every member lane.
    template <typename T> forcedinline const vec4<T> exp(const vec4<T>& a) noexcept
    {
        if constexpr (detail::vec4_transcendental_v<T>)
            return detail::vec4_transcendental(a, [](auto x) { using std::exp; return exp(x); });
        using std::exp;
        return {exp(a.x), exp(a.y), exp(a.z), exp(a.w)};
    }
    /// @brief Return the square root of each coordinate independently in every member lane.
    template <typename T> forcedinline const vec4<T> sqrt(const vec4<T>& a) noexcept
    {
        using std::sqrt;
        if constexpr (detail::vec4_scalar_geometry_v<T>)
            return vec4<T>(sqrt(a.vcl));
        else
            return {sqrt(a.x), sqrt(a.y), sqrt(a.z), sqrt(a.w)};
    }
    /// @brief Return the sine of each coordinate, interpreted in radians, independently in every member lane.
    template <typename T> forcedinline const vec4<T> sin(const vec4<T>& a) noexcept
    {
        if constexpr (detail::vec4_transcendental_v<T>)
            return detail::vec4_transcendental(a, [](auto x) { using std::sin; return sin(x); });
        using std::sin;
        return {sin(a.x), sin(a.y), sin(a.z), sin(a.w)};
    }
    /// @brief Return the cosine of each coordinate, interpreted in radians, independently in every member lane.
    template <typename T> forcedinline const vec4<T> cos(const vec4<T>& a) noexcept
    {
        if constexpr (detail::vec4_transcendental_v<T>)
            return detail::vec4_transcendental(a, [](auto x) { using std::cos; return cos(x); });
        using std::cos;
        return {cos(a.x), cos(a.y), cos(a.z), cos(a.w)};
    }
    /// @brief Apply the default reciprocal-root-based square-root approximation to each coordinate and member lane.
    /// @pre Coordinates are positive finite normal values within the approximation's useful domain.
    template <typename T> forcedinline const vec4<T> approx_sqrt(const vec4<T>& a) noexcept
    {
        return {approx_sqrt(a.x), approx_sqrt(a.y), approx_sqrt(a.z), approx_sqrt(a.w)};
    }

    /// @brief Return numeric -1 for negative inputs and +1 otherwise, including zero, coordinate-wise and
    /// lane-wise.
    template <typename T> forcedinline const vec4<T> sign(const vec4<T>& a) noexcept
    {
        if constexpr (INSTRSET < 5 && std::is_same_v<T, double8>)
            return detail::vec4_geometry_fields(select(a.x < T(0), T(-1), T(1)), select(a.y < T(0), T(-1), T(1)),
                                                select(a.z < T(0), T(-1), T(1)), select(a.w < T(0), T(-1), T(1)));
        else
            return {select(a.x < T(0), T(-1), T(1)), select(a.y < T(0), T(-1), T(1)), select(a.z < T(0), T(-1), T(1)), select(a.w < T(0), T(-1), T(1))};
    }
    /// @brief Return numeric -1 for negative inputs and +1 otherwise, including zero, coordinate-wise and
    /// lane-wise.
    template <> forcedinline const vec4<float> sign(const vec4<float>& a) noexcept
    {
        if constexpr (INSTRSET < 5)
            return detail::vec4_scalar_sign(a);
        else
            return vec4<float>{sign(a.x), sign(a.y), sign(a.z), sign(a.w)};
    }
    /// @brief Return numeric -1 for negative inputs and +1 otherwise, including zero, coordinate-wise and
    /// lane-wise.
    template <> forcedinline const vec4<double> sign(const vec4<double>& a) noexcept
    {
        if constexpr (INSTRSET < 5)
            return detail::vec4_scalar_sign(a);
        else
            return vec4<double>{sign(a.x), sign(a.y), sign(a.z), sign(a.w)};
    }

    /// @brief Return numeric one where b >= a and zero otherwise, coordinate-wise and lane-wise.
    template <typename T> forcedinline const vec4<T> step(const vec4<T>& a, const vec4<T>& b) noexcept
    {
        return {select(b.x < a.x, T(0), T(1)), select(b.y < a.y, T(0), T(1)), select(b.z < a.z, T(0), T(1)), select(b.w < a.w, T(0), T(1))};
    }
    /// @brief Return numeric one where b >= a and zero otherwise, coordinate-wise and lane-wise.
    template <> forcedinline const vec4<float> step(const vec4<float>& a, const vec4<float>& b) noexcept
    {
        return {float(b.x >= a.x), float(b.y >= a.y), float(b.z >= a.z), float(b.w >= a.w)};
    }
    /// @brief Return numeric one where b >= a and zero otherwise, coordinate-wise and lane-wise.
    template <> forcedinline const vec4<double> step(const vec4<double>& a, const vec4<double>& b) noexcept
    {
        return {double(b.x >= a.x), double(b.y >= a.y), double(b.z >= a.z), double(b.w >= a.w)};
    }

    /// @brief Raise each coordinate of a to the corresponding exponent in b, independently in every member lane.
    template <typename T> forcedinline const vec4<T> pow(const vec4<T>& a, const vec4<T>& b) noexcept
    {
        if constexpr (detail::vec4_transcendental_v<T>)
            return detail::vec4_transcendental(a, [](auto x, auto y) { using std::pow; return pow(x, y); }, b);
        using std::pow;
        return {pow(a.x, b.x), pow(a.y, b.y), pow(a.z, b.z), pow(a.w, b.w)};
    }
    /// @brief Raise each coordinate of a to exponent b, independently in every member lane.
    template <typename T> forcedinline const vec4<T> pow(const vec4<T>& a, T b) noexcept
    {
        if constexpr (detail::vec4_transcendental_v<T>)
            return dex::pow(a, vec4<T>(b));
        using std::pow;
        return {pow(a.x, b), pow(a.y, b), pow(a.z, b), pow(a.w, b)};
    }

    /// @brief Truncate every coordinate toward zero, independently in every member lane.
    template <typename T> forcedinline const vec4<T> trunc(const vec4<T>& a) noexcept
    {
        if constexpr (detail::vec4_rounding_v<detail::rounding_direction::toward_zero, T>)
            return detail::vec4_rounding<detail::rounding_direction::toward_zero>(a);
        return {dex::trunc(a.x), dex::trunc(a.y), dex::trunc(a.z), dex::trunc(a.w)};
    }
    /// @brief Round every coordinate downward, independently in every member lane.
    template <typename T> forcedinline const vec4<T> floor(const vec4<T>& a) noexcept
    {
        if constexpr (detail::vec4_rounding_v<detail::rounding_direction::down, T>)
            return detail::vec4_rounding<detail::rounding_direction::down>(a);
        using std::floor;
        return {floor(a.x), floor(a.y), floor(a.z), floor(a.w)};
    }
    /// @brief Round every coordinate upward, independently in every member lane.
    template <typename T> forcedinline const vec4<T> ceil(const vec4<T>& a) noexcept
    {
        if constexpr (detail::vec4_rounding_v<detail::rounding_direction::up, T>)
            return detail::vec4_rounding<detail::rounding_direction::up>(a);
        using std::ceil;
        return {ceil(a.x), ceil(a.y), ceil(a.z), ceil(a.w)};
    }
#endif //GFXMATH_VEC4

#if defined(GFXMATH_ARGB) || defined(GFXMATH_ALL)
    /// @brief Dependent ARGB helper for abs; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> abs(const ARGB<T>& a) noexcept
    {
        return abs(a.vcl);
    }
    /// @brief Dependent ARGB helper for exp; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> exp(const ARGB<T>& a) noexcept
    {
        return exp(a.vcl);
    }
    /// @brief Dependent ARGB helper for sqrt; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> sqrt(const ARGB<T>& a) noexcept
    {
        return sqrt(a.vcl);
    }
    /// @brief Dependent ARGB helper for sin; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> sin(const ARGB<T>& a) noexcept
    {
        return sin(a.vcl);
    }
    /// @brief Dependent ARGB helper for cos; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> cos(const ARGB<T>& a) noexcept
    {
        return cos(a.vcl);
    }
    /// @brief Dependent ARGB helper for approx_sqrt; requires a compatible externally supplied ARGB definition.
    /// @pre Coordinates are positive finite normal values within the approximation's useful domain.
    template <typename T> forcedinline const ARGB<T> approx_sqrt(const ARGB<T>& a) noexcept
    {
        return approx_sqrt(a.vcl);
    }
    /// @brief Dependent ARGB helper for sign; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> sign(const ARGB<T>& a) noexcept
    {
        return select(a.vcl < 0, Vector_t<T, 4>(T(-1)), Vector_t<T, 4>(T(1)));
    }
    /// @brief Dependent ARGB helper for step; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> step(const ARGB<T>& a, const ARGB<T>& b) noexcept
    {
        return select(b.vcl < a.vcl, Vector_t<T, 4>(T(0)), Vector_t<T, 4>(T(1)));
    }
    /// @brief Dependent ARGB helper for pow; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> pow(const ARGB<T>& a, const ARGB<T>& b) noexcept
    {
        return pow(a.vcl, b.vcl);
    }
    /// @brief Dependent ARGB helper for pow; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> pow(const ARGB<T>& a, T b) noexcept
    {
        return pow(a.vcl, b);
    }
    /// @brief Dependent ARGB helper for trunc; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> trunc(const ARGB<T>& a) noexcept
    {
        return truncate(a.vcl);
    }
    /// @brief Dependent ARGB helper for floor; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> floor(const ARGB<T>& a) noexcept
    {
        return floor(a.vcl);
    }
    /// @brief Dependent ARGB helper for ceil; requires a compatible externally supplied ARGB definition.
    template <typename T> forcedinline const ARGB<T> ceil(const ARGB<T>& a) noexcept
    {
        return ceil(a.vcl);
    }
#endif //GFXMATH_ARGB

    /// @brief Return numeric one where b >= a and zero otherwise, coordinate-wise and lane-wise.
    template <typename T> forcedinline const T step(T a, T b) noexcept
    {
        return select(b >= a, T(1), T(0));
    }

    /// @brief Return a/b - floor(a/b), the fractional quotient rather than a remainder scaled by b.
    /// @pre b is nonzero and the quotient is finite.
    template <typename T> forcedinline const T modulo(const T& a, const T& b)
    {
        using std::floor;
        T t = a / b;
        return t - floor(t);
    }

    /// @brief Return numeric -1 for negative inputs and +1 otherwise, including zero, coordinate-wise and
    /// lane-wise.
    static forcedinline float sign(float v) noexcept
    {
        return v < 0 ? -1.0f : 1.0f;
    }
    /// @brief Return numeric -1 for negative inputs and +1 otherwise, including zero, coordinate-wise and
    /// lane-wise.
    static forcedinline double sign(double v) noexcept
    {
        return v < 0 ? -1.0 : 1.0;
    }

#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)
    /// @brief 2-coordinate spatial vector with N independent lanes of float.
    template <int N> using vec2fN = vec2<Float_t<N>>;
    /// @brief 2-coordinate spatial vector with N independent lanes of double.
	template <int N> using vec2dN = vec2<Double_t<N>>;

    /// @brief 2-coordinate spatial vector with one scalar lane of float.
	using vec2f = vec2fN<1>;
    /// @brief 2-coordinate spatial vector with 4 independent lanes of float.
	using vec2f4 = vec2fN<4>;
    /// @brief 2-coordinate spatial vector with 8 independent lanes of float.
	using vec2f8 = vec2fN<8>;
    /// @brief 2-coordinate spatial vector with one scalar lane of double.
	using vec2d = vec2dN<1>;
    /// @brief 2-coordinate spatial vector with 4 independent lanes of double.
	using vec2d4 = vec2dN<4>;
    /// @brief 2-coordinate spatial vector with 8 independent lanes of double.
	using vec2d8 = vec2dN<8>;

    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec2f> { using type = float; };
    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec2f4> { using type = float; };
    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec2f8> { using type = float; };
    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec2d> { using type = double; };
    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec2d4> { using type = double; };
    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec2d8> { using type = double; };

    /// @brief Select a spatial vector whose components use Vector_t<T, N>.
    /// @tparam T Scalar component precision or an already packed component type.
    /// @tparam N Requested component lane count when T is scalar.
	template <typename T, int N> struct V2_TN { using type = vec2<Vector_t<T, N>>; };
    /// @brief Select a spatial vector whose components use Vector_t<T, N>.
    /// @tparam T Scalar component precision or an already packed component type.
    /// @tparam N Requested component lane count when T is scalar.
	template <typename T, int N> using V2_t = typename V2_TN<T, N>::type;
#endif //GFXMATH_VEC2

#if defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
    /// @brief 3-coordinate spatial vector with N independent lanes of float.
	template <int N> using vec3fN = vec3<Float_t<N>>;
    /// @brief 3-coordinate spatial vector with N independent lanes of double.
	template <int N> using vec3dN = vec3<Double_t<N>>;

    /// @brief 3-coordinate spatial vector with one scalar lane of float.
	using vec3f = vec3fN<1>;
    /// @brief 3-coordinate spatial vector with 4 independent lanes of float.
	using vec3f4 = vec3fN<4>;
    /// @brief 3-coordinate spatial vector with 8 independent lanes of float.
	using vec3f8 = vec3fN<8>;
    /// @brief 3-coordinate spatial vector with one scalar lane of double.
	using vec3d = vec3dN<1>;
    /// @brief 3-coordinate spatial vector with 4 independent lanes of double.
	using vec3d4 = vec3dN<4>;
    /// @brief 3-coordinate spatial vector with 8 independent lanes of double.
	using vec3d8 = vec3dN<8>;

    /// @brief Scalar XYZ stored as exactly three elements of type T.
    template <typename T> using vec3_packed = vec3<T, vec3_layout::packed>;
    /// @brief Scalar XYZ followed by one reserved element of type T.
    template <typename T> using vec3_padded = vec3<T, vec3_layout::padded>;
    using vec3fpc = vec3_packed<float>;
    using vec3dpc = vec3_packed<double>;
    using vec3fpd = vec3_padded<float>;
    using vec3dpd = vec3_padded<double>;

#if INSTRSET >= 8
    // Scalar bounds allow Clang to vectorize independent packed and padded XYZ records.
    template <> constexpr forcedinline vec3fpc saturate(vec3fpc v)
    {
        return {saturate(v.x), saturate(v.y), saturate(v.z)};
    }
    template <> constexpr forcedinline vec3fpd saturate(vec3fpd v)
    {
        return {saturate(v.x), saturate(v.y), saturate(v.z)};
    }
#endif

    /// @brief Expose the underlying scalar precision of any vec3 layout.
    template <typename T, vec3_layout Layout> struct Scalar<vec3<T, Layout>>
    {
        using type = Scalar_t<T>;
    };

    /// @brief Convert XYZ to float precision while preserving the layout.
    template <vec3_layout Layout> forcedinline vec3<float, Layout> toFloat(vec3<float, Layout> v) noexcept { return v; }
    template <vec3_layout Layout> forcedinline vec3<float, Layout> toFloat(vec3<double, Layout> v) noexcept { return v; }
    /// @brief Convert XYZ to double precision while preserving the layout.
    template <vec3_layout Layout> forcedinline vec3<double, Layout> toDouble(vec3<float, Layout> v) noexcept { return v; }
    template <vec3_layout Layout> forcedinline vec3<double, Layout> toDouble(vec3<double, Layout> v) noexcept { return v; }

    /// @brief Select a spatial vector whose components use Vector_t<T, N>.
    /// @tparam T Scalar component precision or an already packed component type.
    /// @tparam N Requested component lane count when T is scalar.
	template <typename T, int N> struct V3_TN { using type = vec3<Vector_t<T, N>>; };
    /// @brief Select a spatial vector whose components use Vector_t<T, N>.
    /// @tparam T Scalar component precision or an already packed component type.
    /// @tparam N Requested component lane count when T is scalar.
	template <typename T, int N> using V3_t = typename V3_TN<T, N>::type;
#endif //GFXMATH_VEC3

#if defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
    /// @brief 4-coordinate spatial vector with N independent lanes of float.
	template <int N> using vec4fN = vec4<Float_t<N>>;
    /// @brief 4-coordinate spatial vector with N independent lanes of double.
	template <int N> using vec4dN = vec4<Double_t<N>>;

    /// @brief 4-coordinate spatial vector with one scalar lane of float.
	using vec4f = vec4fN<1>;
    /// @brief 4-coordinate spatial vector with 4 independent lanes of float.
	using vec4f4 = vec4fN<4>;
    /// @brief 4-coordinate spatial vector with 8 independent lanes of float.
	using vec4f8 = vec4fN<8>;
    /// @brief 4-coordinate spatial vector with one scalar lane of double.
	using vec4d = vec4dN<1>;
    /// @brief 4-coordinate spatial vector with 4 independent lanes of double.
	using vec4d4 = vec4dN<4>;
    /// @brief 4-coordinate spatial vector with 8 independent lanes of double.
	using vec4d8 = vec4dN<8>;

    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec4f> { using type = float; };
    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec4f4> { using type = float; };
    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec4f8> { using type = float; };
    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec4d> { using type = double; };
    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec4d4> { using type = double; };
    /// @brief Expose the underlying scalar precision of this spatial-vector alias.
	template <> struct Scalar<vec4d8> { using type = double; };

    /// @brief Return the supplied value in its existing float precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
	forcedinline vec4f toFloat(vec4f v) noexcept { return v; }
    /// @brief Convert spatial coordinates to float precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
	forcedinline vec4f toFloat(vec4d v) noexcept { return vec4f{ to_float(v.vcl) }; }
    /// @brief Convert spatial coordinates to double precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
	forcedinline vec4d toDouble(vec4f v) noexcept { return vec4d{ to_double(v.vcl) }; }
    /// @brief Return the supplied value in its existing double precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
	forcedinline vec4d toDouble(vec4d v) noexcept { return v; }

    /// @brief Select a spatial vector whose components use Vector_t<T, N>.
    /// @tparam T Scalar component precision or an already packed component type.
    /// @tparam N Requested component lane count when T is scalar.
	template <typename T, int N> struct V4_TN { using type = vec4<Vector_t<T, N>>; };
    /// @brief Select a spatial vector whose components use Vector_t<T, N>.
    /// @tparam T Scalar component precision or an already packed component type.
    /// @tparam N Requested component lane count when T is scalar.
	template <typename T, int N> using V4_t = typename V4_TN<T, N>::type;
#endif //GFXMATH_VEC4

#if defined(GFXMATH_RGBA) || defined(GFXMATH_ALL)
    /// @brief 3-channel float spatial-vector alias with N independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	template <int N> using RGBfN = vec3<Float_t<N>>;
    /// @brief 3-channel double spatial-vector alias with N independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	template <int N> using RGBdN = vec3<Double_t<N>>;
    /// @brief 4-channel float spatial-vector alias with N independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	template <int N> using RGBAfN = vec4<Float_t<N>>;
    /// @brief 4-channel double spatial-vector alias with N independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	template <int N> using RGBAdN = vec4<Double_t<N>>;

    /// @brief 3-channel float spatial-vector alias with scalar lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBf = RGBfN<1>;
    /// @brief 3-channel float spatial-vector alias with 4 independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBf4 = RGBfN<4>;
    /// @brief 3-channel float spatial-vector alias with 8 independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBf8 = RGBfN<8>;
    /// @brief 3-channel double spatial-vector alias with scalar lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBd = RGBdN<1>;
    /// @brief 3-channel double spatial-vector alias with 4 independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBd4 = RGBdN<4>;
    /// @brief 3-channel double spatial-vector alias with 8 independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBd8 = RGBdN<8>;

    /// @brief 4-channel float spatial-vector alias with scalar lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBAf = RGBAfN<1>;
    /// @brief 4-channel float spatial-vector alias with 4 independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBAf4 = RGBAfN<4>;
    /// @brief 4-channel float spatial-vector alias with 8 independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBAf8 = RGBAfN<8>;
    /// @brief 4-channel double spatial-vector alias with scalar lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBAd = RGBAdN<1>;
    /// @brief 4-channel double spatial-vector alias with 4 independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBAd4 = RGBAdN<4>;
    /// @brief 4-channel double spatial-vector alias with 8 independent lanes.
    /// @note This alias does not clamp values, convert color space, or premultiply alpha.
	using RGBAd8 = RGBAdN<8>;

    /// @brief Select a spatial vector whose components use Vector_t<T, N>.
    /// @tparam T Scalar component precision or an already packed component type.
    /// @tparam N Requested component lane count when T is scalar.
	template <typename T, int N> using RGB_t = typename V3_TN<T, N>::type;
    /// @brief Select a spatial vector whose components use Vector_t<T, N>.
    /// @tparam T Scalar component precision or an already packed component type.
    /// @tparam N Requested component lane count when T is scalar.
	template <typename T, int N> using RGBA_t = typename V4_TN<T, N>::type;
#endif //GFXMATH_RGBA

    /// @brief Return the supplied value in its existing float precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
	forcedinline float toFloat(float v) noexcept { return v; }
    /// @brief Return the supplied value in its existing float precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
	forcedinline float4 toFloat(float4 v) noexcept { return v; }
    /// @brief Return the supplied value in its existing float precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
	forcedinline float8 toFloat(float8 v) noexcept { return v; }
    /// @brief Return the supplied value in its existing float precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
	forcedinline float16 toFloat(float16 v) noexcept { return v; }
    /// @brief Return the supplied value in its existing double precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
    forcedinline double toDouble(double v) noexcept
    {
        return v;
    }
    /// @brief Return the supplied value in its existing double precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
    forcedinline double2 toDouble(double2 v) noexcept
    {
        return v;
    }
    /// @brief Return the supplied value in its existing double precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
    forcedinline double4 toDouble(double4 v) noexcept
    {
        return v;
    }
    /// @brief Return the supplied value in its existing double precision.
    /// @param v Value to convert or return; independent component lanes are preserved.
    forcedinline double8 toDouble(double8 v) noexcept { return v; }

    /// @brief Dispatch to toFloat or toDouble according to the requested scalar precision.
    /// @tparam T Target precision; use float or double.
    /// @param from Value accepted by the selected conversion overload.
    /// @return The corresponding identity or explicitly supported conversion result.
	template <typename T, typename F>
	auto to_type(F from)
	{
		if constexpr (std::is_same_v<T, float>)
			return toFloat(from);
		else if constexpr (std::is_same_v<T, double>)
			return toDouble(from);
		else
			static_assert("Expected float or double");
	}

#if defined(GFXMATH_VECN) || defined(GFXMATH_ALL)
    /// @brief Fixed-length scalar vector stored as a tuple of scalar/SIMD blocks.
    /// @tparam V Nonempty block list with a common floating scalar precision.
    /// @details Reductions span all blocks and lanes; the tuple is not contiguous scalar storage.
    /// Use extract/insert for value access, or indexed proxies for assignment.
    /// @warning A mutable indexing proxy must not outlive its owning vector.
    template <typename... V> class vectorN
    {
    public:
        static_assert(sizeof...(V) > 0, "vectorN requires at least one scalar or SIMD block");
        /// @brief Tuple type storing the scalar/SIMD blocks in logical order.
        using Tuple = std::tuple<V...>;
        /// @brief Shared float or double scalar precision of every block.
        using Scalar = Scalar_t<std::tuple_element_t<0, Tuple>>;
        /// @brief Number of scalar/SIMD blocks in the storage tuple.
        static inline constexpr size_t numVectors = sizeof...(V);
        /// @brief Total scalar count across all storage blocks.
        static inline constexpr size_t numScalars = (elements_v<V> + ...);
        /// @brief Alias of this vector's scalar precision; the template argument does not change it.
        template <typename> using ScalarCast = Scalar;
        static_assert(std::conjunction_v<std::is_same<Scalar_t<V>, Scalar>...>, "All blocks must have the same scalar type");

        // VCL lanes are read/written through their public API. No assumption
        // about std::tuple layout, SIMD object aliasing or padding is needed.
        /// @brief Writable proxy for one scalar lane of an owning vectorN.
        /// @details Conversion reads the current value; assignment writes through to the owner.
        /// @warning The owner must remain alive; auto deduces this proxy, not a value snapshot.
        class ScalarReference
        {
        public:
            /// @brief Bind a writable lane proxy to an existing vector.
            /// @pre lane is smaller than vector.size(); vector outlives the proxy.
            ScalarReference(vectorN& vector, size_t lane) : owner(vector), index(lane) {}
            /// @brief Read a value snapshot of the referenced scalar lane.
            operator Scalar() const noexcept { return owner.extract(index); }
            /// @brief Assign a scalar value to the referenced lane and return this proxy.
            ScalarReference& operator=(Scalar value) noexcept
            {
                owner.insert(index, value);
                return *this;
            }
            /// @brief Assign a scalar value to the referenced lane and return this proxy.
            ScalarReference& operator=(const ScalarReference& value) noexcept { return *this = Scalar(value); }
            /// @brief Apply += to the referenced scalar lane and return this proxy.
            ScalarReference& operator+=(Scalar value) noexcept { return *this = Scalar(*this) + value; }
            /// @brief Apply -= to the referenced scalar lane and return this proxy.
            ScalarReference& operator-=(Scalar value) noexcept { return *this = Scalar(*this) - value; }
            /// @brief Apply *= to the referenced scalar lane and return this proxy.
            ScalarReference& operator*=(Scalar value) noexcept { return *this = Scalar(*this) * value; }
            /// @brief Apply /= to the referenced scalar lane and return this proxy.
            ScalarReference& operator/=(Scalar value) noexcept { return *this = Scalar(*this) / value; }

        private:
            vectorN& owner;
            size_t index;
        };

        /// @brief Return the total scalar count, including every block and lane.
        static constexpr size_t size() noexcept { return numScalars; }
        /// @brief Return the VCL floating element code: 16 for float, 17 for double.
        static constexpr int elementtype() noexcept { return std::is_same_v<Scalar, float> ? 16 : 17; }
        /// @brief Initialize every scalar in every block to zero.
        vectorN() : tuple(V(0)...) {}
        /// @brief Copy every storage block from another vector.
        vectorN(const vectorN&) = default;
        /// @brief Copy all blocks and return this vector.
        vectorN& operator=(const vectorN&) = default;
        /// @brief Construct directly from a compatible tuple of blocks in logical order.
        vectorN(const Tuple& value) : tuple(value) {}
        /// @brief Broadcast value into every scalar lane of every block.
        vectorN(Scalar value) : tuple(V(value)...) {}
        /// @brief Load an exact-size scalar array in linear block/lane order.
        /// @param values One source value for each scalar in the vector.
        vectorN(const std::array<Scalar, numScalars>& values) : vectorN()
        {
            size_t offset = 0;
            std::apply(
                [&](auto&... blocks)
                {
                    const auto load = [&](auto& block)
                    {
                        using Block = std::remove_reference_t<decltype(block)>;
                        if constexpr (std::is_arithmetic_v<Block>)
                        {
                            block = values[offset];
                        }
                        else
                        {
                            block.load(values.data() + offset);
                        }
                        offset += elements_v<Block>;
                    };
                    (load(blocks), ...);
                },
                tuple);
        }
        /// @brief Return a reference to the underlying block tuple; no scalar-array layout is implied.
        Tuple& getTuple() noexcept { return tuple; }
        /// @brief Return a reference to the underlying block tuple; no scalar-array layout is implied.
        const Tuple& getTuple() const noexcept { return tuple; }
        /// @brief Return a reference to storage block I.
        /// @tparam I Zero-based block index, smaller than numVectors.
        template <size_t I> auto& getVector() noexcept { return std::get<I>(tuple); }
        /// @brief Return a reference to storage block I.
        /// @tparam I Zero-based block index, smaller than numVectors.
        template <size_t I> const auto& getVector() const noexcept { return std::get<I>(tuple); }
        /// @brief Return a writable proxy for a linear scalar index.
        /// @param index Zero-based scalar index, smaller than size().
        /// @return A live proxy; use extract(index) for a value snapshot.
        /// @warning Do not retain the proxy beyond this vector's lifetime.
        ScalarReference operator[](size_t index) noexcept
        {
            assert(index < numScalars);
            return {*this, index};
        }
        /// @brief Return a scalar value snapshot at a valid linear index.
        /// @pre index is smaller than size().
        Scalar operator[](size_t index) const noexcept { return extract(index); }
        /// @brief Read a scalar value in linear block/lane order.
        /// @pre index is smaller than size().
        Scalar extract(size_t index) const noexcept
        {
            assert(index < numScalars);
            return extractBlock<0>(index);
        }
        /// @brief Replace one scalar in linear block/lane order.
        /// @pre index is smaller than size().
        void insert(size_t index, Scalar value) noexcept
        {
            assert(index < numScalars);
            insertBlock<0>(index, value);
        }
        /// @brief Apply component-wise += across matching blocks and return this vector.
        vectorN& operator+=(const vectorN& other) noexcept
        {
            applyAssign(
                other,
                [](auto& a, const auto& b)
                {
                    a += b;
                },
                indices);
            return *this;
        }
        /// @brief Apply component-wise -= across matching blocks and return this vector.
        vectorN& operator-=(const vectorN& other) noexcept
        {
            applyAssign(
                other,
                [](auto& a, const auto& b)
                {
                    a -= b;
                },
                indices);
            return *this;
        }
        /// @brief Apply component-wise *= across matching blocks and return this vector.
        vectorN& operator*=(const vectorN& other) noexcept
        {
            applyAssign(
                other,
                [](auto& a, const auto& b)
                {
                    a *= b;
                },
                indices);
            return *this;
        }
        /// @brief Apply component-wise /= across matching blocks and return this vector.
        vectorN& operator/=(const vectorN& other) noexcept
        {
            applyAssign(
                other,
                [](auto& a, const auto& b)
                {
                    a /= b;
                },
                indices);
            return *this;
        }
        /// @brief Return component-wise + of corresponding scalar elements.
        vectorN operator+(const vectorN& other) const noexcept
        {
            return binary(
                other,
                [](auto a, auto b)
                {
                    return a + b;
                },
                indices);
        }
        /// @brief Return component-wise - of corresponding scalar elements.
        vectorN operator-(const vectorN& other) const noexcept
        {
            return binary(
                other,
                [](auto a, auto b)
                {
                    return a - b;
                },
                indices);
        }
        /// @brief Return component-wise * of corresponding scalar elements.
        vectorN operator*(const vectorN& other) const noexcept
        {
            return binary(
                other,
                [](auto a, auto b)
                {
                    return a * b;
                },
                indices);
        }
        /// @brief Return component-wise / of corresponding scalar elements.
        vectorN operator/(const vectorN& other) const noexcept
        {
            return binary(
                other,
                [](auto a, auto b)
                {
                    return a / b;
                },
                indices);
        }
        /// @brief Return the negation of every scalar element.
        vectorN operator-() const noexcept
        {
            return binary(
                *this,
                [](auto a, auto)
                {
                    return -a;
                },
                indices);
        }
        /// @brief Compare corresponding elements with ==, returning numeric zero/one elements.
        /// @note Use the named predicates when native Boolean masks are required.
        vectorN operator==(const vectorN& other) const noexcept
        {
            return compare(other,
                [](auto a, auto b)
                {
                    return a == b;
                });
        }
        /// @brief Compare corresponding elements with >, returning numeric zero/one elements.
        /// @note Use the named predicates when native Boolean masks are required.
        vectorN operator>(const vectorN& other) const noexcept
        {
            return compare(other,
                [](auto a, auto b)
                {
                    return a > b;
                });
        }
        /// @brief Compare corresponding elements with >=, returning numeric zero/one elements.
        /// @note Use the named predicates when native Boolean masks are required.
        vectorN operator>=(const vectorN& other) const noexcept
        {
            return compare(other,
                [](auto a, auto b)
                {
                    return a >= b;
                });
        }
        /// @brief Compare corresponding elements with <, returning numeric zero/one elements.
        /// @note Use the named predicates when native Boolean masks are required.
        vectorN operator<(const vectorN& other) const noexcept
        {
            return compare(other,
                [](auto a, auto b)
                {
                    return a < b;
                });
        }
        /// @brief Compare corresponding elements with <=, returning numeric zero/one elements.
        /// @note Use the named predicates when native Boolean masks are required.
        vectorN operator<=(const vectorN& other) const noexcept
        {
            return compare(other,
                [](auto a, auto b)
                {
                    return a <= b;
                });
        }
        /// @brief Return a tuple of per-block masks for the equal comparison.
        /// @note The tuple is not reduced to one Boolean.
        auto equals(const vectorN& other) const noexcept
        {
            return masks(
                other,
                [](auto a, auto b)
                {
                    return a == b;
                },
                indices);
        }
        /// @brief Return a tuple of per-block masks for the greater comparison.
        /// @note The tuple is not reduced to one Boolean.
        auto greaterThan(const vectorN& other) const noexcept
        {
            return masks(
                other,
                [](auto a, auto b)
                {
                    return a > b;
                },
                indices);
        }
        /// @brief Return a tuple of per-block masks for the greater-or-equal comparison.
        /// @note The tuple is not reduced to one Boolean.
        auto greaterThanOrEquals(const vectorN& other) const noexcept
        {
            return masks(
                other,
                [](auto a, auto b)
                {
                    return a >= b;
                },
                indices);
        }
        /// @brief Return a tuple of per-block masks for the less comparison.
        /// @note The tuple is not reduced to one Boolean.
        auto lessThan(const vectorN& other) const noexcept
        {
            return masks(
                other,
                [](auto a, auto b)
                {
                    return a < b;
                },
                indices);
        }
        /// @brief Return a tuple of per-block masks for the less-or-equal comparison.
        /// @note The tuple is not reduced to one Boolean.
        auto lessThanOrEquals(const vectorN& other) const noexcept
        {
            return masks(
                other,
                [](auto a, auto b)
                {
                    return a <= b;
                },
                indices);
        }
        /// @brief Return the scalar dot product across every block and lane.
        Scalar dot(const vectorN& other) const noexcept { return dotBlocks(other, indices); }
        /// @brief Return the sum of all scalar elements across every block.
        Scalar sum() const noexcept { return sumBlocks(indices); }
        /// @brief Return the product of all scalar elements across every block.
        Scalar prod() const noexcept
        {
            Scalar result = Scalar(1);
            std::apply(
                [&](const auto&... blocks)
                {
                    const auto multiply = [&](const auto& block)
                    {
                        using Block = std::remove_cv_t<std::remove_reference_t<decltype(block)>>;
                        if constexpr (std::is_arithmetic_v<Block>)
                        {
                            result *= block;
                        }
                        else
                        {
                            for (size_t lane = 0; lane < elements_v<Block>; ++lane)
                            {
                                result *= block.extract((int)lane);
                            }
                        }
                    };
                    (multiply(blocks), ...);
                },
                tuple);
            return result;
        }
        /// @brief Return the squared Euclidean norm over all scalar elements.
        Scalar lengthSquared() const noexcept { return dot(*this); }
        /// @brief Return the Euclidean norm over all scalar elements.
        Scalar length() const noexcept { return std::sqrt(lengthSquared()); }
        /// @brief Divide every element by the global norm plus scalar epsilon; return this vector.
        /// @note A zero vector remains zero.
        vectorN& normalize() noexcept
        {
            *this /= vectorN(length() + Epsilon<Scalar>);
            return *this;
        }
        /// @brief Return a copy divided by the global norm plus scalar epsilon.
        vectorN normalized() const noexcept { return *this / vectorN(length() + Epsilon<Scalar>); }
        /// @brief Scale down only when the largest signed scalar element exceeds one.
        /// @return A copy divided by that maximum, or an unchanged copy.
        /// @note This is neither a norm limit nor an absolute-component limit.
        vectorN limit() const noexcept
        {
            Scalar maximum = extract(0);
            for (size_t index = 1; index < numScalars; ++index)
            {
                maximum = std::max(maximum, extract(index));
            }
            return maximum > Scalar(1) ? *this / vectorN(maximum) : *this;
        }

    private:
        static constexpr auto indices = std::index_sequence_for<V...>{};
        template <size_t I> Scalar extractBlock(size_t index) const noexcept
        {
            using Block = std::tuple_element_t<I, Tuple>;
            if (index < elements_v<Block>)
            {
                if constexpr (std::is_arithmetic_v<Block>)
                {
                    return std::get<I>(tuple);
                }
                else
                {
                    return std::get<I>(tuple).extract((int)index);
                }
            }
            if constexpr (I + 1 < numVectors)
            {
                return extractBlock<I + 1>(index - elements_v<Block>);
            }
            return Scalar(0);
        }
        template <size_t I> void insertBlock(size_t index, Scalar value) noexcept
        {
            using Block = std::tuple_element_t<I, Tuple>;
            if (index < elements_v<Block>)
            {
                if constexpr (std::is_arithmetic_v<Block>)
                {
                    std::get<I>(tuple) = value;
                }
                else
                {
                    std::get<I>(tuple).insert((int)index, value);
                }
                return;
            }
            if constexpr (I + 1 < numVectors)
            {
                insertBlock<I + 1>(index - elements_v<Block>, value);
            }
        }
        template <typename Function, size_t... I> void applyAssign(const vectorN& other, Function function, std::index_sequence<I...>)
        {
            (function(std::get<I>(tuple), std::get<I>(other.tuple)), ...);
        }
        template <typename Function, size_t... I> vectorN binary(const vectorN& other, Function function, std::index_sequence<I...>) const
        {
            return Tuple(function(std::get<I>(tuple), std::get<I>(other.tuple))...);
        }
        template <typename Function> vectorN compare(const vectorN& other, Function function) const
        {
            return binary(
                other,
                [&](auto a, auto b)
                {
                    using Block = decltype(a);
                    if constexpr (std::is_arithmetic_v<Block>)
                    {
                        return Block(function(a, b) ? 1 : 0);
                    }
                    else
                    {
                        return select(function(a, b), Block(1), Block(0));
                    }
                },
                indices);
        }
        template <typename Function, size_t... I> auto masks(const vectorN& other, Function function, std::index_sequence<I...>) const
        {
            return std::make_tuple(function(std::get<I>(tuple), std::get<I>(other.tuple))...);
        }
        template <size_t... I> Scalar dotBlocks(const vectorN& other, std::index_sequence<I...>) const
        {
            return (dex::hadd(std::get<I>(tuple) * std::get<I>(other.tuple)) + ...);
        }
        template <size_t... I> Scalar sumBlocks(std::index_sequence<I...>) const { return (dex::hadd(std::get<I>(tuple)) + ...); }
        Tuple tuple;
    };

    namespace vectorN_impl
    {
        template <size_t Size, size_t VSHead, size_t... VSTail> static constexpr size_t nextVectorSize()
        {
            if constexpr (Size >= VSHead)
                return VSHead;
            else if constexpr (sizeof...(VSTail) > 0 && Size > 0)
                return nextVectorSize<Size, VSTail...>();
            else
                return 0;
        }

        template <size_t Size, size_t... VectorSizes> static constexpr size_t tupleVectors()
        {
            constexpr auto selected = nextVectorSize<Size, VectorSizes...>();
            static_assert(selected > 0, "Vector block sizes cannot represent the requested scalar count");
            constexpr auto r = Size - selected;
            if constexpr (r > 0)
                return 1 + tupleVectors<r, VectorSizes...>();
            return 1;
        }

        template <size_t Size, size_t... VectorSizes> static constexpr size_t tupleVectorScalars(size_t n)
        {
            constexpr size_t vs[] = {VectorSizes...};
            size_t size = Size, s = 0;
            for (++n; s < sizeof...(VectorSizes) && n > 0; ++s)
            {
                while (size >= vs[s] && n > 0)
                {
                    size -= vs[s];
                    --n;
                }
                if (n == 0)
                    break;
            }
            return s < sizeof...(VectorSizes) ? vs[s] : 0;
        }

        template <typename T, typename Seq> struct vectorN_from_vectors;
        template <typename T, size_t... Vectors> struct vectorN_from_vectors<T, std::index_sequence<Vectors...>>
        {
            using type = vectorN<Vector_t<T, Vectors>...>;
        };
        template <typename T, size_t Size, size_t... VectorSizes> struct vectorN_type
        {
            static_assert(Size > 0, "A vector must contain at least one scalar");
            static_assert(sizeof...(VectorSizes) > 0 && ((VectorSizes > 0) && ...), "Block widths must be positive");
            static constexpr auto n = tupleVectors<Size, VectorSizes...>();
            using type = typename vectorN_from_vectors<T,
                seq::modify_t<tupleVectorScalars<Size, VectorSizes...>, std::make_index_sequence<n>>>::type;
        };

    }

    /// @brief Choose blocks greedily from VectorSizes to store exactly Size scalars.
    /// @tparam T Scalar precision supported by Vector_t.
    /// @tparam Size Positive total scalar count.
    /// @tparam VectorSizes Positive supported block widths that can represent the remainder.
    template <typename T, size_t Size, size_t... VectorSizes>
    using vecNT = typename vectorN_impl::vectorN_type<T, Size, VectorSizes...>::type;
    /// @brief Fixed-length scalar vector with preferred block widths 8, 4, and 1.
    /// @tparam Size Positive total scalar count, including any scalar tail.
    template <typename T, size_t Size> using vecN = vecNT<T, Size, 8, 4, 1>;
    /// @brief Fixed-length float vector with preferred block widths 8, 4, and 1.
    /// @tparam Size Positive total scalar count, including any scalar tail.
    template <size_t Size> using vecNf = vecNT<float, Size, 8, 4, 1>;
    /// @brief Fixed-length double vector with preferred block widths 4 and 1.
    /// @tparam Size Positive total scalar count, including any scalar tail.
    template <size_t Size> using vecNd = vecNT<double, Size, 4, 1>;
#endif //GFXMATH_VECN

#if defined(GFXMATH_VEC3) && defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
    // Matrix4 stores four columns: three basis columns followed by translation.
    // Affine transforms have bottom row (0, 0, 0, 1); see the class conventions below.
    /// @brief Four-column transform matrix acting on column vectors as M * v.
    /// @tparam T Scalar float or double; packed matrix component types are unsupported.
    /// @details col0..col2 are basis columns and col3 is translation/homogeneous data.
    /// Right multiplication A * B applies B first. Positive axis angles map +X toward -Y about +Z.
    /// @warning Default construction leaves columns uninitialized. Inverse helpers support
    /// orthogonal affine bases, not general shear or projective matrices.
    template <typename T> class Matrix4
    {
    public:
        /// @brief Leave native columns uninitialized; initialize before any read or transform.
        Matrix4() {}
        /// @brief Construct the identity matrix; the integer is an identity tag, not a diagonal value.
        Matrix4(int) { setIdentity(); }
        /// @brief Copy all four native columns.
        forcedinline Matrix4(const Matrix4& other) : col0(), col1(), col2(), col3()
        {
            if constexpr (std::is_same_v<T, float>)
                detail::matrix_copy_pairs(*this, other);
            else if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
                detail::matrix_copy_bytes<false>(*this, other);
            else
            {
                col0 = other.col0;
                col1 = other.col1;
                col2 = other.col2;
                col3 = other.col3;
            }
        }
        /// @brief Construct from native basis columns and an optional fourth column.
        /// @param col0 First native column.
        /// @param col1 Second native column.
        /// @param col2 Third native column.
        /// @param col3 Fourth column, defaulting to (0, 0, 0, 1).
        forcedinline Matrix4(
            Vector_t<T, 4> col0, Vector_t<T, 4> col1, Vector_t<T, 4> col2, Vector_t<T, 4> col3 = Vector_t<T, 4>{0, 0, 0, 1})
            : col0(col0), col1(col1), col2(col2), col3(col3)
        {
        }
        /// @brief Construct from vec4 columns, with fourth column defaulting to (0, 0, 0, 1).
        forcedinline Matrix4(vec4<T> col0, vec4<T> col1, vec4<T> col2, vec4<T> col3 = vec4<T>{0, 0, 0, 1})
            : col0(col0.vcl), col1(col1.vcl), col2(col2.vcl), col3(col3.vcl)
        {
        }
        /// @brief Construct from three XYZ basis columns with zero basis W and identity fourth column.
        forcedinline Matrix4(vec3<T> col0, vec3<T> col1, vec3<T> col2)
            : col0(vec4<T>(col0).vcl), col1(vec4<T>(col1).vcl), col2(vec4<T>(col2).vcl), col3(Vector_t<T, 4>{0, 0, 0, 1})
        {
        }

        /// @brief Copy every column and return this matrix.
        forcedinline Matrix4& operator=(const Matrix4& other)
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
                detail::matrix_copy_bytes<true>(*this, other);
            else
            {
                col0 = other.col0;
                col1 = other.col1;
                col2 = other.col2;
                col3 = other.col3;
            }
            return *this;
        }

        /// @brief Transform a point with input W forced to one, without homogeneous division.
        /// @param v XYZ position; a supplied vec4 W is ignored.
        /// @return XYZ for vec3 input, or all four output coordinates for vec4 input.
        forcedinline vec3<T> transformPoint(const vec3<T> v) const noexcept
        {
            return transformPoint<vec3_layout::legacy>(v);
        }

        /// @brief Transform XYZ as a point (W = 1), preserving the input layout.
        template <vec3_layout Layout>
        forcedinline vec3<T, Layout> transformPoint(const vec3<T, Layout>& v) const noexcept
        {
            const auto result = multiply(Vector_t<T, 4>(v.x, v.y, v.z, T(1)));
            return {result.extract(0), result.extract(1), result.extract(2)};
        }

        /// @brief Transform XYZ as a point, without homogeneous division.
        template <vec3_layout Layout>
        forcedinline vec3<T, Layout> operator*(const vec3<T, Layout>& v) const noexcept
        {
            return transformPoint<Layout>(v);
        }

        /// @brief Transform a point with input W forced to one, without homogeneous division.
        /// @param v XYZ position; a supplied vec4 W is ignored.
        /// @return XYZ for vec3 input, or all four output coordinates for vec4 input.
        forcedinline vec4<T> transformPoint(const vec4<T> v) const noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
            {
                return detail::matrix_scalar_product(col0, col1, col2, col3, T(v.x), T(v.y), T(v.z), T(1));
            }
            else
            {
                return multiply(v.withW(1));
            }
        }

        /// @brief Transform a point with input W forced to one, without homogeneous division.
        /// @param v XYZ position; a supplied vec4 W is ignored.
        /// @return XYZ for vec3 input, or all four output coordinates for vec4 input.
        //forcedinline V3_t<T, 4> transformPoint(const V3_t<T, 4>& v) const noexcept
        //{
        //    V3_t<T, 4> result;

        //    Vector_t<T, 8> vx(to_type<T>(v.x), 0), vy(to_type<T>(v.y), 0), vz(to_type<T>(v.z), 0), vw(1);
        //    Vector_t<T, 8> c0(col0, col0), c1(col1, col1), c2(col2, col2), c3(col3, col3);

        //    auto r0 =
        //        c0 * permute8<0, 0, 0, 0, 1, 1, 1, 1>(vx) +
        //        c1 * permute8<0, 0, 0, 0, 1, 1, 1, 1>(vy) +
        //        c2 * permute8<0, 0, 0, 0, 1, 1, 1, 1>(vz) +
        //        c3 * permute8<0, 0, 0, 0, 1, 1, 1, 1>(vw);
        //    auto r1 =
        //        c0 * permute8<2, 2, 2, 2, 3, 3, 3, 3>(vx) +
        //        c1 * permute8<2, 2, 2, 2, 3, 3, 3, 3>(vy) +
        //        c2 * permute8<2, 2, 2, 2, 3, 3, 3, 3>(vz) +
        //        c3 * permute8<2, 2, 2, 2, 3, 3, 3, 3>(vw);

        //    auto q0 = blend8<0, 4, 8, 12, 1, 5, 9, 13>(r0, r1);
        //    auto q1 = blend8<2, 6, 10, 14, 3, 7, 11, 15>(r0, r1);

        //    to_type<T>(q0).store(reinterpret_cast<T*>(&result.x));
        //    to_type<T>(q1).store_partial(4, reinterpret_cast<T*>(&result.z));
        //    return result;
        //}

        //template <typename F>
        /// @brief Transform a point with input W forced to one, without homogeneous division.
        /// @param v XYZ position; a supplied vec4 W is ignored.
        /// @return XYZ for vec3 input, or all four output coordinates for vec4 input.
        //forcedinline V3_t<F, 8> transformPoint(const V3_t<F, 8>& v) const noexcept
        //{
        /// @brief Transform a point with input W forced to one, without homogeneous division.
        /// @param v XYZ position; a supplied vec4 W is ignored.
        /// @return XYZ for vec3 input, or all four output coordinates for vec4 input.
        //    auto low = transformPoint(v.get_low());
        /// @brief Transform a point with input W forced to one, without homogeneous division.
        /// @param v XYZ position; a supplied vec4 W is ignored.
        /// @return XYZ for vec3 input, or all four output coordinates for vec4 input.
        //    auto high = transformPoint(v.get_high());
        //    return low.concatenate2(high);
        //}

        /// @brief Transform a point with input W one and divide by computed output W.
        /// @param v Input point or four-lane point batch.
        /// @pre Each computed output W is finite and nonzero.
        /// @return Cartesian coordinates in input/output precision F.
        template <typename F, vec3_layout Layout = vec3_layout::legacy>
        forcedinline vec3<F, Layout> transformPointCartesian(const vec3<F, Layout> v) const noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double> && std::is_same_v<F, double>)
            {
                const auto r = detail::matrix_scalar_product(col0, col1, col2, col3, T(v.x), T(v.y), T(v.z), T(1));
                const auto result = r.vcl / Vector_t<T, 4>(r.w);
                return {F(result.extract(0)), F(result.extract(1)), F(result.extract(2))};
            }
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, float> && std::is_same_v<T, F> &&
                               Layout == vec3_layout::legacy)
            {
                // Keep the first column products independent of spatial input reconstruction.
                using V = Vector_t<T, 4>;
                const T x = T(v.x);
                const V first(col0.extract(0) * x, col0.extract(1) * x, col0.extract(2) * x, col0.extract(3) * x);
                const auto r = ((first + col1 * V(T(v.y))) + col2 * V(T(v.z))) + col3 * V(T(1));
                const auto result = r / permute4<3, 3, 3, 3>(r);
                return {F(result.extract(0)), F(result.extract(1)), F(result.extract(2))};
            }
            else
            {
                const auto r = multiply(Vector_t<T, 4>(T(v.x), T(v.y), T(v.z), T(1)));
                const auto result = r / permute4<3, 3, 3, 3>(r);
                return {F(result.extract(0)), F(result.extract(1)), F(result.extract(2))};
            }
        }

        /// @brief Transform a point with input W one and divide by computed output W.
        /// @param v Input point or four-lane point batch.
        /// @pre Each computed output W is finite and nonzero.
        /// @return Cartesian coordinates in input/output precision F.
        template <typename F> forcedinline vec4<F> transformPointCartesian(const vec4<F> v) const noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double> && std::is_same_v<F, double>)
            {
                const auto r = detail::matrix_scalar_product(col0, col1, col2, col3, T(v.x), T(v.y), T(v.z), T(1));
                const auto result = r.vcl / Vector_t<T, 4>(r.w);
                return {F(result.extract(0)), F(result.extract(1)), F(result.extract(2)), F(result.extract(3))};
            }
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, double> && std::is_same_v<F, float>)
            {
                const auto r = detail::matrix_scalar_product(col0, col1, col2, col3, T(v.x), T(v.y), T(v.z), T(1));
                return {F(r.x / r.w), F(r.y / r.w), F(r.z / r.w), F(r.w / r.w)};
            }
            else
            {
                const vec4<T> input(v.withW(1));
                auto r = vec4<T>(multiply(input.vcl));
                return to_type<F>(r / permute4<3, 3, 3, 3>(r.vcl));
            }
        }

        /// @brief Transform four independent XYZ points and divide each result by its output W.
        /// @param v Input point or four-lane point batch.
        /// @pre Each computed output W is finite and nonzero.
        /// @return Cartesian coordinates in input/output precision F.
        template <typename F> forcedinline V3_t<F, 4> transformPointCartesian(const V3_t<F, 4> v) const noexcept
        {
            const auto x = detail::matrix_batch_convert<T, F>(v.x);
            const auto y = detail::matrix_batch_convert<T, F>(v.y);
            const auto z = detail::matrix_batch_convert<T, F>(v.z);
            const auto w = detail::matrix_batch_row<3, true>(col0, col1, col2, col3, x, y, z, T(1));
            return {detail::matrix_batch_convert<F, T>(detail::matrix_batch_row<0, true>(col0, col1, col2, col3, x, y, z, T(1)) / w),
                detail::matrix_batch_convert<F, T>(detail::matrix_batch_row<1, true>(col0, col1, col2, col3, x, y, z, T(1)) / w),
                detail::matrix_batch_convert<F, T>(detail::matrix_batch_row<2, true>(col0, col1, col2, col3, x, y, z, T(1)) / w)};
        }

        /// @brief Transform a direction with input W zero; ignore translation.
        /// @param v Direction coordinates; supplied W is ignored.
        /// @return Direction result converted to precision F.
        /// @note This does not perform the inverse-transpose operation needed for general normals.
        template <typename F, vec3_layout Layout = vec3_layout::legacy>
        forcedinline vec3<F, Layout> transformDir(const vec3<F, Layout> v) const noexcept
        {
            const auto input = vec4<T>(T(v.x), T(v.y), T(v.z), T(0));
            const vec4<T> result(multiply(input.vcl));
            return {F(result.x), F(result.y), F(result.z)};
        }

        /// @brief Transform a direction with input W zero; ignore translation.
        /// @param v Direction coordinates; supplied W is ignored.
        /// @return Direction result converted to precision F.
        /// @note This does not perform the inverse-transpose operation needed for general normals.
        template <typename F> forcedinline vec4<F> transformDir(const vec4<F> v) const noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double> && std::is_same_v<F, double>)
            {
                const auto r = detail::matrix_scalar_product(col0, col1, col2, col3, T(v.x), T(v.y), T(v.z), T(0));
                return {F(r.x), F(r.y), F(r.z), F(r.w)};
            }
            else
            {
                const auto input = vec4<T>(T(v.x), T(v.y), T(v.z), T(0));
                const vec4<T> result(multiply(input.vcl));
                return {F(result.x), F(result.y), F(result.z), F(result.w)};
            }
        }

        /// @brief Transform four independent XYZ directions with input W zero.
        /// @param v Direction coordinates; supplied W is ignored.
        /// @return Direction result converted to precision F.
        /// @note This does not perform the inverse-transpose operation needed for general normals.
        template <typename F> forcedinline V3_t<F, 4> transformDir(const V3_t<F, 4> v) const noexcept
        {
            const auto x = detail::matrix_batch_convert<T, F>(v.x);
            const auto y = detail::matrix_batch_convert<T, F>(v.y);
            const auto z = detail::matrix_batch_convert<T, F>(v.z);
            return {detail::matrix_batch_convert<F, T>(detail::matrix_batch_row<0, !std::is_same_v<T, F>>(col0, col1, col2, col3, x, y, z, T(0))),
                detail::matrix_batch_convert<F, T>(detail::matrix_batch_row<1, !std::is_same_v<T, F>>(col0, col1, col2, col3, x, y, z, T(0))),
                detail::matrix_batch_convert<F, T>(detail::matrix_batch_row<2, !std::is_same_v<T, F>>(col0, col1, col2, col3, x, y, z, T(0)))};
        }

        /// @brief Return a newly initialized identity matrix.
        static forcedinline Matrix4 identity() { return Matrix4(1); }
        /// @brief Return identity with XYZ translation and homogeneous W one.
        /// @param pos Translation coordinates; a supplied W is ignored.
        static forcedinline Matrix4 translation(const vec3<T> pos) { return Matrix4(1).translateAbsolute(pos); }
        /// @brief Return identity with XYZ translation and homogeneous W one.
        /// @param pos Translation coordinates; a supplied W is ignored.
        static forcedinline Matrix4 translation(const vec4<T> pos) { return Matrix4(1).translateAbsolute(pos.withW(1)); }
        /// @brief Return an axis rotation using the historical negative right-handed angle convention.
        /// @param radians Rotation angle in radians; +pi/2 about +Z maps +X toward -Y.
        /// @param axis Nonzero finite XYZ rotation axis; W is ignored.
        static forcedinline Matrix4 rotation(T radians, const vec3<T> axis)
        {
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
            {
                Matrix4 result;
                detail::matrix_rotation_basis(radians, axis.x, axis.y, axis.z, result.col0, result.col1, result.col2);
                result.col3 = Vector_t<T, 4>{0, 0, 0, 1};
                return result;
            }
            else
                return Matrix4(1).rotateAbsolute(radians, axis);
        }
        /// @brief Return an axis rotation using the historical negative right-handed angle convention.
        /// @param radians Rotation angle in radians; +pi/2 about +Z maps +X toward -Y.
        /// @param axis Nonzero finite XYZ rotation axis; W is ignored.
        static forcedinline Matrix4 rotation(T radians, const vec4<T> axis)
        {
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
            {
                Matrix4 result;
                detail::matrix_rotation_basis(radians, axis.x, axis.y, axis.z, result.col0, result.col1, result.col2);
                result.col3 = Vector_t<T, 4>{0, 0, 0, 1};
                return result;
            }
            else
                return Matrix4(1).rotateAbsolute(radians, axis);
        }
        /// @brief Return a diagonal XYZ scale matrix with homogeneous W one.
        /// @param s Independent XYZ factors, or one factor shared by XYZ; supplied W is ignored.
        static forcedinline Matrix4 scale(const vec3<T> s) { return Matrix4(1).scaleAbsolute(s); }
        /// @brief Return a diagonal XYZ scale matrix with homogeneous W one.
        /// @param s Independent XYZ factors, or one factor shared by XYZ; supplied W is ignored.
        static forcedinline Matrix4 scale(const vec4<T> s) { return Matrix4(1).scaleAbsolute(s.withW(1)); }
        /// @brief Return a diagonal XYZ scale matrix with homogeneous W one.
        /// @param s Independent XYZ factors, or one factor shared by XYZ; supplied W is ignored.
        static forcedinline Matrix4 scale(T s) { return Matrix4(1).scaleAbsolute(vec4<T>(s)); }

        /// @brief Replace all columns with identity and return this matrix.
        forcedinline Matrix4& setIdentity()
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
                detail::matrix_identity_scalar_storage<false, T>(*this);
            else
            {
                col0 = Vector_t<T, 4>{1, 0, 0, 0};
                col1 = Vector_t<T, 4>{0, 1, 0, 0};
                col2 = Vector_t<T, 4>{0, 0, 1, 0};
                col3 = Vector_t<T, 4>{0, 0, 0, 1};
            }
            return *this;
        };

        /// @brief Replace all columns with negative identity, including homogeneous W minus one.
        forcedinline Matrix4& setInvIdentity()
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
                detail::matrix_identity_scalar_storage<true, T>(*this);
            else
            {
                col0 = Vector_t<T, 4>{-1, 0, 0, 0};
                col1 = Vector_t<T, 4>{0, -1, 0, 0};
                col2 = Vector_t<T, 4>{0, 0, -1, 0};
                col3 = Vector_t<T, 4>{0, 0, 0, -1};
            }
            return *this;
        };

        /// @brief Return XYZ of the fourth column.
        forcedinline vec3<T> getTranslation() const
        {
            vec3<T> pos;
            col3.store_partial(3, reinterpret_cast<T*>(&pos));
            return pos;
        }

        /// @brief Return the full fourth column, including homogeneous W.
        forcedinline vec4<T> getTranslation4() const { return col3; }

        /// @brief Replace only translation with XYZ and W one; preserve basis columns.
        /// @param pos New translation; supplied W is ignored.
        /// @return This matrix.
        forcedinline Matrix4& translateAbsolute(const vec3<T> pos)
        {
            col3 = Vector_t<T, 4>{pos.x, pos.y, pos.z, 1};
            return *this;
        }

        /// @brief Replace only translation with XYZ and W one; preserve basis columns.
        /// @param pos New translation; supplied W is ignored.
        /// @return This matrix.
        forcedinline Matrix4& translateAbsolute(const vec4<T> pos)
        {
            col3 = pos.withW(1).vcl;
            return *this;
        }

        /// @brief Right-multiply by a translation and return this matrix.
        /// @param t Translation applied before the existing transform to a column vector.
        forcedinline Matrix4& thenTranslate(const vec3<T> t) { return multiply(translation(t)); }

        /// @brief Right-multiply by a translation and return this matrix.
        /// @param t Translation applied before the existing transform to a column vector.
        forcedinline Matrix4& thenTranslate(const vec4<T> t) { return multiply(translation(t)); }

        /// @brief Return the three basis diagonal entries; this is not a scale decomposition.
        forcedinline vec3<T> getScale() const
        {
            if constexpr (std::is_same_v<T, float>)
            {
                const auto value = detail::matrix_diagonal<T>(col0, col1, col2);
                vec3<T> result;
                value.store_partial(3, &result.x);
                return result;
            }
            else
                return {col0.extract(0), col1.extract(1), col2.extract(2)};
        }

        /// @brief Return basis diagonal entries with appended W one; no scale decomposition is performed.
        forcedinline vec4<T> getScale4() const
        {
            if constexpr (std::is_same_v<T, float>)
                return detail::matrix_diagonal<T>(col0, col1, col2);
            else
                return {col0.extract(0), col1.extract(1), col2.extract(2), 1};
        }

        /// @brief Replace only the three basis diagonal entries and preserve all other values.
        /// @param s New XYZ diagonal entries; supplied W is ignored.
        /// @note This does not rescale or decompose an arbitrary rotated basis.
        forcedinline Matrix4& scaleAbsolute(const vec3<T> s)
        {
            col0.insert(0, s.x);
            col1.insert(1, s.y);
            col2.insert(2, s.z);
            return *this;
        }

        /// @brief Replace only the three basis diagonal entries and preserve all other values.
        /// @param s New XYZ diagonal entries; supplied W is ignored.
        /// @note This does not rescale or decompose an arbitrary rotated basis.
        forcedinline Matrix4& scaleAbsolute(const vec4<T> s)
        {
            col0.insert(0, s.x);
            col1.insert(1, s.y);
            col2.insert(2, s.z);
            return *this;
        }

        /// @brief Right-multiply by an XYZ scale and return this matrix.
        /// @param s Scale applied before the existing transform; a scalar factor affects all XYZ axes.
        forcedinline Matrix4& thenScale(const vec3<T> s) { return multiply(scale(s)); }

        /// @brief Right-multiply by an XYZ scale and return this matrix.
        /// @param s Scale applied before the existing transform; a scalar factor affects all XYZ axes.
        forcedinline Matrix4& thenScale(const vec4<T> s) { return multiply(scale(s)); }

        /// @brief Right-multiply by an XYZ scale and return this matrix.
        /// @param s Scale applied before the existing transform; a scalar factor affects all XYZ axes.
        forcedinline Matrix4& thenScale(T s) { return multiply(scale(s)); }

        /// @brief Extract XYZ angles in radians for the library composition Rz * Ry * Rx.
        /// @pre The basis is a nonsingular rotation; scaled/sheared decomposition is unsupported.
        vec3<T> getEulerRotation() const
        {
            vec3<T> result;
            T c0[4], c1[4], c2[4];
            col0.store(c0);
            col1.store(c1);
            col2.store(c2);
            result.x = atan2(-c1[2], c2[2]);
            auto cosYangle = std::sqrt(c0[0] * c0[0] + c0[1] * c0[1]);
            result.y = atan2(c0[2], cosYangle);
            auto sinXangle = std::sin(result.x);
            auto cosXangle = std::cos(result.x);
            result.z = atan2(cosXangle * c1[0] + sinXangle * c2[0], cosXangle * c1[1] + sinXangle * c2[1]);
            return result;
        }

        /// @brief Extract XYZ angles in radians for the library composition Rz * Ry * Rx.
        /// @pre The basis is a nonsingular rotation; scaled/sheared decomposition is unsupported.
        vec4<T> getEulerRotation4() const { return vec4<T>(getEulerRotation()); }

        /// @brief Replace the three basis columns with an axis rotation and preserve translation.
        /// @param radians Angle in radians; +pi/2 about +Z maps +X toward -Y.
        /// @param axis Nonzero finite XYZ axis, normalized internally with epsilon; W is ignored.
        Matrix4& rotateAbsolute(T radians, const vec3<T>& axis)
        {
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
            {
                detail::matrix_rotation_basis(radians, axis.x, axis.y, axis.z, col0, col1, col2);
                return *this;
            }
            else
            {
                radians = -radians;
                auto axisNorm = axis.normalized();

                const auto sine = std::sin(radians);
                const auto cosine = std::cos(radians);
                const auto cos1 = 1 - cosine;
                const auto u = axisNorm.x;
                const auto v = axisNorm.y;
                const auto w = axisNorm.z;
                const auto u2 = u * u;
                const auto v2 = v * v;
                const auto w2 = w * w;
                const auto uv1c = u * v * cos1;
                const auto vw1c = v * w * cos1;
                const auto uw1c = u * w * cos1;

                col0 = Vector_t<T, 4>{u2 + (1 - u2) * cosine, uv1c + w * sine, uw1c - v * sine, 0};
                col1 = Vector_t<T, 4>{uv1c - w * sine, v2 + (1 - v2) * cosine, vw1c + u * sine, 0};
                col2 = Vector_t<T, 4>{uw1c + v * sine, vw1c - u * sine, w2 + (1 - w2) * cosine, 0};
                return *this;
            }
        }

        /// @brief Replace the three basis columns with an axis rotation and preserve translation.
        /// @param radians Angle in radians; +pi/2 about +Z maps +X toward -Y.
        /// @param axis Nonzero finite XYZ axis, normalized internally with epsilon; W is ignored.
        Matrix4& rotateAbsolute(T radians, const vec4<T> axis)
        {
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
            {
                detail::matrix_rotation_basis(radians, axis.x, axis.y, axis.z, col0, col1, col2);
                return *this;
            }
            else
                return rotateAbsolute(radians, vec3<T>(axis));
        }

        /// @brief Right-multiply by an axis rotation and return this matrix.
        /// @param radians Angle in the historical matrix sign convention.
        /// @param axis Nonzero finite XYZ rotation axis; W is ignored.
        forcedinline Matrix4& thenRotate(T radians, const vec3<T> axis) { return multiply(rotation(radians, axis)); }

        /// @brief Right-multiply by an axis rotation and return this matrix.
        /// @param radians Angle in the historical matrix sign convention.
        /// @param axis Nonzero finite XYZ rotation axis; W is ignored.
        forcedinline Matrix4& thenRotate(T radians, const vec4<T> axis) { return multiply(rotation(radians, axis)); }

        /// @brief Transpose all matrix entries in place and return this matrix.
        forcedinline Matrix4& transpose()
        {
            if constexpr (std::is_same_v<T, float>)
            {
                const auto low01 = blend4<0, 4, 1, 5>(col0, col1);
                const auto low23 = blend4<0, 4, 1, 5>(col2, col3);
                const auto high01 = blend4<2, 6, 3, 7>(col0, col1);
                const auto high23 = blend4<2, 6, 3, 7>(col2, col3);
                col0 = blend4<0, 1, 4, 5>(low01, low23);
                col1 = blend4<2, 3, 6, 7>(low01, low23);
                col2 = blend4<0, 1, 4, 5>(high01, high23);
                col3 = blend4<2, 3, 6, 7>(high01, high23);
            }
            else
            {
                const auto xy01 = blend4<0, 1, 4, 5>(col0, col1);
                const auto xy23 = blend4<0, 1, 4, 5>(col2, col3);
                const auto zw01 = blend4<2, 3, 6, 7>(col0, col1);
                const auto zw23 = blend4<2, 3, 6, 7>(col2, col3);
                col0 = blend4<0, 2, 4, 6>(xy01, xy23);
                col1 = blend4<1, 3, 5, 7>(xy01, xy23);
                col2 = blend4<0, 2, 4, 6>(zw01, zw23);
                col3 = blend4<1, 3, 5, 7>(zw01, zw23);
            }
            return *this;
        }

        /// @brief Transpose all matrix entries in place and return this matrix.
        forcedinline Matrix4 transposed() const { return Matrix4(*this).transpose(); }

        /// @brief Return M * v using all four input coordinates, including supplied W.
        /// @param v A native or spatial four-coordinate column vector.
        forcedinline Vector_t<T, 4> multiply(Vector_t<T, 4> v) const
        {
            return col0 * permute4<0, 0, 0, 0>(v) + col1 * permute4<1, 1, 1, 1>(v) + col2 * permute4<2, 2, 2, 2>(v) +
                   col3 * permute4<3, 3, 3, 3>(v);
        }

        /// @brief Return M * v using all four input coordinates, including supplied W.
        /// @param v A native or spatial four-coordinate column vector.
        forcedinline vec4<T> multiply(const vec4<T> v) const
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
            {
                return detail::matrix_scalar_product(col0, col1, col2, col3, v.x, v.y, v.z, v.w);
            }
            else
            {
                return col0 * permute4<0, 0, 0, 0>(v.vcl) + col1 * permute4<1, 1, 1, 1>(v.vcl) + col2 * permute4<2, 2, 2, 2>(v.vcl) +
                       col3 * permute4<3, 3, 3, 3>(v.vcl);
            }
        }

        /// @brief Compute M * v, then replace result W with the supplied value.
        /// @param v Four-component input; its W participates in the product.
        /// @param setw Input replacement for result W; this reference is not written.
        forcedinline vec4<T> multiply(vec4<T> v, T& setw) const
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
            {
                auto r = detail::matrix_scalar_product(col0, col1, col2, col3, v.x, v.y, v.z, v.w);
                r.w = setw;
                return r;
            }
            else
            {
                vec4<T> vec = col0 * permute4<0, 0, 0, 0>(v.vcl) + col1 * permute4<1, 1, 1, 1>(v.vcl) + col2 * permute4<2, 2, 2, 2>(v.vcl) +
                              col3 * permute4<3, 3, 3, 3>(v.vcl);

                vec.w = setw;
                return vec;
            }
        }

        /// @brief Replace this matrix with this * other; the other transform acts first.
        /// @return This matrix, after multiplication.
        forcedinline Matrix4& multiply(const Matrix4& other)
        {
            *this = {multiply(other.col0), multiply(other.col1), multiply(other.col2), multiply(other.col3)};
            return *this;
        }

        /// @brief Replace this matrix with this * other; the other transform acts first.
        /// @return This matrix, after multiplication.
        forcedinline Matrix4 multipliedWith(const Matrix4& other) const { return Matrix4(*this).multiply(other); }

        /// @brief Return the inverse of a rigid affine transform without scale.
        /// @pre The affine basis is orthonormal; this is not a general matrix inverse.
        Matrix4 inversedNoScale() const
        {
            Matrix4 r;
            auto t0 = blend4<0, 1, 4, 5>(col0, col1);
            auto t1 = blend4<2, 3, 6, 7>(col0, col1);
            r.col0 = blend4<0, 2, 4, 7>(t0, col2);
            r.col1 = blend4<1, 3, 5, 7>(t0, col2);
            r.col2 = blend4<0, 2, 6, 7>(t1, col2);
            r.col3 = mul_add(
                r.col0, permute4<0, 0, 0, 0>(col3), mul_add(r.col1, permute4<1, 1, 1, 1>(col3), r.col2 * permute4<2, 2, 2, 2>(col3)));
            r.col3 = Vector_t<T, 4>{0, 0, 0, 1} - r.col3;
            return r;
        }

        /// @brief Invert a rigid affine transform in place and return this matrix.
        /// @pre The affine basis is orthonormal and has no scale.
        Matrix4& inverseNoScale()
        {
            *this = inversedNoScale();
            return *this;
        }

        /// @brief Return the inverse of an affine transform with orthogonal scaled basis columns.
        /// @pre The supported affine matrix is nonsingular, without shear or projective terms.
        /// @warning Singular or unsupported matrices do not report an error.
        Matrix4 inversed() const
        {
            Matrix4 r;
            auto t0 = blend4<0, 1, 4, 5>(col0, col1);
            auto t1 = blend4<2, 3, 6, 7>(col0, col1);
            r.col0 = blend4<0, 2, 4, 7>(t0, col2);
            r.col1 = blend4<1, 3, 5, 7>(t0, col2);
            r.col2 = blend4<0, 2, 6, 7>(t1, col2);
            auto sizeSqr = r.col0 * r.col0 + r.col1 * r.col1 + r.col2 * r.col2;
            auto rSizeSqr = select(sizeSqr > 0.0f, 1.0f / sizeSqr, 1.0f);
            r.col0 *= rSizeSqr;
            r.col1 *= rSizeSqr;
            r.col2 *= rSizeSqr;
            r.col3 = r.col0 * permute4<0, 0, 0, 0>(col3) + r.col1 * permute4<1, 1, 1, 1>(col3) + r.col2 * permute4<2, 2, 2, 2>(col3);
            r.col3 = Vector_t<T, 4>{0, 0, 0, 1} - r.col3;
            return r;
        }

        /// @brief Invert a supported affine matrix in place and return this matrix.
        /// @pre Mutually orthogonal, nonzero scaled basis columns; no shear or projective terms.
        Matrix4& inverse()
        {
            *this = inversed();
            return *this;
        }

        /// @brief Replace this matrix with a rotation taking direction z toward direction d.
        /// @param d Target unit finite direction.
        /// @param z Source unit finite direction.
        /// @pre The pair is not antiparallel; the formula divides by 1 + dot(z, d).
        /// @return This matrix, with zero translation.
        Matrix4& rotationAlign(const vec3<T> d, const vec3<T> z)
        {
            const auto v = z.cross(d);
            const auto c = z.dot(d);
            const auto k = 1.0f / (1.0f + c);
            col0 = Vector_t<T, 4>{v.x * v.x * k + c, v.x * v.y * k + v.z, v.x * v.z * k - v.y, 0};
            col1 = Vector_t<T, 4>{v.y * v.x * k - v.z, v.y * v.y * k + c, v.y * v.z * k + v.x, 0};
            col2 = Vector_t<T, 4>{v.z * v.x * k + v.y, v.z * v.y * k - v.x, v.z * v.z * k + c, 0};
            col3 = Vector_t<T, 4>{0, 0, 0, 1};
            return *this;
        }

        /*
		* Takes two vec4 and calls rotationAlign(vec3, vec3) using their xyz components.
		* The w-components will be ignored to prevent matrix drift caused when w != 0.
		*/
        /// @brief Replace this matrix with a rotation taking direction z toward direction d.
        /// @param d Target unit finite direction.
        /// @param z Source unit finite direction.
        /// @pre The pair is not antiparallel; the formula divides by 1 + dot(z, d).
        /// @return This matrix, with zero translation.
        Matrix4& rotationAlign4(const vec4<T> d, const vec4<T> z) { return rotationAlign(d, z); }

        /// @brief Return a writable native-column reference selected by i & 3.
        /// @param i Column selector, wrapped to the range zero through three.
        Vector_t<T, 4>& column(int i) { return col[i & 3]; }

        union
        {
            struct
            {
                /// @brief Native storage columns: three basis columns followed by translation/homogeneous data.
                Vector_t<T, 4> col0, col1, col2, col3;
            };
            /// @brief Array overlay of the same four native columns; entries are columns, not rows.
            Vector_t<T, 4> col[4];
        };


    };

    /// @brief Four-column float transform matrix; default construction leaves columns uninitialized.
    using Matrix4f = Matrix4<float>;
    /// @brief Four-column double transform matrix; default construction leaves columns uninitialized.
    using Matrix4d = Matrix4<double>;
    using matrix4f = Matrix4f;
    using matrix4d = Matrix4d;
#endif //Matrix4

#if defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
    //Quaternion online verification tool https://tools.glowbuzzer.com/rotationconverter
    /// @brief Quaternion stored as (x, y, z, w), with W the scalar part.
    /// @tparam T Scalar or native packed floating component type; packed lanes are independent.
    /// @details Default construction is identity. Hamilton product a * b applies b first.
    /// Positive axis angles rotate +X toward +Y about +Z. Rotation helpers expect unit
    /// quaternions and direction inputs with W zero unless stated otherwise.
    template <typename T = float> class Quaternion
    {
    public:
        union
        {
            /// @brief Spatial-vector overlay of the quaternion components; W is the scalar part.
            vec4<T> q; // (x, y, z, w), with w as scalar part
            struct
            {
                /// @brief Quaternion components: imaginary XYZ and scalar W; packed components hold independent lanes.
                T x, y, z, w;
            };
        };

        // Constructors
        /// @brief Construct the identity orientation (0, 0, 0, 1) in every component lane.
        Quaternion() : q(vec4<T>(0, 0, 0, 1)) {}
        /// @brief Copy XYZW components without normalizing the quaternion.
        Quaternion(const vec4<T>& v) : q(v) {}
        /// @brief Construct from imaginary XYZ and scalar W without automatic normalization.
        Quaternion(T x, T y, T z, T w) : q(vec4<T>(x, y, z, w)) {}
        /// @brief Copy every quaternion component and lane.
        Quaternion(const Quaternion& quat) : q(quat.q) {}

        // Static factory: from axis-angle (axis must be normalized, angle in radians)
        /// @brief Construct a right-handed orientation from a unit XYZ axis and an angle.
        /// @param axis Unit finite XYZ axis; W is ignored.
        /// @param angle Angle in radians; positive +Z rotation takes +X toward +Y.
        /// @return Quaternion with XYZ = axis * sin(angle / 2), W = cos(angle / 2).
        forcedinline static Quaternion fromAxisAngle(const vec4<T>& axis, T angle)
        {
            T sine;
            T cosine;

            if constexpr (std::is_arithmetic_v<T>)
            {
                sine = std::sin(angle * T(0.5));
                cosine = std::cos(angle * T(0.5));
            }
            else
            {
                if constexpr (std::is_same_v<T, float16>)
                {
                    using S = Scalar_t<T>;
                    constexpr int lanes = elements_v<T>;
                    std::array<S, lanes> angles, sines, cosines;
                    angle.store(angles.data());
                    for (int i = 0; i < lanes; ++i)
                    {
                        const S halfAngle = angles[i] * S(0.5);
                        sines[i] = std::sin(halfAngle);
                        cosines[i] = std::cos(halfAngle);
                    }
                    sine.load(sines.data());
                    cosine.load(cosines.data());
                }
                else
                {
                    for (int index = 0; index < static_cast<int>(elements_v<T>); ++index)
                    {
                        const auto halfAngle = angle.extract(index) * Scalar_t<T>(0.5);
                        sine.insert(index, std::sin(halfAngle));
                        cosine.insert(index, std::cos(halfAngle));
                    }
                }
            }

            return Quaternion(axis.x * sine, axis.y * sine, axis.z * sine, cosine);
        }

        /// @brief Normalize through vec4 normalization using length plus epsilon; return this quaternion.
        /// @note A zero quaternion remains zero, not identity.
        // Normalize this quaternion to unit length, uses vec4.normalize()
        /// @brief Normalize through vec4 normalization using length plus epsilon; return this quaternion.
        /// @note A zero quaternion remains zero, not identity.
        forcedinline Quaternion& normalize() noexcept
        {
            q.normalize();
            return *this;
        }
        /// @brief Return an epsilon-normalized quaternion copy; leave this quaternion unchanged.
        forcedinline Quaternion normalized() const noexcept { return q.normalized(); }
        /// @brief Normalize using the exact-length vec4 variant and return this quaternion.
        /// @note A zero quaternion remains zero.
        forcedinline Quaternion& normalizex() noexcept
        {
            q.normalizex();
            return *this;
        }
        /// @brief Return a copy normalized with the exact-length vec4 variant.
        forcedinline Quaternion normalizedx() const noexcept
        {
            if constexpr (detail::vec4_lane_normalize_v<T>)
            {
                const T squared = ((x * x + y * y) + z * z) + w * w;
                const T length = sqrt(squared);
                const T denominator = select(length == T(0), T(Epsilon<Scalar_t<T>>), length);
                const double4 divisor(denominator, denominator);
                const double4 xy = double4(x, y) / divisor;
                const double4 zw = double4(z, w) / divisor;
                return Quaternion(xy.get_low(), xy.get_high(), zw.get_low(), zw.get_high());
            }
            else
            {
                return q.normalizedx();
            }
        }

        // Quaternion multiplication: this = this * other
        /// @brief Return the Hamilton product this * other without normalization or mutation.
        /// @note For orientations, other acts first and this orientation acts second.
        forcedinline Quaternion<T> operator*(const Quaternion<T>& other) const
        {
            vec4<T> res;
            res.x = w * other.x + x * other.w + y * other.z - z * other.y;
            res.y = w * other.y - x * other.z + y * other.w + z * other.x;
            res.z = w * other.z + x * other.y - y * other.x + z * other.w;
            res.w = w * other.w - x * other.x - y * other.y - z * other.z;
            return Quaternion(res);
        }

        /// @brief Rotate input XYZ by q * v * inverse(q), discarding the supplied W.
        /// @param vec XYZ vector treated as a quaternion with scalar part zero.
        /// @pre This quaternion is nonzero.
        /// @return Rotated XYZ with quaternion-vector output W.
        forcedinline vec4<T> operator*(const vec4<T>& vec) const
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                using V = Vector_t<T, 4>;
                const T squared = ((x * x + y * y) + z * z) + w * w;
                const V inv = V(-x, -y, -z, w) / V(squared);
                const T ix = inv.extract(0), iy = inv.extract(1), iz = inv.extract(2), iw = inv.extract(3);
                const T vx = vec.x, vy = vec.y, vz = vec.z;
                const T px = ((w * vx + x * T(0)) + y * vz) - z * vy;
                const T py = ((w * vy - x * vz) + y * T(0)) + z * vx;
                const T pz = ((w * vz + x * vy) - y * vx) + z * T(0);
                const T pw = ((w * T(0) - x * vx) - y * vy) - z * vz;
                return vec4<T>(((pw * ix + px * iw) + py * iz) - pz * iy,
                               ((pw * iy - px * iz) + py * iw) + pz * ix,
                               ((pw * iz + px * iy) - py * ix) + pz * iw,
                               ((pw * iw - px * ix) - py * iy) - pz * iz);
            }
            else
            {
                // Treat vector as quaternion (x,y,z,0)
                Quaternion qvec(vec.x, vec.y, vec.z, T(0.0));

                // Multiply: this * qvec * inverse(this)
                Quaternion res = (*this) * qvec * this->inverse();

                // Return rotated vector (x,y,z,0)
                return res.q;

            }
        }

        /// @brief Copy all quaternion components and return this quaternion.
        forcedinline Quaternion& operator=(const Quaternion& other)
        {
            q = other.q;
            return *this;
        }

        // Rotate a vec4 (as 3D vector in xyzw) by this quaternion
        // 1 million calls (microseconds)
        // AVX2 ~2000, AVX ~2400, SSE2 ~2400, SSE ~2400
        // https://blog.molecular-matters.com/2013/05/24/a-faster-quaternion-vector-multiplication/
        /// @brief Rotate a direction with a cross-product-based unit-quaternion formula.
        /// @param vec XYZ direction with W zero.
        /// @pre This quaternion is unit length.
        /// @return Rotated direction; no quaternion normalization is performed.
        forcedinline vec4<T> rotateSSE2(const vec4<T>& vec) const
        {
            if constexpr (std::is_same_v<T, float>)
            {
                using V = Vector_t<T, 4>;
                const vec4<T> qv(permute4<0, 1, 2, -1>(q.vcl));
                const V scalar = permute4<3, 3, 3, 3>(q.vcl);
                const vec4<T> cross(V(T(2)) * detail::vec4_rotation_cross(qv, vec).vcl);
                return vec4<T>((vec.vcl + scalar * cross.vcl) + detail::vec4_rotation_cross(qv, cross).vcl);
            }
            else if constexpr (std::is_same_v<T, double> || (INSTRSET >= 8 && std::is_same_v<T, double8>))
            {
                const vec4<T> qv(x, y, z, T(0));
                const T cx = T(2) * (y * vec.z - z * vec.y);
                const T cy = T(2) * (z * vec.x - x * vec.z);
                const T cz = T(2) * (x * vec.y - y * vec.x);
                const T cw = T(2) * detail::vec4_rotation_cross(qv, vec).w;
                const T crossW = detail::vec4_rotation_cross(qv, vec4<T>(cx, cy, cz, cw)).w;
                return vec4<T>((vec.x + w * cx) + (y * cz - z * cy),
                               (vec.y + w * cy) + (z * cx - x * cz),
                               (vec.z + w * cz) + (x * cy - y * cx),
                               (vec.w + w * cw) + crossW);
            }
            else
            {
                vec4<T> qv(x, y, z, T(0.0));
                vec4<T> v = T(2.0) * detail::vec4_rotation_cross(qv, vec);
                if constexpr (INSTRSET >= 8 && std::is_same_v<T, double>)
                {
                    const vec4<T> weighted = w * v;
                    const vec4<T> crossed = detail::vec4_rotation_cross(qv, v);
                    return vec4<T>((vec.vcl + weighted.vcl) + crossed.vcl);
                }
                else if constexpr (detail::vec4_pair_arithmetic_v<T>)
                {
                    const vec4<T> crossed = detail::vec4_rotation_cross(qv, v);
                    return vec4<T>((vec.x + w * v.x) + crossed.x, (vec.y + w * v.y) + crossed.y,
                                   (vec.z + w * v.z) + crossed.z, (vec.w + w * v.w) + crossed.w);
                }
                else
                    return vec + w * v + detail::vec4_rotation_cross(qv, v);
            }
        }

        // Rotate a vec4 (as 3D vector in xyzw) by this quaternion
        // 1 million calls (microseconds)
        // AVX2 ~1300, AVX ~1300, SSE2 ~21000, SSE ~1300 (SSE2 is a mystery)
        // https://gamedev.stackexchange.com/questions/28395/rotating-vector3-by-a-quaternion
        /// @brief Rotate a direction with the optimized unit-quaternion formula.
        /// @param vec XYZ direction with W zero.
        /// @pre This quaternion is unit length.
        /// @return Rotated direction; general non-unit rotation is unsupported.
        forcedinline vec4<T> rotate(const vec4<T>& vec) const
        {
            if constexpr (std::is_same_v<T, float> || (INSTRSET >= 8 && std::is_same_v<T, double>))
            {
                using V = Vector_t<T, 4>;
                const vec4<T> qv(permute4<0, 1, 2, -1>(q.vcl));
                const V scalar = permute4<3, 3, 3, 3>(q.vcl);
                const V dot = V(T(2) * qv.dot(vec));
                const V cross = detail::vec4_rotation_cross(qv, vec).vcl;
                return vec4<T>((dot * qv.vcl + (V(T(2)) * scalar * scalar - V(T(1))) * vec.vcl) + (V(T(2)) * scalar) * cross);
            }
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, double8>)
            {
                const vec4<T> qv(x, y, z, T(0));
                const T dot = T(2) * qv.dot(vec);
                const T vweight = T(2) * w * w - T(1);
                const T cweight = T(2) * w;
                const auto crossW = detail::vec4_rotation_cross(qv, vec).w;
                return vec4<T>((dot * x + vweight * vec.x) + cweight * (y * vec.z - z * vec.y),
                               (dot * y + vweight * vec.y) + cweight * (z * vec.x - x * vec.z),
                               (dot * z + vweight * vec.z) + cweight * (x * vec.y - y * vec.x),
                               (dot * T(0) + vweight * vec.w) + cweight * crossW);
            }
            else
            {
                vec4<T> qv(x, y, z, T(0.0));
                vec4<T> vp = T(2.0) * qv.dot(vec) * qv + (T(2.0) * q.w * q.w - T(1.0)) * vec + T(2.0) * q.w * detail::vec4_rotation_cross(qv, vec);
                return vp;
            }
        }

        // Inverse of unit quaternion
        /// @brief Return conjugate (-x, -y, -z, w), the inverse of a unit quaternion.
        /// @pre This quaternion is unit length.
        forcedinline Quaternion inverseUnitQ() const { return Quaternion(-x, -y, -z, w); }

        // Inverse of a non-unit quaternion
        /// @brief Return the conjugate divided by squared length.
        /// @pre This quaternion is nonzero; no zero-length error is reported.
        forcedinline Quaternion inverse() const
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                const T squared = ((x * x + y * y) + z * z) + w * w;
                return Quaternion(-x / squared, -y / squared, -z / squared, w / squared);
            }
            else
            {
                vec4<T> conj(-q.x, -q.y, -q.z, q.w);
                vec4<T> sq = [&] {
                    if constexpr (detail::vec4_scalar_tail_arithmetic_v<T>)
                        return vec4<T>(q.vcl * q.vcl);
                    else
                        return q * q;
                }();
                T l2 = sq.x + sq.y + sq.z + sq.w;
                return Quaternion(conj / vec4<T>(l2));

            }
        }

        //Convert quaternion to 3×3 rotation matrix (aligned with VCL usage)
        //Mat3f toRotationMatrix() const
        // {
        //
        //    T xx = v.x * v.x;
        //    T yy = v.y * v.y;
        //    T zz = v.z * v.z;
        //    T xy = v.x * v.y;
        //    T xz = v.x * v.z;
        //    T yz = v.y * v.z;
        //    T wx = v.w * v.x;
        //    T wy = v.w * v.y;
        //    T wz = v.w * v.z;

        //    Mat3f m;
        //    m.rows[0] = Vec3f(1.0f - 2.0f * (yy + zz), 2.0f * (xy - wz), 2.0f * (xz + wy));
        //    m.rows[1] = Vec3f(2.0f * (xy + wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz - wx));
        //    m.rows[2] = Vec3f(2.0f * (xz - wy), 2.0f * (yz + wx), 1.0f - 2.0f * (xx + yy));

        //    return m;
        //}

        // Spherical linear interpolation from *this to target
        /// @brief Spherically interpolate this orientation toward target and assign the result.
        /// @param target Unit target orientation; this quaternion should also be unit length.
        /// @param t Interpolation fraction, conventionally in [0, 1]; not clamped.
        /// @return This quaternion.
        forcedinline Quaternion& slerp(const Quaternion<T>& target, T t)
        {
            *this = slerp(*this, target, t);
            return *this;
        }

        // Spherical linear interpolation from a to b
        /// @brief Return shortest-sign spherical interpolation from unit orientation a to b.
        /// @param a First unit quaternion.
        /// @param b Second unit quaternion; its equivalent sign may be flipped for the shorter path.
        /// @param t Interpolation fraction, conventionally in [0, 1]; not clamped.
        /// @return Normalized result, using a normalized linear fallback near equal orientations.
        forcedinline static Quaternion slerp(const Quaternion<T>& a, const Quaternion<T>& b, T t)
        {
            if constexpr (!std::is_arithmetic_v<T>)
            {
                return Quaternion(detail::quat_slerp_lanes(a.q, b.q, t));
            }
            else
            {
                T dot;
                if constexpr (INSTRSET < 5 && std::is_same_v<T, float>)
                {
                    const auto products = a.q.vcl * b.q.vcl;
                    dot = ((products.extract(0) + products.extract(1)) + products.extract(2)) + products.extract(3);
                }
                else
                    dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                const bool negative = dot < T(0);
                if (negative)
                    dot = -dot;
                // Dots above the clamp limit also take the normalized linear branch.
                if (dot > T(0.9995))
                {
                    Quaternion target = b;
                    if (negative)
                    {
                        if constexpr (detail::vec4_scalar_geometry_v<T>)
                            target.q = vec4<T>(-target.q.vcl);
                        else
                            target.q = -target.q;
                    }
                    if constexpr (std::is_same_v<T, double>)
                    {
                        const vec4<T> difference(target.q.vcl - a.q.vcl);
                        const vec4<T> scaled(difference.vcl * vec4<T>(t).vcl);
                        Quaternion result(vec4<T>(a.q.vcl + scaled.vcl));
                        return result.normalized();
                    }
                    else
                    {
                        Quaternion result(a.q + (target.q - a.q) * vec4<T>(t));
                        return result.normalized();
                    }
                }
                using V = Vector_t<T, 4>;
                const V target = sign_combine(b.q.vcl, V(negative ? -T(0) : T(0)));
                const T initialAngle = std::acos(dot);
                const T angle = initialAngle * t;
                const T sine = std::sin(angle);
                const T initialSine = std::sin(initialAngle);
                const T firstWeight = std::cos(angle) - dot * sine / initialSine;
                const T secondWeight = sine / initialSine;
                const V raw = a.q.vcl * V(firstWeight) + target * V(secondWeight);
                const T length = std::sqrt(horizontal_add(raw * raw));
                return Quaternion(vec4<T>(raw * V(T(1) / (length + Epsilon<T>))));
            }
        }
    };

    /// @brief Scalar float quaternion with imaginary XYZ and scalar W.
    using Quatf = dex::Quaternion<float>;
    /// @brief Scalar double quaternion with imaginary XYZ and scalar W.
    using Quatd = dex::Quaternion<double>;
#endif // Quaternion

	//  1 out, 1 in...
    /// @brief Return 1 deterministic procedural hash component(s) from 1 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T>
	static forcedinline T hash11(T p)
	{
		p = fract(p * .1031f);
		p *= p + 33.33f;
		p *= p + p;
		return fract(p);
	}

#if defined(GFXMATH_VEC2) && defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
	//  1 out, 2 in...
    /// @brief Return 1 deterministic procedural hash component(s) from 2 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T>
	static forcedinline T hash12(const vec2<T> p)
    {
        vec3<T> p3 = fract(vec3<T>(p.x, p.y, p.x) * T(0.1031f));
        p3 += p3.dot(p3.yzx() + T(33.33f));
        return fract((p3.x + p3.y) * p3.z);
    }

    //  2 out, 1 in...
    /// @brief Return 2 deterministic procedural hash component(s) from 1 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T>
	static forcedinline vec2<T> hash21(T p)
	{
		vec3<T> p3 = fract(vec3<T>(p) * vec3<T>(T(0.1031f), T(0.1030f), T(0.0973f)));
		p3 += p3.dot(p3.yzx() + T(33.33f));
		return fract((p3.xx() + p3.yz()) * p3.zy());

	}

	//  2 out, 2 in...
    /// @brief Return 2 deterministic procedural hash component(s) from 2 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T>
	static forcedinline vec2<T> hash22(const vec2<T> p)
    {
        vec3<T> p3 = fract(vec3<T>(p.x, p.y, p.x) * vec3<T>(T(0.1031f), T(0.1030f), T(0.0973f)));
        p3 += p3.dot(p3.yzx() + T(33.33f));
        return fract((p3.xx() + p3.yz()) * p3.zy());
    }

    //  2 out, 3 in...
    /// @brief Return 2 deterministic procedural hash component(s) from 3 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T, vec3_layout Layout> static forcedinline vec2<T> hash23(const vec3<T, Layout> p)
	{
		vec3<T, Layout> p3 = fract(p * vec3<T, Layout>(T(0.1031f), T(0.1030f), T(0.0973f)));
		p3 += p3.dot(p3.yzx() + T(33.33f));
		return fract((p3.xx() + p3.yz()) * p3.zy());
	}

	//  3 out, 2 in...
    /// @brief Return 3 deterministic procedural hash component(s) from 2 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T, vec3_layout Layout> static forcedinline vec3<T, Layout> hash32(const vec2<T> p)
    {
        vec3<T, Layout> p3 = fract(vec3<T, Layout>(p.x, p.y, p.x) * vec3<T, Layout>(T(0.1031f), T(0.1030f), T(0.0973f)));
        p3 += p3.dot(p3.yxz() + T(33.33f));
        return fract((p3.xxy() + p3.yzz()) * p3.zyx());
    }
#endif

#if defined(GFXMATH_VEC2) && defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
	// 4 out, 2 in...
    /// @brief Return 4 deterministic procedural hash component(s) from 2 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T>
	static forcedinline vec4<T> hash42(const vec2<T> p)
	{
		vec4<T> p4 = fract(vec4<T>(p.x, p.y, p.x, p.y) * vec4<T>(T(0.1031f), T(0.1030f), T(0.0973f), T(0.1099f)));
		p4 += p4.dot(p4.wzxy() + T(33.33f));
		return fract((p4.xxyz() + p4.yzzw()) * p4.zywx());

	}
#endif

#if defined(GFXMATH_VEC3) && defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
	// 4 out, 3 in...
    /// @brief Return 4 deterministic procedural hash component(s) from 3 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T, vec3_layout Layout> static forcedinline vec4<T> hash43(const vec3<T, Layout> p)
	{
		vec4<T> p4 = fract(vec4<T>(p.x, p.y, p.z, p.x) * vec4<T>(T(0.1031f), T(0.1030f), T(0.0973f), T(0.1099f)));
		p4 += p4.dot(p4.wzxy() + T(33.33f));
		return fract((p4.xxyz() + p4.yzzw()) * p4.zywx());
	}
#endif

#if defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
	//  1 out, 3 in...
    /// @brief Return 1 deterministic procedural hash component(s) from 3 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T, vec3_layout Layout> static forcedinline T hash13(const vec3<T, Layout> p)
	{
		vec3<T, Layout> p3 = fract(p * T(0.1031f));
		p3 += p3.dot(p3.zyx() + T(31.32f));
		return fract((p3.x + p3.y) * p3.z);
	}

	//  3 out, 1 in...
    /// @brief Return 3 deterministic procedural hash component(s) from 1 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T, vec3_layout Layout> static forcedinline vec3<T, Layout> hash31(T p)
	{
		vec3<T, Layout> p3 = fract(vec3<T, Layout>(p) * vec3<T, Layout>(T(0.1031f), T(0.1030f), T(0.0973f)));
		p3 += p3.dot(p3.yzx() + T(33.33f));
		return fract((p3.xxy() + p3.yzz()) * p3.zyx());
	}

	//  3 out, 3 in...
    /// @brief Return 3 deterministic procedural hash component(s) from 3 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T, vec3_layout Layout> static forcedinline vec3<T, Layout> hash33(const vec3<T, Layout> p)
	{
		vec3<T, Layout> p3 = fract(p * vec3<T, Layout>(T(0.1031f), T(0.1030f), T(0.0973f)));
		p3 += p3.dot(p3.yxz() + T(33.33f));
		return fract((p3.xxy() + p3.yxx()) * p3.zyx());

	}
#endif

#if defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
	// 4 out, 1 in...
    /// @brief Return 4 deterministic procedural hash component(s) from 1 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T>
	static forcedinline vec4<T> hash41(T p)
	{
		vec4<T> p4 = fract(vec4<T>(p) * vec4<T>(T(0.1031f), T(0.1030f), T(0.0973f), T(0.1099f)));
		p4 += p4.dot(p4.wzxy() + T(33.33f));
		return fract((p4.xxyz() + p4.yzzw()) * p4.zywx());

	}

	// 4 out, 4 in...
    /// @brief Return 4 deterministic procedural hash component(s) from 4 input component(s).
    /// @param p Finite input of moderate magnitude; packed lanes are processed independently.
    /// @note Truncation-based fract permits negative outputs. This is not cryptographic hashing.
	template <typename T>
	static forcedinline vec4<T> hash44(const vec4<T> p)
	{
		vec4<T> p4 = fract(p * vec4<T>(T(0.1031f), T(0.1030f), T(0.0973f), T(0.1099f)));
		p4 += p4.dot(p4.wzxy() + T(33.33f));
		return fract((p4.xxyz() + p4.yzzw()) * p4.zywx());
	}
#endif

#if defined(GFXMATH_VEC2) && defined(GFXMATH_VEC3) && defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
    /// @brief Apply a power-1/2.2 curve to color components and preserve vector alpha.
    /// @param cl Nonnegative scalar float/double or float-component vec2/vec3/vec4 color.
    /// @return A value of the input type; values above one are not clamped.
    /// @note This is a power curve, not the piecewise sRGB transfer function.
	template <typename T>
	forcedinline T gammaCorrect(T cl)
	{
		constexpr float b = 1.0f / 2.2f;
		if constexpr (std::is_floating_point_v<T>)
			// return approx_sqrt(cl);
			return std::pow(cl, b);
		// return select(cl <= 0.0031308f, 12.92f * cl, 1.055f * pow(cl, 1.0f / 2.4f) - 0.055f);
		else if constexpr (std::is_base_of_v<vec4<float>, T>)
			return T(std::pow(cl.r, b), std::pow(cl.g, b), std::pow(cl.b, b), cl.a);
		else if constexpr (std::is_base_of_v<vec3<float>, T>)
			return T(std::pow(cl.r, b), std::pow(cl.g, b), std::pow(cl.b, b));
		else if constexpr (std::is_base_of_v<vec2<float>, T>)
			return T(std::pow(cl.x, b), std::pow(cl.y, b));
		else
		{
			static_assert(always_false<T>, "Bad Type");
			return {};
		}
	}

    /// @brief Apply a power-2.2 curve to color components and preserve vector alpha.
    /// @param cl Nonnegative scalar float/double or float-component vec2/vec3/vec4 color.
    /// @return A value of the input type; values above one are not clamped.
    /// @note This is a power curve, not the piecewise sRGB transfer function.
	template <typename T>
	forcedinline T inverseGammaCorrect(T cl)
	{
		constexpr float b = 2.2f;
		if constexpr (std::is_floating_point_v<T>)
			// return cl * cl;
			return std::pow(cl, b);
		// return select(cl <= 0.04045f, cl * 1.0f / 12.92f, std::pow((cl + 0.055f) * 1.0f / 1.055f, 2.4f));
		else if constexpr (std::is_base_of_v<vec4<float>, T>)
			return T(std::pow(cl.r, b), std::pow(cl.g, b), std::pow(cl.b, b), cl.a);
		else if constexpr (std::is_base_of_v<vec3<float>, T>)
			return T(std::pow(cl.r, b), std::pow(cl.g, b), std::pow(cl.b, b));
		else if constexpr (std::is_base_of_v<vec2<float>, T>)
			return T(std::pow(cl.x, b), std::pow(cl.y, b));
		else
		{
			static_assert(always_false<T>, "Bad Type");
			return {};
		}
	}
#endif

#if defined(GFXMATH_MAP2D) || defined(GFXMATH_ALL)
    /// @brief Non-owning row-major view over a caller-owned two-dimensional array.
    /// @tparam T Stored element type.
    /// @details Elements use x + y * width. The view does not allocate or release storage.
    /// Copies share the array pointer but retain their own dimensions and fallback value.
    /// @warning External storage must outlive every view access. Out-of-bounds checked
    /// writes mutate one shared fallback value within this view, not an extra array cell.
	template <typename T>
	class Map2D
	{
	public:
        /// @brief Construct an empty view with null storage, zero dimensions, and a value-initialized fallback.
		Map2D() = default;
        /// @brief Borrow a row-major array and store its dimensions and fallback value.
        /// @param dataArray Caller-owned storage, valid for at least xDim * yDim elements.
        /// @param xDim Nonnegative width in elements.
        /// @param yDim Nonnegative height in elements.
        /// @param defaultValue Value returned by checked out-of-bounds access.
		Map2D(T* dataArray, int xDim, int yDim, T defaultValue = {}) :
			data(dataArray), defValue(defaultValue), xdim(xDim), ydim(yDim)
		{
		}

        /// @brief Rebind the borrowed storage and replace dimensions and fallback value.
        /// @pre dataArray remains valid for xDim * yDim elements while accesses occur.
        /// @param defaultValue Resets the per-view fallback value.
		void initialize(T* dataArray, int xDim, int yDim, T defaultValue = {})
		{
			data = dataArray;
			xdim = xDim;
			ydim = yDim;
			defValue = defaultValue;
		}

        /// @brief Return a value from row-major storage without checking coordinates.
        /// @pre x and y are valid indices and the borrowed array is alive.
		forcedinline T getUnchecked(int x, int y) const noexcept { return data[x + y * xdim]; }
        /// @brief Write a value into row-major storage without checking coordinates.
        /// @param v Value to store at (x, y).
        /// @pre x and y are valid indices and the borrowed array is alive.
		forcedinline void setUnchecked(T v, int x, int y) noexcept { data[x + y * xdim] = v; }
        /// @brief Return an array element reference in bounds, otherwise the per-view fallback reference.
        /// @param x Zero-based horizontal coordinate.
        /// @param y Zero-based vertical coordinate.
        /// @warning Assigning an out-of-bounds result changes all subsequent fallback reads on this view.
		forcedinline T& operator()(int x, int y) noexcept
		{
			return x >= 0 && x < xdim && y >= 0 && y < ydim ? data[x + y * xdim] : defValue;
		}

	protected:
        /// @brief Borrowed row-major storage pointer; this view does not own its allocation.
		T* data = nullptr;
        /// @brief Per-view fallback returned by every checked out-of-bounds access.
		T defValue{};
        /// @brief Stored width and height in elements, used for row-major indexing.
		int xdim = 0, ydim = 0;
	};
#endif

#if defined(_MSC_VER)
#   pragma warning(pop)
#endif

} // namespace dex
