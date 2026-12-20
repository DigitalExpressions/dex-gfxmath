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

#pragma once

// Internal implementation helpers. GfxMath.h includes this header after declaring
// the VCL aliases and vector type templates.

#include <cstring>

#if defined(GFXMATH_VEC2) || defined(GFXMATH_VEC3) || defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
namespace dex::detail
{
    // On VCL targets without native SIMD rounding, double-precision range
    // reduction and exponent handling are expensive. Use scalar libm per lane.
    template <typename T, typename Operation>
    forcedinline T component_scalar_transcendental(T a, Operation operation) noexcept
    {
        double values[T::size()];
        a.store(values);
        for (auto& value : values)
            value = operation(value);
        return T().load(values);
    }

    template <typename T, typename Operation>
    forcedinline T component_scalar_transcendental(T a, Operation operation, T b) noexcept
    {
        double values[T::size()], exponents[T::size()];
        a.store(values);
        b.store(exponents);
        for (int i = 0; i < T::size(); ++i)
            values[i] = operation(values[i], exponents[i]);
        return T().load(values);
    }

    template <typename T>
    inline constexpr bool component_emulated_double_rounding_v = INSTRSET < 5 &&
        (std::is_same_v<T, double2> || std::is_same_v<T, double4> || std::is_same_v<T, double8>);

    enum class rounding_direction { down, up, toward_zero };

    template <rounding_direction Direction, typename T>
    forcedinline T component_scalar_rounding(T a) noexcept
    {
        double values[T::size()];
        a.store(values);
        for (auto& value : values)
        {
            if constexpr (Direction == rounding_direction::down)
                value = std::floor(value);
            else if constexpr (Direction == rounding_direction::up)
                value = std::ceil(value);
            else
                value = std::trunc(value);
        }
        return T().load(values);
    }

    // The callers check the conversion range before narrowing to int32.
    // Correct truncation by one for the requested direction and retain the sign of zero.
    template <rounding_direction Direction, typename T>
    forcedinline T component_round_int32(T a) noexcept
    {
        const auto integers = truncate_to_int32(a);
        T integral;
        if constexpr (std::is_same_v<T, double2>)
            integral = to_double_low(integers);
        else
            integral = to_double(integers);

        if constexpr (Direction == rounding_direction::down)
            integral -= T(1) & (integral > a);
        else if constexpr (Direction == rounding_direction::up)
            integral += T(1) & (integral < a);
        return sign_combine(abs(integral), a);
    }

    template <rounding_direction Direction, typename T>
    forcedinline T component_guarded_round_int32(T a) noexcept
    {
        if (horizontal_and(abs(a) < T(2147483648.0)))
            return component_round_int32<Direction>(a);
        return component_scalar_rounding<Direction>(a);
    }

    template <rounding_direction Direction, typename T>
    forcedinline T component_native_rounding(T a) noexcept
    {
        if constexpr (Direction == rounding_direction::down)
            return floor(a);
        else if constexpr (Direction == rounding_direction::up)
            return ceil(a);
        else
            return truncate(a);
    }

    template <typename T>
    inline constexpr bool emulated_component_v =
        (INSTRSET < 7 && (std::is_same_v<T, float8> || std::is_same_v<T, double4>)) ||
        (INSTRSET < 9 && (std::is_same_v<T, float16> || std::is_same_v<T, double8>));

    // Reconstruct emulated wide components from native-width halves. This lets
    // the compiler eliminate indirect aggregate copies in construction and updates.
    template <typename T>
    constexpr forcedinline decltype(auto) copy_component(T&& value) noexcept
    {
        using V = std::remove_cvref_t<T>;
        if constexpr (emulated_component_v<V>)
            return V(copy_component(value.get_low()), copy_component(value.get_high()));
        else
            return std::forward<T>(value);
    }

} // namespace dex::detail
#endif

#if defined(GFXMATH_VEC2) || defined(GFXMATH_ALL)
namespace dex::detail
{
    template <typename T>
    inline constexpr bool vec2_native_wide_pair_v = INSTRSET == 8 && std::endian::native == std::endian::little &&
        (std::is_same_v<T, float4> || std::is_same_v<T, double2>);

    template <typename T>
    using vec2_wide_component_t = Vector_t<Scalar_t<T>, 2 * elements_v<T>>;

    // A native wide VCL vector contains the two native components in low/high
    // lane order. Preserve the active coordinate objects and copy their bytes
    // together, allowing full-width stores and permutations.
    template <typename T>
    forcedinline void vec2_store_wide_components(vec2<T>& value, vec2_wide_component_t<T> wide) noexcept
    {
        using Wide = vec2_wide_component_t<T>;
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_copyable_v<Wide>);
        static_assert(std::is_trivially_copyable_v<vec2<T>> && std::is_standard_layout_v<vec2<T>>);
        static_assert(sizeof(Wide) == sizeof(vec2<T>) && sizeof(vec2<T>) == 2 * sizeof(T));
        static_assert(offsetof(vec2<T>, x) == 0 && offsetof(vec2<T>, y) == sizeof(T));
        const auto components = std::bit_cast<std::array<T, 2>>(wide);
        std::memcpy(static_cast<void*>(&value), components.data(), sizeof(components));
    }

    template <typename T>
    forcedinline void vec2_store_wide_splat(vec2<T>& value) noexcept
    {
        using Wide = vec2_wide_component_t<T>;
        vec2_store_wide_components(value, Wide(value.x, value.y));
    }

    template <typename T>
    forcedinline void vec2_store_point_broadcast(vec2<T>& value, const vec2<Scalar_t<T>>& point) noexcept
    {
        using Scalar = Scalar_t<T>;
        using Wide = vec2_wide_component_t<T>;
        if constexpr (std::is_same_v<T, float4>)
        {
            // Broadcast both scalar coordinates together, then arrange the lanes.
            const auto bits = std::bit_cast<uint64_t>(std::array<float, 2>{point.x, point.y});
            const Vec4uq repeated(bits);
            const auto pairs = std::bit_cast<Wide>(repeated);
            vec2_store_wide_components(value, permute8<0, 0, 0, 0, 1, 1, 1, 1>(pairs));
        }
        else
        {
            constexpr std::size_t lanes = elements_v<T>;
            std::array<Scalar, 2 * lanes> coordinates;
            for (std::size_t i = 0; i < lanes; ++i)
            {
                coordinates[i] = point.x;
                coordinates[i + lanes] = point.y;
            }
            vec2_store_wide_components(value, std::bit_cast<Wide>(coordinates));
        }
    }

    template <typename T>
    forcedinline vec2<T> vec2_from_wide_components(vec2_wide_component_t<T> wide) noexcept
    {
        vec2<T> result;
        vec2_store_wide_components(result, wide);
        return result;
    }

    // Expose independent scalar points to the caller's loop vectorizer while
    // retaining the original length-plus-epsilon normalization formula.
    template <typename T>
    forcedinline vec2<T> vec2_normalized_scalar_array(const vec2<T>& value) noexcept
    {
        using Scalar = Scalar_t<T>;
        constexpr std::size_t lanes = elements_v<T>;
        using Coordinates = std::array<Scalar, 2 * lanes>;
        const auto coordinates = std::bit_cast<Coordinates>(value);
        Coordinates result;
        for (std::size_t i = 0; i < lanes; ++i)
        {
            const Scalar x = coordinates[i];
            const Scalar y = coordinates[i + lanes];
            const Scalar inverse = Scalar(1) / (std::sqrt(x * x + y * y) + Epsilon<Scalar>);
            result[i] = x * inverse;
            result[i + lanes] = y * inverse;
        }
        return std::bit_cast<vec2<T>>(result);
    }

    // Both native components can participate in one full-width VCL operation.
    template <typename T, typename Operation, typename... Rest>
    forcedinline vec2<T> vec2_wide_apply(const vec2<T>& value, Operation operation, const Rest&... rest) noexcept
    {
        using Wide = vec2_wide_component_t<T>;
        return vec2_from_wide_components<T>(operation(std::bit_cast<Wide>(value), std::bit_cast<Wide>(rest)...));
    }

    template <typename T>
    forcedinline vec2<T> vec2_wide_divide(const vec2<T>& a, const vec2<T>& b) noexcept
    {
        using Wide = vec2_wide_component_t<T>;
        return vec2_from_wide_components<T>(std::bit_cast<Wide>(a) / std::bit_cast<Wide>(b));
    }

    template <typename T>
    forcedinline vec2<T> vec2_wide_left_divide(T a, const vec2<T>& b) noexcept
    {
        using Wide = vec2_wide_component_t<T>;
        using Scalar = Scalar_t<T>;
        const Wide denominator = std::bit_cast<Wide>(b);
        const Wide fallback(Scalar(1) / std::numeric_limits<Scalar>::epsilon());
        return vec2_from_wide_components<T>(select(denominator != Wide(0), Wide(a, a) / denominator, fallback));
    }

    template <typename T>
    forcedinline vec2<T> vec2_wide_sqrt(const vec2<T>& value) noexcept
    {
        using Wide = vec2_wide_component_t<T>;
        return vec2_from_wide_components<T>(sqrt(std::bit_cast<Wide>(value)));
    }

    template <typename T>
    forcedinline T vec2_scalar_dot(const vec2<T>& a, const vec2<T>& b) noexcept
    {
        if constexpr (std::is_same_v<T, float>)
        {
            const auto products = float4(a.x, a.y, 0.0f, 0.0f) * float4(b.x, b.y, 0.0f, 0.0f);
            return products.extract(0) + products.extract(1);
        }
        else
        {
            const auto products = double2(a.x, a.y) * double2(b.x, b.y);
            return products.extract(0) + products.extract(1);
        }
    }

    template <typename T>
    forcedinline auto vec2_pack_scalar_coordinates(const vec2<T>& value) noexcept
    {
        if constexpr (std::is_same_v<T, float>)
            return float4(value.x, value.y, 0.0f, 0.0f);
        else
            return double2(value.x, value.y);
    }

    template <typename T, typename Packed>
    forcedinline vec2<T> vec2_unpack_scalar_coordinates(Packed value) noexcept
    {
        return {value.extract(0), value.extract(1)};
    }

    // Both scalar float coordinates fit in one eight-byte load. Select the
    // source before copying so the compiler can load the whole point once.
    template <typename T>
    forcedinline vec2<T> vec2_select_scalar_float(bool s, const vec2<T>& a, const vec2<T>& b) noexcept
    {
        static_assert(std::is_same_v<T, float> && std::is_standard_layout_v<vec2<T>>);
        static_assert(sizeof(vec2<T>) == 2 * sizeof(T) && offsetof(vec2<T>, x) == 0 && offsetof(vec2<T>, y) == sizeof(T));
        std::array<T, 2> result;
        std::memcpy(result.data(), s ? &a : &b, sizeof(result));
        return {result[0], result[1]};
    }

    template <typename T>
    forcedinline vec2<T> vec2_select_wide(BoolType<T> s, const vec2<T>& a, const vec2<T>& b) noexcept
    {
        using Wide = vec2_wide_component_t<T>;
        return vec2_from_wide_components<T>(select(BoolType<Wide>(s, s), std::bit_cast<Wide>(a), std::bit_cast<Wide>(b)));
    }

    template <typename T>
    forcedinline vec2<T> vec2_change_sign_scalar(bool s, const vec2<T>& a) noexcept
    {
        using Bits = std::conditional_t<std::is_same_v<T, float>, uint32_t, uint64_t>;
        static_assert(std::numeric_limits<T>::is_iec559 && sizeof(T) == sizeof(Bits));
        const Bits sign = Bits(s) << (sizeof(Bits) * 8 - 1);
        return {std::bit_cast<T>(std::bit_cast<Bits>(a.x) ^ sign), std::bit_cast<T>(std::bit_cast<Bits>(a.y) ^ sign)};
    }

    template <typename T>
    forcedinline vec2<T> vec2_change_sign_wide(BoolType<T> s, const vec2<T>& a) noexcept
    {
        using Wide = vec2_wide_component_t<T>;
        const Wide value = std::bit_cast<Wide>(a);
        return vec2_from_wide_components<T>(select(BoolType<Wide>(s, s), -value, value));
    }

    template <typename T, typename Compare>
    forcedinline vec2<T> vec2_scalar_numeric_compare(const vec2<T>& a, const vec2<T>& b, Compare compare) noexcept
    {
        const auto x = vec2_pack_scalar_coordinates(a);
        const auto y = vec2_pack_scalar_coordinates(b);
        using Packed = decltype(vec2_pack_scalar_coordinates(a));
        return vec2_unpack_scalar_coordinates<T>(select(compare(x, y), Packed(1), Packed(0)));
    }

    template <typename T, typename Compare>
    forcedinline vec2<T> vec2_wide_numeric_compare(const vec2<T>& a, const vec2<T>& b, Compare compare) noexcept
    {
        using Wide = vec2_wide_component_t<T>;
        return vec2_from_wide_components<T>(select(compare(std::bit_cast<Wide>(a), std::bit_cast<Wide>(b)), Wide(1), Wide(0)));
    }

    template <typename T>
    forcedinline vec2<T> vec2_sign_wide(const vec2<T>& a) noexcept
    {
        using Wide = vec2_wide_component_t<T>;
        return vec2_from_wide_components<T>(select(std::bit_cast<Wide>(a) < Wide(0), Wide(-1), Wide(1)));
    }

    template <typename T>
    forcedinline vec2<T> vec2_wide_swap(const vec2<T>& value) noexcept
    {
        using Wide = vec2_wide_component_t<T>;
        const Wide wide = std::bit_cast<Wide>(value);
        Wide swapped;
        if constexpr (std::is_same_v<T, float4>)
            swapped = permute8<4, 5, 6, 7, 0, 1, 2, 3>(wide);
        else
            swapped = permute4<2, 3, 0, 1>(wide);
        vec2<T> result;
        vec2_store_wide_components(result, swapped);
        return result;
    }

    // Extract the same lane from each native four-float component without
    // materializing all lanes in separate temporary arrays.
    template <typename T>
    forcedinline vec2<Scalar_t<T>> vec2_extract_float4(const vec2<T>& value, int index) noexcept
    {
        if constexpr (INSTRSET >= 7)
        {
            const Vec4i indices(index);
            return {lookup4(indices, value.x).extract(0), lookup4(indices, value.y).extract(0)};
        }
        else
        {
            // Constant VCL lane indices allow the compiler to select directly
            // from the original component storage when the point is in memory.
            if (index == 0) return {value.x.extract(0), value.y.extract(0)};
            if (index == 1) return {value.x.extract(1), value.y.extract(1)};
            if (index == 2) return {value.x.extract(2), value.y.extract(2)};
            return {value.x.extract(3), value.y.extract(3)};
        }
    }

    template <typename T>
    forcedinline Scalar_t<T> vec2_extract_selected_half(const T& value, int index) noexcept
    {
        if constexpr (T::size() == 4)
        {
            Scalar_t<T> values[T::size()];
            value.store(values);
            return values[index];
        }
        else
        {
            // Choose the relevant half before extraction, including when lane
            // indices are unpredictable over a large batch.
            constexpr int half = T::size() / 2;
            using H = decltype(value.get_low());
            const auto selected = select(BoolType<H>(index >= half), value.get_high(), value.get_low());
            return vec2_extract_selected_half(selected, index & (half - 1));
        }
    }

    template <typename T>
    inline constexpr bool vec2_native_wide_double_v = INSTRSET >= 8 && std::is_same_v<T, double2>;

    template <typename T, typename Operation, typename... B>
    forcedinline vec2<T> vec2_transcendental(const vec2<T>& a, Operation operation, const B&... b) noexcept
    {
        if constexpr (component_emulated_double_rounding_v<T>)
            return {component_scalar_transcendental(a.x, operation, b.x...),
                    component_scalar_transcendental(a.y, operation, b.y...)};
        else if constexpr (vec2_native_wide_double_v<T>)
        {
            // Fill one native four-lane vector with both coordinates.
            const double4 result = operation(double4(a.x, a.y), double4(b.x, b.y)...);
            return {result.get_low(), result.get_high()};
        }
        else
            return {operation(a.x, b.x...), operation(a.y, b.y...)};
    }

    template <rounding_direction Direction, typename T>
    forcedinline vec2<T> vec2_rounding(const vec2<T>& a) noexcept
    {
        if constexpr (component_emulated_double_rounding_v<T>)
        {
            // SSE2 can convert to int32 without emulating floating-point rounding.
            // The scalar fallback preserves the full double range.
            if constexpr (std::is_same_v<T, double2>)
                return {component_guarded_round_int32<Direction>(a.x), component_guarded_round_int32<Direction>(a.y)};
            else
            {
                const T limit(2147483648.0);
                if (horizontal_and((abs(a.x) < limit) & (abs(a.y) < limit)))
                    return {component_round_int32<Direction>(a.x), component_round_int32<Direction>(a.y)};
                return {component_scalar_rounding<Direction>(a.x), component_scalar_rounding<Direction>(a.y)};
            }
        }
        else
        {
            const double4 coordinates(a.x, a.y);
            double4 rounded;
            if constexpr (Direction == rounding_direction::down)
                rounded = floor(coordinates);
            else if constexpr (Direction == rounding_direction::up)
                rounded = ceil(coordinates);
            else
                rounded = truncate(coordinates);
            return {rounded.get_low(), rounded.get_high()};
        }
    }
} // namespace dex::detail
#endif // GFXMATH_VEC2


#if defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
namespace dex::detail
{
    template <typename T>
    inline constexpr bool vec3_scalar_transcendental_v = INSTRSET < 5 &&
        (std::is_same_v<T, double2> || std::is_same_v<T, double4> || std::is_same_v<T, double8>);

    template <typename T>
    inline constexpr bool vec3_native_wide_double_v = INSTRSET >= 8 && std::is_same_v<T, double2>;

    template <bool WideTail, typename T, vec3_layout Layout, typename Operation, typename... B>
    forcedinline vec3<T, Layout> vec3_transcendental(const vec3<T, Layout>& a, Operation operation,
                                                   const B&... b) noexcept
    {
        if constexpr (vec3_scalar_transcendental_v<T>)
            return {component_scalar_transcendental(a.x, operation, b.x...),
                    component_scalar_transcendental(a.y, operation, b.y...),
                    component_scalar_transcendental(a.z, operation, b.z...)};
        else
        {
            // Share the native four-double computation across X and Y.
            const double4 xy = operation(double4(a.x, a.y), double4(b.x, b.y)...);
            if constexpr (WideTail)
            {
                // Power is faster with a native wide tail. Duplicate Z to preserve its domain.
                const double4 z = operation(double4(a.z, a.z), double4(b.z, b.z)...);
                return {xy.get_low(), xy.get_high(), z.get_low()};
            }
            else
                return {xy.get_low(), xy.get_high(), operation(a.z, b.z...)};
        }
    }

    template <typename T>
    inline constexpr bool vec3_native_wide_float_v = INSTRSET >= 8 && std::is_same_v<T, float4>;

    // Computed emulated components already have their native halves assembled.
    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_computed_components(const T& x, const T& y, const T& z) noexcept
    {
        vec3<T, Layout> result;
        result.x = x;
        result.y = y;
        result.z = z;
        return result;
    }

    template <rounding_direction Direction, typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_rounding(const vec3<T, Layout>& a) noexcept
    {
        if constexpr (component_emulated_double_rounding_v<T>)
        {
            // A shared range check amortizes the guard for the widest floor/ceil
            // batches. Per-coordinate checks are faster for the other cases.
            if constexpr (std::is_same_v<T, double8> && Direction != rounding_direction::toward_zero)
            {
                const T limit(2147483648.0);
                if (horizontal_and((abs(a.x) < limit) & (abs(a.y) < limit) & (abs(a.z) < limit)))
                    return vec3_computed_components<T, Layout>(component_round_int32<Direction>(a.x),
                        component_round_int32<Direction>(a.y), component_round_int32<Direction>(a.z));
                return vec3_computed_components<T, Layout>(component_scalar_rounding<Direction>(a.x),
                    component_scalar_rounding<Direction>(a.y), component_scalar_rounding<Direction>(a.z));
            }
            else
                return vec3_computed_components<T, Layout>(component_guarded_round_int32<Direction>(a.x),
                    component_guarded_round_int32<Direction>(a.y), component_guarded_round_int32<Direction>(a.z));
        }
        else
        {
            // Use one native wide operation for X and Y, preserving the coordinate layout.
            using Wide = Vector_t<Scalar_t<T>, 2 * elements_v<T>>;
            const Wide xy = component_native_rounding<Direction>(Wide(a.x, a.y));
            if constexpr (std::is_same_v<T, double2>)
            {
                const Wide z = component_native_rounding<Direction>(Wide(a.z, a.z));
                return {xy.get_low(), xy.get_high(), z.get_low()};
            }
            else
                return {xy.get_low(), xy.get_high(), component_native_rounding<Direction>(a.z)};
        }
    }

    template <typename T>
    inline constexpr bool vec3_native_narrow_v = INSTRSET >= 8 &&
        (std::is_same_v<T, float4> || std::is_same_v<T, double2>);

    template <typename T, vec3_layout Layout>
    forcedinline void vec3_check_coordinate_storage() noexcept
    {
        using D = vec3<T, Layout>;
        static_assert(std::is_standard_layout_v<D> && std::is_trivially_copyable_v<T>);
        static_assert(offsetof(D, x) == 0 && offsetof(D, y) == sizeof(T) && offsetof(D, z) == 2 * sizeof(T));
        static_assert(sizeof(D) >= 3 * sizeof(T));
    }

    // Only the three active coordinate objects participate in ordinary transfers.
    // memmove also handles a transfer that aliases the existing XYZ storage.
    template <typename T, vec3_layout Layout>
    forcedinline void vec3_load_coordinates(vec3<T, Layout>& value, const T* source) noexcept
    {
        vec3_check_coordinate_storage<T, Layout>();
        std::memmove(static_cast<void*>(&value), source, 3 * sizeof(T));
    }

    template <typename T, vec3_layout Layout>
    forcedinline void vec3_store_coordinates(const vec3<T, Layout>& value, T* destination) noexcept
    {
        vec3_check_coordinate_storage<T, Layout>();
        std::memmove(destination, static_cast<const void*>(&value), 3 * sizeof(T));
    }

    template <typename T, vec3_layout Layout>
    forcedinline void vec3_store_pair(vec3<T, Layout>& value, T x, T y, T z) noexcept
    {
        vec3_check_coordinate_storage<T, Layout>();
        using Wide = Vector_t<Scalar_t<T>, 2 * elements_v<T>>;
        static_assert(sizeof(Wide) == 2 * sizeof(T));
        const Wide xy(x, y);
        std::memcpy(static_cast<void*>(&value), &xy, sizeof(xy));
        value.z = z;
    }

    template <typename T, vec3_layout Layout>
    forcedinline void vec3_store_pair(const vec3<T, Layout>& value, T* destination) noexcept
    {
        using Wide = Vector_t<Scalar_t<T>, 2 * elements_v<T>>;
        static_assert(sizeof(Wide) == 2 * sizeof(T));
        const Wide xy(value.x, value.y);
        std::memcpy(destination, &xy, sizeof(xy));
        destination[2] = value.z;
    }

    // Scalar broadcasts expose all independent lanes to the caller's loop vectorizer.
    template <typename T, vec3_layout Layout>
    forcedinline void vec3_store_point_broadcast(vec3<T, Layout>& value,
                                                Scalar_t<T> x, Scalar_t<T> y, Scalar_t<T> z) noexcept
    {
        vec3_check_coordinate_storage<T, Layout>();
        using Scalar = Scalar_t<T>;
        constexpr std::size_t lanes = elements_v<T>;
        std::array<Scalar, 3 * lanes> coordinates;
        static_assert(sizeof(coordinates) == sizeof(value) && std::is_trivially_copyable_v<vec3<T, Layout>>);
        for (std::size_t i = 0; i < lanes; ++i)
        {
            coordinates[i] = x;
            coordinates[i + lanes] = y;
            coordinates[i + 2 * lanes] = z;
        }
        std::memcpy(static_cast<void*>(&value), coordinates.data(), sizeof(coordinates));
    }

    template <typename T, vec3_layout Layout>
    inline constexpr bool vec3_spatial_divide_v =
        (INSTRSET >= 8 && Layout == vec3_layout::legacy && std::is_same_v<T, double>) ||
        (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, float>);

    template <typename T, vec3_layout Layout>
    forcedinline Vector_t<T, 4> vec3_geometry_spatial(const vec3<T, Layout>& value) noexcept
    {
        using V = Vector_t<T, 4>;
        if constexpr (Layout == vec3_layout::padded)
            return permute4<0, 1, 2, -1>(std::bit_cast<V>(value));
        else
            return V(value.x, value.y, value.z, T(0));
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_geometry_result(Vector_t<T, 4> value) noexcept
    {
        if constexpr (Layout == vec3_layout::padded)
            return std::bit_cast<vec3<T, Layout>>(value);
        else
            return {value.extract(0), value.extract(1), value.extract(2)};
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_spatial_divide(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        using V = Vector_t<T, 4>;
        // The fourth coordinate is inactive. A denominator of one keeps it
        // zero without introducing a spurious division by zero.
        V denominator(b.x, b.y, b.z, T(1));
        if constexpr (Layout == vec3_layout::padded)
        {
            denominator = vec3_geometry_spatial(b);
            denominator.insert(3, T(1));
        }
        return vec3_geometry_result<T, Layout>(vec3_geometry_spatial(a) / denominator);
    }

    template <typename T>
    using vec3_geometry_wide_t = Vector_t<Scalar_t<T>, 2 * elements_v<T>>;

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_geometry_from_pair(vec3_geometry_wide_t<T> xy, T z) noexcept
    {
        vec3_check_coordinate_storage<T, Layout>();
        static_assert(sizeof(xy) == 2 * sizeof(T));
        vec3<T, Layout> result;
        std::memcpy(static_cast<void*>(&result), &xy, sizeof(xy));
        result.z = z;
        return result;
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_wide_divide(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        using W = vec3_geometry_wide_t<T>;
        return vec3_geometry_from_pair<T, Layout>(W(a.x, a.y) / W(b.x, b.y), a.z / b.z);
    }

    template <typename T>
    inline constexpr bool vec3_flat_divide_v = std::is_same_v<T, double2> ||
        (INSTRSET < 5 && std::is_same_v<T, double4>);

    // Contiguous component lanes let the compiler vectorize across whole records,
    // including the native AVX2 double2 vector divisor case.
    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_flat_divide(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        using D = vec3<T, Layout>;
        using S = Scalar_t<T>;
        constexpr int count = 3 * elements_v<T>;
        using A = std::array<S, count>;
        static_assert(std::is_trivially_copyable_v<D> && sizeof(D) == sizeof(A));
        const auto numerator = std::bit_cast<A>(a);
        const auto denominator = std::bit_cast<A>(b);
        A result;
        for (int i = 0; i < count; ++i)
            result[i] = numerator[i] / denominator[i];
        return std::bit_cast<D>(result);
    }

    // Keep the original squared-length order, epsilon and exact coordinate
    // division. Scalar lane arrays expose independent norms to auto-vectorization.
    template <bool ZeroFallback, typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_flat_normalized(const vec3<T, Layout>& a) noexcept
    {
        using D = vec3<T, Layout>;
        using S = Scalar_t<T>;
        constexpr int lanes = elements_v<T>;
        using A = std::array<S, 3 * lanes>;
        static_assert(std::is_trivially_copyable_v<D> && sizeof(D) == sizeof(A));
        const auto values = std::bit_cast<A>(a);
        A result;
        for (int i = 0; i < lanes; ++i)
        {
            const S x = values[i], y = values[i + lanes], z = values[i + 2 * lanes];
            const S length = std::sqrt((x * x + y * y) + z * z);
            const S denominator = ZeroFallback ? (length == S(0) ? Epsilon<S> : length) : length + Epsilon<S>;
            result[i] = x / denominator;
            result[i + lanes] = y / denominator;
            result[i + 2 * lanes] = z / denominator;
        }
        return std::bit_cast<D>(result);
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_wide_left_divide(T a, const vec3<T, Layout>& b) noexcept
    {
        using W = vec3_geometry_wide_t<T>;
        const T fallback = T(1) / std::numeric_limits<Scalar_t<T>>::epsilon();
        if constexpr (std::is_same_v<T, double2>)
        {
            vec3_check_coordinate_storage<T, Layout>();
            static_assert(sizeof(W) == 2 * sizeof(T));
            const W denominator(b.y, b.z);
            const W yz = select(denominator != W(0), W(a, a) / denominator, W(fallback, fallback));
            vec3<T, Layout> result;
            result.x = select(b.x != T(0), a / b.x, fallback);
            std::memcpy(reinterpret_cast<char*>(&result) + sizeof(T), &yz, sizeof(yz));
            return result;
        }
        else
        {
            const W denominator(b.x, b.y);
            return vec3_geometry_from_pair<T, Layout>(
                select(denominator != W(0), W(a, a) / denominator, W(fallback, fallback)),
                select(b.z != T(0), a / b.z, fallback));
        }
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_wide_sqrt(const vec3<T, Layout>& a) noexcept
    {
        using W = vec3_geometry_wide_t<T>;
        return vec3_geometry_from_pair<T, Layout>(sqrt(W(a.x, a.y)), sqrt(a.z));
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_scalar_sqrt(const vec3<T, Layout>& a) noexcept
    {
        using std::sqrt;
        if constexpr (std::is_same_v<T, double>)
            return vec3_geometry_result<T, Layout>(sqrt(vec3_geometry_spatial(a)));
        else
        {
            // Computing X separately retains the scalar dependent path while
            // Y and Z share one packed operation in an independent batch.
            const auto yz = sqrt(float4(a.y, a.z, 0, 0));
            return {sqrt(a.x), yz.extract(0), yz.extract(1)};
        }
    }

    template <typename T, vec3_layout Layout>
    inline constexpr bool vec3_scalar_dot_v =
        INSTRSET < 5 && (Layout == vec3_layout::padded ||
                         (Layout == vec3_layout::packed && std::is_same_v<T, double>));

    template <typename T>
    forcedinline auto vec3_scalar_xy(T x, T y) noexcept
    {
        if constexpr (std::is_same_v<T, double>)
            return double2(x, y);
        else
            return float4(x, y, 0, 0);
    }

    template <typename T, vec3_layout Layout>
    forcedinline T vec3_scalar_dot(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        if constexpr (Layout == vec3_layout::padded)
        {
            const auto products = vec3_geometry_spatial(a) * vec3_geometry_spatial(b);
            return (products.extract(0) + products.extract(1)) + products.extract(2);
        }
        else
        {
            const auto xy = vec3_scalar_xy(a.x, a.y) * vec3_scalar_xy(b.x, b.y);
            return (xy.extract(0) + xy.extract(1)) + a.z * b.z;
        }
    }

    template <typename T, vec3_layout Layout>
    inline constexpr bool vec3_tail_distance_squared_v =
        (INSTRSET < 5 && std::is_same_v<T, float> && Layout != vec3_layout::padded) ||
        (INSTRSET >= 8 && std::is_same_v<T, float> && Layout != vec3_layout::packed) ||
        (INSTRSET < 5 && std::is_same_v<T, double> && Layout != vec3_layout::legacy) ||
        (INSTRSET >= 8 && std::is_same_v<T, double> && Layout == vec3_layout::padded);

    template <typename T, vec3_layout Layout>
    forcedinline T vec3_scalar_distance_squared(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        if constexpr (vec3_tail_distance_squared_v<T, Layout>)
        {
            const auto yz = vec3_scalar_xy(a.y, a.z) - vec3_scalar_xy(b.y, b.z);
            const auto squares = yz * yz;
            const T x = a.x - b.x;
            return (x * x + squares.extract(0)) + squares.extract(1);
        }
        else
        {
            const auto xy = vec3_scalar_xy(a.x, a.y) - vec3_scalar_xy(b.x, b.y);
            const auto squares = xy * xy;
            const T z = a.z - b.z;
            return (squares.extract(0) + squares.extract(1)) + z * z;
        }
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_paired_cross(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        const auto yz = vec3_scalar_xy(a.z, a.x) * vec3_scalar_xy(b.x, b.y) -
                        vec3_scalar_xy(a.x, a.y) * vec3_scalar_xy(b.z, b.x);
        return {a.y * b.z - a.z * b.y, yz.extract(0), yz.extract(1)};
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_normalized_scalar_result(const vec3<T, Layout>& a, T denominator) noexcept
    {
        if constexpr (Layout == vec3_layout::padded && std::is_same_v<T, float>)
        {
            const std::array<T, 3> coordinates{a.x / denominator, a.y / denominator, a.z / denominator};
            vec3<T, Layout> result;
            std::memcpy(static_cast<void*>(&result), coordinates.data(), sizeof(coordinates));
            return result;
        }
        else
            return {a.x / denominator, a.y / denominator, a.z / denominator};
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_xyz_bytes(T x, T y, T z) noexcept
    {
        vec3_check_coordinate_storage<T, Layout>();
        const std::array<T, 3> coordinates{x, y, z};
        vec3<T, Layout> result;
        std::memcpy(static_cast<void*>(&result), coordinates.data(), sizeof(coordinates));
        return result;
    }

    // Work on the active spatial coordinates, then restore the reserved
    // scalar from the destination without evaluating it as a numeric value.
    template <typename T, typename Operation>
    forcedinline void vec3_padded_arithmetic_assign(vec3<T, vec3_layout::padded>& a, const vec3<T, vec3_layout::padded>& b, Operation operation) noexcept
    {
        using V = Vector_t<T, 4>;
        using D = vec3<T, vec3_layout::padded>;
        const V result = operation(vec3_geometry_spatial(a), vec3_geometry_spatial(b));
        const V original = std::bit_cast<V>(a);
        a = std::bit_cast<D>(blend4<4, 5, 6, 3>(original, result));
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_cross_coordinates(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        return vec3_xyz_bytes<T, Layout>(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_lane_cross(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        using D = vec3<T, Layout>;
        using S = Scalar_t<T>;
        constexpr int lanes = elements_v<T>;
        using A = std::array<S, 3 * lanes>;
        const auto av = std::bit_cast<A>(a), bv = std::bit_cast<A>(b);
        A result;
        for (int i = 0; i < lanes; ++i)
        {
            result[i] = av[i + lanes] * bv[i + 2 * lanes] - av[i + 2 * lanes] * bv[i + lanes];
            result[i + lanes] = av[i + 2 * lanes] * bv[i] - av[i] * bv[i + 2 * lanes];
            result[i + 2 * lanes] = av[i] * bv[i + lanes] - av[i + lanes] * bv[i];
        }
        return std::bit_cast<D>(result);
    }

    template <typename T, vec3_layout Layout>
    inline constexpr bool vec3_arithmetic_v =
        (INSTRSET < 5 && Layout == vec3_layout::padded && (std::is_same_v<T, float> || std::is_same_v<T, double>)) ||
        (INSTRSET >= 8 && std::is_same_v<T, float4>);

    template <typename T, vec3_layout Layout, typename Operation>
    forcedinline vec3<T, Layout> vec3_arithmetic(const vec3<T, Layout>& a, const vec3<T, Layout>& b, Operation operation) noexcept
    {
        if constexpr (INSTRSET >= 8 && std::is_same_v<T, float4>)
        {
            using W = vec3_geometry_wide_t<T>;
            return vec3_geometry_from_pair<T, Layout>(operation(W(a.x, a.y), W(b.x, b.y)), operation(a.z, b.z));
        }
        else if constexpr (std::is_same_v<T, double>)
        {
            const auto result = operation(vec3_geometry_spatial(a), vec3_geometry_spatial(b));
            return vec3_geometry_result<T, Layout>(permute4<0,1,2,-1>(result));
        }
        else
        {
            // Pair X and Y and initialize the entire padded record.
            const auto xy = operation(vec3_scalar_xy(a.x, a.y), vec3_scalar_xy(b.x, b.y));
            return std::bit_cast<vec3<T, Layout>>(std::array<T,4>{xy.extract(0), xy.extract(1), operation(a.z, b.z), T(0)});
        }
    }

    template <typename T, vec3_layout Layout>
    inline constexpr bool vec3_arithmetic_assign_v = INSTRSET >= 8 && std::is_same_v<T, float4>;

    template <typename T, vec3_layout Layout, typename Operation>
    forcedinline void vec3_arithmetic_assign(vec3<T, Layout>& a, const vec3<T, Layout>& b, Operation operation) noexcept
    {
        const auto result = vec3_arithmetic(a, b, operation);
        // In-place operations update XYZ only, including when a and b alias.
        a.x = result.x;
        a.y = result.y;
        a.z = result.z;
    }

    template <typename T, vec3_layout Layout>
    inline constexpr bool vec3_spatial_reduction_v =
        INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, double>;

    template <typename T, vec3_layout Layout, typename Operation>
    forcedinline T vec3_spatial_reduction(const vec3<T, Layout>& a, Operation operation) noexcept
    {
        const auto v = vec3_geometry_spatial(a);
        return operation(operation(v.extract(0), v.extract(1)), v.extract(2));
    }

    template <typename T, vec3_layout Layout>
    struct Vec3Remainder<vec3<T, Layout>>
    {
        using D = vec3<T, Layout>;
        static constexpr bool use = std::is_floating_point_v<T> && vec3_arithmetic_v<T, Layout>;

        static forcedinline D mod(const D& a, const D& n) noexcept
        {
            using dex::trunc;
            const auto q = trunc(a / n);
            const D product(n.x * q.x, n.y * q.y, n.z * q.z);
            return {a.x - product.x, a.y - product.y, a.z - product.z};
        }
    };

    template <bool Absolute, typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_arithmetic_unary(const vec3<T, Layout>& a) noexcept
    {
        auto operation = [](auto x) {
            if constexpr (Absolute) { using std::abs; return abs(x); }
            else return -x;
        };
        if constexpr (INSTRSET >= 8 && std::is_same_v<T, float4>)
        {
            using W = vec3_geometry_wide_t<T>;
            return vec3_geometry_from_pair<T, Layout>(operation(W(a.x, a.y)), operation(a.z));
        }
        else if constexpr (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, double>)
            return vec3_geometry_result<T, Layout>(permute4<0,1,2,-1>(operation(vec3_geometry_spatial(a))));
        else if constexpr (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, float>)
        {
            static_assert(Absolute);
            // One bitwise operation clears XYZ sign bits and the reserved
            // scalar. Reading the padded record does not evaluate its value.
            using V = Vector_t<T,4>;
            constexpr T magnitude = std::bit_cast<T>(uint32_t(0x7fffffffu));
            return std::bit_cast<vec3<T, Layout>>(std::bit_cast<V>(a) & V(magnitude, magnitude, magnitude, T(0)));
        }
        else
        {
            using U = std::conditional_t<std::is_same_v<T, float>, uint32_t, uint64_t>;
            static_assert(Absolute && std::numeric_limits<T>::is_iec559 && sizeof(T) == sizeof(U));
            constexpr U magnitude = std::numeric_limits<U>::max() >> 1;
            auto clear_sign = [](T x) { return std::bit_cast<T>(std::bit_cast<U>(x) & magnitude); };
            return vec3_xyz_bytes<T, Layout>(clear_sign(a.x), clear_sign(a.y), clear_sign(a.z));
        }
    }

    template <bool Minimum, typename T>
    constexpr forcedinline T vec3_component_extreme(T a, T b) noexcept
    {
        if constexpr (Minimum)
            return min(a, b);
        else
            return max(a, b);
    }

    // VCL native min/max choose the second operand for equal or unordered
    // inputs. Reversing the scalar argument order preserves std::min/max's
    // first-operand behavior, including signed zeros and NaN payloads.
    template <bool Minimum, typename V>
    forcedinline V vec3_scalar_extreme(V a, V b) noexcept
    {
        if constexpr (Minimum)
            return min(b, a);
        else
            return max(b, a);
    }

    template <typename T, vec3_layout Layout>
    inline constexpr bool vec3_minmax_optimized_v =
        (std::is_same_v<T, float> && (INSTRSET < 8 || Layout == vec3_layout::legacy)) ||
        (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, double>) ||
        (INSTRSET >= 8 && std::is_same_v<T, float4>);

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_comparison_components(T x, T y, T z) noexcept
    {
        if constexpr (Layout == vec3_layout::padded)
            return std::bit_cast<vec3<T, Layout>>(std::array<T, 4>{x, y, z, T(0)});
        else
            return vec3_xyz_bytes<T, Layout>(x, y, z);
    }

    template <typename T, vec3_layout Layout, typename V>
    forcedinline vec3<T, Layout> vec3_tail_result(T x, V yz) noexcept
    {
        vec3_check_coordinate_storage<T, Layout>();
        static_assert(std::is_trivially_copyable_v<V> && sizeof(V) >= 2 * sizeof(T));
        vec3<T, Layout> result;
        result.x = x;
        std::memcpy(reinterpret_cast<char*>(&result) + sizeof(T), &yz, 2 * sizeof(T));
        return result;
    }

    template <typename T, vec3_layout Layout>
    forcedinline Vector_t<T, 4> vec3_bounded_spatial(const vec3<T, Layout>& a) noexcept
    {
        vec3_check_coordinate_storage<T, Layout>();
        using V = Vector_t<T, 4>;
        static_assert(std::is_trivially_copyable_v<V> && sizeof(V) == 4 * sizeof(T));
        V value(T(0));
        std::memcpy(static_cast<void*>(&value), static_cast<const void*>(&a), 3 * sizeof(T));
        return value;
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_bounded_result(Vector_t<T, 4> value) noexcept
    {
        vec3_check_coordinate_storage<T, Layout>();
        static_assert(std::is_trivially_copyable_v<Vector_t<T, 4>>);
        vec3<T, Layout> result;
        std::memcpy(static_cast<void*>(&result), &value, 3 * sizeof(T));
        return result;
    }

    // Keep X available for a dependent scalar call. Round Y/Z together and
    // assemble one padded result, avoiding cross-point coordinate shuffles.
    template <rounding_direction Direction, typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_round_padded_float(const vec3<T, Layout>& a) noexcept
    {
        using V = Vector_t<T, 4>;
        const V yz = component_native_rounding<Direction>(V(a.y, a.z, T(0), T(0)));
        T rounded_x;
        if constexpr (Direction == rounding_direction::down)
            rounded_x = std::floor(a.x);
        else
            rounded_x = std::ceil(a.x);
        const V x(rounded_x, T(0), T(0), T(0));
        return vec3_geometry_result<T, Layout>(blend4<4, 0, 1, 2>(yz, x));
    }

    template <bool Minimum, typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_extreme_scalar_spatial_x(const vec3<T, Layout>& a, T b) noexcept
    {
        using V = Vector_t<T, 4>;
        auto result = vec3_geometry_result<T, Layout>(vec3_scalar_extreme<Minimum>(vec3_geometry_spatial(a), V(b, b, b, T(0))));
        result.x = vec3_component_extreme<Minimum>(a.x, b);
        return result;
    }

    template <bool Minimum, typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_extreme_scalar_components(const vec3<T, Layout>& a, T b) noexcept
    {
        return vec3_comparison_components<T, Layout>(vec3_component_extreme<Minimum>(a.x, b),
                                                     vec3_component_extreme<Minimum>(a.y, b),
                                                     vec3_component_extreme<Minimum>(a.z, b));
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_saturate_yz_bytes(const vec3<T, Layout>& a) noexcept
    {
        const auto yz = vec3_scalar_xy(a.y, a.z);
        using V = std::remove_cvref_t<decltype(yz)>;
        const auto clamped = max(min(yz, V(1)), V(0));
        return vec3_tail_result<T, Layout>(saturate(a.x), clamped);
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_saturate_spatial_x(const vec3<T, Layout>& a) noexcept
    {
        using V = Vector_t<T, 4>;
        const V v = vec3_geometry_spatial(a);
        auto result = vec3_geometry_result<T, Layout>(max(min(v, V(1)), V(0)));
        result.x = saturate(a.x);
        return result;
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_sign_coordinates_yz(const vec3<T, Layout>& a) noexcept
    {
        const auto yz = vec3_scalar_xy(a.y, a.z);
        using V = std::remove_cvref_t<decltype(yz)>;
        const auto result = sign_combine(V(1), min(yz, V(0)));
        const T x = std::copysign(T(1), std::min(T(0), a.x));
        return vec3_comparison_components<T, Layout>(x, result.extract(0), result.extract(1));
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_sign_coordinates_bounded(const vec3<T, Layout>& a) noexcept
    {
        using V = Vector_t<T, 4>;
        const V v = vec3_bounded_spatial(a);
        return vec3_geometry_result<T, Layout>(sign_combine(V(T(1), T(1), T(1), T(0)), min(v, V(0))));
    }

    template <typename T, vec3_layout Layout>
    forcedinline bool vec3_greater_coordinates_spatial(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        auto mask = vec3_geometry_spatial(a) > vec3_geometry_spatial(b);
        mask.insert(3, true);
        return horizontal_and(mask);
    }

    template <typename T, vec3_layout Layout>
    forcedinline bool vec3_greater_coordinates_bounded(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        auto mask = vec3_bounded_spatial(a) > vec3_bounded_spatial(b);
        mask.insert(3, true);
        return horizontal_and(mask);
    }

    template <bool Minimum, typename T, vec3_layout Layout, vec3_layout Other>
    forcedinline vec3<T, Layout> vec3_minmax(const vec3<T, Layout>& a, const vec3<T, Other>& b) noexcept
    {
        if constexpr (INSTRSET >= 8 && std::is_same_v<T, float4>)
        {
            using W = vec3_geometry_wide_t<T>;
            return vec3_geometry_from_pair<T, Layout>(vec3_component_extreme<Minimum>(W(a.x, a.y), W(b.x, b.y)),
                                                       vec3_component_extreme<Minimum>(a.z, b.z));
        }
        else if constexpr (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, double>)
            return vec3_geometry_result<T, Layout>(vec3_scalar_extreme<Minimum>(vec3_geometry_spatial(a), vec3_geometry_spatial(b)));
        else if constexpr (std::is_same_v<T, float> && !(INSTRSET < 5 && Layout == vec3_layout::padded))
        {
            const auto yz = vec3_scalar_extreme<Minimum>(vec3_scalar_xy(a.y, a.z), vec3_scalar_xy(b.y, b.z));
            return {vec3_component_extreme<Minimum>(a.x, b.x), yz.extract(0), yz.extract(1)};
        }
        else if constexpr (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, float>)
            return vec3_computed_components<T, Layout>(vec3_component_extreme<Minimum>(a.x,b.x),
                                                       vec3_component_extreme<Minimum>(a.y,b.y),
                                                       vec3_component_extreme<Minimum>(a.z,b.z));
        else
            return {vec3_component_extreme<Minimum>(a.x,b.x), vec3_component_extreme<Minimum>(a.y,b.y),
                    vec3_component_extreme<Minimum>(a.z,b.z)};
    }

    template <typename T, vec3_layout Layout>
    inline constexpr bool vec3_numeric_compare_v =
        (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_same_v<T, float>) ||
        (INSTRSET >= 8 && (std::is_same_v<T, float> || std::is_same_v<T, float4> ||
                           (Layout == vec3_layout::padded && std::is_same_v<T, double>)));

    template <typename T, vec3_layout Layout, typename Compare>
    forcedinline vec3<T, Layout> vec3_numeric_compare(const vec3<T, Layout>& a, const vec3<T, Layout>& b, Compare compare) noexcept
    {
        if constexpr (std::is_same_v<T, float4>)
        {
            using W = vec3_geometry_wide_t<T>;
            return vec3_geometry_from_pair<T, Layout>(select(compare(W(a.x, a.y), W(b.x, b.y)), W(1), W(0)),
                                                       select(compare(a.z, b.z), T(1), T(0)));
        }
        else
        {
            using V = Vector_t<T, 4>;
            const V result = select(compare(vec3_geometry_spatial(a), vec3_geometry_spatial(b)), V(1), V(0));
            return vec3_geometry_result<T, Layout>(permute4<0,1,2,-1>(result));
        }
    }

    template <typename T, vec3_layout Layout, typename Compare>
    forcedinline bool vec3_packed_predicate(const vec3<T, Layout>& a, const vec3<T, Layout>& b, Compare compare) noexcept
    {
        using V = Vector_t<T, 4>;
        auto mask = compare(V(a.x,a.y,a.z,T(0)), V(b.x,b.y,b.z,T(0)));
        mask.insert(3,true);
        return horizontal_and(mask);
    }

    template <typename T>
    forcedinline T vec3_scalar_sign(T x) noexcept
    {
        if constexpr (INSTRSET < 5)
            return std::copysign(T(1), std::min(T(0), x));
        else
            return x < T(0) ? T(-1) : T(1);
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_scalar_sign_point(const vec3<T, Layout>& a) noexcept
    {
        if constexpr (INSTRSET < 5 && std::is_same_v<T, double> && Layout != vec3_layout::legacy)
        {
            using V = Vector_t<T, 4>;
            const auto v = vec3_geometry_spatial(a);
            const auto result = sign_combine(V(1), min(v, V(0)));
            return vec3_geometry_result<T, Layout>(permute4<0,1,2,-1>(result));
        }
        else if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
            return vec3_xyz_bytes<T, Layout>(vec3_scalar_sign(a.x), vec3_scalar_sign(a.y), vec3_scalar_sign(a.z));
        else
        {
            const auto yz = vec3_scalar_xy(a.y, a.z);
            using V = std::remove_cvref_t<decltype(yz)>;
            const auto signs = select(yz < V(0), V(-1), V(1));
            return {vec3_scalar_sign(a.x), signs.extract(0), signs.extract(1)};
        }
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_wide_sign(const vec3<T, Layout>& a) noexcept
    {
        using W = vec3_geometry_wide_t<T>;
        const W xy(a.x,a.y);
        return vec3_geometry_from_pair<T, Layout>(select(xy < W(0), W(-1), W(1)), select(a.z < T(0), T(-1), T(1)));
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_scalar_change_sign(bool mask,const vec3<T, Layout>& a) noexcept
    {
        using B = std::conditional_t<std::is_same_v<T,float>,uint32_t,uint64_t>;
        static_assert(std::numeric_limits<T>::is_iec559 && sizeof(T)==sizeof(B));
        const B sign = B(mask) << (sizeof(B)*8-1);
        return vec3_computed_components<T, Layout>(std::bit_cast<T>(std::bit_cast<B>(a.x)^sign),
                                                     std::bit_cast<T>(std::bit_cast<B>(a.y)^sign),
                                                     std::bit_cast<T>(std::bit_cast<B>(a.z)^sign));
    }

    template <typename T, vec3_layout Layout>
    forcedinline vec3<T, Layout> vec3_wide_change_sign(BoolType<T> mask,const vec3<T, Layout>& a) noexcept
    {
        using W = vec3_geometry_wide_t<T>;
        const W xy(a.x,a.y);
        return vec3_geometry_from_pair<T, Layout>(select(BoolType<W>(mask,mask),-xy,xy),select(mask,-a.z,a.z));
    }

    template <typename T, vec3_layout Layout, vec3_layout Other>
    forcedinline vec3<T, Layout> vec3_scalar_step(const vec3<T, Layout>& a,const vec3<T, Other>& b) noexcept
    {
        if constexpr ((Layout == vec3_layout::padded && (std::is_same_v<T,float> || INSTRSET < 5)) ||
                      (INSTRSET >= 8 && Layout == vec3_layout::packed && std::is_same_v<T,double>))
        {
            using V = Vector_t<T,4>;
            const auto result = select(vec3_geometry_spatial(b) >= vec3_geometry_spatial(a), V(1), V(0));
            return vec3_geometry_result<T,Layout>(permute4<0,1,2,-1>(result));
        }
        else if constexpr (std::is_same_v<T,float>)
        {
            const auto yz = select(vec3_scalar_xy(b.y,b.z)>=vec3_scalar_xy(a.y,a.z),float4(1),float4(0));
            return {T(b.x>=a.x),yz.extract(0),yz.extract(1)};
        }
        else
            return vec3_xyz_bytes<T,Layout>(T(b.x>=a.x),T(b.y>=a.y),T(b.z>=a.z));
    }

    template <bool Mix,typename V>
    forcedinline V vec3_blend_component(V a,V b,V weight) noexcept
    {
        if constexpr (Mix)
            return b*weight+a*(V(1)-weight);
        else
            return a+weight*(b-a);
    }

    template <bool Mix, typename T, vec3_layout Layout, typename L>
    forcedinline vec3<T, Layout> vec3_native_blend_coordinates_components(const vec3<T, Layout>& a, const vec3<T, Layout>& b, const L& weight) noexcept
    {
        if constexpr (std::is_same_v<L, vec3<T, Layout>>)
            return vec3_computed_components<T, Layout>(vec3_blend_component<Mix>(a.x, b.x, weight.x),
                                                       vec3_blend_component<Mix>(a.y, b.y, weight.y),
                                                       vec3_blend_component<Mix>(a.z, b.z, weight.z));
        else
        {
            const T t(weight);
            return vec3_computed_components<T, Layout>(vec3_blend_component<Mix>(a.x, b.x, t),
                                                       vec3_blend_component<Mix>(a.y, b.y, t),
                                                       vec3_blend_component<Mix>(a.z, b.z, t));
        }
    }

    template <bool Mix, typename T, vec3_layout Layout, typename L>
    forcedinline vec3<T, Layout> vec3_blend_coordinates_spatial_x(const vec3<T, Layout>& a, const vec3<T, Layout>& b, const L& weight) noexcept
    {
        using V = Vector_t<T, 4>;
        const V av = vec3_geometry_spatial(a), bv = vec3_geometry_spatial(b);
        V t;
        if constexpr (std::is_same_v<L, vec3<T, Layout>>)
            t = vec3_geometry_spatial(weight);
        else
            t = V(weight, weight, weight, T(0));
        auto result = vec3_geometry_result<T, Layout>(permute4<0, 1, 2, -1>(vec3_blend_component<Mix>(av, bv, t)));
        if constexpr (std::is_same_v<L, vec3<T, Layout>>)
            result.x = vec3_blend_component<Mix>(a.x, b.x, weight.x);
        else
            result.x = vec3_blend_component<Mix>(a.x, b.x, weight);
        return result;
    }

    template <bool Mix, typename T, vec3_layout Layout, typename L>
    forcedinline vec3<T, Layout> vec3_blend_coordinates_yz(const vec3<T, Layout>& a, const vec3<T, Layout>& b, const L& weight) noexcept
    {
        const vec3<T, Layout> t(weight);
        const auto yz = vec3_blend_component<Mix>(vec3_scalar_xy(a.y, a.z), vec3_scalar_xy(b.y, b.z), vec3_scalar_xy(t.y, t.z));
        return vec3_comparison_components<T, Layout>(vec3_blend_component<Mix>(a.x, b.x, t.x), yz.extract(0), yz.extract(1));
    }

    template <bool Mix, typename T, vec3_layout Layout, typename L>
    forcedinline vec3<T, Layout> vec3_blend_coordinates_yz_bytes(const vec3<T, Layout>& a, const vec3<T, Layout>& b, const L& weight) noexcept
    {
        const vec3<T, Layout> t(weight);
        const auto yz = vec3_blend_component<Mix>(vec3_scalar_xy(a.y, a.z), vec3_scalar_xy(b.y, b.z), vec3_scalar_xy(t.y, t.z));
        return vec3_tail_result<T, Layout>(vec3_blend_component<Mix>(a.x, b.x, t.x), yz);
    }

    template <bool Mix, typename T, vec3_layout Layout, typename L>
    forcedinline vec3<T, Layout> vec3_blend_coordinates_bounded_bytes(const vec3<T, Layout>& a, const vec3<T, Layout>& b, const L& weight) noexcept
    {
        using V = Vector_t<T, 4>;
        const V av = vec3_bounded_spatial(a), bv = vec3_bounded_spatial(b);
        V t;
        if constexpr (std::is_same_v<L, vec3<T, Layout>>)
            t = vec3_bounded_spatial(weight);
        else
            t = V(weight, weight, weight, T(0));
        return vec3_bounded_result<T, Layout>(vec3_blend_component<Mix>(av, bv, t));
    }

    // Keep the generic lerp/mix signatures and exact expressions. For the
    // selected scalar layouts, expose Y/Z or the complete padded spatial value
    // to the compiler while preserving a scalar X dependency where necessary.
    template <typename T,vec3_layout Layout>
    struct Vec3Blend<vec3<T,Layout>>
    {
        using D = vec3<T, Layout>;

        template <typename L> static constexpr bool lerp_computed =
            INSTRSET < 5 && (std::is_same_v<T, double8> || std::is_same_v<T, float16>) && std::is_same_v<L, T>;

        template <typename L> static constexpr bool lerp_hybrid =
            std::is_same_v<T, float> && (std::is_same_v<L, D> || std::is_same_v<L, T>) && ((INSTRSET < 5 && Layout != vec3_layout::padded) || (INSTRSET >= 8 && (Layout == vec3_layout::packed || (Layout == vec3_layout::legacy && std::is_same_v<L, D>))));

        template <typename L> static constexpr bool lerp_head =
            std::is_same_v<T, double> && (std::is_same_v<L, D> || std::is_same_v<L, T>) && (Layout == vec3_layout::packed || (INSTRSET >= 8 && Layout == vec3_layout::padded && std::is_same_v<L, D>));

        template <typename L> static constexpr bool lerp_tailcopy =
            INSTRSET >= 8 && std::is_same_v<T, double> && Layout == vec3_layout::padded && std::is_same_v<L, T>;

        static constexpr bool mix_spatialcopy =
            std::is_same_v<T, float> && Layout == vec3_layout::padded;

        static constexpr bool mix_head =
            std::is_same_v<T, double> && (Layout == vec3_layout::packed || (INSTRSET >= 8 && Layout == vec3_layout::padded));

        static constexpr bool mix_tailcopy =
            INSTRSET < 5 && std::is_same_v<T, double> && Layout == vec3_layout::padded;

        template <typename L> static constexpr bool use_lerp =
            (lerp_computed<L>) ||
            (lerp_hybrid<L>) ||
            (lerp_head<L>) ||
            (lerp_tailcopy<L>) ||
            (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_floating_point_v<T> &&
             (std::is_same_v<L,D> || std::is_same_v<L,T>)) ||
            (INSTRSET >= 8 && Layout == vec3_layout::padded && std::is_same_v<T,float> && std::is_same_v<L,D>);
        static constexpr bool use_mix =
            (mix_spatialcopy) ||
            (mix_head) ||
            (mix_tailcopy) ||
            (INSTRSET < 5 && ((Layout == vec3_layout::padded && std::is_floating_point_v<T>) ||
             (Layout == vec3_layout::packed && std::is_same_v<T,float>)));

        template <typename L>
        static forcedinline D lerp(const D& a,const D& b,const L& weight) noexcept
        {
            if constexpr (lerp_computed<L>)
                return vec3_native_blend_coordinates_components<false>(a, b, weight);
            else if constexpr (lerp_hybrid<L>)
                return vec3_blend_coordinates_spatial_x<false>(a, b, weight);
            else if constexpr (lerp_head<L>)
                return vec3_blend_coordinates_yz<false>(a, b, weight);
            else if constexpr (lerp_tailcopy<L>)
                return vec3_blend_coordinates_yz_bytes<false>(a, b, weight);
            else
            {
                const D t(weight);
                if constexpr (std::is_same_v<T,double>)
                    return vec3_geometry_result<T,Layout>(permute4<0,1,2,-1>(vec3_blend_component<false>(
                        vec3_geometry_spatial(a),vec3_geometry_spatial(b),vec3_geometry_spatial(t))));
                else
                {
                    const auto yz=vec3_blend_component<false>(vec3_scalar_xy(a.y,a.z),vec3_scalar_xy(b.y,b.z),vec3_scalar_xy(t.y,t.z));
                    return {vec3_blend_component<false>(a.x,b.x,t.x),yz.extract(0),yz.extract(1)};
                }
            }
        }

        static forcedinline D mix(const D& a,const D& b,const D& t) noexcept
        {
            if constexpr (mix_spatialcopy)
                return vec3_blend_coordinates_bounded_bytes<true>(a, b, t);
            else if constexpr (mix_head)
                return vec3_blend_coordinates_yz<true>(a, b, t);
            else if constexpr (mix_tailcopy)
                return vec3_blend_coordinates_yz_bytes<true>(a, b, t);
            else if constexpr (std::is_same_v<T,double>)
                return vec3_computed_components<T,Layout>(vec3_blend_component<true>(a.x,b.x,t.x),
                                                            vec3_blend_component<true>(a.y,b.y,t.y),
                                                            vec3_blend_component<true>(a.z,b.z,t.z));
            else
            {
                const auto yz=vec3_blend_component<true>(vec3_scalar_xy(a.y,a.z),vec3_scalar_xy(b.y,b.z),vec3_scalar_xy(t.y,t.z));
                return {vec3_blend_component<true>(a.x,b.x,t.x),yz.extract(0),yz.extract(1)};
            }
        }
    };

    // Padded results have a real fourth scalar slot. Construction initializes it
    // to zero; ordinary load and store do not write that slot.
    template <typename T, typename V>
    forcedinline void vec3_store_padded_result(vec3<T, vec3_layout::padded>& value, V coordinates) noexcept
    {
        using D = vec3<T, vec3_layout::padded>;
        vec3_check_coordinate_storage<T, vec3_layout::padded>();
        static_assert(std::is_trivially_copyable_v<D> && sizeof(D) == sizeof(V));
        static_assert(offsetof(D, padding) == 3 * sizeof(T));
        const auto scalars = std::bit_cast<std::array<T, 4>>(coordinates);
        std::memcpy(static_cast<void*>(&value), scalars.data(), sizeof(scalars));
    }

    template <typename T>
    forcedinline void vec3_store_padded_result(vec3<T, vec3_layout::padded>& value,
                                              T x, T y, T z) noexcept
    {
        using V = Vector_t<T, 4>;
        vec3_store_padded_result(value, V(x, y, z, T(0)));
    }

    // Select the last argument for each coordinate, preserving the specified
    // overwrite order when the caller uses a coordinate index more than once.
    template <int Index, int A0, int... A, typename T, typename... Args>
    forcedinline const T& vec3_last_coordinate(const T& original, const T& a0, const Args&... args) noexcept
    {
        const T& selected = Index == A0 ? a0 : original;
        if constexpr (sizeof...(A) == 0)
            return selected;
        else
            return vec3_last_coordinate<Index, A...>(selected, args...);
    }

    template <int... A, typename T, vec3_layout Layout, typename... Args>
    forcedinline void vec3_set_emulated(vec3<T, Layout>& value, const Args&... args) noexcept
    {
        static_assert(((A >= 0 && A < 3) && ...));
        value = vec3<T, Layout>(vec3_last_coordinate<0, A...>(value.x, args...),
                                 vec3_last_coordinate<1, A...>(value.y, args...),
                                 vec3_last_coordinate<2, A...>(value.z, args...));
    }

    template <typename T, vec3_layout Layout, int... A>
    inline constexpr bool vec3_set_padded_blend_v =
        INSTRSET >= 8 && Layout == vec3_layout::padded &&
        (std::is_same_v<T, double> ||
         (std::is_same_v<T, float> &&
          (sizeof...(A) == 1 ||
           (sizeof...(A) == 2 && ((A == 2) && ...)) ||
           (sizeof...(A) == 3 &&
            !std::is_same_v<std::integer_sequence<int, A...>, std::integer_sequence<int, 0, 0, 1>> &&
            !std::is_same_v<std::integer_sequence<int, A...>, std::integer_sequence<int, 0, 1, 2>> &&
            !std::is_same_v<std::integer_sequence<int, A...>, std::integer_sequence<int, 1, 0, 1>>))));

    // Prepare the selected components together and preserve the reserved scalar.
    template <int... A, typename T, typename... Args>
    forcedinline void vec3_set_padded_full(vec3<T, vec3_layout::padded>& value, const Args&... args) noexcept
    {
        static_assert(((A >= 0 && A < 3) && ...));
        using D = vec3<T, vec3_layout::padded>;
        using V = Vector_t<T, 4>;
        constexpr int maskX = ((A == 0) || ...);
        constexpr int maskY = ((A == 1) || ...);
        constexpr int maskZ = ((A == 2) || ...);
        const V destination = std::bit_cast<V>(value);
        const V replacement(vec3_last_coordinate<0, A...>(T(0), args...),
                            vec3_last_coordinate<1, A...>(T(0), args...),
                            vec3_last_coordinate<2, A...>(T(0), args...), T(0));
        value = std::bit_cast<D>(blend4<maskX ? 4 : 0, maskY ? 5 : 1, maskZ ? 6 : 2, 3>(destination, replacement));
    }

    // Selected scalar setters let the compiler vectorize complete XYZ transfers.
    // The byte copy leaves any reserved padded coordinate intact.
    template <typename T, vec3_layout Layout, int... A>
    inline constexpr bool vec3_set_scalar_copy_v =
        (Layout == vec3_layout::packed && std::is_same_v<T, double> && ((A == 0) && ...)) ||
        (Layout == vec3_layout::packed && INSTRSET >= 8 && std::is_same_v<T, float> &&
            (sizeof...(A) == 1 || sizeof...(A) == 3) && (((A == 0) && ...) || ((A == 2) && ...))) ||
        (Layout == vec3_layout::padded && std::is_same_v<T, double> && ((A != 2) && ...)) ||
        (Layout == vec3_layout::padded && std::is_same_v<T, float> &&
            (((A == 0) && ...) || (sizeof...(A) == 2 && ((A != 2) && ...) && (INSTRSET >= 8 || ((A == 0) || ...))) ||
             (INSTRSET < 5 && sizeof...(A) == 1 && ((A == 1) && ...)) ||
             (INSTRSET < 5 && (std::is_same_v<std::integer_sequence<int, A...>, std::integer_sequence<int, 0, 0, 1>> ||
                               std::is_same_v<std::integer_sequence<int, A...>, std::integer_sequence<int, 0, 1, 0>>)) ||
             (INSTRSET >= 8 && (((sizeof...(A) == 1 || sizeof...(A) == 3) && ((A == 2) && ...)) ||
                               std::is_same_v<std::integer_sequence<int, A...>, std::integer_sequence<int, 1, 0, 0>>))));

    template <int... A, typename T, vec3_layout Layout, typename... Args>
    forcedinline void vec3_set_scalar_copy(vec3<T, Layout>& value, const Args&... args) noexcept
    {
        static_assert(((A >= 0 && A < 3) && ...));
        vec3_check_coordinate_storage<T, Layout>();
        const std::array<T, 3> coordinates{vec3_last_coordinate<0, A...>(value.x, args...),
                                           vec3_last_coordinate<1, A...>(value.y, args...),
                                           vec3_last_coordinate<2, A...>(value.z, args...)};
        std::memcpy(static_cast<void*>(&value), coordinates.data(), sizeof(coordinates));
    }

    // Construct a swizzled padded result with its reserved lane initialized to zero.
    template <int A0, int A1, int A2, typename T>
    forcedinline vec3<T, vec3_layout::padded> vec3_padded_swizzle(const vec3<T, vec3_layout::padded>& value) noexcept
    {
        static_assert(A0 >= 0 && A0 < 3 && A1 >= 0 && A1 < 3 && A2 >= 0 && A2 < 3);
        using D = vec3<T, vec3_layout::padded>;
        using V = Vector_t<T, 4>;
        return std::bit_cast<D>(permute4<A0, A1, A2, -1>(V(value.x, value.y, value.z, T(0))));
    }

    template <typename T, typename U, vec3_layout Other>
    forcedinline void vec3_store_padded_conversion(vec3<T, vec3_layout::padded>& value,
                                                   const vec3<U, Other>& source) noexcept
    {
        using V = Vector_t<U, 4>;
        const V coordinates(source.x, source.y, source.z, U(0));
        if constexpr (std::is_same_v<T, float>)
            vec3_store_padded_result(value, to_float(coordinates));
        else
            vec3_store_padded_result(value, to_double(coordinates));
    }

    template <typename T, vec3_layout Layout>
    struct Vec3Saturate<vec3<T, Layout>>
    {
        static constexpr bool use =
            (INSTRSET < 5 && ((std::is_same_v<T, float> && Layout == vec3_layout::padded) || (std::is_same_v<T, double> && Layout == vec3_layout::packed))) ||
            (INSTRSET >= 8 && std::is_same_v<T, double> && Layout == vec3_layout::legacy);

        static forcedinline vec3<T, Layout> apply(const vec3<T, Layout>& a) noexcept
        {
            if constexpr (INSTRSET < 5 && ((std::is_same_v<T, float> && Layout == vec3_layout::padded) || (std::is_same_v<T, double> && Layout == vec3_layout::packed)))
                return vec3_saturate_yz_bytes(a);
            else if constexpr (INSTRSET >= 8 && std::is_same_v<T, double> && Layout == vec3_layout::legacy)
                return vec3_saturate_spatial_x(a);
            else
                return {saturate(a.x), saturate(a.y), saturate(a.z)};
        }
    };

} // namespace dex::detail
#endif // GFXMATH_VEC3

#if defined(GFXMATH_VEC4) || defined(GFXMATH_ALL)
namespace dex::detail
{
    template <typename T>
    inline constexpr bool vec4_component_pair_v = std::endian::native == std::endian::little &&
        (std::is_same_v<T, float4> || std::is_same_v<T, double2> ||
         (INSTRSET == 8 && (std::is_same_v<T, float8> || std::is_same_v<T, double4>)));

    template <typename T>
    inline constexpr bool vec4_native_pair_v = INSTRSET >= 8 && vec4_component_pair_v<T> &&
        (std::is_same_v<T, float4> || std::is_same_v<T, double2>);

    template <typename T>
    inline constexpr bool vec4_emulated_pair_v = vec4_component_pair_v<T> && !vec4_native_pair_v<T>;

    template <typename T>
    inline constexpr bool vec4_byte_transfer_v =
        (INSTRSET < 5 && std::is_same_v<T, float16>) ||
        (INSTRSET >= 8 && std::is_same_v<T, float4>);

    template <typename T>
    forcedinline void vec4_check_coordinate_storage() noexcept
    {
        using D = vec4<T>;
        static_assert(std::is_standard_layout_v<D> && std::is_trivially_copyable_v<T>);
        static_assert(offsetof(D, x) == 0 && offsetof(D, y) == sizeof(T) &&
                      offsetof(D, z) == 2 * sizeof(T) && offsetof(D, w) == 3 * sizeof(T));
        static_assert(sizeof(D) == 4 * sizeof(T));
    }

    // Assemble pairs of active coordinate objects. Using wide VCL values
    // permits full-width stores and avoids indirect aggregate copies.
    template <typename T>
    forcedinline void vec4_store_component_pairs(vec4<T>& value) noexcept
    {
        vec4_check_coordinate_storage<T>();
        using Wide = Vector_t<Scalar_t<T>, 2 * elements_v<T>>;
        static_assert(sizeof(Wide) == 2 * sizeof(T));
        const Wide xy(value.x, value.y), zw(value.z, value.w);
        std::memcpy(static_cast<void*>(&value.x), &xy, sizeof(xy));
        std::memcpy(static_cast<void*>(&value.z), &zw, sizeof(zw));
    }

    // Expose the four independent double2 components as one contiguous result.
    template <int Coordinate, int Sign, typename T>
    forcedinline vec4<T> vec4_axis_double_pair(T w) noexcept
    {
        static_assert(std::is_same_v<T, double2> && Coordinate >= 0 && Coordinate < 3);
        vec4_check_coordinate_storage<T>();
        std::array<double, 8> coordinates{};
        std::fill_n(coordinates.data() + 2 * Coordinate, 2, double(Sign));
        w.store(coordinates.data() + 6);
        vec4<T> result;
        std::memcpy(static_cast<void*>(&result.x), coordinates.data(), sizeof(coordinates));
        return result;
    }

    template <typename T>
    inline constexpr bool vec4_scalar_geometry_v = std::is_same_v<T, float> || std::is_same_v<T, double>;

    template <typename T>
    using vec4_geometry_wide_t = Vector_t<Scalar_t<T>, 2 * elements_v<T>>;

    template <typename T>
    forcedinline vec4<T> vec4_geometry_from_pairs(vec4_geometry_wide_t<T> xy,
                                                  vec4_geometry_wide_t<T> zw) noexcept
    {
        vec4_check_coordinate_storage<T>();
        static_assert(sizeof(xy) == 2 * sizeof(T));
        vec4<T> result;
        std::memcpy(static_cast<void*>(&result.x), &xy, sizeof(xy));
        std::memcpy(static_cast<void*>(&result.z), &zw, sizeof(zw));
        return result;
    }

    template <typename T>
    forcedinline vec4<T> vec4_wide_divide(const vec4<T>& a, const vec4<T>& b) noexcept
    {
        using W = vec4_geometry_wide_t<T>;
        return vec4_geometry_from_pairs<T>(W(a.x, a.y) / W(b.x, b.y), W(a.z, a.w) / W(b.z, b.w));
    }

    template <typename T>
    forcedinline vec4<T> vec4_wide_left_divide(T a, const vec4<T>& b) noexcept
    {
        using W = vec4_geometry_wide_t<T>;
        const T fallback = T(1) / std::numeric_limits<Scalar_t<T>>::epsilon();
        const W xy(b.x, b.y), zw(b.z, b.w), numerator(a, a), zeroFallback(fallback, fallback);
        return vec4_geometry_from_pairs<T>(select(xy != W(0), numerator / xy, zeroFallback),
                                           select(zw != W(0), numerator / zw, zeroFallback));
    }

    // Match the horizontal_add ordering of the scalar VCL spatial representation.
    template <typename T>
    forcedinline T vec4_scalar_squared(T x, T y, T z, T w) noexcept
    {
        return (x * x + z * z) + (y * y + w * w);
    }

    template <typename T>
    forcedinline vec4<T> vec4_geometry_fields(T x, T y, T z, T w) noexcept
    {
        vec4<T> result;
        result.x = x;
        result.y = y;
        result.z = z;
        result.w = w;
        return result;
    }

    // Match scalar SLERP's squared-length grouping and reciprocal epsilon normalization per lane.
    template <typename T>
    forcedinline vec4<T> quat_slerp_lane_normalized(T x, T y, T z, T w)
    {
        const T length = sqrt((x * x + z * z) + (y * y + w * w));
        const T inverse = T(1) / (length + T(Epsilon<Scalar_t<T>>));
        return vec4<T>(x * inverse, y * inverse, z * inverse, w * inverse);
    }

    template <typename T>
    forcedinline vec4<T> quat_slerp_lanes(const vec4<T>& a, const vec4<T>& b, T t)
    {
        using S = Scalar_t<T>;
        constexpr int lanes = elements_v<T>;
        const T signedDot = ((a.x * b.x + a.y * b.y) + a.z * b.z) + a.w * b.w;
        const auto negative = signedDot < T(0);
        const T sign = select(negative, T(-S(0)), T(S(0)));
        const T dot = sign_combine(signedDot, sign);
        // All dots above the clamp limit use the linear branch, including mixed lanes.
        const auto near = dot > T(S(0.9995));
        const vec4<T> target(sign_combine(b.x, sign), sign_combine(b.y, sign),
                             sign_combine(b.z, sign), sign_combine(b.w, sign));
        if (horizontal_and(near))
            return quat_slerp_lane_normalized(a.x + (target.x - a.x) * t, a.y + (target.y - a.y) * t,
                                             a.z + (target.z - a.z) * t, a.w + (target.w - a.w) * t);
        std::array<S, lanes> dots, fractions;
        dot.store(dots.data());
        t.store(fractions.data());

        std::array<S, lanes> sines, initialSines, cosines;
        const auto fill = [&]<bool Mixed>()
        {
            for (int i = 0; i < lanes; ++i)
            {
                if constexpr (Mixed)
                {
                    if (dots[i] > S(0.9995))
                    {
                        sines[i] = S(0);
                        initialSines[i] = S(1);
                        cosines[i] = S(1);
                        continue;
                    }
                }
                const S initialAngle = std::acos(dots[i]);
                const S angle = initialAngle * fractions[i];
                sines[i] = std::sin(angle);
                initialSines[i] = std::sin(initialAngle);
                cosines[i] = std::cos(angle);
            }
        };
        // Separate uniform and mixed coefficient loops where that improves lane throughput.
        if constexpr (std::is_same_v<S, float> || lanes == 4)
        {
            if (horizontal_or(near))
                fill.template operator()<true>();
            else
                fill.template operator()<false>();
        }
        else
            fill.template operator()<true>();
        const T sine = T().load(sines.data());
        const T initialSine = T().load(initialSines.data());
        const T cosine = T().load(cosines.data());
        const T firstWeight = cosine - dot * sine / initialSine;
        const T secondWeight = sine / initialSine;

        T x = a.x * firstWeight + target.x * secondWeight;
        T y = a.y * firstWeight + target.y * secondWeight;
        T z = a.z * firstWeight + target.z * secondWeight;
        T w = a.w * firstWeight + target.w * secondWeight;
        if (horizontal_or(near))
        {
            x = select(near, a.x + (target.x - a.x) * t, x);
            y = select(near, a.y + (target.y - a.y) * t, y);
            z = select(near, a.z + (target.z - a.z) * t, z);
            w = select(near, a.w + (target.w - a.w) * t, w);
        }
        return quat_slerp_lane_normalized(x, y, z, w);
    }

    // Spatial cross, used by the existing quaternion rotation composition.
    template <typename T>
    forcedinline vec4<T> vec4_spatial_cross(const vec4<T>& a, const vec4<T>& b) noexcept
    {
        const auto a1 = permute4<1, 2, 0, V_DC>(a.vcl);
        const auto b1 = permute4<1, 2, 0, V_DC>(b.vcl);
        const auto a2 = permute4<2, 0, 1, V_DC>(a.vcl);
        const auto b2 = permute4<2, 0, 1, V_DC>(b.vcl);
        return vec4<T>(a1 * b2 - a2 * b1);
    }

    template <typename T>
    forcedinline vec4<T> vec4_rotation_cross(const vec4<T>& a, const vec4<T>& b) noexcept
    {
        if constexpr (vec4_scalar_geometry_v<T>)
            return vec4_spatial_cross(a, b);
        else
            return a.cross(b);
    }

    // Matrix storage consists of four contiguous native, trivially copyable columns.
    template <typename M>
    forcedinline void matrix_check_column_storage() noexcept
    {
        using Column = decltype(std::declval<M>().col0);
        static_assert(std::is_standard_layout_v<M> && std::is_trivially_copyable_v<Column>);
        static_assert(offsetof(M, col0) == 0 && offsetof(M, col1) == sizeof(Column) &&
                      offsetof(M, col2) == 2 * sizeof(Column) && offsetof(M, col3) == 3 * sizeof(Column));
        static_assert(sizeof(M) == 4 * sizeof(Column));
    }

    template <bool MayAlias, typename M>
    forcedinline void matrix_copy_bytes(M& target, const M& source) noexcept
    {
        matrix_check_column_storage<M>();
        if constexpr (MayAlias)
            std::memmove(static_cast<void*>(&target), static_cast<const void*>(&source), sizeof(M));
        else
            std::memcpy(static_cast<void*>(&target), static_cast<const void*>(&source), sizeof(M));
    }

    template <typename M>
    forcedinline void matrix_copy_pairs(M& target, const M& source) noexcept
    {
        matrix_check_column_storage<M>();
        using T = Scalar_t<decltype(source.col0)>;
        using Wide = Vector_t<T, 8>;
        static_assert(std::is_trivially_copyable_v<Wide> && sizeof(Wide) == 2 * sizeof(source.col0));
        const Wide first(source.col0, source.col1), second(source.col2, source.col3);
        auto* bytes = reinterpret_cast<std::byte*>(&target);
        std::memcpy(bytes, &first, sizeof(first));
        std::memcpy(bytes + sizeof(first), &second, sizeof(second));
    }

    template <typename T>
    forcedinline Vector_t<T, 4> matrix_diagonal(const Vector_t<T, 4>& c0, const Vector_t<T, 4>& c1,
                                               const Vector_t<T, 4>& c2) noexcept
    {
        const auto xy = blend4<0, 5, V_DC, V_DC>(c0, c1);
        auto result = blend4<0, 1, 6, V_DC>(xy, c2);
        result.insert(3, T(1));
        return result;
    }

    template <bool Negative, typename T, typename M>
    forcedinline void matrix_identity_scalar_storage(M& matrix) noexcept
    {
        using Column = Vector_t<T, 4>;
        matrix_check_column_storage<M>();
        static_assert(std::numeric_limits<T>::is_iec559 && sizeof(Column) == 4 * sizeof(T));
        const T diagonal = Negative ? T(-1) : T(1);
        // Establish the native column objects before copying their representation.
        matrix.col0 = Column(T(0));
        matrix.col1 = Column(T(0));
        matrix.col2 = Column(T(0));
        matrix.col3 = Column(T(0));
        T values[16] = {};
        values[0] = values[5] = values[10] = values[15] = diagonal;
        std::memcpy(static_cast<void*>(&matrix), values, sizeof(values));
    }

    // Matrix axis rotation retains the epsilon norm, negative angle and original diagonal expression.
    template <typename T>
    forcedinline void matrix_rotation_basis(T radians, T x, T y, T z,
                                           Vector_t<T, 4>& c0, Vector_t<T, 4>& c1, Vector_t<T, 4>& c2)
    {
        using V = Vector_t<T, 4>;
        radians = -radians;
        const T denominator = sqrt((x * x + y * y) + z * z) + Epsilon<T>;
        const V n = V(x, y, z, T(0)) / V(denominator);
        const T sine = std::sin(radians);
        const T cosine = std::cos(radians);
        const auto squared = n * n;
        const auto diagonal = squared + (V(T(1)) - squared) * V(cosine);
        // The spatial lanes hold UV, VW, UW terms, paired with W, U, V sine terms.
        const auto mixed = permute4<0, 1, 0, 3>(n) * permute4<1, 2, 2, 3>(n) * V(T(1) - cosine);
        const auto sineTerms = permute4<2, 0, 1, 3>(n * V(sine));
        const auto plus = mixed + sineTerms;
        const auto minus = mixed - sineTerms;
        c0 = V(diagonal.extract(0), plus.extract(0), minus.extract(2), T(0));
        c1 = V(minus.extract(0), diagonal.extract(1), plus.extract(1), T(0));
        c2 = V(plus.extract(2), minus.extract(1), diagonal.extract(2), T(0));
    }

    // Preserve the original left-associated column accumulation for each output coordinate.
    template <int Row, typename T>
    forcedinline T matrix_product_row(const Vector_t<T, 4>& c0, const Vector_t<T, 4>& c1,
                                     const Vector_t<T, 4>& c2, const Vector_t<T, 4>& c3,
                                     T x, T y, T z, T w) noexcept
    {
        return ((c0.extract(Row) * x + c1.extract(Row) * y) + c2.extract(Row) * z) + c3.extract(Row) * w;
    }

    template <typename T>
    forcedinline vec4<T> matrix_scalar_product(const Vector_t<T, 4>& c0, const Vector_t<T, 4>& c1,
                                              const Vector_t<T, 4>& c2, const Vector_t<T, 4>& c3,
                                              T x, T y, T z, T w) noexcept
    {
        return vec4_geometry_fields(matrix_product_row<0>(c0, c1, c2, c3, x, y, z, w),
                                    matrix_product_row<1>(c0, c1, c2, c3, x, y, z, w),
                                    matrix_product_row<2>(c0, c1, c2, c3, x, y, z, w),
                                    matrix_product_row<3>(c0, c1, c2, c3, x, y, z, w));
    }

    template <typename To, typename From>
    forcedinline Vector_t<To, 4> matrix_batch_convert(Vector_t<From, 4> value) noexcept
    {
        if constexpr (std::is_same_v<To, From>)
            return value;
        else if constexpr (std::is_same_v<To, double>)
            return to_double(value);
        else
            return to_float(value);
    }

    // Each VCL lane is a separate point. Keep the matrix accumulation in its original precision.
    template <int Row, bool IncludeW, typename T, typename V>
    forcedinline V matrix_batch_row(const Vector_t<T, 4>& c0, const Vector_t<T, 4>& c1,
                                    const Vector_t<T, 4>& c2, const Vector_t<T, 4>& c3,
                                    V x, V y, V z, T w) noexcept
    {
        const V xyz = V(c0.extract(Row)) * x + V(c1.extract(Row)) * y + V(c2.extract(Row)) * z;
        if constexpr (IncludeW)
            return xyz + V(c3.extract(Row)) * V(w);
        else
            return xyz;
    }

    template <typename T>
    inline constexpr bool vec4_scalar_tail_arithmetic_v = INSTRSET < 5 && std::is_same_v<T, double>;

    template <typename T>
    inline constexpr bool vec4_pair_arithmetic_v = vec4_native_pair_v<T> && std::is_same_v<T, float4>;

    // Keep an independently usable scalar X result while the remaining
    // coordinates benefit from spatial VCL arithmetic.
    template <typename T, typename Operation>
    forcedinline vec4<T> vec4_spatial_arithmetic_tail(const vec4<T>& a, const vec4<T>& b, Operation operation) noexcept
    {
        const auto spatial = operation(a.vcl, b.vcl);
        return vec4_geometry_fields(operation(a.x, b.x), spatial.extract(1), spatial.extract(2), spatial.extract(3));
    }

    // Use native-width pairs for two adjacent member components.
    template <typename T, typename Operation>
    forcedinline vec4<T> vec4_pair_arithmetic(const vec4<T>& a, const vec4<T>& b, Operation operation) noexcept
    {
        using W = vec4_geometry_wide_t<T>;
        return vec4_geometry_from_pairs<T>(operation(W(a.x, a.y), W(b.x, b.y)),
                                           operation(W(a.z, a.w), W(b.z, b.w)));
    }

    // The free dot uses left-associated spatial reduction, distinct from
    // the member dot's pair-ordered horizontal addition.
    template <typename T>
    struct Vec4Dot<vec4<T>>
    {
        static constexpr bool use = std::is_same_v<T, double>;

        static forcedinline T apply(const vec4<T>& a, const vec4<T>& b) noexcept
        {
            const vec4<T> products(a.vcl * b.vcl);
            return ((products.x + products.y) + products.z) + products.w;
        }
    };

    // Evaluate the ordered comparison once across the four spatial coordinates.
    // Only the low four mask bits participate in the Boolean result.
    template <typename T, typename Compare>
    forcedinline bool vec4_masked_predicate(const vec4<T>& a, const vec4<T>& b, int mask, Compare compare) noexcept
    {
        const unsigned selected = static_cast<unsigned>(mask) & 15u;
        if constexpr (INSTRSET >= 8 && std::is_same_v<T, float>)
        {
            BoolType<Vector_t<T, 4>> active;
            active.load_bits(static_cast<uint8_t>(selected));
            return horizontal_and(compare(a.vcl, b.vcl) | ~active);
        }
        else
            return (static_cast<unsigned>(to_bits(compare(a.vcl, b.vcl))) & selected) == selected;
    }

    template <typename T>
    forcedinline vec4<T> vec4_scalar_sign(const vec4<T>& a) noexcept
    {
        // min(0, v) retains positive zero for either zero and for NaN.
        const auto sign = [](T v) { return std::copysign(T(1), std::min(T(0), v)); };
        if constexpr (std::is_same_v<T, float>)
        {
            const float4 tail(a.y, a.z, a.w, 0);
            const auto signs = select(tail < float4(0), float4(-1), float4(1));
            return vec4_geometry_fields(sign(a.x), signs.extract(0), signs.extract(1), signs.extract(2));
        }
        else
        {
            const double2 tail(a.z, a.w);
            const auto signs = select(tail < double2(0), double2(-1), double2(1));
            return vec4_geometry_fields(sign(a.x), sign(a.y), signs.extract(0), signs.extract(1));
        }
    }

    template <bool Mix, typename T>
    forcedinline T vec4_blend_component(T a, T b, T weight) noexcept
    {
        if constexpr (Mix)
            return b * weight + a * (T(1) - weight);
        else
            return a + weight * (b - a);
    }

    template <bool Mix, typename T>
    forcedinline vec4<T> vec4_blend_fields(const vec4<T>& a, const vec4<T>& b, const vec4<T>& weight) noexcept
    {
        return vec4_geometry_fields(vec4_blend_component<Mix>(a.x, b.x, weight.x),
                                    vec4_blend_component<Mix>(a.y, b.y, weight.y),
                                    vec4_blend_component<Mix>(a.z, b.z, weight.z),
                                    vec4_blend_component<Mix>(a.w, b.w, weight.w));
    }

    template <bool Mix, typename T>
    forcedinline vec4<T> vec4_blend_spatial_tail(const vec4<T>& a, const vec4<T>& b, const vec4<T>& weight) noexcept
    {
        // Preserve the scalar X dependency while the other coordinates share
        // spatial VCL arithmetic. The formula and operation order are unchanged.
        const auto spatial = vec4_blend_component<Mix>(a.vcl, b.vcl, weight.vcl);
        return vec4_geometry_fields(vec4_blend_component<Mix>(a.x, b.x, weight.x),
                                    spatial.extract(1), spatial.extract(2), spatial.extract(3));
    }

    template <typename T>
    struct Vec4Blend<vec4<T>>
    {
        using D = vec4<T>;
        static constexpr bool emulated_wide = INSTRSET < 5 && (std::is_same_v<T, float16> || std::is_same_v<T, double8>);
        template <typename L> static constexpr bool use_lerp =
            (vec4_scalar_geometry_v<T> && (std::is_same_v<L, T> || std::is_same_v<L, D>)) ||
            (emulated_wide && std::is_same_v<L, T>);
        static constexpr bool use_mix = vec4_scalar_geometry_v<T> || emulated_wide;

        template <typename L>
        static forcedinline D lerp(const D& a, const D& b, const L& weight) noexcept
        {
            if constexpr (INSTRSET < 5 && std::is_same_v<T, double>)
                return vec4_blend_spatial_tail<false>(a, b, D(weight));
            else if constexpr (vec4_scalar_geometry_v<T>)
                return D(vec4_blend_component<false>(a.vcl, b.vcl, D(weight).vcl));
            else
                return vec4_blend_fields<false>(a, b, D(weight));
        }

        static forcedinline D mix(const D& a, const D& b, const D& weight) noexcept
        {
            if constexpr (std::is_same_v<T, float>)
            {
                const D complement(T(1) - weight.x, T(1) - weight.y, T(1) - weight.z, T(1) - weight.w);
                return b * weight + a * complement;
            }
            else if constexpr (vec4_scalar_geometry_v<T>)
                return D(vec4_blend_component<true>(a.vcl, b.vcl, weight.vcl));
            else
                return vec4_blend_fields<true>(a, b, weight);
        }
    };

    template <typename T>
    struct Vec4Saturate<vec4<T>>
    {
        using D = vec4<T>;
        static constexpr bool use =
            (INSTRSET < 5 && (std::is_same_v<T, float16> || std::is_same_v<T, double8>)) ||
            (vec4_native_pair_v<T> && std::is_same_v<T, float4>);

        static forcedinline D apply(const D& a) noexcept
        {
            if constexpr (vec4_native_pair_v<T> && std::is_same_v<T, float4>)
            {
                using W = vec4_geometry_wide_t<T>;
                return vec4_geometry_from_pairs<T>(max(W(0), min(W(1), W(a.x, a.y))),
                                                   max(W(0), min(W(1), W(a.z, a.w))));
            }
            else
            {
                return vec4_geometry_fields(max(T(0), min(T(1), a.x)), max(T(0), min(T(1), a.y)),
                                            max(T(0), min(T(1), a.z)), max(T(0), min(T(1), a.w)));
            }
        }
    };

    template <typename T>
    inline constexpr bool vec4_lane_normalize_v = vec4_native_pair_v<T> && std::is_same_v<T, double2>;

    // Each lane has its own norm. Preserve both the left-associated batch
    // reduction and the distinction between reciprocal scaling and exact division.
    template <bool ZeroFallback, bool Multiply, typename T>
    forcedinline vec4<T> vec4_lane_normalized(const vec4<T>& a) noexcept
    {
        using S = Scalar_t<T>;
        constexpr int lanes = elements_v<T>;
        using A = std::array<S, 4 * lanes>;
        vec4_check_coordinate_storage<T>();
        static_assert(sizeof(A) == sizeof(vec4<T>));
        A input, output;
        std::memcpy(input.data(), &a.x, sizeof(input));
        for (int i = 0; i < lanes; ++i)
        {
            const S x = input[i], y = input[i + lanes], z = input[i + 2 * lanes], w = input[i + 3 * lanes];
            const S length = std::sqrt(((x * x + y * y) + z * z) + w * w);
            const S denominator = ZeroFallback ? (length == S(0) ? Epsilon<S> : length) : length + Epsilon<S>;
            if constexpr (Multiply)
            {
                const S inverse = S(1) / denominator;
                output[i] = x * inverse;
                output[i + lanes] = y * inverse;
                output[i + 2 * lanes] = z * inverse;
                output[i + 3 * lanes] = w * inverse;
            }
            else
            {
                output[i] = x / denominator;
                output[i + lanes] = y / denominator;
                output[i + 2 * lanes] = z / denominator;
                output[i + 3 * lanes] = w / denominator;
            }
        }
        vec4<T> result;
        std::memcpy(static_cast<void*>(&result.x), output.data(), sizeof(output));
        return result;
    }

    template <int Count, typename T, typename D>
    forcedinline void vec4_copy_subvector(T& destination, const D& source) noexcept
    {
        vec4_check_coordinate_storage<T>();
        static_assert(std::is_standard_layout_v<D> && std::is_trivially_copyable_v<T>);
        static_assert(offsetof(D, x) == 0 && offsetof(D, y) == sizeof(T));
        if constexpr (Count == 3)
            static_assert(offsetof(D, z) == 2 * sizeof(T));
        std::memcpy(static_cast<void*>(&destination), &source.x, Count * sizeof(T));
    }

    template <typename T>
    forcedinline void vec4_load_components(vec4<T>& value, const T* source) noexcept
    {
        vec4_check_coordinate_storage<T>();
        std::memmove(static_cast<void*>(&value.x), source, 4 * sizeof(T));
    }

    template <typename T>
    forcedinline void vec4_store_components(const vec4<T>& value, T* destination) noexcept
    {
        vec4_check_coordinate_storage<T>();
        std::memmove(destination, static_cast<const void*>(&value.x), 4 * sizeof(T));
    }

    // These VCL component types use contiguous scalar lane representations
    // on little-endian targets. Read one lane without spilling the full vector.
    template <typename T>
    inline constexpr bool vec4_lane_bytes_v = std::endian::native == std::endian::little &&
        (std::is_same_v<T, float4> || std::is_same_v<T, float8> || std::is_same_v<T, float16> ||
         std::is_same_v<T, double2> || std::is_same_v<T, double4> || std::is_same_v<T, double8>);

    template <typename T>
    forcedinline Scalar_t<T> vec4_extract_lane(const T& component, int index) noexcept
    {
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) == elements_v<T> * sizeof(Scalar_t<T>));
        Scalar_t<T> result;
        std::memcpy(&result, reinterpret_cast<const unsigned char*>(&component) +
                    index * sizeof(result), sizeof(result));
        return result;
    }

    template <int Index, typename D>
    forcedinline decltype(auto) vec4_coordinate(D& value) noexcept
    {
        static_assert(Index >= 0 && Index < 4);
        if constexpr (Index == 0)
            return (value.x);
        else if constexpr (Index == 1)
            return (value.y);
        else if constexpr (Index == 2)
            return (value.z);
        else
            return (value.w);
    }

    // Select scalar spatial coordinates in a native VCL register, then copy
    // exactly the active coordinates into the existing result layout.
    // Two selected scalar coordinates are consecutive in this result. Copying
    // the native pair directly lets Clang vectorize the compact output loop.
    template <typename Out, int A0, int A1, int A2 = -1, typename T>
    forcedinline Out vec4_gather_double_pair(const vec4<T>& value) noexcept
    {
        static_assert(std::is_same_v<T, double> && A0 >= 0 && A0 < 4 && A1 >= 0 && A1 < 4 && A2 >= -1 && A2 < 4);
        static_assert(std::is_standard_layout_v<Out> && offsetof(Out, x) == 0 && offsetof(Out, y) == sizeof(T));
        const double2 xy(vec4_coordinate<A0>(value), vec4_coordinate<A1>(value));
        Out result;
        std::memcpy(static_cast<void*>(&result.x), &xy, 2 * sizeof(T));
        if constexpr (A2 >= 0)
            result.z = vec4_coordinate<A2>(value);
        return result;
    }

    template <typename Out, int... A, typename T>
    forcedinline Out vec4_spatial_gather(const vec4<T>& value) noexcept
    {
        constexpr std::size_t count = sizeof...(A);
        static_assert(count == 2 || count == 3);
        static_assert(((A >= 0 && A < 4) && ...));
        static_assert(std::is_standard_layout_v<Out> && std::is_floating_point_v<T>);
        static_assert(offsetof(Out, x) == 0 && offsetof(Out, y) == sizeof(T));
        if constexpr (count == 3)
            static_assert(offsetof(Out, z) == 2 * sizeof(T));
        static_assert(sizeof(Out) >= count * sizeof(T));

        constexpr auto indices = [] {
            std::array<int, 4> result{-1, -1, -1, -1};
            std::size_t i = 0;
            ((result[i++] = A), ...);
            return result;
        }();
        constexpr bool repeatLast = count == 2 && INSTRSET < 5 && std::is_same_v<T, float> &&
            ((indices[0] == 3 && indices[1] < 2) || (indices[1] == 3 && indices[0] < 2));
        const auto coordinates = permute4<indices[0], indices[1], repeatLast ? indices[1] : indices[2],
                                           repeatLast ? indices[1] : indices[3]>(value.vcl);
        Out result;
        std::memcpy(static_cast<void*>(&result.x), &coordinates, count * sizeof(T));
        return result;
    }

    template <typename T, int A0, int A1>
    inline constexpr bool vec4_spatial_gather2_v =
        (INSTRSET < 5 && std::is_same_v<T, float> &&
            ((A0 == 0 && A1 >= 2) || (A1 == 0 && A0 >= 2))) ||
        (INSTRSET < 5 && std::is_same_v<T, double> && A0 % 2 == 0 && A1 % 2 == 0) ||
        (INSTRSET < 5 && std::is_same_v<T, float> && ((A0 == 3 && A1 < 2) || (A1 == 3 && A0 < 2))) ||
        (INSTRSET >= 8 && std::is_same_v<T, double> && ((A0 == 0 && A1 >= 2) || (A1 == 0 && A0 >= 2))) ||
        (INSTRSET >= 8 && std::is_same_v<T, float> && A0 == A1 && A0 != 0);

    template <typename T, int A0, int A1, int A2>
    inline constexpr bool vec4_spatial_gather3_v =
        std::is_same_v<T, float> ||
        (INSTRSET < 5 && std::is_same_v<T, double> &&
            !(A0 >= 1 && A1 == 1 && A2 >= 2) &&
            // The permutations with two Y coordinates and Z are faster with scalar component selection.
            !((A0 == 1 && A1 == 2 && A2 == 1) || (A0 == 2 && A1 == 1 && A2 == 1))) ||
        (INSTRSET >= 8 && std::is_same_v<T, double> &&
            (A0 == A1 || A0 == A2 || A1 == A2 ||
             (A1 == 3 && A0 < 2 && A2 < 2) || (A1 == 0 && A0 >= 2 && A2 >= 2)));

    // The blend selects the last replacement per coordinate, so both repeated
    // indices and by-value arguments that originally alias the vector retain
    // the indexed setter's overwrite order.
    template <int Index, int... A>
    constexpr int vec4_set_blend_index() noexcept
    {
        constexpr std::array<int, sizeof...(A)> indices{A...};
        int selected = Index;
        for (std::size_t i = 0; i < indices.size(); ++i)
            if (indices[i] == Index)
                selected = 4 + static_cast<int>(i);
        return selected;
    }

    template <int... A, typename T, typename... Args>
    forcedinline void vec4_set_spatial_blend(vec4<T>& value, Args... args) noexcept
    {
        static_assert(((A >= 0 && A < 4) && ...));
        const std::array<T, 4> replacements{args...};
        using V = Vector_t<T, 4>;
        const V incoming(replacements[0], replacements[1], replacements[2], replacements[3]);
        value.vcl = blend4<vec4_set_blend_index<0, A...>(), vec4_set_blend_index<1, A...>(),
                           vec4_set_blend_index<2, A...>(), vec4_set_blend_index<3, A...>()>(value.vcl, incoming);
    }

    template <rounding_direction Direction, typename T>
    inline constexpr bool vec4_rounding_v = component_emulated_double_rounding_v<T> ||
        (INSTRSET >= 8 && (std::is_same_v<T, float4> ||
            (std::is_same_v<T, double2> && Direction == rounding_direction::toward_zero)));

    template <rounding_direction Direction, typename T>
    forcedinline vec4<T> vec4_rounding(const vec4<T>& a) noexcept
    {
        if constexpr (component_emulated_double_rounding_v<T>)
        {
            // Share the range check across all four coordinates when it reduces
            // the overhead of emulated double4 floor and ceil.
            if constexpr (std::is_same_v<T, double4> && Direction != rounding_direction::toward_zero)
            {
                const T limit(2147483648.0);
                if (horizontal_and((abs(a.x) < limit) & (abs(a.y) < limit) &
                                   (abs(a.z) < limit) & (abs(a.w) < limit)))
                    return {component_round_int32<Direction>(a.x), component_round_int32<Direction>(a.y),
                            component_round_int32<Direction>(a.z), component_round_int32<Direction>(a.w)};
                return {component_scalar_rounding<Direction>(a.x), component_scalar_rounding<Direction>(a.y),
                        component_scalar_rounding<Direction>(a.z), component_scalar_rounding<Direction>(a.w)};
            }
            else
                return {component_guarded_round_int32<Direction>(a.x), component_guarded_round_int32<Direction>(a.y),
                        component_guarded_round_int32<Direction>(a.z), component_guarded_round_int32<Direction>(a.w)};
        }
        else
        {
            // Round pairs of independent coordinates using native wide vectors.
            using Wide = Vector_t<Scalar_t<T>, 2 * elements_v<T>>;
            const Wide xy = component_native_rounding<Direction>(Wide(a.x, a.y));
            const Wide zw = component_native_rounding<Direction>(Wide(a.z, a.w));
            return {xy.get_low(), xy.get_high(), zw.get_low(), zw.get_high()};
        }
    }

    template <typename T>
    inline constexpr bool vec4_transcendental_v = component_emulated_double_rounding_v<T> ||
        (INSTRSET >= 8 && std::is_same_v<T, double2>);

    template <typename T, typename Operation, typename... B>
    forcedinline vec4<T> vec4_transcendental(const vec4<T>& a, Operation operation, const B&... b) noexcept
    {
        if constexpr (component_emulated_double_rounding_v<T>)
        {
            return {component_scalar_transcendental(a.x, operation, b.x...),
                    component_scalar_transcendental(a.y, operation, b.y...),
                    component_scalar_transcendental(a.z, operation, b.z...),
                    component_scalar_transcendental(a.w, operation, b.w...)};
        }
        else
        {
            // Pair independent coordinates at the native four-double width.
            const double4 xy = operation(double4(a.x, a.y), double4(b.x, b.y)...);
            const double4 zw = operation(double4(a.z, a.w), double4(b.z, b.w)...);
            return {xy.get_low(), xy.get_high(), zw.get_low(), zw.get_high()};
        }
    }
} // namespace dex::detail
#endif // GFXMATH_VEC4
