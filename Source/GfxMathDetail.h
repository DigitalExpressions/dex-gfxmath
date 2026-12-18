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

#if defined(GFXMATH_VEC2) || defined(GFXMATH_VEC3) || defined(GFXMATH_ALL)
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
        const W denominator(b.x, b.y);
        return vec3_geometry_from_pair<T, Layout>(
            select(denominator != W(0), W(a, a) / denominator, W(fallback, fallback)),
            select(b.z != T(0), a / b.z, fallback));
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
    forcedinline T vec3_scalar_distance_squared(const vec3<T, Layout>& a, const vec3<T, Layout>& b) noexcept
    {
        const auto xy = vec3_scalar_xy(a.x, a.y) - vec3_scalar_xy(b.x, b.y);
        const auto squares = xy * xy;
        const T z = a.z - b.z;
        return (squares.extract(0) + squares.extract(1)) + z * z;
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

    // Keep the generic lerp/mix signatures and exact expressions. For the
    // selected scalar layouts, expose Y/Z or the complete padded spatial value
    // to the compiler while preserving a scalar X dependency where necessary.
    template <typename T,vec3_layout Layout>
    struct Vec3Blend<vec3<T,Layout>>
    {
        using D=vec3<T,Layout>;
        template <typename L> static constexpr bool use_lerp =
            (INSTRSET < 5 && Layout == vec3_layout::padded && std::is_floating_point_v<T> &&
             (std::is_same_v<L,D> || std::is_same_v<L,T>)) ||
            (INSTRSET >= 8 && Layout == vec3_layout::padded && std::is_same_v<T,float> && std::is_same_v<L,D>);
        static constexpr bool use_mix = INSTRSET < 5 &&
            ((Layout == vec3_layout::padded && std::is_floating_point_v<T>) ||
             (Layout == vec3_layout::packed && std::is_same_v<T,float>));

        template <typename L>
        static forcedinline D lerp(const D& a,const D& b,const L& weight) noexcept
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

        static forcedinline D mix(const D& a,const D& b,const D& t) noexcept
        {
            if constexpr (std::is_same_v<T,double>)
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
} // namespace dex::detail
#endif // GFXMATH_VEC3
