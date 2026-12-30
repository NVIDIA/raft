/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <limits>

namespace raft {

template <typename T>
constexpr T lower_bound()
{
  if constexpr (std::numeric_limits<T>::has_infinity && std::numeric_limits<T>::is_signed) {
    return -std::numeric_limits<T>::infinity();
  }
  return std::numeric_limits<T>::lowest();
}

template <typename T>
constexpr T upper_bound()
{
  if constexpr (std::numeric_limits<T>::has_infinity) { return std::numeric_limits<T>::infinity(); }
  return std::numeric_limits<T>::max();
}

namespace {  // NOLINT
/**
 * This is a hack to allow constexpr definition of `half` constants.
 *
 * Neither union-based nor reinterpret_cast-based type punning is possible within
 * constexpr; at the same time, all non-default constructors of `half` data type are not constexpr
 * as well.
 *
 * Based on the implementation details in `cuda_fp16.hpp`, we define here a new constructor for
 * `half` data type, that is a proper constexpr.
 *
 * When we switch to C++20, perhaps we can use `bit_cast` for the same purpose.
 */
struct __half_constexpr : __half {  // NOLINT
  constexpr explicit inline __half_constexpr(uint16_t u) : __half() { __x = u; }
};
}  // namespace

template <>
constexpr inline auto lower_bound<half>() -> half
{
  return static_cast<half>(__half_constexpr{0xfc00u});
}

template <>
constexpr inline auto upper_bound<half>() -> half
{
  return static_cast<half>(__half_constexpr{0x7c00u});
}

/**
 * This is a hack to allow constexpr definition of `bfloat16` constants.
 *
 * Same reasoning as for `half`: CUDA's `__nv_bfloat16` has no constexpr constructor.
 */
struct __bfloat16_constexpr : __nv_bfloat16 {  // NOLINT
  constexpr explicit inline __bfloat16_constexpr(uint16_t u) : __nv_bfloat16() { __x = u; }
};

template <>
constexpr inline auto lower_bound<__nv_bfloat16>() -> __nv_bfloat16
{
  // Negative infinity in bfloat16 (sign=1, exp=all ones, mantissa=0)
  return static_cast<__nv_bfloat16>(__bfloat16_constexpr{0xff80u});
}

template <>
constexpr inline auto upper_bound<__nv_bfloat16>() -> __nv_bfloat16
{
  // Positive infinity in bfloat16 (sign=0, exp=all ones, mantissa=0)
  return static_cast<__nv_bfloat16>(__bfloat16_constexpr{0x7f80u});
}

}  // namespace raft
