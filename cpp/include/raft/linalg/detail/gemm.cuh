/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "cublaslt_wrappers.hpp"

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/input_validation.hpp>

#include <optional>

namespace raft {
namespace linalg::detail {

template <typename A_T, typename B_T, typename C_T, typename S_T, bool DevicePointerMode = false>
void legacy_gemm(raft::resources const& res,
                 const bool trans_a,
                 const bool trans_b,
                 const int m,
                 const int n,
                 const int k,
                 const S_T* alpha,
                 const A_T* A,
                 const int lda,
                 const B_T* B,
                 const int ldb,
                 const S_T* beta,
                 C_T* C,
                 const int ldc,
                 cudaStream_t stream)
{
  raft::resources res_with_stream{res};
  resource::set_cuda_stream(res_with_stream, stream);
  return matmul<DevicePointerMode, S_T, A_T, B_T, C_T>(res_with_stream,
                                                       trans_a,
                                                       trans_b,
                                                       static_cast<uint64_t>(m),
                                                       static_cast<uint64_t>(n),
                                                       static_cast<uint64_t>(k),
                                                       alpha,
                                                       A,
                                                       static_cast<uint64_t>(lda),
                                                       B,
                                                       static_cast<uint64_t>(ldb),
                                                       beta,
                                                       C,
                                                       static_cast<uint64_t>(ldc));
}

template <typename A_T, typename B_T, typename C_T, typename S_T>
void legacy_gemm(raft::resources const& res,
                 const A_T* a,
                 int n_rows_a,
                 int n_cols_a,
                 const B_T* b,
                 C_T* c,
                 int n_rows_c,
                 int n_cols_c,
                 cublasOperation_t trans_a,
                 cublasOperation_t trans_b,
                 S_T alpha,
                 S_T beta,
                 cudaStream_t stream)
{
  int m  = n_rows_c;
  int n  = n_cols_c;
  auto k = trans_a == CUBLAS_OP_T ? n_rows_a : n_cols_a;
  raft::resources res_with_stream{res};
  resource::set_cuda_stream(res_with_stream, stream);
  return matmul<false, S_T, A_T, B_T, C_T>(res_with_stream,
                                           trans_a == CUBLAS_OP_T,
                                           trans_b == CUBLAS_OP_T,
                                           static_cast<uint64_t>(n_rows_c),
                                           static_cast<uint64_t>(n_cols_c),
                                           static_cast<uint64_t>(k),
                                           &alpha,
                                           a,
                                           static_cast<uint64_t>(trans_a == CUBLAS_OP_T ? k : m),
                                           b,
                                           static_cast<uint64_t>(trans_b == CUBLAS_OP_T ? n : k),
                                           &beta,
                                           c,
                                           static_cast<uint64_t>(m));
}

template <typename A_T, typename B_T, typename C_T>
void legacy_gemm(raft::resources const& res,
                 const A_T* a,
                 int n_rows_a,
                 int n_cols_a,
                 const B_T* b,
                 C_T* c,
                 int n_rows_c,
                 int n_cols_c,
                 cublasOperation_t trans_a,
                 cublasOperation_t trans_b,
                 cudaStream_t stream)
{
  return legacy_gemm(
    res, a, n_rows_a, n_cols_a, b, c, n_rows_c, n_cols_c, trans_a, trans_b, C_T{1}, C_T{0}, stream);
}

template <typename x_T, typename y_T, typename z_T, typename s_T, bool DevicePointerMode = false>
void legacy_gemm(raft::resources const& res,
                 z_T* z,
                 x_T* x,
                 y_T* y,
                 int _M,
                 int _N,
                 int _K,
                 bool isZColMajor,
                 bool isXColMajor,
                 bool isYColMajor,
                 cudaStream_t stream,
                 const s_T* alpha,
                 const s_T* beta)
{
  raft::resources res_with_stream{res};
  resource::set_cuda_stream(res_with_stream, stream);
  if (isZColMajor) {
    return matmul<DevicePointerMode, s_T, x_T, y_T, z_T>(
      res_with_stream,
      !isXColMajor,
      !isYColMajor,
      static_cast<uint64_t>(_M),
      static_cast<uint64_t>(_N),
      static_cast<uint64_t>(_K),
      alpha,
      x,
      static_cast<uint64_t>(isXColMajor ? _M : _K),
      y,
      static_cast<uint64_t>(isYColMajor ? _K : _N),
      beta,
      z,
      static_cast<uint64_t>(_M));
  } else {
    return legacy_gemm<x_T, y_T, z_T, s_T, DevicePointerMode>(
      res, z, y, x, _N, _M, _K, true, !isYColMajor, !isXColMajor, stream, alpha, beta);
  }
}

/** Implements the mdspan raft::linalg::gemm overloads below. */
template <typename ScalarViewType,
          typename InputType,
          typename OutputType,
          typename IndexType,
          typename LayoutPolicyX,
          typename LayoutPolicyY,
          typename LayoutPolicyZ>
void gemm(raft::resources const& res,
          raft::device_matrix_view<const InputType, IndexType, LayoutPolicyX> x,
          raft::device_matrix_view<const InputType, IndexType, LayoutPolicyY> y,
          raft::device_matrix_view<OutputType, IndexType, LayoutPolicyZ> z,
          std::optional<ScalarViewType> alpha,
          std::optional<ScalarViewType> beta,
          std::optional<raft::device_vector_view<const OutputType, IndexType>> bias)
{
  RAFT_EXPECTS(raft::is_row_or_column_major(x), "X is not contiguous");
  RAFT_EXPECTS(raft::is_row_or_column_major(y), "Y is not contiguous");
  RAFT_EXPECTS(raft::is_row_or_column_major(z), "Z is not contiguous");

  RAFT_EXPECTS(x.extent(0) == z.extent(0), "Number of rows of X and Z should be equal");
  RAFT_EXPECTS(y.extent(1) == z.extent(1), "Number of columns of Y and Z should be equal");
  RAFT_EXPECTS(x.extent(1) == y.extent(0), "Number of columns of X and rows of Y should be equal");

  constexpr auto kXColMajor = std::is_same_v<typename decltype(x)::layout_type, raft::col_major>;
  constexpr auto kYColMajor = std::is_same_v<typename decltype(y)::layout_type, raft::col_major>;
  constexpr auto kZColMajor = std::is_same_v<typename decltype(z)::layout_type, raft::col_major>;

  // NB: the function type constraints only ever allow two view types, so using std::is_same_v is
  // fine
  constexpr auto kDeviceMode =
    std::is_same_v<ScalarViewType,
                   raft::device_scalar_view<OutputType, typename ScalarViewType::index_type>>;

  // NB: we rely on the implementation of matmul to set defaults
  OutputType* alpha_ptr = nullptr;
  OutputType* beta_ptr  = nullptr;
  if (alpha.has_value()) { alpha_ptr = alpha.value().data_handle(); }
  if (beta.has_value()) { beta_ptr = beta.value().data_handle(); }
  const OutputType* bias_ptr = nullptr;
  if (bias.has_value()) {
    RAFT_EXPECTS(bias.value().extent(0) == z.extent(kZColMajor ? 0 : 1),
                 "Size of bias should be equal to the number of %s of Z",
                 kZColMajor ? "rows" : "columns");
    bias_ptr = bias.value().data_handle();
  }

  if constexpr (kZColMajor) {
    return matmul<kDeviceMode, OutputType, InputType, InputType, OutputType>(
      res,
      !kXColMajor,
      !kYColMajor,
      static_cast<uint64_t>(z.extent(0)),
      static_cast<uint64_t>(z.extent(1)),
      static_cast<uint64_t>(x.extent(1)),
      alpha_ptr,
      x.data_handle(),
      static_cast<uint64_t>(x.extent(kXColMajor ? 0 : 1)),
      y.data_handle(),
      static_cast<uint64_t>(y.extent(kYColMajor ? 0 : 1)),
      beta_ptr,
      z.data_handle(),
      static_cast<uint64_t>(z.extent(0)),
      bias_ptr);
  } else {
    return matmul<kDeviceMode, OutputType, InputType, InputType, OutputType>(
      res,
      kYColMajor,
      kXColMajor,
      static_cast<uint64_t>(z.extent(1)),
      static_cast<uint64_t>(z.extent(0)),
      static_cast<uint64_t>(x.extent(1)),
      alpha_ptr,
      y.data_handle(),
      static_cast<uint64_t>(y.extent(kYColMajor ? 0 : 1)),
      x.data_handle(),
      static_cast<uint64_t>(x.extent(kXColMajor ? 0 : 1)),
      beta_ptr,
      z.data_handle(),
      static_cast<uint64_t>(z.extent(1)),
      bias_ptr);
  }
}

}  // namespace linalg::detail
}  // namespace raft
