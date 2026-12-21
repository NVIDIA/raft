/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef __REDUCE_ROWS_BY_KEY
#define __REDUCE_ROWS_BY_KEY

#pragma once

#include "detail/mean_rows_by_key.cuh"
#include "detail/reduce_rows_by_key.cuh"

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/reduce_rows_by_key_types.hpp>

#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace raft {
namespace linalg {

/**
 Small helper function to convert from int->char and char->int
 Transform ncols*nrows read of int in 2*nrows reads of int + ncols*rows reads of chars
**/
template <typename IteratorT1, typename IteratorT2>
void convert_array(IteratorT1 dst, IteratorT2 src, int n, cudaStream_t st)
{
  detail::convert_array(dst, src, n, st);
}

/**
 * @brief Computes the weighted reduction of matrix rows for each given key
 *
 * @tparam DataIteratorT Random-access iterator type, for reading input matrix
 *                       (may be a simple pointer type)
 * @tparam KeysIteratorT Random-access iterator type, for reading input keys
 *                       (may be a simple pointer type)
 * @tparam SumsT         Type of the output sums
 * @tparam IdxT          Index type
 *
 * @param[in]  d_A         Input data array (lda x nrows)
 * @param[in]  lda         Real row size for input data, d_A
 * @param[in]  d_keys      Keys for each row (1 x nrows)
 * @param[in]  d_weights   Weights for each observation in d_A (1 x nrows)
 * @param[out] d_keys_char Unused, kept for compatibility (formerly scratch for keys as char)
 * @param[in]  nrows       Number of rows in d_A and d_keys
 * @param[in]  ncols       Number of data columns in d_A
 * @param[in]  nkeys       Number of unique keys in d_keys
 * @param[out] d_sums      Row sums by key (ncols x d_keys)
 * @param[in]  stream      CUDA stream
 * @param[in]  reset_sums  Whether to reset the output sums to zero before reducing
 */
template <typename DataIteratorT,
          typename KeysIteratorT,
          typename WeightT,
          typename SumsT,
          typename IdxT>
void reduce_rows_by_key(const DataIteratorT d_A,
                        IdxT lda,
                        const KeysIteratorT d_keys,
                        const WeightT* d_weights,
                        char* d_keys_char,
                        IdxT nrows,
                        IdxT ncols,
                        IdxT nkeys,
                        SumsT* d_sums,
                        cudaStream_t stream,
                        bool reset_sums = true)
{
  detail::reduce_rows_by_key(
    d_A, lda, d_keys, d_weights, d_keys_char, nrows, ncols, nkeys, d_sums, stream, reset_sums);
}

/**
 * @brief Computes the reduction of matrix rows for each given key
 * @tparam DataIteratorT Random-access iterator type, for reading input matrix (may be a simple
 * pointer type)
 * @tparam KeysIteratorT Random-access iterator type, for reading input keys (may be a simple
 * pointer type)
 * @tparam SumsT         Type of the output sums
 * @tparam IdxT          Index type
 * @param[in]  d_A         Input data array (lda x nrows)
 * @param[in]  lda         Real row size for input data, d_A
 * @param[in]  d_keys      Keys for each row (1 x nrows)
 * @param      d_keys_char Unused, kept for compatibility (formerly scratch for keys as char)
 * @param[in]  nrows       Number of rows in d_A and d_keys
 * @param[in]  ncols       Number of data columns in d_A
 * @param[in]  nkeys       Number of unique keys in d_keys
 * @param[out] d_sums      Row sums by key (ncols x d_keys)
 * @param[in]  stream      CUDA stream
 * @param[in]  reset_sums  Whether to reset the output sums to zero before reducing
 */
template <typename DataIteratorT, typename KeysIteratorT, typename SumsT, typename IdxT>
void reduce_rows_by_key(const DataIteratorT d_A,
                        IdxT lda,
                        const KeysIteratorT d_keys,
                        char* d_keys_char,
                        IdxT nrows,
                        IdxT ncols,
                        IdxT nkeys,
                        SumsT* d_sums,
                        cudaStream_t stream,
                        bool reset_sums = true)
{
  typedef typename std::iterator_traits<DataIteratorT>::value_type DataType;
  reduce_rows_by_key(d_A,
                     lda,
                     d_keys,
                     static_cast<DataType*>(nullptr),
                     d_keys_char,
                     nrows,
                     ncols,
                     nkeys,
                     d_sums,
                     stream,
                     reset_sums);
}

/**
 * @defgroup reduce_rows_by_key Reduce Across Rows by Key
 * @{
 */

/**
 * @brief Computes the weighted sum-reduction of matrix rows for each given key
 * TODO: Support generic reduction lambdas https://github.com/rapidsai/raft/issues/860
 * @tparam ElementType data-type of input and output
 * @tparam KeyType data-type of keys
 * @tparam WeightType data-type of weights
 * @tparam IndexType index type
 * @param[in]  handle      raft::resources
 * @param[in]  d_A         Input raft::device_mdspan (ncols * nrows)
 * @param[in]  d_keys      Keys for each row raft::device_vector_view (1 x nrows)
 * @param[out] d_sums      Row sums by key raft::device_matrix_view (ncols x d_keys)
 * @param[in]  n_unique_keys       Number of unique keys in d_keys
 * @param[out] d_keys_char Unused, kept for compatibility (formerly scratch for keys as char),
 * raft::device_vector_view
 * @param[in]  d_weights   Weights for each observation in d_A raft::device_vector_view optional (1
 * x nrows)
 * @param[in]  reset_sums  Whether to reset the output sums to zero before reducing
 */
template <typename ElementType, typename KeyType, typename WeightType, typename IndexType>
void reduce_rows_by_key(
  raft::resources const& handle,
  raft::device_matrix_view<const ElementType, IndexType, raft::row_major> d_A,
  raft::device_vector_view<const KeyType, IndexType> d_keys,
  raft::device_matrix_view<ElementType, IndexType, raft::row_major> d_sums,
  IndexType n_unique_keys,
  raft::device_vector_view<char, IndexType> d_keys_char,
  std::optional<raft::device_vector_view<const WeightType, IndexType>> d_weights = std::nullopt,
  bool reset_sums                                                                = true)
{
  RAFT_EXPECTS(d_A.extent(0) == d_A.extent(0) && d_sums.extent(1) == n_unique_keys,
               "Output is not of size ncols * n_unique_keys");
  RAFT_EXPECTS(d_keys.extent(0) == d_A.extent(1), "Keys is not of size nrows");

  const bool dry_run = resource::get_dry_run_flag(handle);
  if (d_weights) {
    RAFT_EXPECTS(d_weights.value().extent(0) == d_A.extent(1), "Weights is not of size nrows");

    detail::reduce_rows_by_key(d_A.data_handle(),
                               d_A.extent(0),
                               d_keys.data_handle(),
                               d_weights.value().data_handle(),
                               d_keys_char.data_handle(),
                               d_A.extent(1),
                               d_A.extent(0),
                               n_unique_keys,
                               d_sums.data_handle(),
                               resource::get_cuda_stream(handle).get(),
                               reset_sums,
                               dry_run);
  } else {
    detail::reduce_rows_by_key(d_A.data_handle(),
                               d_A.extent(0),
                               d_keys.data_handle(),
                               d_keys_char.data_handle(),
                               d_A.extent(1),
                               d_A.extent(0),
                               n_unique_keys,
                               d_sums.data_handle(),
                               resource::get_cuda_stream(handle).get(),
                               reset_sums,
                               dry_run);
  }
}

/**
 * @brief Computes the mean of matrix rows for each given key, summing and dividing in FP32.
 *
 * Empty groups give 0. The views are (rows x columns), unlike in the sum overload above, which
 * takes the same row-major data as (ncols x nrows) and (ncols x n_unique_keys) views.
 *
 * A `float` output is summed in place. For a `__half` output the sums are built one column tile at
 * a time in an FP32 buffer of at most 64 MiB or 32 columns, whichever is larger. The sum runs again
 * for every tile, so with several tiles this can take longer than one sum into a full FP32 matrix.
 * The sum kernels may allocate more scratch of their own, for either output type.
 *
 * FP32 sums lose precision in very large groups: adding 1 has no effect from 2^24 on. In a `__half`
 * output, means of 65,520 or more in magnitude become infinite.
 *
 * Usage example:
 * @code{.cpp}
 *  #include <raft/core/device_mdarray.hpp>
 *  #include <raft/core/resources.hpp>
 *  #include <raft/linalg/reduce_rows_by_key.cuh>
 *
 *  // data: nrows x ncols device matrix of __half, keys: device vector of nrows,
 *  // counts: device vector of nkeys, all with int64_t indices
 *  auto means = raft::make_device_matrix<__half, int64_t>(res, nkeys, ncols);
 *  raft::linalg::reduce_rows_by_key<raft::linalg::rows_by_key_op::mean>(
 *    res,
 *    raft::make_const_mdspan(data.view()),
 *    raft::make_const_mdspan(keys.view()),
 *    raft::make_const_mdspan(counts.view()),
 *    means.view());
 * @endcode
 *
 * @tparam Op          The reduction, `rows_by_key_op::mean`
 * @tparam ElementType data-type of the input, at most as wide as `float`; integers above 2^24 in
 *                     magnitude lose precision in the FP32 sums
 * @tparam KeyType     data-type of keys
 * @tparam CountType   data-type of the group sizes
 * @tparam MeanType    data-type of the output, `__half` or `float`
 * @tparam IndexType   index type
 * @param[in]  handle   raft::resources
 * @param[in]  d_A      Input raft::device_matrix_view (nrows x ncols)
 * @param[in]  d_keys   Keys for each row raft::device_vector_view (1 x nrows), in
 *                      [0, n_unique_keys)
 * @param[in]  d_counts Number of rows with each key raft::device_vector_view (1 x n_unique_keys)
 * @param[out] d_means  Means by key raft::device_matrix_view (n_unique_keys x ncols)
 */
template <rows_by_key_op Op,
          typename ElementType,
          typename KeyType,
          typename CountType,
          typename MeanType,
          typename IndexType>
void reduce_rows_by_key(raft::resources const& handle,
                        raft::device_matrix_view<const ElementType, IndexType, raft::row_major> d_A,
                        raft::device_vector_view<const KeyType, IndexType> d_keys,
                        raft::device_vector_view<const CountType, IndexType> d_counts,
                        raft::device_matrix_view<MeanType, IndexType, raft::row_major> d_means)
{
  static_assert(std::is_same_v<MeanType, __half> || std::is_same_v<MeanType, float>,
                "The means are written as __half or float");
  static_assert(sizeof(ElementType) <= sizeof(float),
                "The input type must not be wider than float, the type of the sums");
  RAFT_EXPECTS(d_keys.extent(0) == d_A.extent(0), "Keys is not of size nrows");
  RAFT_EXPECTS(d_counts.extent(0) == d_means.extent(0), "Counts is not of size n_unique_keys");
  RAFT_EXPECTS(d_means.extent(1) == d_A.extent(1), "Output does not have ncols columns");

  detail::mean_rows_by_key(handle,
                           d_A.data_handle(),
                           d_keys.data_handle(),
                           d_counts.data_handle(),
                           d_means.data_handle(),
                           static_cast<int64_t>(d_A.extent(0)),
                           static_cast<int64_t>(d_A.extent(1)),
                           static_cast<int64_t>(d_means.extent(0)));
}

/** @} */  // end of group reduce_rows_by_key

};  // end namespace linalg
};  // end namespace raft

#endif
