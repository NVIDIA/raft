/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef __SPARSE_NORM_H
#define __SPARSE_NORM_H

#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/norm_types.hpp>
#include <raft/sparse/linalg/detail/norm.cuh>

namespace raft {
namespace sparse {
namespace linalg {

/**
 * @brief Perform L1 normalization on the rows of a given CSR-formatted sparse matrix
 *
 * @param ia: row_ind array
 * @param vals: data array
 * @param nnz: size of data array
 * @param m: size of row_ind array
 * @param result: l1 normalized data array
 * @param stream: cuda stream to use
 */
template <typename T, typename indT>
void csr_row_normalize_l1(const indT* ia,  // csr row ex_scan (sorted by row)
                          const T* vals,
                          indT nnz,  // array of values and number of non-zeros
                          int m,     // num rows in csr
                          T* result,
                          cudaStream_t stream)
{  // output array
  detail::csr_row_normalize_l1(ia, vals, nnz, m, result, stream);
}

/**
 * @brief Divide each row of a CSR-formatted sparse matrix by its largest value
 *
 * The divisor is the largest signed value in the row, not the largest absolute value, so this is
 * L_inf normalization only for non-negative data. Rows whose largest value is not greater than
 * std::numeric_limits<float>::min() (about 1.18e-38, regardless of T) are set to zero; this
 * includes rows whose values are all <= 0 and rows of tiny positive values such as 1e-40.
 *
 * @param ia: row_ind array
 * @param vals: data array
 * @param nnz: size of data array
 * @param m: size of row_ind array
 * @param result: normalized data array
 * @param stream: cuda stream to use
 */
template <typename T>
void csr_row_normalize_max(const int* ia,  // csr row ind array (sorted by row)
                           const T* vals,
                           int nnz,  // array of values and number of non-zeros
                           int m,    // num total rows in csr
                           T* result,
                           cudaStream_t stream)
{
  detail::csr_row_normalize_max(ia, vals, nnz, m, result, stream);
}

/**
 * @brief Compute row-wise norm of the input matrix and perform fin_op lambda
 *
 * Row-wise norm is useful while computing pairwise distance matrix, for
 * example.
 * This is used in many clustering algos like knn, kmeans, dbscan, etc...
 *
 * @tparam Type the data type
 * @tparam Lambda device final lambda
 * @tparam IdxType Integer type used to for addressing
 * @param handle raft handle
 * @param ia the input matrix row index array
 * @param data the input matrix nnz data
 * @param nnz number of elements in data
 * @param N number of rows
 * @param norm the output vector of row-wise norm, size [N]
 * @param type the type of norm to be applied
 * @param fin_op the final lambda op
 */
template <typename Type, typename IdxType = int, typename Lambda = raft::identity_op>
void rowNormCsr(raft::resources const& handle,
                const IdxType* ia,
                const Type* data,
                const IdxType nnz,
                const IdxType N,
                Type* norm,
                raft::linalg::NormType type,
                Lambda fin_op = raft::identity_op())
{
  detail::rowNormCsrCaller(
    ia, data, nnz, N, norm, type, fin_op, resource::get_cuda_stream(handle).get());
}

};  // end NAMESPACE linalg
};  // end NAMESPACE sparse
};  // namespace raft

#endif
