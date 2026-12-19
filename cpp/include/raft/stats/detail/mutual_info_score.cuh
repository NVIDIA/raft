/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/**
 * @file mutual_info_score.cuh
 * @brief The Mutual Information is a measure of the similarity between two labels of
 *   the same data.This metric is independent of the absolute values of the labels:
 *   a permutation of the class or cluster label values won't change the
 *   score value in any way.
 *   This metric is furthermore symmetric.This can be useful to
 *   measure the agreement of two independent label assignments strategies
 *   on the same dataset when the real ground truth is not known.
 */
#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/core/interruptible.hpp>
#include <raft/linalg/reduce.cuh>
#include <raft/stats/contingency_matrix.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/block/block_reduce.cuh>

#include <math.h>

#include <algorithm>

namespace raft {
namespace stats {
namespace detail {

/**
 * @brief kernel to calculate the mutual info score
 * @param dContingencyMatrix: the contingency matrix corresponding to the two clusters
 * @param a: the row wise sum of the contingency matrix, which is also the bin counts of first
 * cluster array
 * @param b: the column wise sum of the contingency matrix, which is also the bin counts of second
 * cluster array
 * @param numUniqueClasses: number of unique classes
 * @param size: the size of array a and b (size of the contingency matrix is (size x size))
 * @param d_MI: pointer to the device memory that stores the aggregate mutual information
 */
template <typename T, int BLOCK_DIM_X, int BLOCK_DIM_Y>
RAFT_KERNEL mutual_info_kernel(const int* dContingencyMatrix,
                               const int* a,
                               const int* b,
                               int numUniqueClasses,
                               int size,
                               double* d_MI)
{
  // calculating the indices of pairs of datapoints compared by the current thread
  int j = threadIdx.x + blockIdx.x * blockDim.x;
  int i = threadIdx.y + blockIdx.y * blockDim.y;

  // thread-local variable to count the mutual info
  double localMI = 0.0;

  // the matrix index can exceed the int range
  const size_t idx = static_cast<size_t>(i) * numUniqueClasses + j;

  // the product of the marginals is evaluated as double, as it can exceed the int range
  if (i < numUniqueClasses && j < numUniqueClasses && a[i] != 0 && b[j] != 0 &&
      dContingencyMatrix[idx] != 0) {
    localMI +=
      (double(dContingencyMatrix[idx])) *
      (log(double(size) * double(dContingencyMatrix[idx])) - log(double(a[i]) * double(b[j])));
  }

  // specialize blockReduce for a 2D block of 1024 threads of type uint64_t
  typedef cub::BlockReduce<double, BLOCK_DIM_X, cub::BLOCK_REDUCE_WARP_REDUCTIONS, BLOCK_DIM_Y>
    BlockReduce;

  // Allocate shared memory for blockReduce
  __shared__ typename BlockReduce::TempStorage temp_storage;

  // summing up thread-local counts specific to a block
  localMI = BlockReduce(temp_storage).Sum(localMI);
  __syncthreads();

  // executed once per block
  if (threadIdx.x == 0 && threadIdx.y == 0) { raft::myAtomicAdd(d_MI, localMI); }
}

/**
 * @brief Function to calculate the mutual information between two clusters
 * <a href="https://en.wikipedia.org/wiki/Mutual_information">more info on mutual information</a>
 * @param dry_run: whether to run in dry-run mode
 * @param firstClusterArray: the array of classes of type T
 * @param secondClusterArray: the array of classes of type T
 * @param size: the size of the data points of type int
 * @param lowerLabelRange: the lower bound of the range of labels
 * @param upperLabelRange: the upper bound of the range of labels
 * @param stream: the cudaStream object
 */
template <typename T>
double mutual_info_score(bool dry_run,
                         const T* firstClusterArray,
                         const T* secondClusterArray,
                         int size,
                         T lowerLabelRange,
                         T upperLabelRange,
                         cudaStream_t stream)
{
  int numUniqueClasses = upperLabelRange - lowerLabelRange + 1;

  // the number of elements of the contingency matrix can exceed the int range
  const size_t contingencyMatrixSize = static_cast<size_t>(numUniqueClasses) * numUniqueClasses;

  // declaring, allocating and initializing memory for the contingency matrix
  rmm::device_uvector<int> dContingencyMatrix(contingencyMatrixSize, stream);
  if (!dry_run) {
    RAFT_CUDA_TRY(
      cudaMemsetAsync(dContingencyMatrix.data(), 0, contingencyMatrixSize * sizeof(int), stream));
  }

  // workspace allocation
  size_t workspaceSz = raft::stats::detail::getContingencyMatrixWorkspaceSize(
    dry_run, size, firstClusterArray, stream, lowerLabelRange, upperLabelRange);
  rmm::device_uvector<char> pWorkspace(workspaceSz, stream);

  // calculating the contingency matrix
  if (!dry_run) {
    raft::stats::contingencyMatrix(firstClusterArray,
                                   secondClusterArray,
                                   (int)size,
                                   (int*)dContingencyMatrix.data(),
                                   stream,
                                   (void*)pWorkspace.data(),
                                   workspaceSz,
                                   lowerLabelRange,
                                   upperLabelRange);
  }

  // creating device buffers for all the parameters involved in ARI calculation
  // device variables
  rmm::device_uvector<int> a(numUniqueClasses, stream);
  rmm::device_uvector<int> b(numUniqueClasses, stream);
  rmm::device_scalar<double> d_MI(stream);

  // host variables
  double h_MI;

  // initializing device memory
  if (!dry_run) {
    RAFT_CUDA_TRY(cudaMemsetAsync(a.data(), 0, numUniqueClasses * sizeof(int), stream));
    RAFT_CUDA_TRY(cudaMemsetAsync(b.data(), 0, numUniqueClasses * sizeof(int), stream));
    RAFT_CUDA_TRY(cudaMemsetAsync(d_MI.data(), 0, sizeof(double), stream));
  }

  // calculating the row-wise sums
  raft::linalg::detail::reduce<true, true, int, int, size_t>(
    dry_run, a.data(), dContingencyMatrix.data(), numUniqueClasses, numUniqueClasses, 0, stream);

  // calculating the column-wise sums
  raft::linalg::detail::reduce<true, false, int, int, size_t>(
    dry_run, b.data(), dContingencyMatrix.data(), numUniqueClasses, numUniqueClasses, 0, stream);

  if (dry_run) { return 0.0; }

  // kernel configuration
  static const int BLOCK_DIM_Y = 16, BLOCK_DIM_X = 16;
  dim3 numThreadsPerBlock(BLOCK_DIM_X, BLOCK_DIM_Y);
  dim3 numBlocks(raft::ceildiv<int>(numUniqueClasses, numThreadsPerBlock.x),
                 raft::ceildiv<int>(numUniqueClasses, numThreadsPerBlock.y));

  // calling the kernel
  raft::launch_kernel(stream,
                      numBlocks,
                      numThreadsPerBlock,
                      mutual_info_kernel<T, BLOCK_DIM_X, BLOCK_DIM_Y>,
                      dContingencyMatrix.data(),
                      a.data(),
                      b.data(),
                      numUniqueClasses,
                      size,
                      d_MI.data());

  // updating in the host memory
  h_MI = d_MI.value(stream);

  raft::interruptible::synchronize(stream);

  // MI must be non-negative
  return std::max(h_MI / size, 0.0);
}

};  // end namespace detail
};  // end namespace stats
};  // namespace raft
