/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/detail/reduce_rows_by_key.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/kernel_launch.hpp>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace raft {
namespace linalg {
namespace detail {

// Writes the tile's means; with one tile over all columns, `means` is also the sums buffer.
template <typename MeanType, typename CountType>
RAFT_KERNEL finish_mean_kernel(const float* sums,
                               const CountType* counts,
                               MeanType* means,
                               int64_t tile_cols,
                               int64_t ncols,
                               int64_t col0,
                               int64_t n)
{
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  const int64_t key = i / tile_cols;
  const float count = static_cast<float>(counts[key]);
  means[key * ncols + col0 + i % tile_cols] =
    static_cast<MeanType>(raft::div_checkzero_op{}(sums[i], count));
}

/**
 * @brief Means of matrix rows per key: FP32 sums and division, `MeanType` (`__half` or `float`)
 * output. Empty groups give 0.
 *
 * For a `__half` output the sums are built one column tile at a time in an FP32 buffer of at most
 * 64 MiB or 32 columns, whichever is larger. The sum kernels may allocate more scratch of their
 * own, for either output type.
 *
 * @param[in]  d_A      Input data (nrows x ncols, row-major)
 * @param[in]  d_keys   Group of each row, in [0, nkeys)
 * @param[in]  d_counts Number of rows in each group (nkeys)
 * @param[out] d_means  Means (nkeys x ncols, row-major)
 */
template <typename ElementType, typename KeyType, typename CountType, typename MeanType>
void mean_rows_by_key(raft::resources const& handle,
                      const ElementType* d_A,
                      const KeyType* d_keys,
                      const CountType* d_counts,
                      MeanType* d_means,
                      int64_t nrows,
                      int64_t ncols,
                      int64_t nkeys)
{
  if (ncols == 0 || nkeys == 0) { return; }
  const auto stream  = resource::get_cuda_stream(handle).get();
  const bool dry_run = resource::get_dry_run_flag(handle);
  if (nrows == 0) {
    if (!dry_run) {
      RAFT_CUDA_TRY(cudaMemsetAsync(d_means, 0, nkeys * ncols * sizeof(MeanType), stream));
    }
    return;
  }

  constexpr int64_t kMaxScratchBytes = int64_t{64} << 20;
  const int64_t tile_cols =
    std::is_same_v<MeanType, float>
      ? ncols
      : std::min(ncols, std::max<int64_t>(32, kMaxScratchBytes / (4 * nkeys) / 32 * 32));
  auto tile_sums = raft::make_device_vector<float, int64_t>(
    handle, std::is_same_v<MeanType, float> ? 0 : tile_cols * nkeys);

  for (int64_t col0 = 0; col0 < ncols; col0 += tile_cols) {
    const int64_t width = std::min(tile_cols, ncols - col0);
    float* sums         = nullptr;
    if constexpr (std::is_same_v<MeanType, float>) {
      sums = d_means;
    } else {
      sums = tile_sums.data_handle();
    }
    // In a dry run d_A may be null or a small probe, so it must not be offset.
    reduce_rows_by_key(dry_run ? d_A : d_A + col0,
                       ncols,
                       d_keys,
                       static_cast<char*>(nullptr),
                       nrows,
                       width,
                       nkeys,
                       sums,
                       stream,
                       true,
                       dry_run);
    constexpr int64_t kBlock = 256;
    const int64_t n          = nkeys * width;
    raft::launch_kernel(handle,
                        dim3(static_cast<unsigned>((n + kBlock - 1) / kBlock)),
                        dim3(kBlock),
                        finish_mean_kernel<MeanType, CountType>,
                        static_cast<const float*>(sums),
                        d_counts,
                        d_means,
                        width,
                        ncols,
                        col0,
                        n);
  }
}

}  // namespace detail
}  // namespace linalg
}  // namespace raft
