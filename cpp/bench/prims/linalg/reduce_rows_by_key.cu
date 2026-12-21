/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <common/benchmark.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/linalg/reduce_rows_by_key.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_fp16.h>

#include <cstdint>
#include <vector>

namespace raft::bench::linalg {

struct rrbk_params {
  int64_t rows, cols;
  int64_t keys;
};

template <typename T, typename KeyT>
struct reduce_rows_by_key : public fixture {
  reduce_rows_by_key(const rrbk_params& p)
    : params(p),
      in(p.rows * p.cols, stream),
      out(p.keys * p.cols, stream),
      keys(p.rows, stream),
      workspace(p.rows, stream)
  {
    raft::random::RngState rng{42};
    raft::random::uniformInt(handle, rng, keys.data(), p.rows, (KeyT)0, (KeyT)p.keys);
  }

  void run_benchmark(::benchmark::State& state) override
  {
    loop_on_state(state, [this]() {
      raft::linalg::reduce_rows_by_key(in.data(),
                                       params.cols,
                                       keys.data(),
                                       workspace.data(),
                                       params.rows,
                                       params.cols,
                                       params.keys,
                                       out.data(),
                                       stream.get(),
                                       false);
    });
  }

 protected:
  rrbk_params params;
  rmm::device_uvector<T> in, out;
  rmm::device_uvector<KeyT> keys;
  rmm::device_uvector<char> workspace;
};  // struct reduce_rows_by_key

const std::vector<rrbk_params> kInputSizes{
  {10000, 128, 64},
  {100000, 128, 64},
  {1000000, 128, 64},
  {10000000, 128, 64},
  {10000, 128, 256},
  {100000, 128, 256},
  {1000000, 128, 256},
  {10000000, 128, 256},
  {10000, 128, 1024},
  {100000, 128, 1024},
  {1000000, 128, 1024},
  {10000000, 128, 1024},
  {10000, 128, 4096},
  {100000, 128, 4096},
  {1000000, 128, 4096},
  {10000000, 128, 4096},
};

RAFT_BENCH_REGISTER((reduce_rows_by_key<float, uint32_t>), "", kInputSizes);
RAFT_BENCH_REGISTER((reduce_rows_by_key<double, uint32_t>), "", kInputSizes);

struct half_input_op {
  RAFT_INLINE_FUNCTION __half operator()(int64_t i) const
  {
    return __float2half(0.5f + static_cast<float>(i % 1021) / 1024.f);
  }
};

enum class half_route { mean, fp32_div_cast };

// mean: reduce_rows_by_key<rows_by_key_op::mean>. fp32_div_cast: FP32 sums, divide, cast to FP16.
template <half_route Route>
struct reduce_means_by_key_half : public fixture {
  reduce_means_by_key_half(const rrbk_params& p)
    : fixture(true),
      params(p),
      in(p.rows * p.cols, stream),
      out(p.keys * p.cols, stream),
      keys(p.rows, stream),
      counts(p.keys, stream)
  {
    raft::random::RngState rng{42};
    raft::random::uniformInt(handle, rng, keys.data(), p.rows, uint32_t{0}, uint32_t(p.keys));
    raft::linalg::map_offset(
      handle, raft::make_device_vector_view(in.data(), p.rows * p.cols), half_input_op{});
    std::vector<uint32_t> h_keys(p.rows), h_counts(p.keys, 0);
    raft::update_host(h_keys.data(), keys.data(), p.rows, stream);
    raft::resource::sync_stream(handle, stream);
    for (auto k : h_keys) {
      ++h_counts[k];
    }
    raft::update_device(counts.data(), h_counts.data(), p.keys, stream);
    raft::resource::sync_stream(handle, stream);
  }

  void run(const raft::resources& res)
  {
    auto a =
      raft::make_device_matrix_view<const __half, int64_t>(in.data(), params.rows, params.cols);
    auto k = raft::make_device_vector_view<const uint32_t, int64_t>(keys.data(), params.rows);
    auto c = raft::make_device_vector_view<const uint32_t, int64_t>(counts.data(), params.keys);
    auto means =
      raft::make_device_matrix_view<__half, int64_t>(out.data(), params.keys, params.cols);
    if constexpr (Route == half_route::mean) {
      raft::linalg::reduce_rows_by_key<raft::linalg::rows_by_key_op::mean>(res, a, k, c, means);
    } else {
      auto sums = raft::make_device_matrix<float, int64_t>(res, params.keys, params.cols);
      raft::linalg::reduce_rows_by_key(in.data(),
                                       params.cols,
                                       keys.data(),
                                       static_cast<char*>(nullptr),
                                       params.rows,
                                       params.cols,
                                       params.keys,
                                       sums.data_handle(),
                                       raft::resource::get_cuda_stream(res).get(),
                                       true);
      auto sums_view = sums.view();
      raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(
        res, raft::make_const_mdspan(sums_view), c, sums_view, raft::div_checkzero_op{});
      raft::linalg::map(res, raft::make_const_mdspan(sums_view), means, raft::cast_op<__half>{});
    }
  }

  void run_benchmark(::benchmark::State& state) override
  {
    loop_on_state(state, [this]() { run(handle); });
  }

 protected:
  rrbk_params params;
  rmm::device_uvector<__half> in, out;
  rmm::device_uvector<uint32_t> keys, counts;
};  // struct reduce_means_by_key_half

const std::vector<rrbk_params> kHalfInputSizes{
  {1000000, 128, 1024},    // 1 tile
  {100000, 4096, 65536},   // 16 tiles
  {1000000, 1024, 65536},  // 4 tiles, each sorted
};

RAFT_BENCH_REGISTER((reduce_means_by_key_half<half_route::mean>), "", kHalfInputSizes);
RAFT_BENCH_REGISTER((reduce_means_by_key_half<half_route::fp32_div_cast>), "", kHalfInputSizes);

}  // namespace raft::bench::linalg
