/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include <raft/random/rng.cuh>
#include <raft/util/bitonic_sort.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <cuda/stream>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>

namespace raft::util {

constexpr int kMaxBlockSize = 512;
constexpr int kMaxCapacity  = 128;

struct test_spec {
  int n_inputs;
  int warp_width;
  int capacity;
  bool ascending;

  [[nodiscard]] auto len() const -> int { return n_inputs * warp_width * capacity; }
};

auto operator<<(std::ostream& os, const test_spec& ss) -> std::ostream&
{
  os << "spec{n_inputs: " << ss.n_inputs << ", input_len: " << (ss.warp_width * ss.capacity) << " ("
     << ss.warp_width << " * " << ss.capacity << ")";
  os << (ss.ascending ? "; asc}" : "; dsc}");
  return os;
}

template <int Capacity, typename T>
RAFT_KERNEL bitonic_kernel(T* arr, bool ascending, int warp_width, int n_inputs)
{
  const int tid          = blockDim.x * blockIdx.x + threadIdx.x;
  const int subwarp_id   = tid / warp_width;
  const int subwarp_lane = tid % warp_width;
  T local_arr[Capacity];  // NOLINT
  // Split the data into chunks of size `warp_width * Capacity`, each thread pointing
  // to the beginning of its stride within the chunk.
  T* per_thread_arr = arr + subwarp_id * warp_width * Capacity + subwarp_lane;

  if (subwarp_id < n_inputs) {
#pragma unroll
    for (int i = 0; i < Capacity; i++) {
      local_arr[i] = per_thread_arr[i * warp_width];
    }
  }

  bitonic<Capacity>(ascending, warp_width).sort(local_arr);

  if (subwarp_id < n_inputs) {
#pragma unroll
    for (int i = 0; i < Capacity; i++) {
      per_thread_arr[i * warp_width] = local_arr[i];
    }
  }
}

template <int Capacity>
struct bitonic_launch {
  template <typename T>
  static void run(const test_spec& spec, T* arr, cuda::stream_ref stream)
  {
    ASSERT(spec.capacity <= Capacity, "Invalid input: the requested capacity is too high.");
    ASSERT(spec.warp_width <= WarpSize,
           "Invalid input: the requested warp_width must be not larger than the WarpSize.");
    if constexpr (Capacity > 1) {
      if (spec.capacity < Capacity) {
        return bitonic_launch<std::max(1, Capacity / 2)>::run(spec, arr, stream);
      }
    }
    int max_block_size, min_grid_size;
    RAFT_CUDA_TRY(cudaOccupancyMaxPotentialBlockSize(
      &min_grid_size, &max_block_size, bitonic_kernel<Capacity, T>, 0, kMaxBlockSize));
    const int n_warps =
      ceildiv(std::min(spec.n_inputs * spec.warp_width, max_block_size), WarpSize);
    const int block_dim  = n_warps * WarpSize;
    const int n_subwarps = block_dim / spec.warp_width;
    const int grid_dim   = ceildiv(spec.n_inputs, n_subwarps);
    raft::launch_kernel(stream,
                        grid_dim,
                        block_dim,
                        bitonic_kernel<Capacity, T>,
                        arr,
                        spec.ascending,
                        spec.warp_width,
                        spec.n_inputs);
  }
};

template <typename T>
class BitonicTest : public testing::TestWithParam<test_spec> {  // NOLINT
 protected:
  const test_spec spec;  // NOLINT
  std::vector<T> in;     // NOLINT
  std::vector<T> out;    // NOLINT
  std::vector<T> ref;    // NOLINT
  raft::resources handle_;

  void segmented_sort(std::vector<T>& vec, int k, bool ascending)  // NOLINT
  {
    std::vector<int> p(vec.size());
    std::iota(p.begin(), p.end(), 0);
    std::sort(p.begin(), p.end(), [&vec, k, ascending](int i, int j) {
      const int ik = i / k;
      const int jk = j / k;
      if (ik == jk) { return ascending ? vec[i] < vec[j] : vec[i] > vec[j]; }
      return ik < jk;
    });
    for (auto i = int(vec.size()) - 1; i > 0; i--) {
      auto j = p[i];
      while (j > i)
        j = p[j];
      std::swap(vec[j], vec[i]);
    }
  }

  void fill_random(rmm::device_uvector<T>& arr)
  {
    raft::random::RngState rng(42);
    if constexpr (std::is_floating_point_v<T>) {
      return raft::random::normal(handle_, rng, arr.data(), arr.size(), T(10), T(100));
    }
    if constexpr (std::is_integral_v<T>) {
      return raft::random::normalInt(handle_, rng, arr.data(), arr.size(), T(10), T(100));
    }
  }

 public:
  explicit BitonicTest()
    : spec(testing::TestWithParam<test_spec>::GetParam()),
      in(spec.len()),
      out(spec.len()),
      ref(spec.len())
  {
    auto stream = resource::get_cuda_stream(handle_);

    // generate input
    rmm::device_uvector<T> arr_d(spec.len(), stream);
    fill_random(arr_d);
    update_host(in.data(), arr_d.data(), arr_d.size(), stream);

    // calculate the results
    bitonic_launch<kMaxCapacity>::run(spec, arr_d.data(), stream);
    update_host(out.data(), arr_d.data(), arr_d.size(), stream);

    // make sure the results are available on host
    stream.sync();

    // calculate the reference
    std::copy(in.begin(), in.end(), ref.begin());
    segmented_sort(ref, spec.warp_width * spec.capacity, spec.ascending);
  }

  void run() { ASSERT_TRUE(hostVecMatch(ref, out, Compare<T>())); }
};

auto inputs = ::testing::Values(test_spec{1, 1, 1, true},
                                test_spec{1, 2, 1, true},
                                test_spec{1, 4, 1, true},
                                test_spec{1, 8, 1, true},
                                test_spec{1, 16, 1, false},
                                test_spec{1, 32, 1, false},
                                test_spec{1, 32, 2, false},
                                test_spec{1, 32, 4, true},
                                test_spec{1, 32, 8, true},
                                test_spec{5, 32, 2, true},
                                test_spec{7, 16, 4, true},
                                test_spec{7, 8, 2, true},
                                test_spec{70, 4, 32, true},
                                test_spec{70, 1, 64, true},
                                test_spec{70, 2, 128, false});

using Floats = BitonicTest<float>;                     // NOLINT
TEST_P(Floats, Run) { run(); }                         // NOLINT
INSTANTIATE_TEST_CASE_P(BitonicTest, Floats, inputs);  // NOLINT

using Ints = BitonicTest<int>;                       // NOLINT
TEST_P(Ints, Run) { run(); }                         // NOLINT
INSTANTIATE_TEST_CASE_P(BitonicTest, Ints, inputs);  // NOLINT

using Doubles = BitonicTest<double>;                    // NOLINT
TEST_P(Doubles, Run) { run(); }                         // NOLINT
INSTANTIATE_TEST_CASE_P(BitonicTest, Doubles, inputs);  // NOLINT

using UInts32 = BitonicTest<uint32_t>;                  // NOLINT
TEST_P(UInts32, Run) { run(); }                         // NOLINT
INSTANTIATE_TEST_CASE_P(BitonicTest, UInts32, inputs);  // NOLINT

using Ints64 = BitonicTest<int64_t>;                   // NOLINT
TEST_P(Ints64, Run) { run(); }                         // NOLINT
INSTANTIATE_TEST_CASE_P(BitonicTest, Ints64, inputs);  // NOLINT

template <int Capacity, bool TieBreak, typename KeyT>
RAFT_KERNEL bitonic_kv_kernel(
  KeyT* keys, int64_t* idx, uint32_t* extra, bool ascending, int warp_width, int n_inputs)
{
  const int tid          = blockDim.x * blockIdx.x + threadIdx.x;
  const int subwarp_id   = tid / warp_width;
  const int subwarp_lane = tid % warp_width;
  KeyT local_k[Capacity]{};      // NOLINT
  int64_t local_i[Capacity]{};   // NOLINT
  uint32_t local_e[Capacity]{};  // NOLINT
  const int base = subwarp_id * warp_width * Capacity + subwarp_lane;

  if (subwarp_id < n_inputs) {
#pragma unroll
    for (int i = 0; i < Capacity; i++) {
      local_k[i] = keys[base + i * warp_width];
      local_i[i] = idx[base + i * warp_width];
      local_e[i] = extra[base + i * warp_width];
    }
  }

  bitonic<Capacity, TieBreak>(ascending, warp_width).sort(local_k, local_i, local_e);

  if (subwarp_id < n_inputs) {
#pragma unroll
    for (int i = 0; i < Capacity; i++) {
      keys[base + i * warp_width]  = local_k[i];
      idx[base + i * warp_width]   = local_i[i];
      extra[base + i * warp_width] = local_e[i];
    }
  }
}

template <int Capacity, bool TieBreak, typename KeyT>
void run_kv_case(int warp_width,
                 bool ascending,
                 const std::vector<KeyT>& h_k_in,
                 const std::vector<int64_t>& h_i_in,
                 const std::vector<uint32_t>& h_e_in,
                 bool check_nan_multiset = false)
{
  raft::resources handle;
  auto stream         = resource::get_cuda_stream(handle);
  const int seg       = warp_width * Capacity;
  const int n_inputs  = static_cast<int>(h_k_in.size()) / seg;
  const int n_warps   = ceildiv(std::min(n_inputs * warp_width, kMaxBlockSize), WarpSize);
  const int block_dim = n_warps * WarpSize;
  const int grid_dim  = ceildiv(n_inputs, block_dim / warp_width);

  rmm::device_uvector<KeyT> d_k(h_k_in.size(), stream);
  rmm::device_uvector<int64_t> d_i(h_i_in.size(), stream);
  rmm::device_uvector<uint32_t> d_e(h_e_in.size(), stream);
  update_device(d_k.data(), h_k_in.data(), h_k_in.size(), stream);
  update_device(d_i.data(), h_i_in.data(), h_i_in.size(), stream);
  update_device(d_e.data(), h_e_in.data(), h_e_in.size(), stream);

  raft::launch_kernel(stream,
                      grid_dim,
                      block_dim,
                      bitonic_kv_kernel<Capacity, TieBreak, KeyT>,
                      d_k.data(),
                      d_i.data(),
                      d_e.data(),
                      ascending,
                      warp_width,
                      n_inputs);

  std::vector<KeyT> h_k_out(h_k_in.size());
  std::vector<int64_t> h_i_out(h_i_in.size());
  std::vector<uint32_t> h_e_out(h_e_in.size());
  update_host(h_k_out.data(), d_k.data(), d_k.size(), stream);
  update_host(h_i_out.data(), d_i.data(), d_i.size(), stream);
  update_host(h_e_out.data(), d_e.data(), d_e.size(), stream);
  stream.sync();

  for (int s = 0; s < n_inputs; ++s) {
    using Elem = std::tuple<KeyT, int64_t, uint32_t>;
    std::vector<Elem> got(seg);
    std::vector<Elem> ref(seg);
    for (int j = 0; j < seg; ++j) {
      got[j] = {h_k_out[s * seg + j], h_i_out[s * seg + j], h_e_out[s * seg + j]};
      ref[j] = {h_k_in[s * seg + j], h_i_in[s * seg + j], h_e_in[s * seg + j]};
    }
    if (check_nan_multiset) {
      auto by_extra = [](const Elem& a, const Elem& b) { return std::get<2>(a) < std::get<2>(b); };
      std::sort(got.begin(), got.end(), by_extra);
      std::sort(ref.begin(), ref.end(), by_extra);
      for (int j = 0; j < seg; ++j) {
        EXPECT_EQ(std::get<1>(got[j]), std::get<1>(ref[j]));
        EXPECT_EQ(std::get<2>(got[j]), std::get<2>(ref[j]));
        if constexpr (std::is_floating_point_v<KeyT>) {
          EXPECT_EQ(std::isnan(std::get<0>(got[j])), std::isnan(std::get<0>(ref[j])));
          if (!std::isnan(std::get<0>(ref[j]))) {
            EXPECT_EQ(std::get<0>(got[j]), std::get<0>(ref[j]));
          }
        }
      }
      continue;
    }

    std::sort(ref.begin(), ref.end(), [ascending](const Elem& a, const Elem& b) {
      if (std::get<0>(a) != std::get<0>(b)) {
        return ascending ? (std::get<0>(a) < std::get<0>(b)) : (std::get<0>(a) > std::get<0>(b));
      }
      return ascending ? (std::get<1>(a) < std::get<1>(b)) : (std::get<1>(a) > std::get<1>(b));
    });
    for (int j = 0; j < seg; ++j) {
      EXPECT_EQ(std::get<0>(got[j]), std::get<0>(ref[j]))
        << "ww=" << warp_width << " cap=" << Capacity << " tie=" << TieBreak << " asc=" << ascending
        << " seg=" << s << " pos=" << j;
      if constexpr (TieBreak) {
        EXPECT_EQ(std::get<1>(got[j]), std::get<1>(ref[j]))
          << "ww=" << warp_width << " cap=" << Capacity << " asc=" << ascending << " seg=" << s
          << " pos=" << j;
      }
    }
    // Verify exact multiset preservation across both payloads (no loss or duplication on ties).
    auto by_extra = [](const Elem& a, const Elem& b) { return std::get<2>(a) < std::get<2>(b); };
    std::sort(got.begin(), got.end(), by_extra);
    std::sort(ref.begin(), ref.end(), by_extra);
    EXPECT_EQ(got, ref) << "ww=" << warp_width << " cap=" << Capacity << " tie=" << TieBreak
                        << " asc=" << ascending << " seg=" << s;
  }
}

TEST(BitonicKeyValueTest, MultiPayloadTiesAndEdgeCases)
{
  std::mt19937_64 rng(2026);
  for (int ww : {1, 2, 4, 8, 16, 32}) {
    for (bool asc : {false, true}) {
      const int n_inputs = 8;
      // Capacity = 1 and Capacity = 2
      auto make_float_inputs = [&](int cap) {
        const int seg   = ww * cap;
        const int total = n_inputs * seg;
        std::vector<float> k(total);
        std::vector<int64_t> idx(total);
        std::vector<uint32_t> extra(total);
        for (int s = 0; s < n_inputs; ++s) {
          for (int j = 0; j < seg; ++j) {
            const int p = s * seg + j;
            extra[p]    = static_cast<uint32_t>(p);
            idx[p]      = static_cast<int64_t>(seg - 1 - j);
            if (s == 0) {
              k[p] = 1.0f;  // all-equal keys
            } else if (s == 1) {
              k[p] = (j & 1) ? -0.0f : +0.0f;  // signed zeros
            } else if (s == 2) {
              k[p]   = 2.0f;
              idx[p] = static_cast<int64_t>(j / 2);  // equal keys AND equal indices
            } else if (s == 3) {
              k[p] = (j % 4 == 0) ? std::numeric_limits<float>::infinity()
                                  : ((j % 4 == 1) ? -std::numeric_limits<float>::infinity()
                                                  : static_cast<float>(j % 3));
            } else if (s == 4) {
              k[p] = static_cast<float>(rng() % 4);  // heavy ties
            } else {
              k[p] = static_cast<float>(static_cast<int32_t>(rng() % 1000) - 500) * 0.25f;
            }
          }
        }
        return std::make_tuple(k, idx, extra);
      };

      {
        auto [k, idx, extra] = make_float_inputs(1);
        run_kv_case<1, false, float>(ww, asc, k, idx, extra);
        run_kv_case<1, true, float>(ww, asc, k, idx, extra);
      }
      {
        auto [k, idx, extra] = make_float_inputs(2);
        run_kv_case<2, false, float>(ww, asc, k, idx, extra);
        run_kv_case<2, true, float>(ww, asc, k, idx, extra);
      }

      // NaN multiset preservation: no element loss or duplication.
      {
        const int seg = ww;
        std::vector<float> k(seg);
        std::vector<int64_t> idx(seg);
        std::vector<uint32_t> extra(seg);
        for (int j = 0; j < seg; ++j) {
          k[j] =
            (j % 5 == 0) ? std::numeric_limits<float>::quiet_NaN() : static_cast<float>(seg - j);
          idx[j]   = static_cast<int64_t>(100 + j);
          extra[j] = static_cast<uint32_t>(j);
        }
        run_kv_case<1, false, float>(ww, asc, k, idx, extra, /*check_nan_multiset=*/true);
        run_kv_case<1, true, float>(ww, asc, k, idx, extra, /*check_nan_multiset=*/true);
      }
    }
  }
}

}  // namespace raft::util
