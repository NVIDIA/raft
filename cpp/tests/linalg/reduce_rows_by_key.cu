/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/reduce_rows_by_key.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <cuda_fp16.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace raft {
namespace linalg {

template <typename Type>
RAFT_KERNEL naiveReduceRowsByKeyKernel(const Type* d_A,
                                       int lda,
                                       uint32_t* d_keys,
                                       const Type* d_weight,
                                       char* d_char_keys,
                                       int nrows,
                                       int ncols,
                                       int nkeys,
                                       Type* d_sums)
{
  int c = threadIdx.x + blockIdx.x * blockDim.x;
  if (c >= ncols) return;
  int this_key = threadIdx.y + blockIdx.y * blockDim.y;

  Type sum = 0.0;
  for (int r = 0; r < nrows; r++) {
    if (this_key != d_keys[r]) continue;
    Type wt = 1;
    if (d_weight) wt = d_weight[r];
    sum += d_A[lda * r + c] * wt;
  }
  d_sums[this_key * ncols + c] = sum;
}
template <typename Type>
void naiveReduceRowsByKey(const Type* d_A,
                          int lda,
                          uint32_t* d_keys,
                          const Type* d_weight,
                          char* d_char_keys,
                          int nrows,
                          int ncols,
                          int nkeys,
                          Type* d_sums,
                          cudaStream_t stream)
{
  cudaMemset(d_sums, 0, sizeof(Type) * nkeys * ncols);

  raft::launch_kernel(stream,
                      dim3((ncols + 31) / 32, nkeys),
                      dim3(32, 1),
                      naiveReduceRowsByKeyKernel,
                      d_A,
                      lda,
                      d_keys,
                      d_weight,
                      d_char_keys,
                      nrows,
                      ncols,
                      nkeys,
                      d_sums);
}

template <typename T>
struct ReduceRowsInputs {
  T tolerance;
  int nobs;
  uint32_t cols;
  uint32_t nkeys;
  unsigned long long int seed;
  bool weighted;
  T max_weight;
};

template <typename T>
::std::ostream& operator<<(::std::ostream& os, const ReduceRowsInputs<T>& dims)
{
  return os;
}

template <typename T>
class ReduceRowTest : public ::testing::TestWithParam<ReduceRowsInputs<T>> {
 public:
  ReduceRowTest()
    : params(::testing::TestWithParam<ReduceRowsInputs<T>>::GetParam()),
      stream(resource::get_cuda_stream(handle).get()),
      in(params.nobs * params.cols, stream),
      out(params.nkeys * params.cols, stream),
      out_ref(params.nkeys * params.cols, stream),
      keys(params.nobs, stream),
      scratch_buf(params.nobs, stream)
  {
  }

 protected:
  void SetUp() override
  {
    raft::random::RngState r(params.seed);
    raft::random::RngState r_int(params.seed);

    uint32_t nobs  = params.nobs;
    uint32_t cols  = params.cols;
    uint32_t nkeys = params.nkeys;
    uniform(handle, r, in.data(), nobs * cols, T(0.0), T(2.0 / nobs));
    uniformInt(handle, r_int, keys.data(), nobs, (uint32_t)0, nkeys);

    rmm::device_uvector<T> weight(0, stream);
    if (params.weighted) {
      weight.resize(nobs, stream);
      raft::random::RngState r(params.seed);
      uniform(handle, r, weight.data(), nobs, T(1), params.max_weight);
    }

    naiveReduceRowsByKey(in.data(),
                         cols,
                         keys.data(),
                         params.weighted ? weight.data() : nullptr,
                         scratch_buf.data(),
                         nobs,
                         cols,
                         nkeys,
                         out_ref.data(),
                         stream);
    auto input_view = raft::make_device_matrix_view<const T>(
      in.data(), params.cols, static_cast<uint32_t>(params.nobs));
    auto output_view = raft::make_device_matrix_view(out.data(), params.cols, params.nkeys);
    auto keys_view   = raft::make_device_vector_view<const uint32_t>(
      keys.data(), static_cast<uint32_t>(params.nobs));
    auto scratch_buf_view =
      raft::make_device_vector_view(scratch_buf.data(), static_cast<uint32_t>(params.nobs));
    std::optional<raft::device_vector_view<const T>> weights_view;
    if (params.weighted) {
      weights_view.emplace(weight.data(), static_cast<uint32_t>(params.nobs));
    }

    reduce_rows_by_key(
      handle, input_view, keys_view, output_view, params.nkeys, scratch_buf_view, weights_view);
    resource::sync_stream(handle, stream);
  }

 protected:
  ReduceRowsInputs<T> params;
  raft::resources handle;
  cudaStream_t stream = 0;

  int device_count = 0;
  rmm::device_uvector<T> in, out, out_ref;
  rmm::device_uvector<uint32_t> keys;
  rmm::device_uvector<char> scratch_buf;
};

// ReduceRowTestFloat
// 128 Obs, 32 cols, 6 clusters
const std::vector<ReduceRowsInputs<float>> inputsf2 = {{0.000001f, 128, 32, 6, 1234ULL, false},
                                                       {0.000001f, 128, 32, 6, 1234ULL, true, 1.0},
                                                       {0.000001f, 128, 32, 6, 1234ULL, true, 2.0}};
typedef ReduceRowTest<float> ReduceRowTestF;
TEST_P(ReduceRowTestF, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<float>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests, ReduceRowTestF, ::testing::ValuesIn(inputsf2));

// ReduceRowTestDouble
// 128 Obs, 32 cols, 6 clusters, double precision
const std::vector<ReduceRowsInputs<double>> inputsd2 = {
  {0.00000001, 128, 32, 6, 1234ULL, false},
  {0.00000001, 128, 32, 6, 1234ULL, true, 2.0},
  {0.00000001, 128, 32, 6, 1234ULL, true, 8.0}};
typedef ReduceRowTest<double> ReduceRowTestD;
TEST_P(ReduceRowTestD, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<double>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests, ReduceRowTestD, ::testing::ValuesIn(inputsd2));

// ReduceRowTestFewKeys
// 128 Obs, 32-128 cols, 3-10 clusters
const std::vector<ReduceRowsInputs<float>> inputsf_small_nkey = {
  {0.000001f, 128, 32, 3, 1234ULL, false},
  {0.000001f, 128, 32, 3, 1234ULL, true, 5.0},
  {0.000001f, 128, 32, 3, 1234ULL, true, 8.0},
  {0.00001f, 10000, 128, 10, 1234ULL, true, 4.0}};  // widest few-keys rows
typedef ReduceRowTest<float> ReduceRowTestFewKeys;
TEST_P(ReduceRowTestFewKeys, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<float>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowTestFewKeys,
                        ::testing::ValuesIn(inputsf_small_nkey));

// ReduceRowTestBigSpace
// 512 Obs, 1024 cols, 32 clusters, double precision
const std::vector<ReduceRowsInputs<double>> inputsd_big_space = {
  {0.00000001, 512, 1024, 40, 1234ULL, false},
  {0.00000001, 512, 1024, 40, 1234ULL, true, 4.0},
  {0.00000001, 512, 1024, 40, 1234ULL, true, 16.0}};
typedef ReduceRowTest<double> ReduceRowTestBigSpace;
TEST_P(ReduceRowTestBigSpace, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<double>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowTestBigSpace,
                        ::testing::ValuesIn(inputsd_big_space));

// ReduceRowTestManyObs
// 100000 Obs, 37 cols, 32 clusters
const std::vector<ReduceRowsInputs<float>> inputsf_many_obs = {
  {0.00001f, 100000, 37, 32, 1234ULL, false},
  {0.00001f, 100000, 37, 32, 1234ULL, true, 4.0},
  {0.00001f, 100000, 37, 32, 1234ULL, true, 16.0}};
typedef ReduceRowTest<float> ReduceRowTestManyObs;
TEST_P(ReduceRowTestManyObs, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<float>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowTestManyObs,
                        ::testing::ValuesIn(inputsf_many_obs));

// ReduceRowTestManyClusters
// 100000 Obs, 37 cols, 2048 clusters
const std::vector<ReduceRowsInputs<float>> inputsf_many_cluster = {
  {0.00001f, 100000, 37, 2048, 1234ULL, false},
  {0.00001f, 100000, 37, 2048, 1234ULL, true, 32.0},
  {0.00001f, 100000, 37, 2048, 1234ULL, true, 16.0}};
typedef ReduceRowTest<float> ReduceRowTestManyClusters;
TEST_P(ReduceRowTestManyClusters, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<float>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowTestManyClusters,
                        ::testing::ValuesIn(inputsf_many_cluster));

// ReduceRowTestLargeClustersAndCols
// 100000 Obs, 5000 cols, 3072 clusters: Should trigger the vectorized kernel on GPU newer than 9.0.
const std::vector<ReduceRowsInputs<float>> inputsf_vectorized = {
  {0.00001f, 100000, 5000, 3072, 1234ULL, false},
  {0.00001f, 100000, 5000, 3072, 1234ULL, true, 32.0},
  {0.00001f, 100000, 5000, 3072, 1234ULL, true, 16.0}};
typedef ReduceRowTest<float> ReduceRowTestLargeClustersAndCols;
TEST_P(ReduceRowTestLargeClustersAndCols, Result)
{
  ASSERT_TRUE(raft::devArrMatch(out_ref.data(),
                                out.data(),
                                params.cols * params.nkeys,
                                raft::CompareApprox<float>(params.tolerance)));
}
INSTANTIATE_TEST_CASE_P(ReduceRowTests,
                        ReduceRowTestLargeClustersAndCols,
                        ::testing::ValuesIn(inputsf_vectorized));

TEST(ReduceRowsByKeyDryRun, SortedPathAllocations)
{
  raft::resources handle;
  auto stream           = resource::get_cuda_stream(handle).get();
  constexpr int nrows   = 100000;
  constexpr int ncols   = 64;
  constexpr int nkeys   = 1024;
  constexpr int end_bit = 10;  // > 8 bits so that >1 radix passes
  rmm::device_uvector<float> in(nrows * ncols, stream);
  rmm::device_uvector<float> sums(nkeys * ncols, stream);
  rmm::device_uvector<uint32_t> keys(nrows, stream);
  raft::random::RngState r(1234ULL);
  uniformInt(handle, r, keys.data(), nrows, 0u, uint32_t{nkeys});
  RAFT_CUDA_TRY(cudaMemsetAsync(in.data(), 0, in.size() * sizeof(float), stream));

  size_t sort_bytes = 0;
  cub::DoubleBuffer<uint32_t> sort_keys, sort_values;
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(
    nullptr, sort_bytes, sort_keys, sort_values, nrows, 0, end_bit, stream));
  const size_t expected = 4 * nrows * sizeof(uint32_t) + sort_bytes;

  auto action = [&](raft::resources const& res) {
    detail::sum_rows_by_key_rowmajor_sorted(in.data(),
                                            ncols,
                                            keys.data(),
                                            static_cast<const float*>(nullptr),
                                            nrows,
                                            ncols,
                                            nkeys,
                                            sums.data(),
                                            resource::get_cuda_stream(res).get(),
                                            resource::get_dry_run_flag(res));
  };
  const auto dry = raft::util::dry_run_execute(handle, action);
  EXPECT_EQ(dry.device_global, expected);
  execute_with_dry_run_check(handle, action, alloc_behavior::ARGUMENT_DRIVEN, expected);
}

TEST(ReduceRowsByKeyDryRun, FewKeysPathAllocations)
{
  raft::resources handle;
  auto stream         = resource::get_cuda_stream(handle).get();
  constexpr int nrows = 100000;
  constexpr int ncols = 16;
  constexpr int nkeys = 8;
  rmm::device_uvector<float> in(nrows * ncols, stream);
  rmm::device_uvector<float> sums(nkeys * ncols, stream);
  rmm::device_uvector<uint32_t> keys(nrows, stream);
  raft::random::RngState r(1234ULL);
  uniformInt(handle, r, keys.data(), nrows, 0u, uint32_t{nkeys});
  RAFT_CUDA_TRY(cudaMemsetAsync(in.data(), 0, in.size() * sizeof(float), stream));

  auto action = [&](raft::resources const& res) {
    detail::sum_rows_by_key_rowmajor_few_keys(in.data(),
                                              ncols,
                                              keys.data(),
                                              static_cast<const float*>(nullptr),
                                              nrows,
                                              ncols,
                                              nkeys,
                                              sums.data(),
                                              resource::get_cuda_stream(res).get(),
                                              resource::get_dry_run_flag(res));
  };
  // 2 blocks for this input size
  execute_with_dry_run_check(
    handle, action, alloc_behavior::ARGUMENT_DRIVEN, 2 * nkeys * ncols * sizeof(float));
}

TEST(ReduceRowsByKeyFewKeys, SumDeterminism)
{
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle).get();
  for (auto [nrows, ncols, nkeys] : {std::array<int, 3>{500, 4, 4},
                                     std::array<int, 3>{300, 3, 3},
                                     std::array<int, 3>{100000, 16, 8}}) {
    rmm::device_uvector<float> in(nrows * ncols, stream), out(nkeys * ncols, stream);
    rmm::device_uvector<uint32_t> keys(nrows, stream);
    ASSERT_EQ(
      detail::sum_rows_by_key_select_kernel(in.data(), ncols, nrows, ncols, nkeys, out.data())
        .kernel,
      detail::sum_rows_by_key_kernel::few_keys);
    raft::random::RngState r(1234ULL);
    uniform(handle, r, in.data(), in.size(), -1.f, 1.f);
    uniformInt(handle, r, keys.data(), nrows, 0u, uint32_t(nkeys));

    // Bitwise identical across runs.
    std::vector<float> first(out.size()), cur(out.size());
    for (int run = 0; run < 10; ++run) {
      reduce_rows_by_key(in.data(),
                         ncols,
                         keys.data(),
                         static_cast<char*>(nullptr),
                         nrows,
                         ncols,
                         nkeys,
                         out.data(),
                         stream);
      raft::update_host((run == 0 ? first : cur).data(), out.data(), out.size(), stream);
      resource::sync_stream(handle, stream);
      if (run > 0) {
        EXPECT_EQ(0, std::memcmp(first.data(), cur.data(), first.size() * sizeof(float)))
          << "{nrows=" << nrows << ", ncols=" << ncols << ", nkeys=" << nkeys << "}: run " << run
          << " differs from run 0";
      }
    }
  }
}

template <typename MeanType, typename IndexType = int64_t, typename ElementType>
std::vector<MeanType> run_mean_rows_by_key(raft::resources const& handle,
                                           const std::vector<ElementType>& h_in,
                                           const std::vector<int64_t>& h_keys,
                                           const std::vector<int32_t>& h_counts,
                                           int64_t ncols,
                                           MeanType fill)
{
  auto stream      = resource::get_cuda_stream(handle).get();
  const int64_t nr = h_keys.size();
  const int64_t nk = h_counts.size();
  rmm::device_uvector<ElementType> in(h_in.size(), stream);
  rmm::device_uvector<int64_t> keys(nr, stream);
  rmm::device_uvector<int32_t> counts(nk, stream);
  rmm::device_uvector<MeanType> out(nk * ncols, stream);
  std::vector<MeanType> h_out(nk * ncols, fill);
  raft::update_device(in.data(), h_in.data(), h_in.size(), stream);
  raft::update_device(keys.data(), h_keys.data(), nr, stream);
  raft::update_device(counts.data(), h_counts.data(), nk, stream);
  raft::update_device(out.data(), h_out.data(), h_out.size(), stream);

  reduce_rows_by_key<rows_by_key_op::mean>(
    handle,
    raft::make_device_matrix_view<const ElementType, IndexType>(in.data(), nr, ncols),
    raft::make_device_vector_view<const int64_t, IndexType>(keys.data(), nr),
    raft::make_device_vector_view<const int32_t, IndexType>(counts.data(), nk),
    raft::make_device_matrix_view<MeanType, IndexType>(out.data(), nk, ncols));
  raft::update_host(h_out.data(), out.data(), h_out.size(), stream);
  resource::sync_stream(handle, stream);
  return h_out;
}

// Whole-number inputs in [-16, 16] make the FP32 sums exact in any order, so the comparison is
// bitwise. Only even keys occur, so every odd group is empty.
template <typename MeanType, typename ElementType = __half, typename IndexType = int64_t>
void check_mean_matches_reference(int64_t nrows, int64_t ncols, int64_t nkeys)
{
  raft::resources handle;
  std::mt19937 gen(1234);
  std::uniform_int_distribution<int> value(-16, 16);
  std::uniform_int_distribution<int64_t> half_key(0, nkeys / 2 - 1);

  std::vector<ElementType> h_in(nrows * ncols);
  std::vector<int64_t> h_keys(nrows);
  std::vector<int32_t> h_counts(nkeys, 0);
  std::vector<float> sums(nkeys * ncols, 0.f);
  for (auto& x : h_in) {
    x = static_cast<ElementType>(static_cast<float>(value(gen)));
  }
  for (int64_t r = 0; r < nrows; ++r) {
    h_keys[r] = 2 * half_key(gen);
    h_counts[h_keys[r]]++;
    for (int64_t c = 0; c < ncols; ++c) {
      sums[h_keys[r] * ncols + c] += static_cast<float>(h_in[r * ncols + c]);
    }
  }

  const auto out = run_mean_rows_by_key<MeanType, IndexType>(
    handle, h_in, h_keys, h_counts, ncols, static_cast<MeanType>(7.f));
  const auto means = raft::make_host_matrix_view<const MeanType, int64_t>(out.data(), nkeys, ncols);
  for (int64_t key = 0; key < nkeys; ++key) {
    const int32_t count = h_counts[key];
    for (int64_t c = 0; c < ncols; ++c) {
      const auto expected =
        count == 0 ? static_cast<MeanType>(0.f)
                   : static_cast<MeanType>(sums[key * ncols + c] / static_cast<float>(count));
      ASSERT_EQ(0, std::memcmp(&means(key, c), &expected, sizeof(MeanType)))
        << "key " << key << ", column " << c << ": got " << static_cast<float>(means(key, c))
        << ", expected " << static_cast<float>(expected);
    }
  }
}

TEST(ReduceRowsByKeyMean, MatchesReference)
{
  for (auto [nrows, ncols, nkeys] : {std::array<int64_t, 3>{10000, 32, 6},
                                     std::array<int64_t, 3>{10000, 300, 2048},
                                     std::array<int64_t, 3>{100000, 512, 16},
                                     std::array<int64_t, 3>{140000, 300, 65536}}) {
    SCOPED_TRACE("{nrows=" + std::to_string(nrows) + ", ncols=" + std::to_string(ncols) +
                 ", nkeys=" + std::to_string(nkeys) + "}");
    check_mean_matches_reference<__half>(nrows, ncols, nkeys);
    check_mean_matches_reference<float>(nrows, ncols, nkeys);
    check_mean_matches_reference<__half, float, uint32_t>(nrows, ncols, nkeys);
    check_mean_matches_reference<float, float, uint32_t>(nrows, ncols, nkeys);
  }
}

TEST(ReduceRowsByKeyMean, SumAboveHalfMax)
{
  raft::resources handle;
  constexpr int64_t nrows = 1000, ncols = 40;
  const auto out =
    run_mean_rows_by_key<__half>(handle,
                                 std::vector<__half>(nrows * ncols, static_cast<__half>(60000.f)),
                                 std::vector<int64_t>(nrows, 0),
                                 std::vector<int32_t>{nrows},
                                 ncols,
                                 __half{});
  for (auto x : out) {
    EXPECT_EQ(static_cast<float>(x), 60000.f);
  }
}

TEST(ReduceRowsByKeyMean, ZeroRows)
{
  raft::resources handle;
  constexpr int64_t ncols = 8, nkeys = 5;
  const std::vector<__half> no_rows;
  const std::vector<int32_t> counts(nkeys, 0);
  for (auto x : run_mean_rows_by_key<__half>(handle, no_rows, {}, counts, ncols, __half(7.f))) {
    EXPECT_EQ(static_cast<float>(x), 0.f);
  }
  for (auto x : run_mean_rows_by_key<float>(handle, no_rows, {}, counts, ncols, 7.f)) {
    EXPECT_EQ(x, 0.f);
  }
}

TEST(ReduceRowsByKeyMean, ZeroColumnsOrGroups)
{
  raft::resources handle;
  const std::vector<__half> no_data;
  EXPECT_NO_THROW(run_mean_rows_by_key<__half>(handle, no_data, {0, 1, 1}, {1, 2}, 0, __half{}));
  EXPECT_NO_THROW(run_mean_rows_by_key<__half>(handle, no_data, {}, {}, 8, __half{}));
}

TEST(ReduceRowsByKeyMean, RejectsMismatchedShapes)
{
  raft::resources handle;
  constexpr int64_t nrows = 10, ncols = 4, nkeys = 3;
  // The shapes are checked before any access, so null buffers are enough.
  auto call =
    [&](std::array<int64_t, 2> in, int64_t keys, int64_t counts, std::array<int64_t, 2> out) {
      reduce_rows_by_key<rows_by_key_op::mean>(
        handle,
        raft::make_device_matrix_view<const __half, int64_t>(nullptr, in[0], in[1]),
        raft::make_device_vector_view<const int64_t, int64_t>(nullptr, keys),
        raft::make_device_vector_view<const int32_t, int64_t>(nullptr, counts),
        raft::make_device_matrix_view<__half, int64_t>(nullptr, out[0], out[1]));
    };
  EXPECT_THROW(call({nrows, ncols}, nrows + 1, nkeys, {nkeys, ncols}), raft::logic_error);
  EXPECT_THROW(call({nrows, ncols}, nrows, nkeys + 1, {nkeys, ncols}), raft::logic_error);
  EXPECT_THROW(call({nrows, ncols}, nrows, nkeys, {nkeys, ncols + 1}), raft::logic_error);
  EXPECT_THROW(call({ncols, nrows}, nrows, nkeys, {ncols, nkeys}), raft::logic_error);
}

TEST(ReduceRowsByKeyMean, NanStaysInItsGroup)
{
  raft::resources handle;
  constexpr int64_t nrows = 1000, ncols = 40, nkeys = 4;
  std::vector<__half> h_in(nrows * ncols, static_cast<__half>(1.f));
  std::vector<int64_t> h_keys(nrows);
  std::vector<int32_t> h_counts(nkeys, 0);
  for (int64_t r = 0; r < nrows; ++r) {
    h_keys[r] = r % nkeys;
    h_counts[h_keys[r]]++;
  }
  constexpr int64_t nan_row = 123, nan_col = 5;
  h_in[nan_row * ncols + nan_col] = static_cast<__half>(std::numeric_limits<float>::quiet_NaN());

  const auto out = run_mean_rows_by_key<__half>(handle, h_in, h_keys, h_counts, ncols, __half{});
  for (int64_t i = 0; i < nkeys * ncols; ++i) {
    if (i == h_keys[nan_row] * ncols + nan_col) {
      EXPECT_TRUE(std::isnan(static_cast<float>(out[i]))) << "index " << i;
    } else {
      EXPECT_EQ(static_cast<float>(out[i]), 1.f) << "index " << i;
    }
  }
}

TEST(ReduceRowsByKeyMean, ScratchIsBounded)
{
  raft::resources handle;
  constexpr int64_t nrows = 1000, ncols = 4096;
  // Nothing is read or written in a dry run, so null buffers are enough for the sizes in question.
  auto estimate = [&](auto tag, int64_t nkeys) {
    using MeanType = decltype(tag);
    return raft::util::dry_run_execute(handle, [&](raft::resources const& res) {
      reduce_rows_by_key<rows_by_key_op::mean>(
        res,
        raft::make_device_matrix_view<const __half, int64_t>(nullptr, nrows, ncols),
        raft::make_device_vector_view<const int64_t, int64_t>(nullptr, nrows),
        raft::make_device_vector_view<const int32_t, int64_t>(nullptr, nkeys),
        raft::make_device_matrix_view<MeanType, int64_t>(nullptr, nkeys, ncols));
    });
  };
  const auto dry_half  = estimate(__half{}, 65536);
  const auto dry_float = estimate(float{}, 65536);
  EXPECT_GE(dry_half.total(), size_t{64} << 20);
  EXPECT_LT(dry_half.total(), size_t{128} << 20);  // not 1 GiB
  EXPECT_EQ(dry_float.total(), size_t{0});

  // 64 MiB would be 16 columns here, but a tile has at least 32.
  constexpr int64_t many_keys = 1000000;
  const auto dry_many_keys    = estimate(__half{}, many_keys);
  EXPECT_GE(dry_many_keys.total(), size_t{32} * many_keys * sizeof(float));
  EXPECT_LT(dry_many_keys.total(), size_t{64} * many_keys * sizeof(float));
}

template <typename MeanType>
void check_mean_dry_run(int64_t nrows, int64_t ncols, int64_t nkeys, size_t min_alloc)
{
  raft::resources handle;
  auto stream = resource::get_cuda_stream(handle).get();
  rmm::device_uvector<__half> in(nrows * ncols, stream);
  rmm::device_uvector<int64_t> keys(nrows, stream);
  rmm::device_uvector<int32_t> counts(nkeys, stream);
  rmm::device_uvector<MeanType> out(nkeys * ncols, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(in.data(), 0, in.size() * sizeof(__half), stream));
  RAFT_CUDA_TRY(cudaMemsetAsync(keys.data(), 0, keys.size() * sizeof(int64_t), stream));
  RAFT_CUDA_TRY(cudaMemsetAsync(counts.data(), 0, counts.size() * sizeof(int32_t), stream));

  auto action = [&](raft::resources const& res) {
    reduce_rows_by_key<rows_by_key_op::mean>(
      res,
      raft::make_device_matrix_view<const __half, int64_t>(in.data(), nrows, ncols),
      raft::make_device_vector_view<const int64_t, int64_t>(keys.data(), nrows),
      raft::make_device_vector_view<const int32_t, int64_t>(counts.data(), nkeys),
      raft::make_device_matrix_view<MeanType, int64_t>(out.data(), nkeys, ncols));
  };
  execute_with_dry_run_check(handle, action, alloc_behavior::ARGUMENT_DRIVEN, min_alloc);
}

TEST(ReduceRowsByKeyMean, DryRunMatchesRealUse)
{
  check_mean_dry_run<__half>(100000, 300, 65536, size_t{64} << 20);  // elementwise, two tiles
  for (auto [nrows, ncols, nkeys] : {std::array<int64_t, 3>{10000, 32, 6},        // few keys
                                     std::array<int64_t, 3>{100000, 300, 16}}) {  // sorted
    check_mean_dry_run<__half>(nrows, ncols, nkeys, 1);
    check_mean_dry_run<float>(nrows, ncols, nkeys, 0);
  }
}

}  // end namespace linalg
}  // end namespace raft
