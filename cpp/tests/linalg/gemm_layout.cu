/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/kernel_launch.hpp>

#include <gtest/gtest.h>

namespace raft {
namespace linalg {

template <typename T>
struct GemmLayoutInputs {
  int M;
  int N;
  int K;
  bool zLayout;
  bool xLayout;
  bool yLayout;
  unsigned long long int seed;
};

// Reference GEMM implementation.
template <typename T>
RAFT_KERNEL naiveGemm(
  T* Z, T* X, T* Y, int M, int N, int K, bool isZColMajor, bool isXColMajor, bool isYColMajor)
{
  int tidx = blockIdx.x * blockDim.x + threadIdx.x;
  int tidy = blockIdx.y * blockDim.y + threadIdx.y;

  for (int m = tidy; m < M; m += (blockDim.y * gridDim.y)) {
    for (int n = tidx; n < N; n += (blockDim.x * gridDim.x)) {
      T temp = T(0.0);
      for (int k = 0; k < K; k++) {
        int xIndex = isXColMajor ? m + k * M : m * K + k;
        int yIndex = isYColMajor ? k + n * K : k * N + n;
        temp += X[xIndex] * Y[yIndex];
      }
      int zIndex = isZColMajor ? m + n * M : m * N + n;
      Z[zIndex]  = temp;
    }
  }
}

template <typename T>
class GemmLayoutTest : public ::testing::TestWithParam<GemmLayoutInputs<T>> {
 protected:
  void SetUp() override
  {
    params = ::testing::TestWithParam<GemmLayoutInputs<T>>::GetParam();

    raft::resources handle;

    raft::random::RngState r(params.seed);

    // We compute Z = X * Y and compare against reference result
    // Dimensions of X : M x K
    // Dimensions of Y : K x N
    // Dimensions of Z : M x N

    T* X = NULL;  // Argument X
    T* Y = NULL;  // Argument Y

    size_t xElems = params.M * params.K;
    size_t yElems = params.K * params.N;
    size_t zElems = params.M * params.N;

    RAFT_CUDA_TRY(cudaMalloc(&X, xElems * sizeof(T)));
    RAFT_CUDA_TRY(cudaMalloc(&Y, yElems * sizeof(T)));
    RAFT_CUDA_TRY(cudaMalloc(&refZ, zElems * sizeof(T)));
    RAFT_CUDA_TRY(cudaMalloc(&Z, zElems * sizeof(T)));

    uniform(handle, r, X, xElems, T(-10.0), T(10.0));
    uniform(handle, r, Y, yElems, T(-10.0), T(10.0));

    dim3 blocks(raft::ceildiv<int>(params.M, 128), raft::ceildiv<int>(params.N, 4), 1);
    dim3 threads(128, 4, 1);

    raft::launch_kernel(cudaStream_t{0},
                        blocks,
                        threads,
                        naiveGemm,
                        refZ,
                        X,
                        Y,
                        params.M,
                        params.N,
                        params.K,
                        params.zLayout,
                        params.xLayout,
                        params.yLayout);

    auto x_view_row_major = raft::make_device_matrix_view(X, params.M, params.K);
    auto y_view_row_major = raft::make_device_matrix_view(Y, params.K, params.N);
    auto z_view_row_major = raft::make_device_matrix_view(Z, params.M, params.N);

    auto x_view_col_major =
      raft::make_device_matrix_view<T, int, raft::col_major>(X, params.M, params.K);
    auto y_view_col_major =
      raft::make_device_matrix_view<T, int, raft::col_major>(Y, params.K, params.N);
    auto z_view_col_major =
      raft::make_device_matrix_view<T, int, raft::col_major>(Z, params.M, params.N);

    raft::execute_with_dry_run_check(
      handle,
      [&](raft::resources const& h) {
        if (params.xLayout && params.yLayout && params.zLayout) {
          gemm(h, x_view_col_major, y_view_col_major, z_view_col_major);
        } else if (params.xLayout && params.yLayout && !params.zLayout) {
          gemm(h, x_view_col_major, y_view_col_major, z_view_row_major);
        } else if (params.xLayout && !params.yLayout && params.zLayout) {
          gemm(h, x_view_col_major, y_view_row_major, z_view_col_major);
        } else if (!params.xLayout && params.yLayout && params.zLayout) {
          gemm(h, x_view_row_major, y_view_col_major, z_view_col_major);
        } else if (params.xLayout && !params.yLayout && !params.zLayout) {
          gemm(h, x_view_col_major, y_view_row_major, z_view_row_major);
        } else if (!params.xLayout && params.yLayout && !params.zLayout) {
          gemm(h, x_view_row_major, y_view_col_major, z_view_row_major);
        } else if (!params.xLayout && !params.yLayout && params.zLayout) {
          gemm(h, x_view_row_major, y_view_row_major, z_view_col_major);
        } else if (!params.xLayout && !params.yLayout && !params.zLayout) {
          gemm(h, x_view_row_major, y_view_row_major, z_view_row_major);
        }
      },
      raft::alloc_behavior::ARGUMENT_DRIVEN);

    resource::sync_stream(handle);

    RAFT_CUDA_TRY(cudaFree(X));
    RAFT_CUDA_TRY(cudaFree(Y));
  }

  void TearDown() override
  {
    RAFT_CUDA_TRY(cudaFree(refZ));
    RAFT_CUDA_TRY(cudaFree(Z));
  }

 protected:
  GemmLayoutInputs<T> params;
  T* refZ = NULL;  // Reference result for comparison
  T* Z    = NULL;  // Computed result
};

const std::vector<GemmLayoutInputs<float>> inputsf = {
  {80, 70, 80, true, true, true, 76430ULL},
  {80, 100, 40, true, true, false, 426646ULL},
  {20, 100, 20, true, false, true, 237703ULL},
  {100, 60, 30, true, false, false, 538004ULL},
  {50, 10, 60, false, true, true, 73012ULL},
  {90, 90, 30, false, true, false, 538147ULL},
  {30, 100, 10, false, false, true, 412352ULL},
  {40, 80, 100, false, false, false, 2979410ULL}};

const std::vector<GemmLayoutInputs<double>> inputsd = {
  {10, 70, 40, true, true, true, 535648ULL},
  {30, 30, 30, true, true, false, 956681ULL},
  {70, 80, 50, true, false, true, 875083ULL},
  {80, 90, 70, true, false, false, 50744ULL},
  {90, 90, 30, false, true, true, 506321ULL},
  {40, 100, 70, false, true, false, 638418ULL},
  {80, 50, 30, false, false, true, 701529ULL},
  {50, 80, 60, false, false, false, 893038ULL}};

typedef GemmLayoutTest<float> GemmLayoutTestF;
TEST_P(GemmLayoutTestF, Result)
{
  ASSERT_TRUE(raft::devArrMatch(refZ, Z, params.M * params.N, raft::CompareApprox<float>(2e-4)));
}

typedef GemmLayoutTest<double> GemmLayoutTestD;
TEST_P(GemmLayoutTestD, Result)
{
  ASSERT_TRUE(raft::devArrMatch(refZ, Z, params.M * params.N, raft::CompareApprox<float>(1e-6)));
}

INSTANTIATE_TEST_SUITE_P(GemmLayoutTests, GemmLayoutTestF, ::testing::ValuesIn(inputsf));

INSTANTIATE_TEST_SUITE_P(GemmLayoutTests, GemmLayoutTestD, ::testing::ValuesIn(inputsd));

// C = alpha * A * B + beta * C + bias, with bias[i] added to row i of C (the cuBLASLt bias
// epilogue), for A and B of type T: float, or half with float accumulation and output. The bias
// starts bias_offset elements into its buffer, so an odd offset leaves it only 4-byte aligned.
template <typename T>
void gemm_bias_test(int bias_offset)
{
  raft::resources handle;
  auto stream     = resource::get_cuda_stream(handle);
  constexpr int m = 2;
  constexpr int n = 2;
  constexpr int k = 3;
  float alpha     = 2.0f;
  float beta      = 3.0f;
  // Column-major A = [1 2 3; 4 5 6], B = [7 8; 9 10; 11 12], C = [1 2; 3 4] and bias = [10; 20].
  std::vector<T> a_host;
  std::vector<T> b_host;
  for (float v : {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f}) {
    a_host.push_back(T(v));
  }
  for (float v : {7.0f, 9.0f, 11.0f, 8.0f, 10.0f, 12.0f}) {
    b_host.push_back(T(v));
  }
  std::vector<float> c_host    = {1.0f, 3.0f, 2.0f, 4.0f};
  std::vector<float> bias_host = {10.0f, 20.0f};
  // alpha * A * B + beta * C = [119 134; 287 320], plus 10 on row 0 and 20 on row 1.
  std::vector<float> expected = {129.0f, 307.0f, 144.0f, 340.0f};

  auto a    = raft::make_device_matrix<T, int, raft::col_major>(handle, m, k);
  auto b    = raft::make_device_matrix<T, int, raft::col_major>(handle, k, n);
  auto c    = raft::make_device_matrix<float, int, raft::col_major>(handle, m, n);
  auto bias = raft::make_device_vector<float, int>(handle, bias_offset + m);
  raft::update_device(a.data_handle(), a_host.data(), a_host.size(), stream);
  raft::update_device(b.data_handle(), b_host.data(), b_host.size(), stream);
  raft::update_device(c.data_handle(), c_host.data(), c_host.size(), stream);
  raft::update_device(bias.data_handle() + bias_offset, bias_host.data(), bias_host.size(), stream);

  raft::execute_with_dry_run_check(
    handle,
    [&](raft::resources const& h) {
      gemm(h,
           raft::make_const_mdspan(a.view()),
           raft::make_const_mdspan(b.view()),
           c.view(),
           std::make_optional(raft::make_host_scalar_view(&alpha)),
           std::make_optional(raft::make_host_scalar_view(&beta)),
           std::make_optional(
             raft::make_device_vector_view<const float, int>(bias.data_handle() + bias_offset, m)));
    },
    raft::alloc_behavior::ARGUMENT_DRIVEN);

  std::vector<float> result(m * n);
  raft::update_host(result.data(), c.data_handle(), result.size(), stream);
  resource::sync_stream(handle);
  for (int i = 0; i < m * n; ++i) {
    EXPECT_FLOAT_EQ(result[i], expected[i]) << "Mismatch at index " << i;
  }
}

// The mdspan overload adds the bias along the leading dimension of Z's storage: bias[i] to row i
// of a col-major Z and bias[j] to column j of a row-major Z.
template <typename LayoutPolicyZ>
void gemm_bias_mdspan_test()
{
  raft::resources handle;
  auto stream     = resource::get_cuda_stream(handle);
  constexpr int m = 2;
  constexpr int n = 2;
  constexpr int k = 3;
  float alpha     = 2.0f;
  float beta      = 3.0f;
  // A = [1 2 3; 4 5 6], B = [7 8; 9 10; 11 12], C = [1 2; 3 4] and bias = [10; 20].
  // alpha * A * B + beta * C = [119 134; 287 320].
  constexpr bool kZColMajor    = std::is_same_v<LayoutPolicyZ, raft::col_major>;
  std::vector<float> a_host    = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> b_host    = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  std::vector<float> bias_host = {10.0f, 20.0f};
  std::vector<float> c_host    = kZColMajor ? std::vector<float>{1.0f, 3.0f, 2.0f, 4.0f}
                                            : std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f};
  // In storage order: [129 144; 307 340] col-major, [129 154; 297 340] row-major.
  std::vector<float> expected = kZColMajor ? std::vector<float>{129.0f, 307.0f, 144.0f, 340.0f}
                                           : std::vector<float>{129.0f, 154.0f, 297.0f, 340.0f};

  auto a    = raft::make_device_matrix<float, int>(handle, m, k);
  auto b    = raft::make_device_matrix<float, int>(handle, k, n);
  auto c    = raft::make_device_matrix<float, int, LayoutPolicyZ>(handle, m, n);
  auto bias = raft::make_device_vector<float, int>(handle, kZColMajor ? m : n);
  raft::update_device(a.data_handle(), a_host.data(), a_host.size(), stream);
  raft::update_device(b.data_handle(), b_host.data(), b_host.size(), stream);
  raft::update_device(c.data_handle(), c_host.data(), c_host.size(), stream);
  raft::update_device(bias.data_handle(), bias_host.data(), bias_host.size(), stream);

  raft::execute_with_dry_run_check(
    handle,
    [&](raft::resources const& h) {
      gemm(h,
           raft::make_const_mdspan(a.view()),
           raft::make_const_mdspan(b.view()),
           c.view(),
           std::make_optional(raft::make_host_scalar_view(&alpha)),
           std::make_optional(raft::make_host_scalar_view(&beta)),
           std::make_optional(raft::make_const_mdspan(bias.view())));
    },
    raft::alloc_behavior::ARGUMENT_DRIVEN);

  std::vector<float> result(m * n);
  raft::update_host(result.data(), c.data_handle(), result.size(), stream);
  resource::sync_stream(handle);
  for (int i = 0; i < m * n; ++i) {
    EXPECT_FLOAT_EQ(result[i], expected[i]) << "Mismatch at index " << i;
  }
}

TEST(GemmBias, Float)
{
  gemm_bias_test<float>(0);
  gemm_bias_test<float>(1);
}

TEST(GemmBias, Half)
{
  gemm_bias_test<half>(0);
  gemm_bias_test<half>(1);
}

// C = A * B for half A and B with float output, where A, B and C start a_offset, b_offset and
// c_offset elements into their buffers. An offset of 1, 2 or 4 half elements leaves the operand
// less than 16-byte aligned. The values are small integers, so the product is exact.
void gemm_half_offset_test(raft::resources const& handle, int a_offset, int b_offset, int c_offset)
{
  auto stream     = resource::get_cuda_stream(handle);
  constexpr int m = 1000;
  constexpr int n = 100;
  constexpr int k = 128;
  float alpha     = 1.0f;
  float beta      = 0.0f;

  std::vector<half> a_host(m * k);
  std::vector<half> b_host(k * n);
  for (int i = 0; i < m * k; ++i) {
    a_host[i] = half(float(i % 7 - 3));
  }
  for (int i = 0; i < k * n; ++i) {
    b_host[i] = half(float(i % 5 - 2));
  }
  std::vector<float> expected(m * n, 0.0f);
  for (int j = 0; j < n; ++j) {
    for (int p = 0; p < k; ++p) {
      for (int i = 0; i < m; ++i) {
        expected[i + j * m] += float(a_host[i + p * m]) * float(b_host[p + j * k]);
      }
    }
  }

  auto a = raft::make_device_vector<half, int>(handle, a_offset + m * k);
  auto b = raft::make_device_vector<half, int>(handle, b_offset + k * n);
  auto c = raft::make_device_vector<float, int>(handle, c_offset + m * n);
  raft::update_device(a.data_handle() + a_offset, a_host.data(), a_host.size(), stream);
  raft::update_device(b.data_handle() + b_offset, b_host.data(), b_host.size(), stream);

  gemm(handle,
       false,
       false,
       m,
       n,
       k,
       &alpha,
       a.data_handle() + a_offset,
       m,
       b.data_handle() + b_offset,
       k,
       &beta,
       c.data_handle() + c_offset,
       m,
       stream.get());

  ASSERT_TRUE(raft::devArrMatchHost(expected.data(),
                                    c.data_handle() + c_offset,
                                    expected.size(),
                                    raft::Compare<float>(),
                                    stream.get()))
    << "a_offset = " << a_offset << ", b_offset = " << b_offset << ", c_offset = " << c_offset;
}

// The handle is shared, so a misaligned call also follows aligned calls of the same shape.
TEST(GemmHalf, MisalignedOperands)
{
  raft::resources handle;
  for (int offset : {0, 1, 2, 4, 8}) {
    gemm_half_offset_test(handle, offset, 0, 0);
    gemm_half_offset_test(handle, 0, offset, 0);
    gemm_half_offset_test(handle, 0, 0, offset);
  }
}

// cuBLASLt has no bias epilogue for the integer GEMMs, so a bias with an integer C is rejected.
template <typename S, typename C>
void gemm_bias_integer_test()
{
  raft::resources handle;
  constexpr int m = 8;
  constexpr int n = 8;
  constexpr int k = 16;
  S alpha         = 1;
  S beta          = 0;
  auto a          = raft::make_device_vector<int8_t>(handle, m * k);
  auto b          = raft::make_device_vector<int8_t>(handle, k * n);
  auto c          = raft::make_device_vector<C>(handle, m * n);
  auto bias       = raft::make_device_vector<C>(handle, m);
  EXPECT_THROW(detail::matmul(handle,
                              false,
                              false,
                              m,
                              n,
                              k,
                              &alpha,
                              static_cast<const int8_t*>(a.data_handle()),
                              m,
                              static_cast<const int8_t*>(b.data_handle()),
                              k,
                              &beta,
                              c.data_handle(),
                              m,
                              static_cast<const C*>(bias.data_handle())),
               raft::logic_error);
}

TEST(GemmBias, IntegerOutputThrows)
{
  gemm_bias_integer_test<int32_t, int32_t>();
  gemm_bias_integer_test<float, int8_t>();
}

TEST(GemmBias, MdspanColMajor) { gemm_bias_mdspan_test<raft::col_major>(); }

TEST(GemmBias, MdspanRowMajor) { gemm_bias_mdspan_test<raft::row_major>(); }

}  // end namespace linalg
}  // end namespace raft
