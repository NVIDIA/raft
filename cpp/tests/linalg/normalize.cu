/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/normalize.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/itertools.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace raft {
namespace linalg {

template <typename T, typename IdxT>
struct RowNormalizeInputs {
  T tolerance;
  IdxT rows, cols;
  raft::linalg::NormType norm_type;
  unsigned long long int seed;
};

template <typename T, typename IdxT>
::std::ostream& operator<<(::std::ostream& os, const RowNormalizeInputs<T, IdxT>& I)
{
  os << "{ " << I.tolerance << ", " << I.rows << ", " << I.cols << ", " << I.norm_type << ", "
     << I.seed << '}' << std::endl;
  return os;
}

template <typename T, typename IdxT>
void rowNormalizeRef(
  T* out, const T* in, IdxT cols, IdxT rows, raft::linalg::NormType norm_type, cudaStream_t stream)
{
  rmm::device_uvector<T> norm(rows, stream);
  if (norm_type == raft::linalg::L2Norm) {
    raft::linalg::rowNorm<raft::linalg::L2Norm, true>(
      norm.data(), in, cols, rows, stream, raft::sqrt_op());
  } else if (norm_type == raft::linalg::L1Norm) {
    raft::linalg::rowNorm<raft::linalg::L1Norm, true>(
      norm.data(), in, cols, rows, stream, raft::identity_op());
  } else if (norm_type == raft::linalg::LinfNorm) {
    raft::linalg::rowNorm<raft::linalg::LinfNorm, true>(
      norm.data(), in, cols, rows, stream, raft::identity_op());
  } else {
    RAFT_FAIL("Unsupported norm type");
  }
  raft::linalg::matrixVectorOp<true, false>(
    out, in, norm.data(), cols, rows, raft::div_op{}, stream);
}

template <typename T, typename IdxT>
class RowNormalizeTest : public ::testing::TestWithParam<RowNormalizeInputs<T, IdxT>> {
 public:
  RowNormalizeTest()
    : params(::testing::TestWithParam<RowNormalizeInputs<T, IdxT>>::GetParam()),
      stream(resource::get_cuda_stream(handle).get()),
      data(params.rows * params.cols, stream),
      out_exp(params.rows * params.cols, stream),
      out_act(params.rows * params.cols, stream)
  {
  }

  void SetUp() override
  {
    raft::random::RngState r(params.seed);
    int len = params.rows * params.cols;
    uniform(handle, r, data.data(), len, T(-10.0), T(10.0));

    rowNormalizeRef(
      out_exp.data(), data.data(), params.cols, params.rows, params.norm_type, stream);

    auto input_view = raft::make_device_matrix_view<const T, IdxT, raft::row_major>(
      data.data(), params.rows, params.cols);
    auto output_view = raft::make_device_matrix_view<T, IdxT, raft::row_major>(
      out_act.data(), params.rows, params.cols);
    raft::execute_with_dry_run_check(
      handle,
      [&](raft::resources const& h) {
        if (params.norm_type == raft::linalg::L1Norm) {
          raft::linalg::row_normalize<raft::linalg::L1Norm>(h, input_view, output_view);
        } else if (params.norm_type == raft::linalg::L2Norm) {
          raft::linalg::row_normalize<raft::linalg::L2Norm>(h, input_view, output_view);
        } else if (params.norm_type == raft::linalg::LinfNorm) {
          raft::linalg::row_normalize<raft::linalg::LinfNorm>(h, input_view, output_view);
        }
      },
      raft::alloc_behavior::NO_ALLOCATIONS);

    resource::sync_stream(handle, stream);
  }

 protected:
  raft::resources handle;
  cudaStream_t stream;

  RowNormalizeInputs<T, IdxT> params;
  rmm::device_uvector<T> data, out_exp, out_act;
};

const std::vector<RowNormalizeInputs<float, int>> inputsf_i32 =
  raft::util::itertools::product<RowNormalizeInputs<float, int>>(
    {0.00001f},
    {11, 101, 12345},
    {2, 3, 7, 12, 33, 125, 254},
    {raft::linalg::L1Norm, raft::linalg::L2Norm, raft::linalg::LinfNorm},
    {1234ULL});
const std::vector<RowNormalizeInputs<double, int>> inputsd_i32 =
  raft::util::itertools::product<RowNormalizeInputs<double, int>>(
    {0.00000001},
    {11, 101, 12345},
    {2, 3, 7, 12, 33, 125, 254},
    {raft::linalg::L1Norm, raft::linalg::L2Norm, raft::linalg::LinfNorm},
    {1234ULL});
const std::vector<RowNormalizeInputs<float, uint32_t>> inputsf_u32 =
  raft::util::itertools::product<RowNormalizeInputs<float, uint32_t>>(
    {0.00001f},
    {11u, 101u, 12345u},
    {2u, 3u, 7u, 12u, 33u, 125u, 254u},
    {raft::linalg::L1Norm, raft::linalg::L2Norm, raft::linalg::LinfNorm},
    {1234ULL});
const std::vector<RowNormalizeInputs<double, uint32_t>> inputsd_u32 =
  raft::util::itertools::product<RowNormalizeInputs<double, uint32_t>>(
    {0.00000001},
    {11u, 101u, 12345u},
    {2u, 3u, 7u, 12u, 33u, 125u, 254u},
    {raft::linalg::L1Norm, raft::linalg::L2Norm, raft::linalg::LinfNorm},
    {1234ULL});

#define ROWNORMALIZE_TEST(test_type, test_name, test_inputs)               \
  typedef RAFT_DEPAREN(test_type) test_name;                               \
  TEST_P(test_name, Result)                                                \
  {                                                                        \
    ASSERT_TRUE(raft::devArrMatch(out_exp.data(),                          \
                                  out_act.data(),                          \
                                  params.rows * params.cols,               \
                                  raft::CompareApprox(params.tolerance))); \
  }                                                                        \
  INSTANTIATE_TEST_CASE_P(RowNormalizeTests, test_name, ::testing::ValuesIn(test_inputs))

ROWNORMALIZE_TEST((RowNormalizeTest<float, int>), RowNormalizeTestFI32, inputsf_i32);
ROWNORMALIZE_TEST((RowNormalizeTest<double, int>), RowNormalizeTestDI32, inputsd_i32);
ROWNORMALIZE_TEST((RowNormalizeTest<float, uint32_t>), RowNormalizeTestFU32, inputsf_u32);
ROWNORMALIZE_TEST((RowNormalizeTest<double, uint32_t>), RowNormalizeTestDU32, inputsd_u32);

// Rows with norm <= eps must be copied to the output unchanged (no division applied),
// even when the output is a separate buffer.
template <raft::linalg::NormType norm_type>
void rowNormalizeSmallNormRows(int cols)
{
  raft::resources handle;
  cudaStream_t stream = resource::get_cuda_stream(handle).get();
  const int rows      = 3;
  const float eps     = 1.0f;

  std::vector<float> h_in(rows * cols);
  for (int j = 0; j < cols; j++) {
    h_in[j]            = float(j % 7) - 3.0f;
    h_in[cols + j]     = 0.0f;
    h_in[2 * cols + j] = 1e-4f;
  }
  h_in[0] = 5.0f;

  float norm = 0.0f;
  for (int j = 0; j < cols; j++) {
    float v = h_in[j];
    if (norm_type == raft::linalg::L1Norm) {
      norm += std::abs(v);
    } else if (norm_type == raft::linalg::L2Norm) {
      norm += v * v;
    } else {
      norm = std::max(norm, std::abs(v));
    }
  }
  if (norm_type == raft::linalg::L2Norm) { norm = std::sqrt(norm); }

  std::vector<float> h_exp(h_in);
  for (int j = 0; j < cols; j++) {
    h_exp[j] = h_in[j] / norm;
  }

  rmm::device_uvector<float> in(rows * cols, stream);
  rmm::device_uvector<float> out(rows * cols, stream);
  rmm::device_uvector<float> exp(rows * cols, stream);
  std::vector<float> h_sentinel(rows * cols, 999.0f);
  raft::update_device(in.data(), h_in.data(), rows * cols, stream);
  raft::update_device(out.data(), h_sentinel.data(), rows * cols, stream);
  raft::update_device(exp.data(), h_exp.data(), rows * cols, stream);

  raft::linalg::row_normalize<norm_type>(
    handle,
    raft::make_device_matrix_view<const float, int, raft::row_major>(in.data(), rows, cols),
    raft::make_device_matrix_view<float, int, raft::row_major>(out.data(), rows, cols),
    eps);
  resource::sync_stream(handle, stream);

  ASSERT_TRUE(raft::devArrMatch(
    exp.data(), out.data(), rows, cols, raft::CompareApprox<float>(1e-5f), stream));
}

TEST(RowNormalizeSmallNorm, Thin)
{
  for (int cols : {2, 4, 33, 254}) {
    rowNormalizeSmallNormRows<raft::linalg::L1Norm>(cols);
    rowNormalizeSmallNormRows<raft::linalg::L2Norm>(cols);
    rowNormalizeSmallNormRows<raft::linalg::LinfNorm>(cols);
  }
}

TEST(RowNormalizeSmallNorm, Medium)
{
  for (int cols : {1024, 4099}) {
    rowNormalizeSmallNormRows<raft::linalg::L1Norm>(cols);
    rowNormalizeSmallNormRows<raft::linalg::L2Norm>(cols);
    rowNormalizeSmallNormRows<raft::linalg::LinfNorm>(cols);
  }
}

}  // end namespace linalg
}  // end namespace raft
