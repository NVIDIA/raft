/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../test_utils.cuh"

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/stats/mutual_info_score.cuh>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>

namespace raft {
namespace stats {

// parameter structure definition
struct mutualInfoParam {
  int nElements;
  int lowerLabelRange;
  int upperLabelRange;
  bool sameArrays;
  double tolerance;
};

// test fixture class
template <typename T>
class mutualInfoTest : public ::testing::TestWithParam<mutualInfoParam> {
 protected:
  // the constructor
  void SetUp() override
  {
    // getting the parameters
    params = ::testing::TestWithParam<mutualInfoParam>::GetParam();

    nElements       = params.nElements;
    lowerLabelRange = params.lowerLabelRange;
    upperLabelRange = params.upperLabelRange;

    // generating random value test input
    std::vector<int> arr1(nElements, 0);
    std::vector<int> arr2(nElements, 0);
    std::random_device rd;
    std::default_random_engine dre(rd());
    std::uniform_int_distribution<int> intGenerator(lowerLabelRange, upperLabelRange);

    std::generate(arr1.begin(), arr1.end(), [&]() { return intGenerator(dre); });
    if (params.sameArrays) {
      arr2 = arr1;
    } else {
      std::generate(arr2.begin(), arr2.end(), [&]() { return intGenerator(dre); });
    }

    // generating the golden output
    // calculating the contingency matrix
    int numUniqueClasses     = upperLabelRange - lowerLabelRange + 1;
    const auto hGoldenOutput = std::make_unique<int[]>(numUniqueClasses * numUniqueClasses);
    int i, j;
    for (i = 0; i < nElements; i++) {
      int row    = arr1[i] - lowerLabelRange;
      int column = arr2[i] - lowerLabelRange;

      hGoldenOutput[row * numUniqueClasses + column] += 1;
    }

    const auto a = std::make_unique<int[]>(numUniqueClasses);
    const auto b = std::make_unique<int[]>(numUniqueClasses);

    // and also the reducing contingency matrix along row and column
    for (i = 0; i < numUniqueClasses; ++i) {
      for (j = 0; j < numUniqueClasses; ++j) {
        a[i] += hGoldenOutput[i * numUniqueClasses + j];
        b[i] += hGoldenOutput[j * numUniqueClasses + i];
      }
    }

    // calculating the truth mutual information
    for (int i = 0; i < numUniqueClasses; ++i) {
      for (int j = 0; j < numUniqueClasses; ++j) {
        // the product of the marginals is evaluated as double, as it can exceed the int range
        if (a[i] != 0 && b[j] != 0 && hGoldenOutput[i * numUniqueClasses + j] != 0) {
          truthmutualInfo +=
            (double)(hGoldenOutput[i * numUniqueClasses + j]) *
            (log((double)(double(nElements) * hGoldenOutput[i * numUniqueClasses + j])) -
             log(double(a[i]) * double(b[j])));
        }
      }
    }

    truthmutualInfo /= nElements;

    // allocating and initializing memory to the GPU
    stream = resource::get_cuda_stream(handle).get();

    rmm::device_uvector<T> firstClusterArray(nElements, stream);
    rmm::device_uvector<T> secondClusterArray(nElements, stream);
    RAFT_CUDA_TRY(
      cudaMemsetAsync(firstClusterArray.data(), 0, firstClusterArray.size() * sizeof(T), stream));
    RAFT_CUDA_TRY(
      cudaMemsetAsync(secondClusterArray.data(), 0, secondClusterArray.size() * sizeof(T), stream));

    raft::update_device(firstClusterArray.data(), &arr1[0], (int)nElements, stream);
    raft::update_device(secondClusterArray.data(), &arr2[0], (int)nElements, stream);

    // calling the mutualInfo CUDA implementation
    raft::execute_with_dry_run_check(
      handle,
      [&](raft::resources const& h) {
        computedmutualInfo = raft::stats::mutual_info_score(
          h,
          raft::make_device_vector_view<const T>(firstClusterArray.data(), nElements),
          raft::make_device_vector_view<const T>(secondClusterArray.data(), nElements),
          lowerLabelRange,
          upperLabelRange);
      },
      raft::alloc_behavior::DATA_DRIVEN);
  }

  // declaring the data values
  raft::resources handle;
  mutualInfoParam params;
  T lowerLabelRange, upperLabelRange;
  int nElements             = 0;
  double truthmutualInfo    = 0;
  double computedmutualInfo = 0;
  cudaStream_t stream       = 0;
};

// setting test parameter values
const std::vector<mutualInfoParam> inputs = {{199, 1, 10, false, 0.000001},
                                             {200, 15, 100, false, 0.000001},
                                             {100, 1, 20, false, 0.000001},
                                             {10, 1, 10, false, 0.000001},
                                             {198, 1, 100, false, 0.000001},
                                             {300, 3, 99, false, 0.000001},
                                             {199, 1, 10, true, 0.000001},
                                             {200, 15, 100, true, 0.000001},
                                             {100, 1, 20, true, 0.000001},
                                             {10, 1, 10, true, 0.000001},
                                             {198, 1, 100, true, 0.000001},
                                             {300, 3, 99, true, 0.000001},
                                             {200000, 1, 2, false, 0.000001},
                                             {200000, 1, 2, true, 0.000001},
                                             {500000, 1, 5, false, 0.000001},
                                             {500000, 1, 5, true, 0.000001}};

// writing the test suite
typedef mutualInfoTest<int> mutualInfoTestClass;
TEST_P(mutualInfoTestClass, Result)
{
  ASSERT_NEAR(computedmutualInfo, truthmutualInfo, params.tolerance);
}
INSTANTIATE_TEST_CASE_P(mutualInfo, mutualInfoTestClass, ::testing::ValuesIn(inputs));

// 2x2 contingency matrices (in row-major order) of nearly independent labelings, for which
// rounding errors make the sum of the terms of the mutual information slightly negative
const std::vector<std::vector<int>> nearlyIndependentContingencies = {
  {3200, 3201, 3199, 3200}, {2000, 3999, 4001, 8000}, {1800, 4801, 4799, 12800}};

TEST(mutualInfoNearlyIndependent, NonNegative)
{
  raft::resources handle;
  cudaStream_t stream = resource::get_cuda_stream(handle).get();

  for (const auto& contingency : nearlyIndependentContingencies) {
    // generating the labelings from the contingency matrix
    std::vector<int> arr1, arr2;
    for (int cell = 0; cell < 4; ++cell) {
      arr1.insert(arr1.end(), contingency[cell], cell / 2);
      arr2.insert(arr2.end(), contingency[cell], cell % 2);
    }
    int nElements = arr1.size();

    rmm::device_uvector<int> firstClusterArray(nElements, stream);
    rmm::device_uvector<int> secondClusterArray(nElements, stream);
    raft::update_device(firstClusterArray.data(), arr1.data(), nElements, stream);
    raft::update_device(secondClusterArray.data(), arr2.data(), nElements, stream);

    double computedmutualInfo = raft::stats::mutual_info_score(
      handle,
      raft::make_device_vector_view<const int>(firstClusterArray.data(), nElements),
      raft::make_device_vector_view<const int>(secondClusterArray.data(), nElements),
      0,
      1);

    ASSERT_GE(computedmutualInfo, 0.0);
    ASSERT_NEAR(computedmutualInfo, 0.0, 0.000001);
  }
}

// The contingency matrix of this many labels has more elements than the int range
TEST(mutualInfoManyLabels, MatchesEntropy)
{
  std::size_t free_bytes, total_bytes;
  RAFT_CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
  if (free_bytes < std::size_t(9) << 30) GTEST_SKIP() << "needs ~9 GB of free device memory";

  raft::resources handle;
  cudaStream_t stream = resource::get_cuda_stream(handle).get();

  constexpr int nLabels = 46500;
  std::vector<int> labels(nLabels);
  std::iota(labels.begin(), labels.end(), 0);

  rmm::device_uvector<int> clusterArray(nLabels, stream);
  raft::update_device(clusterArray.data(), labels.data(), nLabels, stream);
  auto clusterView = raft::make_device_vector_view<const int>(clusterArray.data(), nLabels);

  double computedmutualInfo =
    raft::stats::mutual_info_score(handle, clusterView, clusterView, 0, nLabels - 1);

  // the mutual information of a labeling with itself is its entropy
  ASSERT_NEAR(computedmutualInfo, std::log(double(nLabels)), 0.000001);
}

}  // end namespace stats
}  // end namespace raft
