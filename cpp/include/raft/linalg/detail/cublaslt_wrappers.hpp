/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <raft/core/cublas_macros.hpp>
#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/nvtx.hpp>
#include <raft/core/resource/cublaslt_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/custom_resource.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cache.hpp>
#include <raft/util/cuda_data_type.hpp>

#include <cuda_fp16.hpp>

#include <cublasLt.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

namespace raft {
namespace linalg::detail {

/** Get the cublas compute type for the combination of input types. */
template <typename S, typename A, typename B, typename C>
auto get_matmul_type() -> cublasComputeType_t
{
  static_assert(std::is_same_v<S, float> && std::is_same_v<A, float> && std::is_same_v<B, float> &&
                  std::is_same_v<C, float>,
                "Unsupported combination of input types. Consult cublas API for supported types.");
  return CUBLAS_COMPUTE_32F;
}

template <>
inline auto get_matmul_type<float, float, float, float>() -> cublasComputeType_t
{
  return CUBLAS_COMPUTE_32F;
}
template <>
inline auto get_matmul_type<float, half, half, float>() -> cublasComputeType_t
{
  return CUBLAS_COMPUTE_32F;
}
template <>
inline auto get_matmul_type<float, int8_t, int8_t, float>() -> cublasComputeType_t
{
  return CUBLAS_COMPUTE_32F;
}
template <>
inline auto get_matmul_type<float, half, half, half>() -> cublasComputeType_t
{
  return CUBLAS_COMPUTE_32F;
}
template <>
inline auto get_matmul_type<half, half, half, half>() -> cublasComputeType_t
{
  return CUBLAS_COMPUTE_16F;
}
template <>
inline auto get_matmul_type<int32_t, int8_t, int8_t, int32_t>() -> cublasComputeType_t
{
  return CUBLAS_COMPUTE_32I;
}
template <>
inline auto get_matmul_type<float, int8_t, int8_t, int8_t>() -> cublasComputeType_t
{
  return CUBLAS_COMPUTE_32I;
}
template <>
inline auto get_matmul_type<double, double, double, double>() -> cublasComputeType_t
{
  return CUBLAS_COMPUTE_64F;
}

/**
 * Smallest alignment of the A, B and C pointers, rounded down to the few cases that select
 * different cuBLASLt algorithms. Keeping it coarse keeps the number of cached descriptors per shape
 * small.
 */
enum class operand_alignment : uint8_t {
  /** All operands are 256-byte aligned, cuBLASLt's default assumption. */
  full,
  /** All operands are at least 16-byte aligned, enough for vectorized loads. */
  vector,
  /** At least one operand is less than 16-byte aligned; only element alignment is assumed. */
  element
};

/** Unique representation of a matrix multiplication (assuming fixed types). */
struct matmul_key_t {
  uint64_t m;
  uint64_t n;
  uint64_t k;
  uint64_t lda;
  uint64_t ldb;
  uint64_t ldc;
  bool trans_a;
  bool trans_b;
  uint64_t workspace_budget{0};
  /**
   * Alignment in bytes (capped at 256) of the bias vector added to every column of C
   * (CUBLASLT_EPILOGUE_BIAS), or 0 without a bias. The heuristic picks the algorithm for it.
   */
  uint32_t bias_alignment{0};
  /**
   * Alignment of the A, B and C pointers. The heuristic only returns algorithms that work for it
   * (CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_*_BYTES).
   */
  operand_alignment alignment{operand_alignment::full};
};

inline auto operator==(const matmul_key_t& a, const matmul_key_t& b) -> bool
{
  return a.m == b.m && a.n == b.n && a.k == b.k && a.lda == b.lda && a.ldb == b.ldb &&
         a.ldc == b.ldc && a.trans_a == b.trans_a && a.trans_b == b.trans_b &&
         a.workspace_budget == b.workspace_budget && a.bias_alignment == b.bias_alignment &&
         a.alignment == b.alignment;
}

struct matmul_key_hash {
  inline auto operator()(const matmul_key_t& x) const noexcept -> std::size_t
  {
    return x.m * x.n * x.k + x.lda * x.ldb * x.ldc + size_t{x.trans_a} + size_t{x.trans_b} * 2 +
           x.workspace_budget + size_t{x.bias_alignment} + static_cast<size_t>(x.alignment);
  }
};

/** Alignment in bytes of @p ptr: lowest set bit of its address, capped at 256 (0 for nullptr). */
inline auto get_pointer_alignment(const void* ptr) noexcept -> uint32_t
{
  const auto address = reinterpret_cast<uintptr_t>(ptr);
  return static_cast<uint32_t>(std::min<uintptr_t>(address & (~address + 1), 256));
}

/** Alignment of the A, B and C operands of a matmul. */
inline auto get_operand_alignment(const void* a, const void* b, const void* c) noexcept
  -> operand_alignment
{
  const auto alignment =
    std::min({get_pointer_alignment(a), get_pointer_alignment(b), get_pointer_alignment(c)});
  if (alignment == 256) { return operand_alignment::full; }
  if (alignment >= 16) { return operand_alignment::vector; }
  return operand_alignment::element;
}

/**
 * cuBLASLt 13.6.0, shipped with CUDA 13.3, may select algorithm 68 once A's physical span reaches
 * 2^31 elements. That algorithm fails during execution for FP32.
 */
inline auto needs_cublaslt_13_6_workaround(const matmul_key_t& args, std::size_t version) noexcept
  -> bool
{
  constexpr uint64_t max_safe_span = (uint64_t{1} << 31) - 1;
  const auto a_columns             = args.trans_a ? args.m : args.k;
  return version == 130600 && args.lda != 0 && a_columns > max_safe_span / args.lda;
}

/**
 * Querying with a physical A leading dimension that is not 16-byte aligned suppresses algorithm 68.
 * The returned algorithm is then used with the real descriptors.
 */
inline auto get_cublaslt_13_6_heuristic_args(const matmul_key_t& args) noexcept -> matmul_key_t
{
  constexpr uint64_t fp32_elements_per_16_bytes = 4;
  auto heuristic_args                           = args;
  if (heuristic_args.lda % fp32_elements_per_16_bytes == 0) { ++heuristic_args.lda; }
  return heuristic_args;
}

inline auto get_cublaslt_algorithm_id(const cublasLtMatmulHeuristicResult_t& heuristic) -> int
{
  int algorithm_id{};
  std::size_t bytes_written{};
  RAFT_CUBLAS_TRY(cublasLtMatmulAlgoConfigGetAttribute(
    &heuristic.algo, CUBLASLT_ALGO_CONFIG_ID, &algorithm_id, sizeof(algorithm_id), &bytes_written));
  return algorithm_id;
}

/** Descriptor for a column-major cublasLt matrix. */
struct cublastlt_matrix_layout {
  cublasLtMatrixLayout_t res{nullptr};
  inline cublastlt_matrix_layout(cudaDataType dtype, uint64_t rows, uint64_t cols, uint64_t ld)
  {
    RAFT_CUBLAS_TRY(cublasLtMatrixLayoutCreate(&res, dtype, rows, cols, ld));
  }
  inline cublastlt_matrix_layout(const cublastlt_matrix_layout&)                    = delete;
  inline auto operator=(const cublastlt_matrix_layout&) -> cublastlt_matrix_layout& = delete;
  inline cublastlt_matrix_layout(cublastlt_matrix_layout&& other) noexcept
    : res(std::exchange(other.res, nullptr))
  {
  }
  inline auto operator=(cublastlt_matrix_layout&& other) noexcept -> cublastlt_matrix_layout&
  {
    std::swap(res, other.res);
    return *this;
  }

  inline ~cublastlt_matrix_layout() noexcept
  {
    if (res != nullptr) { RAFT_CUBLAS_TRY_NO_THROW(cublasLtMatrixLayoutDestroy(res)); }
  }

  // NOLINTNEXTLINE
  inline operator cublasLtMatrixLayout_t() const noexcept { return res; }

  template <typename T>
  static inline auto for_matmul(bool col_major, uint64_t rows, uint64_t cols, uint64_t ld)
    -> cublastlt_matrix_layout
  {
    return cublastlt_matrix_layout{
      get_cuda_data_type<T>(), col_major ? rows : cols, col_major ? cols : rows, ld};
  }

  template <typename T>
  static inline auto for_strided_batched_matmul(bool col_major,
                                                uint64_t rows,
                                                uint64_t cols,
                                                uint64_t ld,
                                                int32_t batch_count,
                                                int64_t batch_stride) -> cublastlt_matrix_layout
  {
    RAFT_EXPECTS(batch_count > 0, "cuBLASLt batch count must be positive");
    auto layout = for_matmul<T>(col_major, rows, cols, ld);
    RAFT_CUBLAS_TRY(cublasLtMatrixLayoutSetAttribute(
      layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    RAFT_CUBLAS_TRY(cublasLtMatrixLayoutSetAttribute(
      layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &batch_stride, sizeof(batch_stride)));
    return layout;
  }
};

/** Descriptor for a cublasLt matmul function. */
struct cublastlt_matmul_desc {
  cublasLtMatmulDesc_t res{nullptr};
  inline cublastlt_matmul_desc(cublasComputeType_t compute_type, cudaDataType scale_type)
  {
    RAFT_CUBLAS_TRY(cublasLtMatmulDescCreate(&res, compute_type, scale_type));
  }
  inline cublastlt_matmul_desc(const cublastlt_matmul_desc&)                    = delete;
  inline auto operator=(const cublastlt_matmul_desc&) -> cublastlt_matmul_desc& = delete;
  inline cublastlt_matmul_desc(cublastlt_matmul_desc&& other) noexcept
    : res(std::exchange(other.res, nullptr))
  {
  }
  inline auto operator=(cublastlt_matmul_desc&& other) noexcept -> cublastlt_matmul_desc&
  {
    std::swap(res, other.res);
    return *this;
  }

  inline ~cublastlt_matmul_desc() noexcept
  {
    if (res != nullptr) { RAFT_CUBLAS_TRY_NO_THROW(cublasLtMatmulDescDestroy(res)); }
  }

  // NOLINTNEXTLINE
  inline operator cublasLtMatmulDesc_t() const noexcept { return res; }

  template <typename S, typename A, typename B, typename C, bool DevicePointerMode = false>
  static inline auto for_matmul(bool transpose_a,
                                bool transpose_b,
                                cublasComputeType_t compute_type = get_matmul_type<S, A, B, C>())
    -> cublastlt_matmul_desc
  {
    auto desc = cublastlt_matmul_desc{compute_type, get_cuda_data_type<S>()};
    if constexpr (DevicePointerMode) {
      const cublasPointerMode_t mode = CUBLAS_POINTER_MODE_DEVICE;
      RAFT_CUBLAS_TRY(cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &mode, sizeof(mode)));
    }
    const cublasOperation_t trans_op = CUBLAS_OP_T;
    if (transpose_a) {
      RAFT_CUBLAS_TRY(cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_op, sizeof(trans_op)));
    }
    if (transpose_b) {
      RAFT_CUBLAS_TRY(cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_op, sizeof(trans_op)));
    }
    return desc;
  }

  /**
   * Add the vector @p bias of C's element type to every column of the result
   * (CUBLASLT_EPILOGUE_BIAS). The heuristic query doesn't dereference @p bias, but infers its
   * alignment from it.
   */
  template <typename C>
  inline void set_bias_epilogue(const C* bias)
  {
    const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    RAFT_CUBLAS_TRY(cublasLtMatmulDescSetAttribute(
      res, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    const cudaDataType_t bias_type = get_cuda_data_type<C>();
    RAFT_CUBLAS_TRY(cublasLtMatmulDescSetAttribute(
      res, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type)));
    RAFT_CUBLAS_TRY(
      cublasLtMatmulDescSetAttribute(res, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  }
};

/** Preference descriptor for a cublasLt matmul heuristic query. */
struct cublastlt_matmul_preference {
  cublasLtMatmulPreference_t res{nullptr};

  inline cublastlt_matmul_preference() { RAFT_CUBLAS_TRY(cublasLtMatmulPreferenceCreate(&res)); }
  inline cublastlt_matmul_preference(const cublastlt_matmul_preference&) = delete;
  inline auto operator=(const cublastlt_matmul_preference&)
    -> cublastlt_matmul_preference& = delete;

  inline ~cublastlt_matmul_preference() noexcept
  {
    RAFT_CUBLAS_TRY_NO_THROW(cublasLtMatmulPreferenceDestroy(res));
  }

  // NOLINTNEXTLINE
  inline operator cublasLtMatmulPreference_t() const noexcept { return res; }
};

/** Full description of matmul. */
struct matmul_desc {
  cublastlt_matmul_desc desc;
  cublastlt_matrix_layout a;
  cublastlt_matrix_layout b;
  cublastlt_matrix_layout c;
  cublasLtMatmulHeuristicResult_t heuristics;

  /** @p bias, if any, is a bias pointer with the alignment in @p args. */
  template <typename S, typename A, typename B, typename C, bool DevicePointerMode = false>
  static inline auto create(raft::resources const& res,
                            const matmul_key_t& args,
                            const C* bias = nullptr) -> matmul_desc
  {
    matmul_desc r{
      cublastlt_matmul_desc::for_matmul<S, A, B, C, DevicePointerMode>(args.trans_a, args.trans_b),
      cublastlt_matrix_layout::for_matmul<A>(!(args.trans_a), args.m, args.k, args.lda),
      cublastlt_matrix_layout::for_matmul<B>(!(args.trans_b), args.k, args.n, args.ldb),
      cublastlt_matrix_layout::for_matmul<C>(true, args.m, args.n, args.ldc)};
    if (bias != nullptr) { r.desc.set_bias_epilogue(bias); }

    bool use_cublaslt_13_6_workaround = false;
    if constexpr (std::is_same_v<S, float> && std::is_same_v<A, float> &&
                  std::is_same_v<B, float> && std::is_same_v<C, float>) {
      use_cublaslt_13_6_workaround = needs_cublaslt_13_6_workaround(args, cublasLtGetVersion());
    }

    int algo_count;
    cublastlt_matmul_preference preference;
    RAFT_CUBLAS_TRY(cublasLtMatmulPreferenceSetAttribute(preference,
                                                         CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                         &args.workspace_budget,
                                                         sizeof(args.workspace_budget)));
    // Fully aligned operands keep cuBLASLt's default of 256 bytes.
    if (args.alignment != operand_alignment::full) {
      const bool vector            = args.alignment == operand_alignment::vector;
      const auto set_min_alignment = [&](cublasLtMatmulPreferenceAttributes_t attribute,
                                         std::size_t bytes) {
        const auto alignment = static_cast<uint32_t>(bytes);
        RAFT_CUBLAS_TRY(cublasLtMatmulPreferenceSetAttribute(
          preference, attribute, &alignment, sizeof(alignment)));
      };
      set_min_alignment(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, vector ? 16 : sizeof(A));
      set_min_alignment(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, vector ? 16 : sizeof(B));
      set_min_alignment(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, vector ? 16 : sizeof(C));
      set_min_alignment(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, vector ? 16 : sizeof(C));
    }
    const auto query_heuristic = [&](cublasLtMatrixLayout_t a_layout,
                                     cublasLtMatrixLayout_t c_layout) {
      RAFT_CUBLAS_TRY(cublasLtMatmulAlgoGetHeuristic(resource::get_cublaslt_handle(res),
                                                     r.desc,
                                                     a_layout,
                                                     r.b,
                                                     c_layout,
                                                     c_layout,
                                                     preference,
                                                     1,
                                                     &r.heuristics,
                                                     &algo_count));
    };

    if (use_cublaslt_13_6_workaround) {
      const auto heuristic_args = get_cublaslt_13_6_heuristic_args(args);
      const auto heuristic_a    = cublastlt_matrix_layout::for_matmul<A>(
        !(heuristic_args.trans_a), heuristic_args.m, heuristic_args.k, heuristic_args.lda);
      query_heuristic(heuristic_a, r.c);
    } else {
      query_heuristic(r.a, r.c);
    }

    RAFT_EXPECTS(algo_count > 0, "cuBLASLt did not return a matmul algorithm");
    constexpr int faulty_algorithm = 68;
    if (use_cublaslt_13_6_workaround) {
      RAFT_EXPECTS(get_cublaslt_algorithm_id(r.heuristics) != faulty_algorithm,
                   "cuBLASLt 13.6.0 returned faulty algorithm 68 for the workaround query");
    }
    return r;
  }
};

/** Cache with the default constructor; tagged with input types to use separate caches. */
template <typename S, typename A, typename B, typename C, bool DevicePointerMode>
struct matmul_cache {
  /** Number of matmul invocations to cache. */
  static constexpr size_t kDefaultSize = 100;
  cache::lru<matmul_key_t, matmul_key_hash, std::equal_to<>, std::shared_ptr<matmul_desc>> value{
    kDefaultSize};
};

/**
 * A helper structure to allocate alpha and beta pointers if not provided.
 * This designed to do a minimal amount of synchronization.
 */
template <bool DevicePointerMode, typename S>
struct coef_wrapper {
  const S* alpha;
  const S* beta;
};

template <typename S>
struct coef_wrapper<false, S> {
  S alpha_default = 1;
  S beta_default  = 0;
  const S* alpha;
  const S* beta;
  coef_wrapper(const S* alpha_in, const S* beta_in, cuda::stream_ref)
    : alpha(alpha_in == nullptr ? &alpha_default : alpha_in),
      beta(beta_in == nullptr ? &beta_default : beta_in)
  {
  }
};

template <typename S>
struct coef_wrapper<true, S> {
  S* store = nullptr;
  cuda::stream_ref stream;
  const S* alpha;
  const S* beta;
  coef_wrapper(const S* alpha_in, const S* beta_in, cuda::stream_ref stream)
    : stream(stream), alpha(alpha_in), beta(beta_in)
  {
    if (alpha != nullptr && beta != nullptr) { return; }
    S defaults[2] = {1, 0};
    RAFT_CUDA_TRY(cudaMallocAsync(&store, 2 * sizeof(S), stream.get()));
    RAFT_CUDA_TRY(
      cudaMemcpyAsync(store, defaults, 2 * sizeof(S), cudaMemcpyHostToDevice, stream.get()));
    if (alpha == nullptr) { alpha = &store[0]; }
    if (beta == nullptr) { beta = &store[1]; }
  }
  ~coef_wrapper() noexcept
  {
    if (store != nullptr) { RAFT_CUDA_TRY_NO_THROW(cudaFreeAsync(store, stream.get())); }
  }
};

/**
 * Run a strided-batched cublasLt matmul without an algorithm or workspace preference.
 *
 * The matrix dimensions and leading dimensions follow the same column-major convention as
 * `matmul`. Batch strides are measured in elements.
 */
template <bool DevicePointerMode = false, typename S, typename A, typename B, typename C>
void matmul_strided_batched(raft::resources const& res,
                            bool trans_a,
                            bool trans_b,
                            uint64_t m,
                            uint64_t n,
                            uint64_t k,
                            const S* alpha,
                            const A* a_ptr,
                            uint64_t lda,
                            int64_t stride_a,
                            const B* b_ptr,
                            uint64_t ldb,
                            int64_t stride_b,
                            const S* beta,
                            C* c_ptr,
                            uint64_t ldc,
                            int64_t stride_c,
                            int32_t batch_count,
                            cublasComputeType_t compute_type)
{
  common::nvtx::range<common::nvtx::domain::raft> batch_scope(
    "linalg::detail::matmul_strided_batched(m = %d, n = %d, k = %d, batch_count = %d)",
    m,
    n,
    k,
    batch_count);

  auto operation = cublastlt_matmul_desc::for_matmul<S, A, B, C, DevicePointerMode>(
    trans_a, trans_b, compute_type);

  auto a_layout = cublastlt_matrix_layout::for_strided_batched_matmul<A>(
    !trans_a, m, k, lda, batch_count, stride_a);
  auto b_layout = cublastlt_matrix_layout::for_strided_batched_matmul<B>(
    !trans_b, k, n, ldb, batch_count, stride_b);
  auto c_layout =
    cublastlt_matrix_layout::for_strided_batched_matmul<C>(true, m, n, ldc, batch_count, stride_c);

  const uint64_t workspace_budget = std::min<std::uint64_t>(
    resource::get_cublaslt_workspace_size(res), resource::get_workspace_free_bytes(res));
  cublastlt_matmul_preference preference;
  RAFT_CUBLAS_TRY(cublasLtMatmulPreferenceSetAttribute(preference,
                                                       CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                       &workspace_budget,
                                                       sizeof(workspace_budget)));
  cublasLtMatmulHeuristicResult_t heuristics;
  int algo_count;
  RAFT_CUBLAS_TRY(cublasLtMatmulAlgoGetHeuristic(resource::get_cublaslt_handle(res),
                                                 operation,
                                                 a_layout,
                                                 b_layout,
                                                 c_layout,
                                                 c_layout,
                                                 preference,
                                                 1,
                                                 &heuristics,
                                                 &algo_count));
  RAFT_EXPECTS(algo_count > 0, "cuBLASLt did not return a matmul algorithm");

  // Allocated before the dry-run check so that dry runs account for the workspace.
  std::optional<raft::device_vector<std::byte, std::size_t>> workspace;
  if (heuristics.workspaceSize > 0) {
    workspace.emplace(raft::make_device_mdarray<std::byte, std::size_t>(
      res,
      resource::get_workspace_resource_ref(res),
      raft::make_extents<std::size_t>(heuristics.workspaceSize)));
  }
  if (resource::get_dry_run_flag(res)) { return; }

  auto stream = resource::get_cuda_stream(res);
  coef_wrapper<DevicePointerMode, S> coefficients(alpha, beta, stream);
  RAFT_CUBLAS_TRY(cublasLtMatmul(resource::get_cublaslt_handle(res),
                                 operation,
                                 coefficients.alpha,
                                 a_ptr,
                                 a_layout,
                                 b_ptr,
                                 b_layout,
                                 coefficients.beta,
                                 c_ptr,
                                 c_layout,
                                 c_ptr,
                                 c_layout,
                                 &heuristics.algo,
                                 workspace ? workspace->data_handle() : nullptr,
                                 heuristics.workspaceSize,
                                 stream.get()));
}

/**
 * @brief the wrapper of cublasLt matmul function
 *  It computes the following equation: C = alpha .* opA(A) * opB(B) + beta .* C
 *
 * @tparam DevicePointerMode whether pointers alpha, beta point to device memory
 * @tparam S the type of scale parameters alpha, beta
 * @tparam A the element type of matrix A
 * @tparam B the element type of matrix B
 * @tparam C the element type of matrix C
 *
 * @param [in] res raft resources
 * @param [in] trans_a cublas transpose op for A
 * @param [in] trans_b cublas transpose op for B
 * @param [in] m number of rows of C
 * @param [in] n number of columns of C
 * @param [in] k number of rows of opB(B) / number of columns of opA(A)
 * @param [in] alpha host or device scalar, if nullptr, the default value 1 will be used
 * @param [in] a_ptr such a matrix that the shape of column-major opA(A) is [m, k]
 * @param [in] lda leading dimension of A
 * @param [in] b_ptr such a matrix that the shape of column-major opA(B) is [k, n]
 * @param [in] ldb leading dimension of B
 * @param [in] beta host or device scalar, if nullptr, the default value 0 will be used
 * @param [inout] c_ptr column-major matrix of size [m, n]
 * @param [in] ldc leading dimension of C
 * @param [in] bias optional device vector of m elements added to every column of C,
 *   C[i, j] += bias[i] (the cuBLASLt bias epilogue); nullptr adds nothing. Not supported for
 *   integer C
 */
template <bool DevicePointerMode = false, typename S, typename A, typename B, typename C>
void matmul(raft::resources const& res,
            bool trans_a,
            bool trans_b,
            uint64_t m,
            uint64_t n,
            uint64_t k,
            const S* alpha,
            const A* a_ptr,
            uint64_t lda,
            const B* b_ptr,
            uint64_t ldb,
            const S* beta,
            C* c_ptr,
            uint64_t ldc,
            const C* bias = nullptr)
{
  // cuBLASLt has no bias epilogue for the integer GEMMs (int32 or int8 output).
  if constexpr (std::is_integral_v<C>) {
    RAFT_EXPECTS(bias == nullptr,
                 "raft::linalg::gemm: bias is not supported for integer output types");
  }
  common::nvtx::range<common::nvtx::domain::raft> batch_scope(
    "linalg::matmul(m = %d, n = %d, k = %d)", m, n, k);
  std::shared_ptr<matmul_desc> mm_desc{nullptr};
  const uint64_t workspace_budget = std::min<std::uint64_t>(
    resource::get_cublaslt_workspace_size(res), resource::get_workspace_free_bytes(res));
  matmul_key_t mm_key{m,
                      n,
                      k,
                      lda,
                      ldb,
                      ldc,
                      trans_a,
                      trans_b,
                      workspace_budget,
                      get_pointer_alignment(bias),
                      get_operand_alignment(a_ptr, b_ptr, c_ptr)};
  auto& cache =
    resource::get_custom_resource<matmul_cache<S, A, B, C, DevicePointerMode>>(res)->value;
  if (!cache.get(mm_key, &mm_desc)) {
    mm_desc.reset(
      new matmul_desc{matmul_desc::create<S, A, B, C, DevicePointerMode>(res, mm_key, bias)});
    cache.set(mm_key, mm_desc);
  }
  const auto workspace_size = mm_desc->heuristics.workspaceSize;
  std::optional<raft::device_vector<std::byte, std::size_t>> workspace;
  if (workspace_size > 0) {
    workspace.emplace(raft::make_device_mdarray<std::byte, std::size_t>(
      res,
      resource::get_workspace_resource_ref(res),
      raft::make_extents<std::size_t>(workspace_size)));
  }
  if (resource::get_dry_run_flag(res)) { return; }
  // The bias pointer is a descriptor attribute and the cached descriptor is shared, so a call with
  // a bias gets a descriptor of its own (with the cached layouts and algorithm).
  std::optional<cublastlt_matmul_desc> bias_desc;
  if (bias != nullptr) {
    bias_desc.emplace(
      cublastlt_matmul_desc::for_matmul<S, A, B, C, DevicePointerMode>(trans_a, trans_b));
    bias_desc->set_bias_epilogue(bias);
  }
  // Allocate alpha and beta pointers if not provided.
  coef_wrapper<DevicePointerMode, S> w(alpha, beta, resource::get_cuda_stream(res));
  RAFT_CUBLAS_TRY(cublasLtMatmul(resource::get_cublaslt_handle(res),
                                 bias_desc.has_value() ? *bias_desc : mm_desc->desc,
                                 w.alpha,
                                 a_ptr,
                                 mm_desc->a,
                                 b_ptr,
                                 mm_desc->b,
                                 w.beta,
                                 c_ptr,
                                 mm_desc->c,
                                 c_ptr,
                                 mm_desc->c,
                                 &(mm_desc->heuristics.algo),
                                 workspace ? workspace->data_handle() : nullptr,
                                 workspace_size,
                                 resource::get_cuda_stream(res).get()));
}

}  // namespace linalg::detail
}  // namespace raft
