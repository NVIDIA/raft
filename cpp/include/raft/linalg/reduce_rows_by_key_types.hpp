/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

namespace raft {
namespace linalg {

/**
 * @ingroup reduce_rows_by_key
 * @brief Reduction to select explicitly in `reduce_rows_by_key`. Overloads without it compute sums.
 */
enum class rows_by_key_op {
  /** Sum of the rows of each key divided by the number of rows */
  mean
};

}  // namespace linalg
}  // namespace raft
