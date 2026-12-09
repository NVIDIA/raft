/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/core/error.hpp>

#include <cstddef>
#include <list>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>

namespace raft {
namespace cache {

/**
 * Associative cache with least recently used replacement policy.
 * The cache is thread-safe and is meant to be used when it is safe to occasionally
 * create duplicate values under concurrency.
 */
template <typename K,
          typename HashK = std::hash<K>,
          typename EqK   = std::equal_to<K>,
          typename... Values>
class lru {
 public:
  /** Default cache size. */
  static constexpr size_t kDefaultSize = 100;

  explicit lru(size_t size = kDefaultSize) : size_(size), data_(size), order_(size)
  {
    for (size_t i = 0; i < size_; i++) {
      order_[i] = i + 1;
      data_[i]  = std::nullopt;
    }
    RAFT_EXPECTS(size >= 1, "The cache must fit at least one record.");
  }

  /**
   * Insert @p key even when it is already present.
   *
   * Use this when destroying a duplicate immediately costs more than an extra slot.
   * A second `set` of the same key occupies another slot; `get` returns the
   * newest one. An evicted record is destroyed after the cache mutex is released.
   */
  void set(const K& key, const Values&... values)
  {
    // C++17 elides this prvalue into `retired`, so the evicted record is destroyed after `guard`.
    [[maybe_unused]] auto retired = [&] {
      std::lock_guard<std::mutex> guard(lock_);
      return insert(key, values...);
    }();
  }

  /**
   * Copy the cached record for @p key into @p values, or insert @p values when @p key is absent.
   *
   * Use this when an extra slot costs more than destroying a duplicate immediately, for example
   * plain values. Returns @c true when the key was already present, matching @c get. The previous
   * argument values, and any evicted record, are destroyed after the cache mutex is released.
   */
  auto get_or_set(const K& key, Values&... values) -> bool
  {
    std::optional<std::tuple<K, Values...>> found;
    // Same elision as `set`: `retired` outlives the mutex.
    [[maybe_unused]] auto retired = [&] {
      std::lock_guard<std::mutex> guard(lock_);
      if (const auto* val = find(key)) {
        found = *val;
        return std::optional<std::tuple<K, Values...>>{};
      }
      return insert(key, values...);
    }();
    if (!found.has_value()) { return false; }
    set_values(*found, &values..., std::index_sequence_for<Values...>());
    return true;
  }

  auto get(const K& key, Values*... values) -> bool
  {
    std::lock_guard<std::mutex> guard(lock_);
    if (const auto* val = find(key)) {
      set_values(*val, values..., std::index_sequence_for<Values...>());
      return true;
    }
    return false;
  }

 private:
  std::size_t size_;
  std::vector<std::optional<std::tuple<K, Values...>>> data_;
  std::vector<std::size_t> order_;
  std::mutex lock_{};
  std::size_t root_{0};

  // Place `pos` at the root of the queue.
  inline void update_lru(std::size_t prev, std::size_t pos)
  {
    if (pos != root_) {
      order_[prev] = order_[pos];
      order_[pos]  = root_;
      root_        = pos;
    }
  }

  // Pointer remains valid until the mutex is released.
  inline auto find(const K& key) -> std::tuple<K, Values...>*
  {
    auto pos  = root_;
    auto prev = root_;
    while (pos < size_ && data_[pos].has_value()) {
      auto& val = data_[pos].value();
      if (std::get<0>(val) == key) {
        update_lru(prev, pos);
        return &data_[pos].value();
      }
      prev = pos;
      pos  = order_[pos];
    }
    return nullptr;
  }

  inline auto insert(const K& key, const Values&... values)
    -> std::optional<std::tuple<K, Values...>>
  {
    auto pos  = root_;
    auto prev = root_;
    while (true) {
      auto next = order_[pos];
      if (next >= size_ || !data_[pos].has_value()) { break; }
      prev = pos;
      pos  = next;
    }
    update_lru(prev, pos);
    // Named return: NRVO constructs this optional in the caller's `retired`.
    auto retired = std::move(data_[pos]);
    data_[pos].emplace(key, values...);
    return retired;
  }

  template <size_t... Is>
  static void set_values(const std::tuple<K, Values...>& tup,
                         Values*... vals,
                         std::index_sequence<Is...>)
  {
    ((*vals = std::get<Is + 1>(tup)), ...);
  }
};

};  // namespace cache
}  // namespace raft
