#include "utils/Zobrist.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

Zobrist::Zobrist(int features) {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<std::size_t> distribution(1, SIZE_MAX);
  values_.reserve(static_cast<std::size_t>(features));
  for (int i = 0; i < features; ++i) {
    values_.push_back(distribution(gen));
  }
}

std::size_t Zobrist::size() const { return values_.size(); }

std::size_t Zobrist::get_value(std::size_t index) const {
  return values_[index];
}

std::vector<std::size_t> Zobrist::get_values() const { return values_; }
