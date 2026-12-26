#include "utils/Zobrist.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

Zobrist::Zobrist(const int features) {
  if (features < 0) {
    throw std::invalid_argument("Zobrist feature count must be >= 0");
  }
  std::random_device rd;
  std::seed_seq seed{rd(), rd(), rd(), rd()};
  std::mt19937_64 gen(seed);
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
