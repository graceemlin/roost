#ifndef ROOST_UTILS_ZOBRIST_H_
#define ROOST_UTILS_ZOBRIST_H_

#include <cstddef>
#include <vector>

// Zobrist for GameState uses kBoardSize * kBoardSize * 2 + 1 features. These
// correspond to black stones on the current board, white stones, and whether
// black is to move.
class Zobrist {
 public:
  explicit Zobrist(int features);

  [[nodiscard]] std::size_t size() const;
  [[nodiscard]] std::size_t get_value(std::size_t index) const;
  [[nodiscard]] std::vector<std::size_t> get_values() const;

 private:
  std::vector<std::size_t> values_;
};

#endif  // ROOST_UTILS_ZOBRIST_H_
