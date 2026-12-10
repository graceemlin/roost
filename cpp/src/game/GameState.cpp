#include "game/GameState.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/game_defs.h"
#include "utils/Zobrist.h"

namespace game {

namespace {

constexpr std::size_t kBoardArea = static_cast<std::size_t>(kNumBoardPoints);
constexpr std::size_t kTurnZobristIndex = kBoardArea * 2;
constexpr std::size_t kZobristSize = kTurnZobristIndex + 1;
constexpr float kZeroSnapEps = 1e-4f;
constexpr float kScoreWinEps = 1e-4f;

const std::shared_ptr<Zobrist>& DefaultZobrist() {
  static const auto kDefaultZobrist =
      std::make_shared<Zobrist>(static_cast<int>(kZobristSize));
  return kDefaultZobrist;
}

std::int64_t QuantizeMillis(float value) {
  return static_cast<std::int64_t>(
      std::llround(static_cast<double>(value) * 1000.0));
}

std::uint64_t SplitMix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31U);
}

void HashCombine(std::uint64_t* seed, std::uint64_t value) {
  *seed ^=
      SplitMix64(value) + 0x9e3779b97f4a7c15ULL + (*seed << 6U) + (*seed >> 2U);
}

}  // namespace

GameState::GameState(float komi, CouponConfig coupon_config,
                     const std::shared_ptr<Zobrist>& zobrist)
    : komi_(komi) {
  if (!std::isfinite(komi) || !std::isfinite(coupon_config.top_coupon) ||
      !std::isfinite(coupon_config.coupon_step)) {
    throw std::invalid_argument("komi and coupon values must be finite");
  }
  if (coupon_config.num_coupons < 0 ||
      coupon_config.num_coupons > kMaxCoupons) {
    throw std::invalid_argument("num_coupons out of valid range");
  }
  if (coupon_config.top_coupon < 0.0f || coupon_config.coupon_step < 0.0f) {
    throw std::invalid_argument("coupon values must be non-negative");
  }
  if (coupon_config.num_coupons > 0) {
    top_coupon_ = (coupon_config.top_coupon < kZeroSnapEps)
                      ? 0.0f
                      : coupon_config.top_coupon;
    coupon_step_ = coupon_config.coupon_step;
    remaining_coupons_ = coupon_config.num_coupons;
  }

  if (zobrist == nullptr) {
    zobrist_ = DefaultZobrist();
  } else {
    zobrist_ = zobrist;
    assert(zobrist_->size() >= kZobristSize);
  }
  std::memset(boards_, 0, sizeof(boards_));
  std::memset(liberties_, 0, sizeof(liberties_));
  legal_action_idxes_.reserve(kNumActions);
  for (int i = 0; i < kNumBoardPoints; ++i) {
    legal_action_idxes_.push_back(i);
  }
  if (remaining_coupons_ <= 0 || top_coupon_ <= 0.0f) {
    legal_action_idxes_.push_back(kPassActionIndex);
  }
  if (remaining_coupons_ > 0) {
    legal_action_idxes_.push_back(kCouponActionIndex);
  }
  for (auto& uf_chain : uf_chains_) {
    for (auto& cell : uf_chain) {
      cell = std::make_pair(-1, -1);
    }
  }
  // Black moves first; all stone features are initially off on an empty board.
  board_hash_ = zobrist_->get_value(kTurnZobristIndex);
}

GameState::GameState(float komi, const std::shared_ptr<Zobrist>& zobrist)
    : GameState(komi, CouponConfig{}, zobrist) {}

Color GameState::get_turn() const {
  assert(!done_);
  return turn_;
}

int GameState::get_num_turns() const { return static_cast<int>(turns_); }

const Color* GameState::get_board(int i) const { return &boards_[i][0][0]; }

float GameState::get_komi() const { return komi_; }

float GameState::get_top_coupon() const { return top_coupon_; }

float GameState::get_coupon_step() const { return coupon_step_; }

int GameState::get_remaining_coupons() const { return remaining_coupons_; }

float GameState::get_coupon_score_diff() const { return coupon_score_diff_; }

std::pair<int, int> GameState::get_ko_point() const { return ko_point_; }

int GameState::get_passes() const { return static_cast<int>(passes_); }

bool GameState::done() const { return done_; }

Color GameState::winner() const { return winner_; }

float GameState::score() const {
  bool white_reachable[kBoardSize][kBoardSize];
  bool black_reachable[kBoardSize][kBoardSize];
  std::memset(white_reachable, 0, sizeof(white_reachable));
  std::memset(black_reachable, 0, sizeof(black_reachable));
  for (int x = 0; x < kBoardSize; ++x) {
    for (int y = 0; y < kBoardSize; ++y) {
      if (boards_[0][x][y] == Color::kBlack) {
        DfsScore(x, y, Color::kWhite, black_reachable);
      } else if (boards_[0][x][y] == Color::kWhite) {
        DfsScore(x, y, Color::kBlack, white_reachable);
      }
    }
  }
  int area_diff = 0;
  for (int x = 0; x < kBoardSize; ++x) {
    for (int y = 0; y < kBoardSize; ++y) {
      if (white_reachable[x][y] && !black_reachable[x][y]) {
        --area_diff;
      } else if (black_reachable[x][y] && !white_reachable[x][y]) {
        ++area_diff;
      }
    }
  }
  return static_cast<float>(area_diff) + coupon_score_diff_ - komi_;
}

bool GameState::is_legal_action(Action action) const {
  if (turn_ != action.get_color() || done_) {
    return false;
  }
  if (action.get_type() == ActionType::kResign) {
    return true;
  }
  return std::find(legal_action_idxes_.begin(), legal_action_idxes_.end(),
                   action.get_index()) != legal_action_idxes_.end();
}

const std::vector<int>* GameState::get_legal_action_indexes() const {
  if (done_) {
    return nullptr;
  }
  return &legal_action_idxes_;
}

void GameState::move(Action action) {
  if (!is_legal_action(action)) {
    throw std::invalid_argument("illegal action played");
  }
  const Color mover = turn_;
  ++turns_;
  turn_ = opposite(turn_);
  board_hash_ ^= zobrist_->get_value(kTurnZobristIndex);
  switch (action.get_type()) {
    case ActionType::kResign:
      done_ = true;
      winner_ = turn_;
      ko_point_ = {-1, -1};
      legal_action_idxes_.clear();
      return;
    case ActionType::kPass:
      ShiftBoardHistory();
      ++passes_;
      if (passes_ >= 2) {
        done_ = true;
        SetWinnerFromScore();
        ko_point_ = {-1, -1};
        legal_action_idxes_.clear();
        return;
      }
      break;
    case ActionType::kCoupon:
      assert(remaining_coupons_ > 0);
      coupon_score_diff_ +=
          (mover == Color::kBlack) ? top_coupon_ : -top_coupon_;
      --remaining_coupons_;
      if (remaining_coupons_ > 0) {
        top_coupon_ -= coupon_step_;
        if (top_coupon_ < kZeroSnapEps) {
          top_coupon_ = 0.0f;
        }
      } else {
        top_coupon_ = 0.0f;
        coupon_step_ = 0.0f;
      }
      passes_ = 0;
      ShiftBoardHistory();
      break;
    case ActionType::kPlay: {
      passes_ = 0;
      ShiftBoardHistory();
      const int x = action.get_x();
      const int y = action.get_y();
      boards_[0][x][y] = mover;
      const std::size_t color_offset =
          (mover == Color::kBlack ? 0 : kBoardArea);
      board_hash_ ^= zobrist_->get_value(
          color_offset + (static_cast<std::size_t>(x) * kBoardSize + y));
      UfMake(x, y);
      bool capture = false;
      std::set<std::pair<int, int>> neighbor_set;
      for (const auto& a : kNeighbors) {
        const int nx = a[0] + x;
        const int ny = a[1] + y;
        if (0 <= nx && nx < kBoardSize && 0 <= ny && ny < kBoardSize) {
          if (boards_[0][nx][ny] == mover) {
            UfUnion(x, y, nx, ny);
          } else if (boards_[0][nx][ny] == opposite(mover)) {
            const std::pair<int, int> head = UfFind(nx, ny);
            if (!neighbor_set.contains(head) &&
                --(liberties_[head.first][head.second]) == 0) {
              // Remove dead neighbors and XOR out captured stone coordinates.
              for (const std::pair<int, int>& stone :
                   chain_lists_[head.first][head.second]) {
                const std::size_t cap_offset =
                    (boards_[0][stone.first][stone.second] == Color::kBlack
                         ? 0
                         : kBoardArea);
                board_hash_ ^= zobrist_->get_value(
                    cap_offset +
                    (static_cast<std::size_t>(stone.first) * kBoardSize +
                     stone.second));
                boards_[0][stone.first][stone.second] = Color::kEmpty;
              }
              capture = true;
              UfDelete(head.first, head.second);
            }
            neighbor_set.insert(head);
          }
        }
      }
      if (capture) {
        for (int x0 = 0; x0 < kBoardSize; ++x0) {
          for (int y0 = 0; y0 < kBoardSize; ++y0) {
            if (boards_[0][x0][y0] == mover && !chain_lists_[x0][y0].empty()) {
              UpdateLibertiesAtHead(x0, y0);
            }
          }
        }
      } else {
        const std::pair<int, int> head = UfFind(x, y);
        UpdateLibertiesAtHead(head.first, head.second);
      }
      break;
    }
  }

  // Recompute all legal actions for the next player.
  legal_action_idxes_.clear();
  ko_point_ = {-1, -1};
  Color original_board[kBoardSize][kBoardSize];
  std::memcpy(original_board, boards_[0], sizeof(original_board));
  bool dirty_board = false;
  for (int x = 0; x < kBoardSize; ++x) {
    for (int y = 0; y < kBoardSize; ++y) {
      if (dirty_board) {
        std::memcpy(boards_[0], original_board, sizeof(original_board));
        dirty_board = false;
      }
      if (boards_[0][x][y] != Color::kEmpty) {
        continue;
      }
      bool ext_lib = false;
      std::set<std::pair<int, int>> chain_heads;
      for (const auto& a : kNeighbors) {
        const int nx = a[0] + x;
        const int ny = a[1] + y;
        if (0 <= nx && nx < kBoardSize && 0 <= ny && ny < kBoardSize) {
          if (boards_[0][nx][ny] == turn_) {
            chain_heads.insert(UfFind(nx, ny));
          } else if (boards_[0][nx][ny] == Color::kEmpty) {
            ext_lib = true;
          }
        }
      }
      bool capture = false;
      const Color opposite_c = opposite(turn_);
      for (const auto& a : kNeighbors) {
        const int nx = a[0] + x;
        const int ny = a[1] + y;
        if (0 <= nx && nx < kBoardSize && 0 <= ny && ny < kBoardSize &&
            boards_[0][nx][ny] == opposite_c) {
          const std::pair<int, int> head = UfFind(nx, ny);
          if (liberties_[head.first][head.second] == 1) {
            capture = true;
            dirty_board = true;
            for (const std::pair<int, int>& stone :
                 chain_lists_[head.first][head.second]) {
              boards_[0][stone.first][stone.second] = Color::kEmpty;
            }
          }
        }
      }
      if (capture) {
        boards_[0][x][y] = turn_;
        // Simple ko: forbid immediately recreating the previous board state.
        if (std::memcmp(boards_[0], boards_[1], sizeof(boards_[0])) == 0) {
          ko_point_ = {x, y};
          continue;
        }
      } else if (!ext_lib) {
        for (const std::pair<int, int>& head : chain_heads) {
          assert(liberties_[head.first][head.second] >= 1);
          if (liberties_[head.first][head.second] > 1) {
            legal_action_idxes_.push_back(x * kBoardSize + y);
            break;
          }
        }
        continue;
      }
      legal_action_idxes_.push_back(x * kBoardSize + y);
    }
  }
  if (remaining_coupons_ <= 0 || top_coupon_ <= 0.0f) {
    legal_action_idxes_.push_back(kPassActionIndex);
  }
  if (remaining_coupons_ > 0) {
    legal_action_idxes_.push_back(kCouponActionIndex);
  }
  if (dirty_board) {
    std::memcpy(boards_[0], original_board, sizeof(original_board));
  }
  if (turns_ >= static_cast<unsigned int>(kMaxGameLength)) {
    done_ = true;
    SetWinnerFromScore();
    ko_point_ = {-1, -1};
    legal_action_idxes_.clear();
  }
}

std::size_t GameState::hash() const {
  auto h = static_cast<std::uint64_t>(board_hash_);
  const bool pass_legal = remaining_coupons_ <= 0 || top_coupon_ <= 0.0f;
  HashCombine(&h, static_cast<std::uint64_t>(done_ ? 1U : 0U));
  HashCombine(&h, static_cast<std::uint64_t>(
                      done_ ? (static_cast<int>(winner_) + 2) : 0));
  HashCombine(&h, static_cast<std::uint64_t>(passes_));
  HashCombine(&h, static_cast<std::uint64_t>(pass_legal ? 1U : 0U));
  const std::int64_t ko_row = static_cast<std::int64_t>(ko_point_.first) + 1;
  const std::int64_t ko_col = static_cast<std::int64_t>(ko_point_.second) + 1;
  HashCombine(&h,
              static_cast<std::uint64_t>(ko_row * (kBoardSize + 1) + ko_col));
  HashCombine(&h, static_cast<std::uint64_t>(remaining_coupons_));
  if (remaining_coupons_ > 0) {
    HashCombine(&h, static_cast<std::uint64_t>(QuantizeMillis(top_coupon_)));
    HashCombine(&h, static_cast<std::uint64_t>(QuantizeMillis(coupon_step_)));
  } else {
    HashCombine(&h, 0U);
    HashCombine(&h, 0U);
  }
  HashCombine(&h,
              static_cast<std::uint64_t>(QuantizeMillis(coupon_score_diff_)));
  HashCombine(&h, static_cast<std::uint64_t>(QuantizeMillis(komi_)));
  return static_cast<std::size_t>(h);
}

bool GameState::operator==(const GameState& other) const {
  const bool pass_legal = remaining_coupons_ <= 0 || top_coupon_ <= 0.0f;
  const bool other_pass_legal =
      other.remaining_coupons_ <= 0 || other.top_coupon_ <= 0.0f;
  if (done_ != other.done_ || turn_ != other.turn_ ||
      passes_ != other.passes_ || pass_legal != other_pass_legal ||
      ko_point_ != other.ko_point_ ||
      remaining_coupons_ != other.remaining_coupons_) {
    return false;
  }
  if (done_ && winner_ != other.winner_) {
    return false;
  }
  if (remaining_coupons_ > 0) {
    if (QuantizeMillis(top_coupon_) != QuantizeMillis(other.top_coupon_) ||
        QuantizeMillis(coupon_step_) != QuantizeMillis(other.coupon_step_)) {
      return false;
    }
  }
  if (QuantizeMillis(coupon_score_diff_) !=
          QuantizeMillis(other.coupon_score_diff_) ||
      QuantizeMillis(komi_) != QuantizeMillis(other.komi_)) {
    return false;
  }
  return std::memcmp(boards_[0], other.boards_[0], sizeof(boards_[0])) == 0;
}

std::string GameState::to_string() const {
  std::string str;
  for (int x = 0; x < kBoardSize; ++x) {
    str += '\n';
    for (int y = 0; y < kBoardSize; ++y) {
      switch (boards_[0][x][y]) {
        case Color::kBlack:
          str += 'X';
          break;
        case Color::kWhite:
          str += 'O';
          break;
        case Color::kEmpty:
          str += '.';
          break;
      }
    }
  }
  return str;
}

void GameState::ShiftBoardHistory() {
  for (int i = kGameHistoryLen - 1; i > 0; --i) {
    std::memcpy(boards_[i], boards_[i - 1], sizeof(boards_[i]));
  }
}

void GameState::SetWinnerFromScore() {
  const float game_score = score();
  if (game_score > kScoreWinEps) {
    winner_ = Color::kBlack;
  } else if (game_score < -kScoreWinEps) {
    winner_ = Color::kWhite;
  } else {
    winner_ = Color::kEmpty;
  }
}

void GameState::DfsScore(int x, int y, Color opposite_color,
                         bool reachable[][kBoardSize]) const {
  if (reachable[x][y]) {
    return;
  }
  reachable[x][y] = true;
  for (const auto& a : kNeighbors) {
    const int nx = a[0] + x;
    const int ny = a[1] + y;
    if (0 <= nx && nx < kBoardSize && 0 <= ny && ny < kBoardSize &&
        boards_[0][nx][ny] != opposite_color) {
      DfsScore(nx, ny, opposite_color, reachable);
    }
  }
}

void GameState::UpdateLibertiesAtHead(int x, int y) {
  assert(UfFind(x, y) == std::make_pair(x, y));
  std::set<std::pair<int, int>> lib_set;
  for (const std::pair<int, int>& stone : chain_lists_[x][y]) {
    const int x0 = stone.first;
    const int y0 = stone.second;
    for (const auto& a : kNeighbors) {
      const int nx = a[0] + x0;
      const int ny = a[1] + y0;
      if (0 <= nx && nx < kBoardSize && 0 <= ny && ny < kBoardSize &&
          boards_[0][nx][ny] == Color::kEmpty) {
        lib_set.insert({nx, ny});
      }
    }
  }
  liberties_[x][y] = static_cast<int>(lib_set.size());
}

void GameState::UfMake(int x, int y) {
  uf_chains_[x][y].first = x;
  uf_chains_[x][y].second = y;
  chain_lists_[x][y].emplace(x, y);
}

std::pair<int, int> GameState::UfFind(int x, int y) {
  int parent_x = uf_chains_[x][y].first;
  int parent_y = uf_chains_[x][y].second;
  while (parent_x != x || parent_y != y) {
    uf_chains_[x][y] = uf_chains_[parent_x][parent_y];
    x = parent_x;
    y = parent_y;
    parent_x = uf_chains_[x][y].first;
    parent_y = uf_chains_[x][y].second;
  }
  return {x, y};
}

void GameState::UfUnion(int x1, int y1, int x2, int y2) {
  const std::pair<int, int> head_1 = UfFind(x1, y1);
  const std::pair<int, int> head_2 = UfFind(x2, y2);
  if (head_1 == head_2) {
    return;
  }
  if (chain_lists_[head_1.first][head_1.second].size() >=
      chain_lists_[head_2.first][head_2.second].size()) {
    uf_chains_[head_2.first][head_2.second] = head_1;
    chain_lists_[head_1.first][head_1.second].insert(
        chain_lists_[head_2.first][head_2.second].begin(),
        chain_lists_[head_2.first][head_2.second].end());
    chain_lists_[head_2.first][head_2.second].clear();
    liberties_[head_2.first][head_2.second] = 0;
  } else {
    uf_chains_[head_1.first][head_1.second] = head_2;
    chain_lists_[head_2.first][head_2.second].insert(
        chain_lists_[head_1.first][head_1.second].begin(),
        chain_lists_[head_1.first][head_1.second].end());
    chain_lists_[head_1.first][head_1.second].clear();
    liberties_[head_1.first][head_1.second] = 0;
  }
}

void GameState::UfDelete(int x1, int y1) {
  const std::pair<int, int> head = UfFind(x1, y1);
  for (const std::pair<int, int>& stone :
       chain_lists_[head.first][head.second]) {
    uf_chains_[stone.first][stone.second] = {-1, -1};
  }
  chain_lists_[head.first][head.second].clear();
}

}  // namespace game
