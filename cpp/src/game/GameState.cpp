#include "game/GameState.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include "game/Action.h"
#include "game/game_defs.h"
#include "utils/Zobrist.h"

namespace game {

namespace {

constexpr std::size_t kBoardArea = static_cast<std::size_t>(kNumBoardPoints);
constexpr std::size_t kTurnZobristIndex = kBoardArea * 2;
constexpr std::size_t kZobristSize = kTurnZobristIndex + 1;
constexpr float kZeroSnapEps = 1e-4f;

const Zobrist& DefaultZobrist() {
  static const Zobrist kDefaultZobrist(static_cast<int>(kZobristSize));
  return kDefaultZobrist;
}

struct PointNeighbors {
  std::array<std::uint8_t, 4> idx{};
  std::uint8_t count = 0;
};

constexpr std::array<PointNeighbors, kNumBoardPoints> BuildPointNeighbors() {
  std::array<PointNeighbors, kNumBoardPoints> table{};
  for (int p = 0; p < kNumBoardPoints; ++p) {
    const int x = p / kBoardSize;
    const int y = p % kBoardSize;
    for (const auto& delta : kNeighbors) {
      const int nx = x + delta[0];
      const int ny = y + delta[1];
      if (0 <= nx && nx < kBoardSize && 0 <= ny && ny < kBoardSize) {
        table[p].idx[table[p].count++] =
            static_cast<std::uint8_t>(nx * kBoardSize + ny);
      }
    }
  }
  return table;
}

constexpr std::array<PointNeighbors, kNumBoardPoints> kPointNeighbors =
    BuildPointNeighbors();

int PointIndex(std::int8_t idx) {
  assert(idx >= 0 && idx < kNumBoardPoints);
  return static_cast<unsigned char>(idx);
}

struct BoardBitmask {
  std::uint64_t lo = 0;
  std::uint64_t hi = 0;

  void Set(int idx) {
    assert(0 <= idx && idx < kNumBoardPoints);
    if (idx < 64) {
      lo |= (std::uint64_t{1} << idx);
    } else {
      hi |= (std::uint64_t{1} << (idx - 64));
    }
  }

  [[nodiscard]] int Popcount() const {
    return std::popcount(lo) + std::popcount(hi);
  }
};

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
      !std::isfinite(coupon_config.coupon_step) ||
      std::abs(komi) > kMaxConfigMagnitude ||
      coupon_config.top_coupon > kMaxConfigMagnitude ||
      coupon_config.coupon_step > kMaxConfigMagnitude) {
    throw std::invalid_argument(
        "komi and coupon values must be finite and bounded");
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

  if (zobrist != nullptr) {
    if (zobrist->size() < kZobristSize) {
      throw std::invalid_argument("Custom Zobrist table is too small");
    }
    custom_zobrist_ = zobrist;
  }
  uf_parent_.fill(-1);
  chain_next_.fill(-1);
  legal_action_count_ = 0;
  for (int i = 0; i < kNumBoardPoints; ++i) {
    legal_action_idxes_[static_cast<std::size_t>(legal_action_count_++)] = i;
  }
  if (remaining_coupons_ <= 0 || top_coupon_ <= 0.0f) {
    legal_action_idxes_[static_cast<std::size_t>(legal_action_count_++)] =
        kPassActionIndex;
  }
  if (remaining_coupons_ > 0) {
    legal_action_idxes_[static_cast<std::size_t>(legal_action_count_++)] =
        kCouponActionIndex;
  }
  // Black moves first; all stone features are initially off on an empty board.
  board_hash_ = ZobristTable().get_value(kTurnZobristIndex);
}

GameState::GameState(float komi, const std::shared_ptr<Zobrist>& zobrist)
    : GameState(komi, CouponConfig{}, zobrist) {}

Color GameState::get_turn() const {
  assert(!done_);
  return turn_;
}

int GameState::get_num_turns() const { return static_cast<int>(turns_); }

const Color* GameState::get_board(int i) const { return boards_[i].data(); }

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
      const Color stone = boards_[0][x * kBoardSize + y];
      if (stone == Color::kBlack) {
        DfsScore(x, y, Color::kWhite, black_reachable);
      } else if (stone == Color::kWhite) {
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
  const auto end = legal_action_idxes_.begin() + legal_action_count_;
  return std::find(legal_action_idxes_.begin(), end, action.get_index()) != end;
}

std::span<const int> GameState::get_legal_action_indexes() const {
  if (done_) {
    return {};
  }
  return {legal_action_idxes_.data(),
          static_cast<std::size_t>(legal_action_count_)};
}

void GameState::move(Action action) {
  if (!is_legal_action(action)) {
    throw std::invalid_argument("illegal action played");
  }
  const Zobrist& zobrist = ZobristTable();
  const Color mover = turn_;
  ++turns_;
  turn_ = opposite(turn_);
  board_hash_ ^= zobrist.get_value(kTurnZobristIndex);
  switch (action.get_type()) {
    case ActionType::kResign:
      done_ = true;
      winner_ = turn_;
      ko_point_ = {-1, -1};
      legal_action_count_ = 0;
      return;
    case ActionType::kPass:
      ShiftBoardHistory();
      ++passes_;
      ko_point_ = {-1, -1};
      if (passes_ >= 2) {
        done_ = true;
        SetWinnerFromScore();
        legal_action_count_ = 0;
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
      ko_point_ = {-1, -1};
      break;
    case ActionType::kPlay: {
      passes_ = 0;
      ShiftBoardHistory();
      const int p = action.get_index();
      boards_[0][p] = mover;
      const std::size_t mover_offset =
          (mover == Color::kBlack ? 0 : kBoardArea);
      board_hash_ ^=
          zobrist.get_value(mover_offset + static_cast<std::size_t>(p));
      UfMake(p);

      const PointNeighbors& p_nbrs = kPointNeighbors[p];
      for (int i = 0; i < p_nbrs.count; ++i) {
        const int n = p_nbrs.idx[i];
        if (boards_[0][n] == mover) {
          UfUnion(p, n);
        }
      }

      const int p_head = UfFind(p);
      const Color opp = turn_;
      const std::size_t opp_offset = (opp == Color::kBlack ? 0 : kBoardArea);
      int captured_count = 0;
      int captured_stone = -1;
      std::array<int, 4> seen_opp{};
      int seen_count = 0;
      BoardBitmask affected;

      for (int i = 0; i < p_nbrs.count; ++i) {
        const int n = p_nbrs.idx[i];
        if (boards_[0][n] != opp) {
          continue;
        }
        const int opp_head = UfFind(n);
        if (std::find(seen_opp.begin(), seen_opp.begin() + seen_count,
                      opp_head) != seen_opp.begin() + seen_count) {
          continue;
        }
        seen_opp[seen_count++] = opp_head;
        assert(liberties_[opp_head] >= 1);
        if (--liberties_[opp_head] == 0) {
          // Remove dead stones and record adjacent mover chains to update.
          int cur = opp_head;
          do {
            board_hash_ ^=
                zobrist.get_value(opp_offset + static_cast<std::size_t>(cur));
            boards_[0][cur] = Color::kEmpty;
            captured_stone = cur;
            ++captured_count;
            const PointNeighbors& c_nbrs = kPointNeighbors[cur];
            for (int k = 0; k < c_nbrs.count; ++k) {
              const int cn = c_nbrs.idx[k];
              if (boards_[0][cn] == mover) {
                affected.Set(UfFind(cn));
              }
            }
            cur = PointIndex(chain_next_[cur]);
          } while (cur != opp_head);
          UfDelete(opp_head);
        }
      }

      if (captured_count > 0) {
        affected.Set(p_head);
        for (int half = 0; half < 2; ++half) {
          std::uint64_t bits = (half == 0) ? affected.lo : affected.hi;
          while (bits != 0) {
            UpdateLibertiesAtHead(half * 64 + std::countr_zero(bits));
            bits &= (bits - 1);
          }
        }
      } else {
        UpdateLibertiesAtHead(p_head);
      }

      ko_point_ = {-1, -1};
      if (captured_count == 1 && chain_size_[p_head] == 1 &&
          liberties_[p_head] == 1) {
        bool other_atari = false;
        const PointNeighbors& cap_nbrs = kPointNeighbors[captured_stone];
        for (int i = 0; i < cap_nbrs.count; ++i) {
          const int cn = cap_nbrs.idx[i];
          if (boards_[0][cn] == mover) {
            const int nh = UfFind(cn);
            if (nh != p_head && liberties_[nh] == 1) {
              other_atari = true;
              break;
            }
          }
        }
        if (!other_atari) {
          ko_point_ = {captured_stone / kBoardSize,
                       captured_stone % kBoardSize};
        }
      }
      break;
    }
  }

  if (turns_ >= static_cast<unsigned int>(kMaxGameLength)) {
    done_ = true;
    SetWinnerFromScore();
    ko_point_ = {-1, -1};
    legal_action_count_ = 0;
    return;
  }

  // Recompute all legal actions for the next player.
  legal_action_count_ = 0;
  const int ko_idx = (ko_point_.first >= 0)
                         ? (ko_point_.first * kBoardSize + ko_point_.second)
                         : -1;
  for (int idx = 0; idx < kNumBoardPoints; ++idx) {
    if (boards_[0][idx] != Color::kEmpty || idx == ko_idx) {
      continue;
    }
    const PointNeighbors& nbrs = kPointNeighbors[idx];
    for (int i = 0; i < nbrs.count; ++i) {
      const int n = nbrs.idx[i];
      const Color c = boards_[0][n];
      if (c == Color::kEmpty) {
        legal_action_idxes_[static_cast<std::size_t>(legal_action_count_++)] =
            idx;
        break;
      }
      const int head = UfFind(n);
      if ((c == turn_ && liberties_[head] > 1) ||
          (c == mover && liberties_[head] == 1)) {
        legal_action_idxes_[static_cast<std::size_t>(legal_action_count_++)] =
            idx;
        break;
      }
    }
  }
  if (remaining_coupons_ <= 0 || top_coupon_ <= 0.0f) {
    legal_action_idxes_[static_cast<std::size_t>(legal_action_count_++)] =
        kPassActionIndex;
  }
  if (remaining_coupons_ > 0) {
    legal_action_idxes_[static_cast<std::size_t>(legal_action_count_++)] =
        kCouponActionIndex;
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
  return boards_[0] == other.boards_[0];
}

std::string GameState::to_string() const {
  std::string str;
  for (int x = 0; x < kBoardSize; ++x) {
    str += '\n';
    for (int y = 0; y < kBoardSize; ++y) {
      switch (boards_[0][x * kBoardSize + y]) {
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

const Zobrist& GameState::ZobristTable() const {
  return custom_zobrist_ ? *custom_zobrist_ : DefaultZobrist();
}

void GameState::ShiftBoardHistory() {
  for (int i = kGameHistoryLen - 1; i > 0; --i) {
    boards_[i] = boards_[i - 1];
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
        boards_[0][nx * kBoardSize + ny] != opposite_color) {
      DfsScore(nx, ny, opposite_color, reachable);
    }
  }
}

void GameState::UpdateLibertiesAtHead(int head) {
  assert(UfFind(head) == head);
  BoardBitmask libs;
  int cur = head;
  do {
    const PointNeighbors& nbrs = kPointNeighbors[cur];
    for (int i = 0; i < nbrs.count; ++i) {
      const int n = nbrs.idx[i];
      if (boards_[0][n] == Color::kEmpty) {
        libs.Set(n);
      }
    }
    cur = PointIndex(chain_next_[cur]);
  } while (cur != head);
  liberties_[head] = static_cast<std::int8_t>(libs.Popcount());
}

void GameState::UfMake(int idx) {
  uf_parent_[idx] = static_cast<std::int8_t>(idx);
  chain_next_[idx] = static_cast<std::int8_t>(idx);
  chain_size_[idx] = 1;
  liberties_[idx] = 0;
}

int GameState::UfFind(int idx) {
  int parent = PointIndex(uf_parent_[idx]);
  while (parent != idx) {
    const int grandparent = PointIndex(uf_parent_[parent]);
    uf_parent_[idx] = static_cast<std::int8_t>(grandparent);
    idx = parent;
    parent = grandparent;
  }
  return idx;
}

void GameState::UfUnion(int idx1, int idx2) {
  int h1 = UfFind(idx1);
  int h2 = UfFind(idx2);
  if (h1 == h2) {
    return;
  }
  if (chain_size_[h1] < chain_size_[h2]) {
    std::swap(h1, h2);
  }
  uf_parent_[h2] = static_cast<std::int8_t>(h1);
  std::swap(chain_next_[h1], chain_next_[h2]);
  chain_size_[h1] = static_cast<std::int8_t>(chain_size_[h1] + chain_size_[h2]);
  chain_size_[h2] = 0;
  liberties_[h2] = 0;
}

void GameState::UfDelete(int idx) {
  const int head = UfFind(idx);
  int cur = head;
  do {
    const int next = PointIndex(chain_next_[cur]);
    uf_parent_[cur] = -1;
    chain_next_[cur] = -1;
    cur = next;
  } while (cur != head);
  chain_size_[head] = 0;
  liberties_[head] = 0;
}

}  // namespace game
