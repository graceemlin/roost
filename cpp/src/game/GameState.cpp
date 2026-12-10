#include "game/GameState.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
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

constexpr std::size_t kBoardArea =
    static_cast<std::size_t>(kBoardSize) * static_cast<std::size_t>(kBoardSize);
constexpr std::size_t kTurnZobristIndex = kBoardArea * 2;
constexpr std::size_t kZobristSize = kTurnZobristIndex + 1;

}  // namespace

GameState::GameState(float komi, const std::shared_ptr<Zobrist>& zobrist)
    : turn_(Color::kBlack),
      winner_(Color::kEmpty),
      komi_(komi),
      turns_(0),
      passes_(0),
      done_(false) {
  if (zobrist == nullptr) {
    zobrist_ = std::make_shared<Zobrist>(static_cast<int>(kZobristSize));
  } else {
    zobrist_ = zobrist;
    assert(zobrist_->size() >= kZobristSize);
  }
  std::memset(boards_, 0, sizeof(boards_));
  std::memset(liberties_, 0, sizeof(liberties_));
  legal_action_idxes_.reserve(kBoardSize * kBoardSize + 1);
  for (int i = 0; i < kBoardSize * kBoardSize + 1; ++i) {
    legal_action_idxes_.push_back(i);
  }
  for (auto& uf_chain : uf_chains_) {
    for (auto& cell : uf_chain) {
      cell = std::make_pair(-1, -1);
    }
  }
  // Black moves first; all stone features are initially off on an empty board.
  hash_ = zobrist_->get_value(kTurnZobristIndex);
}

Color GameState::get_turn() const {
  assert(!done_);
  return turn_;
}

int GameState::get_num_turns() const { return static_cast<int>(turns_); }

const Color* GameState::get_board(int i) const { return &boards_[i][0][0]; }

float GameState::get_komi() const { return komi_; }

bool GameState::done() const { return done_; }

Color GameState::winner() const { return winner_; }

float GameState::score() const {
  bool white_reachable[kBoardSize][kBoardSize];
  bool black_reachable[kBoardSize][kBoardSize];
  std::memset(white_reachable, false, sizeof(white_reachable));
  std::memset(black_reachable, false, sizeof(black_reachable));
  for (int x = 0; x < kBoardSize; ++x) {
    for (int y = 0; y < kBoardSize; ++y) {
      if (boards_[0][x][y] == Color::kBlack) {
        dfs_score_(x, y, Color::kWhite, black_reachable);
      } else if (boards_[0][x][y] == Color::kWhite) {
        dfs_score_(x, y, Color::kBlack, white_reachable);
      }
    }
  }
  float count = -komi_;
  for (int x = 0; x < kBoardSize; ++x) {
    for (int y = 0; y < kBoardSize; ++y) {
      if (white_reachable[x][y] && !black_reachable[x][y]) {
        --count;
      } else if (black_reachable[x][y] && !white_reachable[x][y]) {
        ++count;
      }
    }
  }
  return count;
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
  ++turns_;
  turn_ = opposite(turn_);
  hash_ ^= zobrist_->get_value(kTurnZobristIndex);
  switch (action.get_type()) {
    case ActionType::kResign:
      done_ = true;
      winner_ = turn_;
      return;
    case ActionType::kPass:
      ++passes_;
      if (passes_ >= 2) {
        done_ = true;
        const float game_score = score();
        if (game_score > 1e-8f) {
          winner_ = Color::kBlack;
        } else if (game_score < -1e-8f) {
          winner_ = Color::kWhite;
        }
        return;
      }
      break;
    case ActionType::kPlay: {
      passes_ = 0;
      for (int i = kGameHistoryLen - 1; i > 0; --i) {
        std::memcpy(boards_[i], boards_[i - 1], sizeof(boards_[i]));
      }
      const int x = action.get_x();
      const int y = action.get_y();
      boards_[0][x][y] = action.get_color();
      const std::size_t color_offset =
          (action.get_color() == Color::kBlack ? 0 : kBoardArea);
      hash_ ^= zobrist_->get_value(
          color_offset + (static_cast<std::size_t>(x) * kBoardSize + y));
      uf_make_(x, y);
      bool capture = false;
      std::set<std::pair<int, int>> neighbor_set;
      for (const auto& a : kNeighbors) {
        const int nx = a[0] + x;
        const int ny = a[1] + y;
        if (0 <= nx && nx < kBoardSize && 0 <= ny && ny < kBoardSize) {
          if (boards_[0][nx][ny] == action.get_color()) {
            uf_union_(x, y, nx, ny);
          } else if (boards_[0][nx][ny] == opposite(action.get_color())) {
            const std::pair<int, int> head = uf_find_(nx, ny);
            if (!neighbor_set.contains(head) &&
                --(liberties_[head.first][head.second]) == 0) {
              // Remove dead neighbors and XOR out captured stone coordinates.
              for (const std::pair<int, int>& stone :
                   chain_lists_[head.first][head.second]) {
                const std::size_t cap_offset =
                    (boards_[0][stone.first][stone.second] == Color::kBlack
                         ? 0
                         : kBoardArea);
                hash_ ^= zobrist_->get_value(
                    cap_offset +
                    (static_cast<std::size_t>(stone.first) * kBoardSize +
                     stone.second));
                boards_[0][stone.first][stone.second] = Color::kEmpty;
              }
              capture = true;
              uf_delete_(head.first, head.second);
            }
            neighbor_set.insert(head);
          }
        }
      }
      if (capture) {
        for (int x0 = 0; x0 < kBoardSize; ++x0) {
          for (int y0 = 0; y0 < kBoardSize; ++y0) {
            if (boards_[0][x0][y0] == action.get_color() &&
                !chain_lists_[x0][y0].empty()) {
              update_liberties_at_head_(x0, y0);
            }
          }
        }
      } else {
        const std::pair<int, int> head = uf_find_(x, y);
        update_liberties_at_head_(head.first, head.second);
      }
      break;
    }
  }

  // Recompute all legal actions for the next player.
  legal_action_idxes_.clear();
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
            chain_heads.insert(uf_find_(nx, ny));
          } else if (boards_[0][nx][ny] == Color::kEmpty) {
            ext_lib = true;
          }
        }
      }
      std::size_t stone_count = 0;
      for (const std::pair<int, int>& head : chain_heads) {
        stone_count += chain_lists_[head.first][head.second].size();
      }
      // Upstream Tetris Go rule (removed in Phase 1).
      if (stone_count == 3) {
        continue;
      }
      bool capture = false;
      const Color opposite_c = opposite(turn_);
      for (const auto& a : kNeighbors) {
        const int nx = a[0] + x;
        const int ny = a[1] + y;
        if (0 <= nx && nx < kBoardSize && 0 <= ny && ny < kBoardSize &&
            boards_[0][nx][ny] == opposite_c) {
          const std::pair<int, int> head = uf_find_(nx, ny);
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
        bool kill = false;
        for (int i = 1; i < kGameHistoryLen; i += 2) {
          if (std::memcmp(boards_[0], boards_[i], sizeof(boards_[0])) == 0) {
            kill = true;
            break;
          }
        }
        if (kill) {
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
  legal_action_idxes_.push_back(kBoardSize * kBoardSize);
  if (dirty_board) {
    std::memcpy(boards_[0], original_board, sizeof(original_board));
  }
  if (turns_ >= static_cast<unsigned int>(kMaxGameLength)) {
    done_ = true;
    const float game_score = score();
    if (game_score > 1e-8f) {
      winner_ = Color::kBlack;
    } else if (game_score < -1e-8f) {
      winner_ = Color::kWhite;
    }
  }
}

std::size_t GameState::hash() const { return hash_; }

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

void GameState::dfs_score_(int x, int y, Color opposite_color,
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
      dfs_score_(nx, ny, opposite_color, reachable);
    }
  }
}

void GameState::update_liberties_at_head_(int x, int y) {
  assert(uf_find_(x, y) == std::make_pair(x, y));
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

void GameState::uf_make_(int x, int y) {
  uf_chains_[x][y].first = x;
  uf_chains_[x][y].second = y;
  chain_lists_[x][y].emplace(x, y);
}

std::pair<int, int> GameState::uf_find_(int x, int y) {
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

void GameState::uf_union_(int x1, int y1, int x2, int y2) {
  const std::pair<int, int> head_1 = uf_find_(x1, y1);
  const std::pair<int, int> head_2 = uf_find_(x2, y2);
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

void GameState::uf_delete_(int x1, int y1) {
  const std::pair<int, int> head = uf_find_(x1, y1);
  for (const std::pair<int, int>& stone :
       chain_lists_[head.first][head.second]) {
    uf_chains_[stone.first][stone.second] = {-1, -1};
  }
  chain_lists_[head.first][head.second].clear();
}

}  // namespace game
