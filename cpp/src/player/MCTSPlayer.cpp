#include "player/MCTSPlayer.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/Evaluator.h"
#include "player/MCTS_defs.h"

namespace {

int CountBoardStones(const game::GameState& state) {
  const game::Color* board = state.get_board(0);
  int count = 0;
  for (int i = 0; i < game::kNumBoardPoints; ++i) {
    if (board[i] != game::Color::kEmpty) {
      ++count;
    }
  }
  return count;
}

}  // namespace

MCTSPlayer::MCTSPlayer(std::shared_ptr<Evaluator> evaluator, int playouts,
                       bool eval_mode, bool use_pcr, int pcr_small, int pcr_big,
                       float c_score, bool score_only, int min_pass_stones,
                       float c_score_dynamic)
    : evaluator_(std::move(evaluator)),
      gen_(rd_()),
      playouts_(playouts),
      eval_mode_(eval_mode),
      use_pcr_(use_pcr),
      pcr_small_(pcr_small),
      pcr_big_(pcr_big),
      c_score_(c_score),
      score_only_(score_only),
      min_pass_stones_(min_pass_stones),
      c_score_dynamic_(c_score_dynamic) {
  if (evaluator_ == nullptr) {
    throw std::invalid_argument("MCTSPlayer requires a non-null evaluator");
  }
  if (!std::isfinite(c_score_) || c_score_ < 0.0f) {
    throw std::invalid_argument("c_score must be finite and non-negative");
  }
  if (!std::isfinite(c_score_dynamic_) || c_score_dynamic_ < 0.0f) {
    throw std::invalid_argument(
        "c_score_dynamic must be finite and non-negative");
  }
  if (min_pass_stones_ < 0 || min_pass_stones_ > game::kNumBoardPoints) {
    throw std::invalid_argument(
        "min_pass_stones must be in [0, kNumBoardPoints]");
  }
}

float MCTSPlayer::ComputeUtility(float win_value, float total_score_points,
                                 float c_score, bool score_only) {
  if (score_only) {
    return total_score_points / kScoreUtilityScale;
  }
  if (c_score == 0.0f) {
    return win_value;
  }
  return win_value +
         c_score * std::tanh(total_score_points / kScoreUtilityScale);
}

float MCTSPlayer::SearchUtility(float win_value,
                                float total_score_points) const {
  float utility =
      ComputeUtility(win_value, total_score_points, c_score_, score_only_);
  if (!score_only_ && c_score_dynamic_ > 0.0f) {
    utility +=
        c_score_dynamic_ * std::tanh((total_score_points - score_center_) /
                                     kDynamicScoreUtilityScale);
  }
  return utility;
}

std::vector<int> MCTSPlayer::GetSearchActions(
    const game::GameState& state) const {
  const std::vector<int>& legal = *state.get_legal_action_indexes();
  if (min_pass_stones_ <= 0 || legal.size() <= 1 ||
      CountBoardStones(state) >= min_pass_stones_) {
    return legal;
  }
  std::vector<int> filtered;
  filtered.reserve(legal.size());
  for (const int idx : legal) {
    if (idx != game::kPassActionIndex) {
      filtered.push_back(idx);
    }
  }
  return filtered.empty() ? legal : filtered;
}

game::Action MCTSPlayer::get_move(game::GameState state,
                                  std::string* playout_log) {
  if (state.done()) {
    throw std::logic_error("get_move called on finished game");
  }
  // Expand the root first (if new) so the dynamic score-utility center can be
  // frozen at the root's expected score before any child selection happens.
  const bool fresh_root = !map_.contains(state);
  if (fresh_root) {
    Visit(state);
  }
  score_center_ = map_.at(state).mean_score;
  if (!fresh_root) {
    Visit(state);
  }

  if (!eval_mode_ && use_pcr_) {
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    if (dist(gen_) < kPcrProbability) {
      ApplyDirichletNoise(state);
      for (int i = 1; i < pcr_big_; ++i) {
        Visit(state);
      }
    } else {
      for (int i = 1; i < pcr_small_; ++i) {
        Visit(state);
      }
    }
  } else {
    if (!eval_mode_) {
      ApplyDirichletNoise(state);
    }
    for (int i = 1; i < playouts_; ++i) {
      Visit(state);
    }
  }

  const auto root_it = map_.find(state);
  if (root_it == map_.end()) {
    throw std::logic_error("map_ does not contain root state");
  }
  const MCTSNode& root = root_it->second;
  const std::vector<int> legal_actions = GetSearchActions(state);

  if (playout_log != nullptr) {
    *playout_log = "C[";
    for (const int legal_idx : legal_actions) {
      if (root.visit_counts[legal_idx] > 0) {
        *playout_log += std::to_string(legal_idx) + ' ' +
                        std::to_string(root.visit_counts[legal_idx]) + ",";
      }
    }
    *playout_log += "]\n";
  }

  // Prune strictly older turns while always preserving the active root even if
  // it transposed to a cached key originally inserted at an earlier turn.
  std::erase_if(map_, [&state](const auto& item) {
    const auto& [map_state, info] = item;
    return !(map_state == state) &&
           map_state.get_num_turns() < state.get_num_turns();
  });

  const MCTSNode& pruned_root = map_.at(state);
  constexpr int kMaxPolicyIdx = game::kNumActions - 1;
  if (!eval_mode_ && state.get_num_turns() < kTemp0MoveNumTrain) {
    int total_visits = 0;
    for (const int legal_idx : legal_actions) {
      total_visits += pruned_root.visit_counts[legal_idx];
    }
    if (total_visits > 0) {
      std::uniform_int_distribution<> dist(1, total_visits);
      const int vis_num = dist(gen_);
      int counter = 0;
      for (const int legal_idx : legal_actions) {
        counter += pruned_root.visit_counts[legal_idx];
        if (counter >= vis_num) {
          assert(0 <= legal_idx && legal_idx <= kMaxPolicyIdx);
          return {state.get_turn(), legal_idx};
        }
      }
    }
  }

  const float sign = (state.get_turn() == game::Color::kBlack) ? 1.0f : -1.0f;
  int best_action_idx = -1;
  int max_visits = -1;
  float best_tie = -std::numeric_limits<float>::infinity();
  for (const int legal_idx : legal_actions) {
    const int visits = pruned_root.visit_counts[legal_idx];
    const float tie_score =
        visits > 0 ? sign * SearchUtility(pruned_root.q_win[legal_idx],
                                          pruned_root.q_score[legal_idx])
                   : pruned_root.priors[legal_idx];
    if (visits > max_visits || (visits == max_visits && tie_score > best_tie)) {
      best_action_idx = legal_idx;
      max_visits = visits;
      best_tie = tie_score;
    }
  }
  if (best_action_idx < 0 || best_action_idx > kMaxPolicyIdx) {
    throw std::logic_error("invalid best action chosen");
  }
  return {state.get_turn(), best_action_idx};
}

game::Action MCTSPlayer::get_move(game::GameState state) {
  return get_move(std::move(state), nullptr);
}

float MCTSPlayer::get_wr(game::GameState state) {
  const auto it = map_.find(state);
  if (it == map_.end()) {
    return 0.5f;
  }
  return (it->second.mean_win + 1.0f) / 2.0f;
}

float MCTSPlayer::get_score_mean(game::GameState state) {
  const auto it = map_.find(state);
  if (it == map_.end()) {
    return 0.0f;
  }
  return it->second.mean_score;
}

void MCTSPlayer::reset() { map_.clear(); }

double MCTSPlayer::get_eval_time() { return eval_time_; }

MCTSPlayer::BackupResult MCTSPlayer::Visit(const game::GameState& state,
                                           int depth) {
  if (state.done()) {
    float terminal_win = 0.0f;
    if (state.winner() == game::Color::kBlack) {
      terminal_win = 1.0f;
    } else if (state.winner() == game::Color::kWhite) {
      terminal_win = -1.0f;
    }
    return {terminal_win, state.score()};
  }

  constexpr auto kPolicySize = static_cast<std::size_t>(game::kNumActions);
  const std::vector<int> legal_actions = GetSearchActions(state);
  if (!map_.contains(state)) {
    const auto start = std::chrono::steady_clock::now();
    const Evaluator::Evaluation eval = evaluator_->Evaluate(state);
    const auto end = std::chrono::steady_clock::now();
    const std::chrono::duration<double> elapsed_seconds = end - start;
    eval_time_ += elapsed_seconds.count();

    if (eval.policy.size() != kPolicySize) {
      throw std::invalid_argument(
          "Evaluator returned policy with unexpected length");
    }
    if (!std::isfinite(eval.value) || !std::isfinite(eval.score_mean)) {
      throw std::invalid_argument(
          "Evaluator returned non-finite win value or score mean");
    }

    MCTSNode node;

    // Mask out illegal actions, zero non-finite entries, and normalize priors
    // strictly over legal moves (identical to Python UCTNode.expand).
    float prior_sum = 0.0f;
    for (const int legal_idx : legal_actions) {
      const float raw_p = eval.policy[legal_idx];
      const float p = std::isfinite(raw_p) ? std::max(0.0f, raw_p) : 0.0f;
      node.priors[legal_idx] = p;
      prior_sum += p;
    }
    if (std::isfinite(prior_sum) && prior_sum > 1e-8f) {
      for (const int legal_idx : legal_actions) {
        node.priors[legal_idx] /= prior_sum;
      }
    } else if (!legal_actions.empty()) {
      const float uniform = 1.0f / static_cast<float>(legal_actions.size());
      for (const int legal_idx : legal_actions) {
        node.priors[legal_idx] = uniform;
      }
    }

    // Reconstruct total final score in points (Black perspective) by adding
    // the known off-board lead (coupon_score_diff - komi) back to predicted
    // remaining score (final_area_diff + future_coupon_diff).
    const float total_score =
        eval.score_mean * game::kScoreScale +
        (state.get_coupon_score_diff() - state.get_komi());
    if (!std::isfinite(total_score)) {
      throw std::invalid_argument(
          "Evaluator score_mean overflowed finite range");
    }
    node.total_visits = 1;
    node.mean_win = eval.value;
    node.mean_score = total_score;
    node.nn_win = eval.value;
    node.nn_score = total_score;
    map_.emplace(state, node);
    return {eval.value, total_score};
  }

  // Guard against rare multi-ply board cycles (e.g., triple ko) in the
  // transposition table where GameState::operator== ignores turns_.
  if (depth >= game::kMaxGameLength) {
    const MCTSNode& cycle_node = map_.at(state);
    return {cycle_node.mean_win, cycle_node.mean_score};
  }

  int best_action_idx = -1;
  {
    const MCTSNode& node = map_.at(state);
    float max_u = -std::numeric_limits<float>::infinity();
    const float sqrt_term = std::sqrt(static_cast<float>(node.total_visits));
    float explored_p = 0.0f;
    for (const int legal_idx : legal_actions) {
      if (node.visit_counts[legal_idx] > 0) {
        explored_p += node.priors[legal_idx];
      }
    }
    const float sign = (state.get_turn() == game::Color::kBlack) ? 1.0f : -1.0f;
    // Anchor FPU to the stronger of the node's raw NN evaluation and its
    // backed-up mean: a single blundering high-prior child cannot drag FPU
    // below raw NN, while an upward turn-flip jump in child evaluations cannot
    // leave FPU stuck below all children and lock out siblings. Use lighter
    // (but non-zero) FPU reduction at root so fast PCR searches explore
    // siblings while still concentrating visits after escaping a blunder.
    const float parent_nn_u = sign * SearchUtility(node.nn_win, node.nn_score);
    const float node_mean_u =
        sign * SearchUtility(node.mean_win, node.mean_score);
    const float fpu_base = std::max(parent_nn_u, node_mean_u);
    const float c_fpu = (depth == 0) ? kMctsRootCfpu : kMctsCfpu;
    float c_fpu_term = fpu_base - c_fpu * std::sqrt(explored_p);
    if (!score_only_) {
      c_fpu_term = std::max(c_fpu_term, -1.0f - c_score_ - c_score_dynamic_);
    }

    for (const int legal_idx : legal_actions) {
      float q_term = c_fpu_term;
      if (node.visit_counts[legal_idx] > 0) {
        q_term = sign *
                 SearchUtility(node.q_win[legal_idx], node.q_score[legal_idx]);
      } else if (legal_idx == game::kPassActionIndex &&
                 state.get_passes() >= 1) {
        // A second consecutive pass ends the game: value it exactly from the
        // terminal score rather than the FPU guess, so the side to move sees
        // "if I pass now I win/lose by X" before its first visit.
        game::GameState terminal = state;
        terminal.move(game::Action(state.get_turn(), legal_idx));
        float terminal_win = 0.0f;
        if (terminal.winner() == game::Color::kBlack) {
          terminal_win = 1.0f;
        } else if (terminal.winner() == game::Color::kWhite) {
          terminal_win = -1.0f;
        }
        q_term = sign * SearchUtility(terminal_win, terminal.score());
      }
      const float u =
          q_term + kMctsCpuct * node.priors[legal_idx] * sqrt_term /
                       static_cast<float>(1 + node.visit_counts[legal_idx]);
      if (u > max_u) {
        max_u = u;
        best_action_idx = legal_idx;
      }
    }
  }
  if (best_action_idx < 0) {
    throw std::logic_error("invalid mcts action");
  }

  game::GameState state_copy = state;
  state_copy.move(game::Action(state.get_turn(), best_action_idx));
  const BackupResult result = Visit(state_copy, depth + 1);

  // Re-fetch node after recursion so map_ rehash cannot invalidate references.
  MCTSNode& node = map_.at(state);
  const int old_edge_n = node.visit_counts[best_action_idx];
  node.q_win[best_action_idx] =
      (node.q_win[best_action_idx] * static_cast<float>(old_edge_n) +
       result.win_value) /
      static_cast<float>(old_edge_n + 1);
  node.q_score[best_action_idx] =
      (node.q_score[best_action_idx] * static_cast<float>(old_edge_n) +
       result.total_score) /
      static_cast<float>(old_edge_n + 1);
  node.visit_counts[best_action_idx] = old_edge_n + 1;

  const int old_n = node.total_visits;
  node.mean_win =
      (node.mean_win * static_cast<float>(old_n) + result.win_value) /
      static_cast<float>(old_n + 1);
  node.mean_score =
      (node.mean_score * static_cast<float>(old_n) + result.total_score) /
      static_cast<float>(old_n + 1);
  node.total_visits = old_n + 1;
  return result;
}

void MCTSPlayer::ApplyDirichletNoise(const game::GameState& state) {
  if (state.done()) {
    return;
  }
  const auto it = map_.find(state);
  if (it == map_.end()) {
    return;
  }
  MCTSNode& node = it->second;
  const std::vector<int> legal_actions = GetSearchActions(state);
  const std::size_t num_values = legal_actions.size();
  if (num_values == 0) {
    return;
  }
  const float alpha = kDirichletUnscaledAlpha / static_cast<float>(num_values);
  std::gamma_distribution<float> dist(alpha, 1.0f);
  std::vector<float> values;
  values.reserve(num_values);
  float sum = 1e-8f;
  for (std::size_t i = 0; i < num_values; ++i) {
    values.push_back(dist(gen_));
    assert(!std::isnan(values[i]));
    sum += values[i];
  }
  for (std::size_t i = 0; i < num_values; ++i) {
    values[i] /= sum;
    assert(!std::isnan(values[i]));
  }
  const float dirichlet_epsilon =
      eval_mode_ ? kDirichletEpsilonVal : kDirichletEpsilonTrain;
  for (std::size_t i = 0; i < num_values; ++i) {
    const int idx = legal_actions[i];
    assert(!std::isnan(node.priors[idx]));
    node.priors[idx] = (1.0f - dirichlet_epsilon) * node.priors[idx] +
                       dirichlet_epsilon * values[i];
    if (std::isnan(node.priors[idx])) {
      throw std::logic_error("Dirichlet noise generated NaN policy");
    }
  }
}
