#include "player/MCTSPlayer.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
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

MCTSPlayer::MCTSPlayer(std::shared_ptr<Evaluator> evaluator, int playouts,
                       bool eval_mode, bool use_pcr, int pcr_small, int pcr_big)
    : evaluator_(std::move(evaluator)),
      gen_(rd_()),
      playouts_(playouts),
      eval_mode_(eval_mode),
      use_pcr_(use_pcr),
      pcr_small_(pcr_small),
      pcr_big_(pcr_big),
      eval_time_(0.0) {}

game::Action MCTSPlayer::get_move(game::GameState state,
                                  std::string* playout_log) {
  if (state.done()) {
    throw std::logic_error("get_move called on finished game\n");
  }
  visit(state);
  if (!eval_mode_ && use_pcr_) {
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    if (dist(gen_) < kPcrProbability) {
      apply_dirichlet_noise_(state);
      for (int i = 1; i < pcr_big_; ++i) {
        visit(state);
      }
    } else {
      for (int i = 1; i < pcr_small_; ++i) {
        visit(state);
      }
    }
  } else {
    apply_dirichlet_noise_(state);
    for (int i = 1; i < playouts_; ++i) {
      visit(state);
    }
  }
  if (playout_log != nullptr) {
    *playout_log = "C[";
    for (const int legal_idx : *(state.get_legal_action_indexes())) {
      if (!map_.contains(state)) {
        throw std::logic_error("map_ does not contain state");
      }
      if (map_[state].visit_counts[legal_idx] > 0) {
        *playout_log += std::to_string(legal_idx) + ' ' +
                        std::to_string(map_[state].visit_counts[legal_idx]) +
                        ",";
      }
    }
    *playout_log += "]\n";
  }

  constexpr int kMaxPolicyIdx = game::kBoardSize * game::kBoardSize;
  if ((!eval_mode_ || state.get_num_turns() < kTemp0MoveNumVal) &&
      state.get_num_turns() < kTemp0MoveNumTrain) {
    const int total_visits = std::accumulate(map_[state].visit_counts.begin(),
                                             map_[state].visit_counts.end(), 0);
    if (total_visits > 0) {
      std::uniform_int_distribution<> dist(1, total_visits);
      const int vis_num = dist(gen_);
      int counter = 0;
      for (const int legal_idx : *(state.get_legal_action_indexes())) {
        counter += map_[state].visit_counts[legal_idx];
        if (counter >= vis_num) {
          assert(0 <= legal_idx && legal_idx <= kMaxPolicyIdx);
          return {state.get_turn(), legal_idx};
        }
      }
    }
  }
  int best_action_idx = -1;
  int max_visits = -1;
  for (const int legal_idx : *(state.get_legal_action_indexes())) {
    if (map_[state].visit_counts[legal_idx] > max_visits) {
      best_action_idx = legal_idx;
      max_visits = map_[state].visit_counts[legal_idx];
    }
  }
  if (best_action_idx < 0 || best_action_idx > kMaxPolicyIdx) {
    throw std::logic_error("invalid best action chosen");
  }
  std::erase_if(map_, [&state](const auto& item) {
    const auto& [map_state, info] = item;
    return map_state.get_num_turns() <= state.get_num_turns();
  });
  return {state.get_turn(), best_action_idx};
}

game::Action MCTSPlayer::get_move(game::GameState state) {
  return get_move(std::move(state), nullptr);
}

float MCTSPlayer::get_wr(game::GameState state) {
  return (map_[state].mean_value + 1.0f) / 2.0f;
}

void MCTSPlayer::reset() { map_.clear(); }

double MCTSPlayer::get_eval_time() { return eval_time_; }

float MCTSPlayer::visit(const game::GameState& state) {
  if (state.done()) {
    if (state.winner() == game::Color::kBlack) {
      return 1.0f;
    }
    if (state.winner() == game::Color::kWhite) {
      return -1.0f;
    }
    return 0.0f;
  }
  constexpr std::size_t kPolicySize = game::kBoardSize * game::kBoardSize + 1;
  if (!map_.contains(state)) {
    map_[state].visit_counts.assign(kPolicySize, 0);
    map_[state].q_values.assign(kPolicySize, 0.0f);

    const auto start = std::chrono::system_clock::now();
    const Evaluator::Evaluation eval = evaluator_->Evaluate(state);
    const auto end = std::chrono::system_clock::now();
    const std::chrono::duration<double> elapsed_seconds = end - start;
    eval_time_ += elapsed_seconds.count();

    map_[state].priors = eval.policy;
    map_[state].total_visits = 1;
    map_[state].mean_value = eval.value;
    assert(map_[state].priors.size() == kPolicySize);

    return eval.value;
  }

  float max_u = -100000000.0f;
  int best_action_idx = -1;
  const float sqrt_term =
      std::sqrt(static_cast<float>(map_[state].total_visits));
  float explored_p = 0.0f;
  for (const int legal_idx : *(state.get_legal_action_indexes())) {
    if (map_[state].visit_counts[legal_idx] > 0) {
      explored_p += map_[state].priors[legal_idx];
    }
  }
  const float sign = (state.get_turn() == game::Color::kBlack) ? 1.0f : -1.0f;
  const float c_fpu_term =
      sign * map_[state].mean_value - kMctsCfpu * std::sqrt(explored_p);

  for (const int legal_idx : *(state.get_legal_action_indexes())) {
    float q_term = c_fpu_term;
    if (map_[state].visit_counts[legal_idx] > 0) {
      q_term = sign * map_[state].q_values[legal_idx];
    }
    const float u =
        q_term +
        kMctsCpuct * map_[state].priors[legal_idx] * sqrt_term /
            static_cast<float>(1 + map_[state].visit_counts[legal_idx]);
    if (u > max_u) {
      max_u = u;
      best_action_idx = legal_idx;
    }
  }
  if (best_action_idx < 0) {
    throw std::logic_error("invalid mcts action");
  }
  game::GameState state_copy = state;
  state_copy.move(game::Action(state.get_turn(), best_action_idx));
  const float result = visit(state_copy);
  map_[state].mean_value =
      ((map_[state].mean_value * static_cast<float>(map_[state].total_visits)) +
       result) /
      static_cast<float>(map_[state].total_visits + 1);
  ++(map_[state].total_visits);
  if (!state_copy.done()) {
    map_[state].q_values[best_action_idx] = map_[state_copy].mean_value;
    map_[state].visit_counts[best_action_idx] = map_[state_copy].total_visits;
  } else {
    map_[state].q_values[best_action_idx] = result;
    ++(map_[state].visit_counts[best_action_idx]);
  }
  return result;
}

void MCTSPlayer::apply_dirichlet_noise_(const game::GameState& state) {
  if (state.done()) {
    return;
  }
  const std::vector<int> legal_actions = *state.get_legal_action_indexes();
  const std::size_t num_values = legal_actions.size();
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
    assert(!std::isnan(map_[state].priors[legal_actions[i]]));
    map_[state].priors[legal_actions[i]] =
        (1.0f - dirichlet_epsilon) * map_[state].priors[legal_actions[i]] +
        dirichlet_epsilon * values[i];
    if (std::isnan(map_[state].priors[legal_actions[i]])) {
      std::cout << "Dirichlet noise generated isnan policy\n";
      throw std::logic_error("Dirichlet noise generated isnan policy\n");
    }
  }
}
