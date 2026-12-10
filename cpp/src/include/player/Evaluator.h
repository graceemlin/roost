#ifndef ROOST_PLAYER_EVALUATOR_H_
#define ROOST_PLAYER_EVALUATOR_H_

#include <utility>
#include <vector>

#include "game/GameState.h"

class Evaluator {
 public:
  struct Evaluation {
    Evaluation(std::vector<float> policy_in, float value_in)
        : policy(std::move(policy_in)), value(value_in) {}

    // Always returns a vector with length equal to the number of policy
    // indices; MCTS filters out illegal actions.
    std::vector<float> policy;
    // Value ranges from +1 (Black win) to -1 (White win).
    float value;
  };

  virtual ~Evaluator() = default;
  virtual Evaluation Evaluate(const game::GameState& state) = 0;
};

#endif  // ROOST_PLAYER_EVALUATOR_H_
