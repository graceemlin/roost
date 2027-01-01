#ifndef ROOST_TEST_TEST_HELPERS_H_
#define ROOST_TEST_TEST_HELPERS_H_

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <numeric>
#include <sstream>
#include <string>

#include "game/game_defs.h"
#include "player/Evaluator.h"

inline testing::AssertionResult CheckValidEvaluation(
    const Evaluator::Evaluation& eval) {
  if (eval.policy.size() != static_cast<std::size_t>(game::kNumActions)) {
    return testing::AssertionFailure()
           << "Unexpected policy size: " << eval.policy.size();
  }
  for (std::size_t i = 0; i < eval.policy.size(); ++i) {
    if (!std::isfinite(eval.policy[i]) || eval.policy[i] < 0.0f) {
      return testing::AssertionFailure()
             << "Invalid policy[" << i << "] = " << eval.policy[i];
    }
  }
  const float sum =
      std::accumulate(eval.policy.begin(), eval.policy.end(), 0.0f);
  if (!std::isfinite(sum) || std::abs(sum - 1.0f) > 1e-3f) {
    return testing::AssertionFailure()
           << "Policy sum is not normalized: " << sum;
  }
  if (!std::isfinite(eval.value) || eval.value < -1.001f ||
      eval.value > 1.001f) {
    return testing::AssertionFailure()
           << "Win value out of range: " << eval.value;
  }
  if (!std::isfinite(eval.score_mean)) {
    return testing::AssertionFailure()
           << "Score mean is not finite: " << eval.score_mean;
  }
  return testing::AssertionSuccess();
}

inline int SumLoggedVisits(const std::string& log) {
  const std::size_t open = log.find("C[");
  const std::size_t close = log.find(']', open);
  if (open == std::string::npos || close == std::string::npos) {
    return -1;
  }
  const std::string body = log.substr(open + 2, close - open - 2);
  int total = 0;
  std::istringstream ss(body);
  std::string token;
  while (std::getline(ss, token, ',')) {
    if (token.empty()) {
      continue;
    }
    int idx = -1;
    int count = 0;
    std::istringstream pair_ss(token);
    if (pair_ss >> idx >> count) {
      total += count;
    }
  }
  return total;
}

#endif  // ROOST_TEST_TEST_HELPERS_H_
