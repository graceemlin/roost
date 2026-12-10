#ifndef ROOST_PLAY_MATCH_H_
#define ROOST_PLAY_MATCH_H_

#include <memory>
#include <random>

#include "player/AbstractPlayer.h"

inline constexpr float kResignThreshold = 0.05f;
inline constexpr float kNoResignPct = 0.25f;
inline constexpr int kResignConsecutiveMoves = 8;

class Match {
 public:
  Match(std::shared_ptr<AbstractPlayer> black,
        std::shared_ptr<AbstractPlayer> white);
  // Runs one game and returns the final score from Black's perspective.
  float run(int game_id);

 private:
  std::shared_ptr<AbstractPlayer> players_[2];
  std::random_device rd_;
  std::mt19937 gen_;
};

#endif  // ROOST_PLAY_MATCH_H_
