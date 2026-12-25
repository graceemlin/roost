#ifndef ROOST_PLAY_MATCH_H_
#define ROOST_PLAY_MATCH_H_

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "game/Action.h"
#include "game/game_defs.h"
#include "player/AbstractPlayer.h"

inline constexpr float kResignThreshold = 0.05f;
inline constexpr float kNoResignPct = 0.25f;
inline constexpr int kResignConsecutiveMoves = 8;
inline constexpr float kDefaultMatchKomi = 7.5f;
inline constexpr std::uint32_t kDefaultOpeningSeed = 2026;

// Configuration for a single or randomized Environmental Go match.
struct MatchConfig {
  float komi = kDefaultMatchKomi;
  game::CouponConfig coupon_config{};
  // When true, each Match::run() samples komi and a descending coupon stack
  // across the configured ranges for self-play diversity.
  bool randomize_environment = false;
  float min_komi = -12.5f;
  float max_komi = 12.5f;
  float min_top_coupon = 0.0f;
  float max_top_coupon = 15.0f;
  float coupon_step = 0.5f;
  float empty_stack_prob = 0.2f;
  // Optional fixed opening moves played before alternating search (e.g. for
  // color-paired strength evaluation matches).
  std::vector<game::Action> opening_moves;
  // Resignation defaults to disabled so self-play records exact numeric scores
  // for training the score-margin head.
  bool resign_enabled = false;
  float no_resign_pct = kNoResignPct;
  // Directory where "<game_id>.sgf" is written.
  std::string output_dir = ".";
};

// Builds deterministic color-paired opening configs for strength evaluation.
// Returns one config per pair of games using the given RNG seed.
std::vector<MatchConfig> BuildPairedOpenings(
    int games, const std::string& save_dir,
    std::uint32_t seed = kDefaultOpeningSeed);

class Match {
 public:
  Match(std::shared_ptr<AbstractPlayer> black,
        std::shared_ptr<AbstractPlayer> white, MatchConfig config = {});
  // Runs one game, writes "<output_dir>/<game_id>.sgf", and returns the final
  // score from Black's perspective (or +1.0f/-1.0f matching winner on resign).
  float run(int game_id);

 private:
  void SampleEnvironment(float* komi, game::CouponConfig* coupon_config);

  std::array<std::shared_ptr<AbstractPlayer>, 2> players_;
  MatchConfig config_;
  std::random_device rd_;
  std::mt19937 gen_;
};

#endif  // ROOST_PLAY_MATCH_H_
