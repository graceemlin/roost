#ifndef ROOST_PLAYER_MCTS_DEFS_H_
#define ROOST_PLAYER_MCTS_DEFS_H_

inline constexpr float kDirichletUnscaledAlpha = 0.03f * 19.0f * 19.0f;
inline constexpr float kDirichletEpsilonTrain = 0.25f;
inline constexpr float kDirichletEpsilonVal = 0.1f;
inline constexpr float kMctsCpuct = 1.1f;
inline constexpr float kMctsCfpu = 0.2f;
// Lighter FPU reduction at the search root (matches KataGo's
// rootFpuReductionMax = 0.1 vs internal 0.2): keeps sibling exploration active
// on fast PCR searches while still concentrating visits after a blunder.
inline constexpr float kMctsRootCfpu = 0.1f;
inline constexpr float kPcrProbability = 0.25f;
inline constexpr int kTemp0MoveNumTrain = 20;
inline constexpr int kTemp0MoveNumVal = 16;
inline constexpr float kDefaultScoreUtilityWeight = 0.15f;
inline constexpr float kScoreUtilityScale = 20.0f;
// KataGo-style dynamic score utility: tanh((score - center) / scale) where the
// center is the root's expected score at the start of each search. Unlike the
// static term it never saturates when one side is far ahead or behind, so the
// search keeps preferring moves that gain points (and keeps refusing to pass
// while the opponent is still scoring) in decided games.
inline constexpr float kDefaultDynamicScoreUtilityWeight = 0.3f;
inline constexpr float kDynamicScoreUtilityScale = 10.0f;
inline constexpr int kDefaultSelfPlayMinPassStones = 32;
inline constexpr int kMaxSearchThreads = 64;

#endif  // ROOST_PLAYER_MCTS_DEFS_H_
