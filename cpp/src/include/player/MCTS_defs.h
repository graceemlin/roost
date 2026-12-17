#ifndef ROOST_PLAYER_MCTS_DEFS_H_
#define ROOST_PLAYER_MCTS_DEFS_H_

inline constexpr float kDirichletUnscaledAlpha = 0.03f * 19.0f * 19.0f;
inline constexpr float kDirichletEpsilonTrain = 0.25f;
inline constexpr float kDirichletEpsilonVal = 0.1f;
inline constexpr float kMctsCpuct = 1.1f;
inline constexpr float kMctsCfpu = 0.2f;
inline constexpr float kPcrProbability = 0.25f;
inline constexpr int kTemp0MoveNumTrain = 20;
inline constexpr int kTemp0MoveNumVal = 16;
inline constexpr float kDefaultScoreUtilityWeight = 0.15f;
inline constexpr float kScoreUtilityScale = 20.0f;
inline constexpr int kDefaultSelfPlayMinPassStones = 32;

#endif  // ROOST_PLAYER_MCTS_DEFS_H_
