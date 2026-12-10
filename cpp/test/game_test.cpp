#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/Evaluator.h"
#include "player/MCTSPlayer.h"
#include "utils/Zobrist.h"

namespace {

class UniformEvaluator : public Evaluator {
 public:
  Evaluation Evaluate(const game::GameState& /*state*/) override {
    constexpr int kPolicySize = game::kBoardSize * game::kBoardSize + 1;
    return {std::vector<float>(kPolicySize, 1.0f / kPolicySize), 0.0f};
  }
};

// Demonstrates ko logic and scoring.
TEST(GameTest, GameStateLogicTest) {
  game::GameState state(7.5f);
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 2));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 1));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 0));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 1));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  EXPECT_FALSE(state.is_legal_action(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 0)));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 5, 5));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 8, 0));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 1));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 0));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 2, 0));
  EXPECT_FLOAT_EQ(state.score(), -2.5f);
}

TEST(GameTest, GameStateLogicTest2) {
  game::GameState state(7.5f);
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 1));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 1));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 2));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 2));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 0));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 3));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 1));
  EXPECT_FLOAT_EQ(state.score(), -7.5f);
}

// Regression test for upstream Bug #1: Zobrist capture must XOR out captured
// stone coordinates rather than the capturing stone's coordinates.
TEST(GameTest, ZobristHashConsistentAfterCapture) {
  auto zobrist =
      std::make_shared<Zobrist>(game::kBoardSize * game::kBoardSize * 2 + 1);

  // Path A: Black captures a White stone at (0, 0) via (0, 1) and (1, 0).
  game::GameState state_capture(7.5f, zobrist);
  state_capture.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 1));
  state_capture.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 0));
  state_capture.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 0));
  // Board now has Black at (0, 1) and (1, 0), empty at (0, 0), White to move.

  // Path B: Same final stones and turn without any capture.
  game::GameState state_direct(7.5f, zobrist);
  state_direct.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 1));
  state_direct.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  state_direct.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 0));

  EXPECT_EQ(state_capture.hash(), state_direct.hash());
}

// Regression test for upstream Bug #2: Draw terminal state must back up 0.0f
// (winrate 0.5), never -1.0f (White win).
TEST(GameTest, MctsScoresDrawAsNeutralNotWhiteWin) {
  game::GameState draw_state(0.0f);
  // After one pass, passing again yields a 0.0 score draw (winner == kEmpty).
  draw_state.move(game::Action(game::Color::kBlack, game::ActionType::kPass));

  auto eval = std::make_shared<UniformEvaluator>();
  MCTSPlayer player(eval, /*playouts=*/30, /*eval_mode=*/true);
  player.get_move(draw_state);
  EXPECT_NEAR(player.get_wr(draw_state), 0.5f, 0.05f);

  // Verify the draw position itself has score 0 and winner kEmpty.
  game::GameState finished = draw_state;
  finished.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  EXPECT_TRUE(finished.done());
  EXPECT_FLOAT_EQ(finished.score(), 0.0f);
  EXPECT_EQ(finished.winner(), game::Color::kEmpty);

  // Evaluate a terminal-only forced draw via a single-pass position where the
  // evaluator always gives 0.0 and Pass leads directly to a draw.
  class PassOnlyEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& /*state*/) override {
      constexpr int kPolicySize = game::kBoardSize * game::kBoardSize + 1;
      std::vector<float> policy(kPolicySize, 0.0f);
      policy[kPolicySize - 1] = 1.0f;  // Prioritize PASS.
      return {policy, 0.0f};
    }
  };
  MCTSPlayer pass_player(std::make_shared<PassOnlyEvaluator>(), /*playouts=*/10,
                         /*eval_mode=*/true);
  pass_player.get_move(draw_state);
  // If draw were scored as -1.0f, White's winrate would drop below 0.5 toward 0
  // (Black winrate near 0.0); with draw == 0.0f, Black winrate stays ~0.5.
  EXPECT_NEAR(pass_player.get_wr(draw_state), 0.5f, 0.05f);
}

}  // namespace
