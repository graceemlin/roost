#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "play/GTP.h"
#include "play/Match.h"
#include "player/AbstractPlayer.h"
#include "player/Evaluator.h"
#include "player/MCTSPlayer.h"
#include "player/RandomPlayer.h"
#include "utils/Zobrist.h"

namespace {

class UniformEvaluator : public Evaluator {
 public:
  Evaluation Evaluate(const game::GameState& /*state*/) override {
    return {std::vector<float>(game::kNumActions, 1.0f / game::kNumActions),
            0.0f};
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
  EXPECT_EQ(state_capture, state_direct);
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
      std::vector<float> policy(game::kNumActions, 0.0f);
      policy[game::kPassActionIndex] = 1.0f;  // Prioritize PASS.
      return {policy, 0.0f};
    }
  };
  MCTSPlayer pass_player(std::make_shared<PassOnlyEvaluator>(), /*playouts=*/10,
                         /*eval_mode=*/true);
  pass_player.get_move(draw_state);
  EXPECT_NEAR(pass_player.get_wr(draw_state), 0.5f, 0.05f);
}

TEST(GameTest, FourStoneChainIsLegalAfterTetrisRemoval) {
  game::GameState state(0.0f);
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 1));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 7));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 2));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 6));
  const game::Action fourth_stone(game::Color::kBlack, game::ActionType::kPlay,
                                  0, 3);
  EXPECT_TRUE(state.is_legal_action(fourth_stone));
  state.move(fourth_stone);
  EXPECT_EQ(state.get_board(0)[3], game::Color::kBlack);
}

TEST(GameTest, CouponStackExecutionScoringAndExhaustion) {
  const game::CouponConfig cfg{/*top_coupon=*/5.0f, /*coupon_step=*/1.5f,
                               /*num_coupons=*/3};
  game::GameState state(/*komi=*/0.5f, cfg);

  // Positive coupon active: COUPON is legal, PASS is illegal.
  EXPECT_TRUE(state.is_legal_action(
      game::Action(game::Color::kBlack, game::ActionType::kCoupon)));
  EXPECT_FALSE(state.is_legal_action(
      game::Action(game::Color::kBlack, game::ActionType::kPass)));

  // Black takes 5.0 coupon -> top becomes 3.5, remaining = 2.
  state.move(game::Action(game::Color::kBlack, game::ActionType::kCoupon));
  EXPECT_FLOAT_EQ(state.get_coupon_score_diff(), 5.0f);
  EXPECT_FLOAT_EQ(state.get_top_coupon(), 3.5f);
  EXPECT_EQ(state.get_remaining_coupons(), 2);
  EXPECT_FLOAT_EQ(state.score(), 4.5f);

  // White takes 3.5 coupon -> diff = 1.5, top becomes 2.0, remaining = 1.
  state.move(game::Action(game::Color::kWhite, game::ActionType::kCoupon));
  EXPECT_FLOAT_EQ(state.get_coupon_score_diff(), 1.5f);
  EXPECT_FLOAT_EQ(state.get_top_coupon(), 2.0f);
  EXPECT_EQ(state.get_remaining_coupons(), 1);
  EXPECT_FLOAT_EQ(state.score(), 1.0f);

  // Black takes final 2.0 coupon -> diff = 3.5, stack exhausted.
  state.move(game::Action(game::Color::kBlack, game::ActionType::kCoupon));
  EXPECT_FLOAT_EQ(state.get_coupon_score_diff(), 3.5f);
  EXPECT_FLOAT_EQ(state.get_top_coupon(), 0.0f);
  EXPECT_FLOAT_EQ(state.get_coupon_step(), 0.0f);
  EXPECT_EQ(state.get_remaining_coupons(), 0);
  EXPECT_FALSE(state.is_legal_action(
      game::Action(game::Color::kWhite, game::ActionType::kCoupon)));
  EXPECT_TRUE(state.is_legal_action(
      game::Action(game::Color::kWhite, game::ActionType::kPass)));

  // Two passes end the game and preserve coupon score minus komi.
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  EXPECT_TRUE(state.done());
  EXPECT_FLOAT_EQ(state.score(), 3.0f);
  EXPECT_EQ(state.winner(), game::Color::kBlack);
  EXPECT_EQ(state.get_legal_action_indexes(), nullptr);
}

TEST(GameTest, ZeroValueCouponAllowsPassAndNeverUnderflows) {
  const game::CouponConfig cfg{/*top_coupon=*/0.5f, /*coupon_step=*/1.0f,
                               /*num_coupons=*/2};
  game::GameState state(/*komi=*/0.0f, cfg);
  state.move(game::Action(game::Color::kBlack, game::ActionType::kCoupon));
  // 0.5 - 1.0 clamps to 0.0f (never negative), so PASS becomes legal.
  EXPECT_FLOAT_EQ(state.get_top_coupon(), 0.0f);
  EXPECT_EQ(state.get_remaining_coupons(), 1);
  EXPECT_TRUE(state.is_legal_action(
      game::Action(game::Color::kWhite, game::ActionType::kPass)));
  EXPECT_TRUE(state.is_legal_action(
      game::Action(game::Color::kWhite, game::ActionType::kCoupon)));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kCoupon));
  EXPECT_FLOAT_EQ(state.get_coupon_score_diff(), 0.5f);
  EXPECT_EQ(state.get_remaining_coupons(), 0);
}

TEST(GameTest, CouponActionLiftsSimpleKo) {
  const game::CouponConfig cfg{/*top_coupon=*/4.0f, /*coupon_step=*/0.5f,
                               /*num_coupons=*/6};
  game::GameState state(/*komi=*/0.0f, cfg);

  // Set up a simple ko where Black captures White at (0, 0).
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 2));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 1));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 0));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 1));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));

  // Immediate recapture by White at (0, 1) is forbidden by simple ko.
  const game::Action recapture(game::Color::kWhite, game::ActionType::kPlay, 0,
                               1);
  EXPECT_FALSE(state.is_legal_action(recapture));
  EXPECT_EQ(state.get_ko_point(), std::make_pair(0, 1));

  // White plays an environmental coupon threat; Black responds with a coupon.
  state.move(game::Action(game::Color::kWhite, game::ActionType::kCoupon));
  EXPECT_EQ(state.get_ko_point(), std::make_pair(-1, -1));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kCoupon));

  // Now White's ko recapture at (0, 1) is legal.
  EXPECT_TRUE(state.is_legal_action(recapture));
  state.move(recapture);
  EXPECT_EQ(state.get_board(0)[1], game::Color::kWhite);
}

TEST(GameTest, HashAndEqualityDistinguishAllEnvGoFields) {
  auto zobrist =
      std::make_shared<Zobrist>(game::kBoardSize * game::kBoardSize * 2 + 1);
  const game::CouponConfig cfg_a{5.0f, 0.5f, 4};
  const game::CouponConfig cfg_b{4.5f, 0.5f, 4};
  const game::CouponConfig cfg_c{5.0f, 1.0f, 4};
  const game::CouponConfig cfg_d{5.0f, 0.5f, 3};

  const game::GameState base(7.5f, cfg_a, zobrist);
  const game::GameState diff_top(7.5f, cfg_b, zobrist);
  const game::GameState diff_step(7.5f, cfg_c, zobrist);
  const game::GameState diff_count(7.5f, cfg_d, zobrist);
  const game::GameState diff_komi(6.5f, cfg_a, zobrist);

  EXPECT_NE(base, diff_top);
  EXPECT_NE(base.hash(), diff_top.hash());
  EXPECT_NE(base, diff_step);
  EXPECT_NE(base.hash(), diff_step.hash());
  EXPECT_NE(base, diff_count);
  EXPECT_NE(base.hash(), diff_count.hash());
  EXPECT_NE(base, diff_komi);
  EXPECT_NE(base.hash(), diff_komi.hash());

  // Different coupon_score_diff with identical remaining stack and board.
  game::GameState black_took_first(0.0f, game::CouponConfig{4.0f, 1.0f, 2},
                                   zobrist);
  black_took_first.move(
      game::Action(game::Color::kBlack, game::ActionType::kCoupon));
  black_took_first.move(
      game::Action(game::Color::kWhite, game::ActionType::kCoupon));
  // diff = +4 - 3 = +1.0, remaining = 0, Black to move, empty board.

  const game::GameState empty_stack_zero(0.0f, game::CouponConfig{}, zobrist);
  EXPECT_NE(black_took_first, empty_stack_zero);
  EXPECT_NE(black_took_first.hash(), empty_stack_zero.hash());

  // Done states compare safely without nullptr dereference.
  game::GameState done_a(0.0f, game::CouponConfig{}, zobrist);
  done_a.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  done_a.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  const game::GameState done_b = done_a;
  EXPECT_TRUE(std::equal_to<game::GameState>{}(done_a, done_b));
  EXPECT_FALSE(std::equal_to<game::GameState>{}(done_a, empty_stack_zero));
}

TEST(GameTest, ActionCouponSerializationAndGtpParsing) {
  const game::Action b_coupon(game::Color::kBlack, game::ActionType::kCoupon);
  const game::Action w_coupon(game::Color::kWhite, game::kCouponActionIndex);
  EXPECT_EQ(b_coupon.get_index(), game::kCouponActionIndex);
  EXPECT_EQ(b_coupon.get_type(), game::ActionType::kCoupon);
  EXPECT_EQ(b_coupon.to_string(), "COUPON");
  EXPECT_EQ(b_coupon.to_gtp_string(), "= COUPON\n");
  EXPECT_EQ(b_coupon.to_sgf_string(), ";B[zz]");

  EXPECT_EQ(w_coupon.get_color(), game::Color::kWhite);
  EXPECT_EQ(w_coupon.get_type(), game::ActionType::kCoupon);
  EXPECT_EQ(w_coupon.to_sgf_string(), ";W[zz]");

  const game::Action parsed_b = game::Action::from_action("play b coupon");
  EXPECT_EQ(parsed_b.get_color(), game::Color::kBlack);
  EXPECT_EQ(parsed_b.get_type(), game::ActionType::kCoupon);

  const game::Action parsed_w = game::Action::from_action("PLAY W COUPON");
  EXPECT_EQ(parsed_w.get_color(), game::Color::kWhite);
  EXPECT_EQ(parsed_w.get_type(), game::ActionType::kCoupon);

  const game::Action parsed_j9 = game::Action::from_action("play b j9");
  EXPECT_EQ(parsed_j9.get_type(), game::ActionType::kPlay);
  EXPECT_EQ(parsed_j9.get_x(), 0);
  EXPECT_EQ(parsed_j9.get_y(), 8);

  EXPECT_THROW((void)game::Action::from_action("play b i5"),
               std::invalid_argument);
  EXPECT_THROW((void)game::Action::from_action("invalid"),
               std::invalid_argument);
}

TEST(GameTest, InvalidCouponConfigThrows) {
  EXPECT_THROW((void)game::GameState(7.5f, game::CouponConfig{5.0f, 0.5f, -1}),
               std::invalid_argument);
  EXPECT_THROW((void)game::GameState(
                   7.5f, game::CouponConfig{5.0f, 0.5f, game::kMaxCoupons + 1}),
               std::invalid_argument);
  EXPECT_THROW((void)game::GameState(7.5f, game::CouponConfig{-1.0f, 0.5f, 2}),
               std::invalid_argument);
  EXPECT_THROW((void)game::GameState(7.5f, game::CouponConfig{5.0f, -0.5f, 2}),
               std::invalid_argument);
  EXPECT_THROW((void)game::GameState(std::numeric_limits<float>::quiet_NaN()),
               std::invalid_argument);
  EXPECT_THROW(
      (void)game::GameState(
          7.5f,
          game::CouponConfig{std::numeric_limits<float>::infinity(), 0.5f, 2}),
      std::invalid_argument);
  EXPECT_THROW((void)game::Action::from_action("play b d4 extra"),
               std::invalid_argument);
}

TEST(GameTest, DefaultZobristSatisfiesHashContractAndPassLegalDistinction) {
  // Two independently default-constructed equal states must have equal hashes.
  const game::GameState state_a(7.5f, game::CouponConfig{5.0f, 0.5f, 4});
  const game::GameState state_b(7.5f, game::CouponConfig{5.0f, 0.5f, 4});
  EXPECT_EQ(state_a, state_b);
  EXPECT_EQ(state_a.hash(), state_b.hash());

  // top_coupon = 0.0004f (PASS illegal) must NOT collide with top_coupon = 0.0f
  // (PASS legal) even though both round to 0 under QuantizeMillis.
  const game::GameState tiny_pos(0.0f, game::CouponConfig{0.0004f, 0.0f, 1});
  const game::GameState exact_zero(0.0f, game::CouponConfig{0.0f, 0.0f, 1});
  EXPECT_FALSE(tiny_pos.is_legal_action(
      game::Action(game::Color::kBlack, game::ActionType::kPass)));
  EXPECT_TRUE(exact_zero.is_legal_action(
      game::Action(game::Color::kBlack, game::ActionType::kPass)));
  EXPECT_NE(tiny_pos, exact_zero);
  EXPECT_NE(tiny_pos.hash(), exact_zero.hash());
}

TEST(GameTest, Float32DriftExactDrawAndZeroCouponPassUnlock) {
  // Exact mathematical draw: Black takes 0.3, White takes 0.2 and 0.1.
  game::GameState draw_state(0.0f, game::CouponConfig{0.3f, 0.1f, 3});
  draw_state.move(game::Action(game::Color::kBlack, game::ActionType::kCoupon));
  draw_state.move(game::Action(game::Color::kWhite, game::ActionType::kCoupon));
  draw_state.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  draw_state.move(game::Action(game::Color::kWhite, game::ActionType::kCoupon));
  // Balance board area to 0 with a symmetric White stone.
  draw_state.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  draw_state.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  draw_state.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  draw_state.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  EXPECT_TRUE(draw_state.done());
  EXPECT_EQ(draw_state.winner(), game::Color::kEmpty);

  // 50 subtractions of 0.1f from 5.0f must snap the 51st coupon to 0.0f so
  // PASS unlocks cleanly.
  game::GameState drift_state(0.0f, game::CouponConfig{5.0f, 0.1f, 51});
  for (int i = 0; i < 50; ++i) {
    drift_state.move(
        game::Action(drift_state.get_turn(), game::ActionType::kCoupon));
  }
  EXPECT_EQ(drift_state.get_remaining_coupons(), 1);
  EXPECT_FLOAT_EQ(drift_state.get_top_coupon(), 0.0f);
  EXPECT_TRUE(drift_state.is_legal_action(
      game::Action(drift_state.get_turn(), game::ActionType::kPass)));
}

TEST(GameTest, EncodeFeaturesNineChannelsPerspectiveAndClipping) {
  constexpr std::size_t kArea = static_cast<std::size_t>(game::kNumBoardPoints);
  constexpr std::size_t kTotal =
      static_cast<std::size_t>(game::kInputChannels) * kArea;
  std::array<float, kTotal> buf{};

  // Active coupon stack, Black plays (1, 2), now White to move.
  game::GameState state(/*komi=*/5.0f, game::CouponConfig{7.5f, 1.5f, 3});
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 2));
  EncodeFeatures(state, buf.data());

  const std::size_t idx_1_2 = 1 * game::kBoardSize + 2;
  // White to move: Black's stone at (1, 2) is opponent (channel 1), not ch 0.
  EXPECT_FLOAT_EQ(buf[0 * kArea + idx_1_2], 0.0f);
  EXPECT_FLOAT_EQ(buf[1 * kArea + idx_1_2], 1.0f);
  // Previous board (t - 1) was empty.
  EXPECT_FLOAT_EQ(buf[2 * kArea + idx_1_2], 0.0f);
  EXPECT_FLOAT_EQ(buf[3 * kArea + idx_1_2], 0.0f);
  // Channel 4: White to move -> 0.0f.
  EXPECT_FLOAT_EQ(buf[4 * kArea], 0.0f);
  // Channels 5-7: top=7.5/15=0.5, step=1.5/15=0.1, active=1.0.
  EXPECT_FLOAT_EQ(buf[5 * kArea], 0.5f);
  EXPECT_FLOAT_EQ(buf[6 * kArea], 0.1f);
  EXPECT_FLOAT_EQ(buf[7 * kArea], 1.0f);
  // Channel 8: (0 - 5.0) / 20.0 = -0.25.
  EXPECT_FLOAT_EQ(buf[8 * kArea], -0.25f);

  // White takes a 7.5 coupon -> now Black to move, prev_board has Black (1, 2).
  state.move(game::Action(game::Color::kWhite, game::ActionType::kCoupon));
  EncodeFeatures(state, buf.data());
  EXPECT_FLOAT_EQ(buf[0 * kArea + idx_1_2], 1.0f);
  EXPECT_FLOAT_EQ(buf[2 * kArea + idx_1_2], 1.0f);
  EXPECT_FLOAT_EQ(buf[4 * kArea], 1.0f);
  EXPECT_FLOAT_EQ(buf[5 * kArea], 6.0f / game::kCouponScale);
  EXPECT_FLOAT_EQ(buf[6 * kArea], 1.5f / game::kCouponScale);
  EXPECT_FLOAT_EQ(buf[7 * kArea], 1.0f);
  EXPECT_FLOAT_EQ(buf[8 * kArea], (-7.5f - 5.0f) / game::kScoreScale);

  // Black plays (3, 4) -> White to move: Black (1, 2) was on prev_board
  // (t - 1), so Channel 3 (opponent stones at t - 1) must be 1.0 at (1, 2).
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 3, 4));
  EncodeFeatures(state, buf.data());
  EXPECT_FLOAT_EQ(buf[1 * kArea + idx_1_2], 1.0f);
  EXPECT_FLOAT_EQ(buf[3 * kArea + idx_1_2], 1.0f);
  EXPECT_FLOAT_EQ(buf[3 * kArea + (3 * game::kBoardSize + 4)], 0.0f);

  // Exhaust remaining 2 coupons -> channels 5, 6, 7 become 0.0f.
  state.move(game::Action(game::Color::kWhite, game::ActionType::kCoupon));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kCoupon));
  EncodeFeatures(state, buf.data());
  EXPECT_FLOAT_EQ(buf[5 * kArea], 0.0f);
  EXPECT_FLOAT_EQ(buf[6 * kArea], 0.0f);
  EXPECT_FLOAT_EQ(buf[7 * kArea], 0.0f);

  // Extreme off-board lead clips to [-3.0, 3.0].
  const game::GameState high_komi(/*komi=*/200.0f);
  EncodeFeatures(high_komi, buf.data());
  EXPECT_FLOAT_EQ(buf[8 * kArea], -3.0f);

  const game::GameState neg_komi(/*komi=*/-200.0f);
  EncodeFeatures(neg_komi, buf.data());
  EXPECT_FLOAT_EQ(buf[8 * kArea], 3.0f);

  // Invalid inputs throw.
  EXPECT_THROW(EncodeFeatures(neg_komi, nullptr), std::invalid_argument);
  game::GameState finished(0.0f);
  finished.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  finished.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  EXPECT_THROW(EncodeFeatures(finished, buf.data()), std::invalid_argument);
}

// Exact alternating-sum value (Black perspective) of remaining arithmetic
// coupon stack when the current player to move takes the first coupon.
float RemainingCouponStackValue(const game::GameState& state) {
  const int rem = state.get_remaining_coupons();
  float top = state.get_top_coupon();
  const float step = state.get_coupon_step();
  float sign = (state.get_turn() == game::Color::kBlack) ? 1.0f : -1.0f;
  float total = 0.0f;
  for (int i = 0; i < rem; ++i) {
    total += sign * top;
    top = std::max(0.0f, top - step);
    sign = -sign;
  }
  return total;
}

TEST(GameTest, MctsMasksCouponWhenStackEmptyAndExploresWhenActive) {
  class CouponBiasedEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& /*state*/) override {
      std::vector<float> policy(game::kNumActions,
                                0.01f / static_cast<float>(game::kNumActions));
      policy[game::kCouponActionIndex] = 0.99f;
      return {policy, 0.0f, 0.0f};
    }
  };

  auto eval = std::make_shared<CouponBiasedEvaluator>();

  // Empty stack: COUPON must be masked out and never visited or played.
  const game::GameState empty_stack(0.0f, game::CouponConfig{0.0f, 0.5f, 0});
  MCTSPlayer empty_player(eval, /*playouts=*/30, /*eval_mode=*/true);
  std::string empty_log;
  const game::Action empty_action =
      empty_player.get_move(empty_stack, &empty_log);
  EXPECT_NE(empty_action.get_type(), game::ActionType::kCoupon);
  EXPECT_EQ(empty_log.find("82 "), std::string::npos);

  // Active stack: COUPON is explored & chosen; PASS is masked out.
  const game::GameState active_stack(0.0f, game::CouponConfig{8.0f, 0.5f, 4});
  MCTSPlayer active_player(eval, /*playouts=*/30, /*eval_mode=*/true);
  std::string active_log;
  const game::Action active_action =
      active_player.get_move(active_stack, &active_log);
  EXPECT_EQ(active_action.get_type(), game::ActionType::kCoupon);
  EXPECT_NE(active_log.find("82 "), std::string::npos);
  EXPECT_EQ(active_log.find("81 "), std::string::npos);
}

// Assigns uniform prior to empty non-reserved board points (excluding PASS) so
// synthetic mock-evaluator tests do not hit real empty-board Go +81 scoring
// after coupons exhaust.
void AssignNeutralBoardPolicy(const game::GameState& state,
                              std::vector<float>* policy, int reserved_a,
                              int reserved_b) {
  const game::Color* board = state.get_board(0);
  int count = 0;
  for (int i = 0; i < game::kNumBoardPoints; ++i) {
    if (i != reserved_a && i != reserved_b && board[i] == game::Color::kEmpty) {
      ++count;
    }
  }
  if (count == 0) {
    (*policy)[game::kPassActionIndex] = 1.0f;
    return;
  }
  const float p = 1.0f / static_cast<float>(count);
  for (int i = 0; i < game::kNumBoardPoints; ++i) {
    if (i != reserved_a && i != reserved_b && board[i] == game::Color::kEmpty) {
      (*policy)[i] = p;
    }
  }
}

TEST(GameTest, MctsScoreUtilityWeightAndWhiteSignFlip) {
  constexpr int kMoveA = 1 * game::kBoardSize + 1;
  constexpr int kMoveB = 7 * game::kBoardSize + 7;

  // Evaluator that differentiates move A and move B by score margin on
  // equal win values, and verifies c_score == 0 recovers pure win/loss.
  class TwoMoveScoreEvaluator : public Evaluator {
   public:
    TwoMoveScoreEvaluator(game::Color root_color, float win_a, float score_a,
                          float win_b, float score_b)
        : root_color_(root_color),
          win_a_(win_a),
          score_a_(score_a),
          win_b_(win_b),
          score_b_(score_b) {}

    Evaluation Evaluate(const game::GameState& state) override {
      std::vector<float> policy(game::kNumActions, 0.0f);
      const game::Color* board = state.get_board(0);
      if (board[kMoveA] == root_color_) {
        AssignNeutralBoardPolicy(state, &policy, kMoveA, kMoveB);
        return {policy, win_a_, score_a_ / game::kScoreScale};
      }
      if (board[kMoveB] == root_color_) {
        AssignNeutralBoardPolicy(state, &policy, kMoveA, kMoveB);
        return {policy, win_b_, score_b_ / game::kScoreScale};
      }
      policy[kMoveA] = 0.5f;
      policy[kMoveB] = 0.5f;
      return {policy, 0.0f, 0.0f};
    }

   private:
    game::Color root_color_;
    float win_a_;
    float score_a_;
    float win_b_;
    float score_b_;
  };

  // Black win tie (+1.0 vs +1.0): c_score > 0 breaks tie toward +12 vs +2.
  const game::GameState black_root(0.0f);
  auto black_tie_eval = std::make_shared<TwoMoveScoreEvaluator>(
      game::Color::kBlack, 1.0f, 2.0f, 1.0f, 12.0f);
  MCTSPlayer black_score_player(black_tie_eval, /*playouts=*/60,
                                /*eval_mode=*/true, false, 0, 0,
                                /*c_score=*/0.25f);
  const game::Action black_pick = black_score_player.get_move(black_root);
  EXPECT_EQ(black_pick.get_index(), kMoveB);
  EXPECT_GT(black_score_player.get_score_mean(black_root), 5.0f);

  // White win tie (-1.0 vs -1.0): White flips sign on both win and score, so
  // White must pick move B (-12 points) over move A (-2 points).
  game::GameState white_root(0.0f);
  white_root.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  auto white_tie_eval = std::make_shared<TwoMoveScoreEvaluator>(
      game::Color::kWhite, -1.0f, -2.0f, -1.0f, -12.0f);
  MCTSPlayer white_score_player(white_tie_eval, /*playouts=*/60,
                                /*eval_mode=*/true, false, 0, 0,
                                /*c_score=*/0.25f);
  const game::Action white_pick = white_score_player.get_move(white_root);
  EXPECT_EQ(white_pick.get_index(), kMoveB);
  EXPECT_LT(white_score_player.get_score_mean(white_root), -5.0f);

  // c_score == 0.0f recovers pure AlphaZero win/loss: move A (+0.6 win, -15
  // score) must beat move B (+0.4 win, +15 score).
  auto pure_win_eval = std::make_shared<TwoMoveScoreEvaluator>(
      game::Color::kBlack, 0.6f, -15.0f, 0.4f, 15.0f);
  MCTSPlayer pure_win_player(pure_win_eval, /*playouts=*/80,
                             /*eval_mode=*/true, false, 0, 0,
                             /*c_score=*/0.0f);
  EXPECT_EQ(pure_win_player.get_move(black_root).get_index(), kMoveA);

  // Verify root stats remain queryable after turn >= 20 (regression check for
  // upstream early-prune bug).
  game::GameState late_state(0.0f);
  for (int row = 2; row <= 4 && late_state.get_num_turns() < 22; ++row) {
    for (int col = 0; col < game::kBoardSize && late_state.get_num_turns() < 22;
         ++col) {
      const game::Action play(late_state.get_turn(), game::ActionType::kPlay,
                              row, col);
      ASSERT_TRUE(late_state.is_legal_action(play));
      late_state.move(play);
    }
  }
  ASSERT_EQ(late_state.get_num_turns(), 22);
  ASSERT_EQ(late_state.get_turn(), game::Color::kBlack);
  MCTSPlayer late_player(black_tie_eval, /*playouts=*/30, /*eval_mode=*/true,
                         false, 0, 0, /*c_score=*/0.25f);
  late_player.get_move(late_state);
  EXPECT_GT(late_player.get_wr(late_state), 0.7f);
}

TEST(GameTest, MctsCgtMiaiGoteTemperatureThreshold) {
  // Local game {+5 | -5} (10-pt miai gote, temperature T = 5.0): first stone
  // played on either miai point M1=(2,2) or M2=(6,6) settles the 10-pt fight.
  constexpr int kMiai1 = 2 * game::kBoardSize + 2;
  constexpr int kMiai2 = 6 * game::kBoardSize + 6;

  class MiaiGoteEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      const game::Color* board = state.get_board(0);
      float local_val = 0.0f;
      bool settled = false;
      if (board[kMiai1] == game::Color::kBlack ||
          board[kMiai2] == game::Color::kBlack) {
        local_val = 5.0f;
        settled = true;
      } else if (board[kMiai1] == game::Color::kWhite ||
                 board[kMiai2] == game::Color::kWhite) {
        local_val = -5.0f;
        settled = true;
      }
      std::vector<float> policy(game::kNumActions, 0.0f);
      if (!settled) {
        policy[kMiai1] = 1.0f / 3.0f;
        policy[kMiai2] = 1.0f / 3.0f;
        if (state.get_remaining_coupons() > 0) {
          policy[game::kCouponActionIndex] = 1.0f / 3.0f;
        }
      } else if (state.get_remaining_coupons() > 0) {
        policy[game::kCouponActionIndex] = 1.0f;
      } else {
        AssignNeutralBoardPolicy(state, &policy, kMiai1, kMiai2);
      }
      const float rem_score = local_val + RemainingCouponStackValue(state);
      return {policy, 0.0f, rem_score / game::kScoreScale};
    }
  };

  auto eval = std::make_shared<MiaiGoteEvaluator>();

  // Above temperature (T = 6.0 > 5.0, full descending stack): choose COUPON.
  const game::GameState hot_stack(0.0f, game::CouponConfig{6.0f, 0.5f, 12});
  MCTSPlayer hot_player(eval, /*playouts=*/250, /*eval_mode=*/true, false, 0, 0,
                        /*c_score=*/1.0f);
  EXPECT_EQ(hot_player.get_move(hot_stack).get_type(),
            game::ActionType::kCoupon);

  // Below temperature (T = 4.0 < 5.0, full descending stack): choose M1 or M2.
  const game::GameState cool_stack(0.0f, game::CouponConfig{4.0f, 0.5f, 8});
  MCTSPlayer cool_player(eval, /*playouts=*/250, /*eval_mode=*/true, false, 0,
                         0, /*c_score=*/1.0f);
  const game::Action cool_move = cool_player.get_move(cool_stack);
  EXPECT_TRUE(cool_move.get_index() == kMiai1 ||
              cool_move.get_index() == kMiai2);
}

TEST(GameTest, MctsCgtBlackSenteTemperatureThresholdForBothPlayers) {
  // 6-point Black sente at S=(3,3) with forced White answer at R=(3,4):
  // - If Black plays S and White answers R -> +6, Black keeps sente.
  // - If Black plays S and White tenukis -> Black plays R for +20.
  // - If White plays reverse-sente S first -> 0, Black to move.
  // Exact CGT game G = {{+20 | +6} | 0} has temperature T = 6.0 for BOTH
  // Black and White.
  constexpr int kSente = 3 * game::kBoardSize + 3;
  constexpr int kReply = 3 * game::kBoardSize + 4;

  class BlackSenteEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      const game::Color* board = state.get_board(0);
      const game::Color s_stone = board[kSente];
      const game::Color r_stone = board[kReply];

      std::vector<float> policy(game::kNumActions, 0.0f);
      float local_val = 3.0f;
      if (s_stone == game::Color::kEmpty) {
        // Local sente fight unsettled.
        policy[kSente] = 0.5f;
        if (state.get_remaining_coupons() > 0) {
          policy[game::kCouponActionIndex] = 0.5f;
        }
      } else if (s_stone == game::Color::kWhite) {
        // White played reverse sente: settled at 0.
        local_val = 0.0f;
        if (state.get_remaining_coupons() > 0) {
          policy[game::kCouponActionIndex] = 1.0f;
        } else {
          AssignNeutralBoardPolicy(state, &policy, kSente, kReply);
        }
      } else if (r_stone == game::Color::kWhite) {
        // Black played S, White answered R: settled at +6 in Black sente.
        local_val = 6.0f;
        if (state.get_remaining_coupons() > 0) {
          policy[game::kCouponActionIndex] = 1.0f;
        } else {
          AssignNeutralBoardPolicy(state, &policy, kSente, kReply);
        }
      } else if (r_stone == game::Color::kBlack) {
        // Black played S and followed up at R: +20 breakthrough.
        local_val = 20.0f;
        if (state.get_remaining_coupons() > 0) {
          policy[game::kCouponActionIndex] = 1.0f;
        } else {
          AssignNeutralBoardPolicy(state, &policy, kSente, kReply);
        }
      } else {
        // Black played S, R still open (White must answer R or suffer +20).
        local_val = 6.0f;
        policy[kReply] = 0.5f;
        if (state.get_remaining_coupons() > 0) {
          policy[game::kCouponActionIndex] = 0.5f;
        }
      }
      const float rem_score = local_val + RemainingCouponStackValue(state);
      return {policy, 0.0f, rem_score / game::kScoreScale};
    }
  };

  auto eval = std::make_shared<BlackSenteEvaluator>();

  // Black to move: T = 8.0 > 6.0 -> COUPON; T = 4.0 < 6.0 -> S=(3,3).
  const game::GameState black_hot(0.0f, game::CouponConfig{8.0f, 0.5f, 16});
  MCTSPlayer black_hot_player(eval, /*playouts=*/350, /*eval_mode=*/true, false,
                              0, 0, /*c_score=*/1.0f);
  EXPECT_EQ(black_hot_player.get_move(black_hot).get_type(),
            game::ActionType::kCoupon);

  const game::GameState black_cool(0.0f, game::CouponConfig{4.0f, 0.5f, 8});
  MCTSPlayer black_cool_player(eval, /*playouts=*/350, /*eval_mode=*/true,
                               false, 0, 0, /*c_score=*/1.0f);
  EXPECT_EQ(black_cool_player.get_move(black_cool).get_index(), kSente);

  // White to move (after neutral Black stone at (0,0)):
  // T = 8.0 > 6.0 -> COUPON; T = 4.0 < 6.0 -> reverse-sente S=(3,3).
  game::GameState white_hot(0.0f, game::CouponConfig{8.0f, 0.5f, 16});
  white_hot.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  MCTSPlayer white_hot_player(eval, /*playouts=*/350, /*eval_mode=*/true, false,
                              0, 0, /*c_score=*/1.0f);
  EXPECT_EQ(white_hot_player.get_move(white_hot).get_type(),
            game::ActionType::kCoupon);

  game::GameState white_cool(0.0f, game::CouponConfig{4.0f, 0.5f, 8});
  white_cool.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  MCTSPlayer white_cool_player(eval, /*playouts=*/350, /*eval_mode=*/true,
                               false, 0, 0, /*c_score=*/1.0f);
  EXPECT_EQ(white_cool_player.get_move(white_cool).get_index(), kSente);
}

TEST(GameTest, MctsScoreOnlyModeAndKomiCouponInvariance) {
  constexpr int kMoveA = 1 * game::kBoardSize + 1;
  constexpr int kMoveB = 7 * game::kBoardSize + 7;

  // Feature-only evaluator reading strictly from EncodeFeatures (never calling
  // get_komi or get_coupon_score_diff directly), with adversarial win values.
  class FeatureOnlyAdversarialEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      std::array<float, game::kInputChannels * game::kNumBoardPoints> buf{};
      EncodeFeatures(state, buf.data());
      constexpr std::size_t kArea =
          static_cast<std::size_t>(game::kNumBoardPoints);
      const bool cur_is_black = buf[4 * kArea] > 0.5f;
      const float* black_plane =
          cur_is_black ? buf.data() : (buf.data() + kArea);

      std::vector<float> policy(game::kNumActions, 0.0f);
      if (black_plane[kMoveA] > 0.5f) {
        AssignNeutralBoardPolicy(state, &policy, kMoveA, kMoveB);
        // Misleading +1 win, worse remaining score (-10).
        return {policy, 1.0f, -10.0f / game::kScoreScale};
      }
      if (black_plane[kMoveB] > 0.5f) {
        AssignNeutralBoardPolicy(state, &policy, kMoveA, kMoveB);
        // Misleading -1 win, better remaining score (+10).
        return {policy, -1.0f, 10.0f / game::kScoreScale};
      }
      policy[kMoveA] = 0.5f;
      policy[kMoveB] = 0.5f;
      return {policy, 0.0f, 0.0f};
    }
  };

  auto eval = std::make_shared<FeatureOnlyAdversarialEvaluator>();

  // 1. score_only ignores adversarial win_value even at extreme komi=100.
  const game::GameState base_state(/*komi=*/100.0f);
  MCTSPlayer base_player(eval, /*playouts=*/80, /*eval_mode=*/true, false, 0, 0,
                         /*c_score=*/0.0f, /*score_only=*/true);
  EXPECT_EQ(base_player.get_move(base_state).get_index(), kMoveB);
  const float base_score = base_player.get_score_mean(base_state);
  EXPECT_NEAR(base_score, 10.0f - 100.0f, 3.0f);

  // 2. Shifting both komi and coupon_score_diff by +12.5 leaves channel 8 and
  // reconstructed total_score strictly invariant.
  game::GameState shifted_state(/*komi=*/112.5f,
                                game::CouponConfig{12.5f, 0.5f, 1});
  shifted_state.move(
      game::Action(game::Color::kBlack, game::ActionType::kCoupon));
  shifted_state.move(
      game::Action(game::Color::kWhite, game::ActionType::kPass));
  MCTSPlayer shifted_player(eval, /*playouts=*/80, /*eval_mode=*/true, false, 0,
                            0, /*c_score=*/0.0f, /*score_only=*/true);
  EXPECT_EQ(shifted_player.get_move(shifted_state).get_index(), kMoveB);
  EXPECT_NEAR(shifted_player.get_score_mean(shifted_state), base_score, 1e-4f);
}

TEST(GameTest, MctsPreservesRootOnEarlierTurnTransposition) {
  // Reproduces a legal 6-move transposition where turn-0 search inserts a
  // cached node at turn 4, and the real game later reaches the identical board
  // position at turn 6. Pruning must never erase the active root.
  constexpr int kM0 = 3 * game::kBoardSize + 3;
  constexpr int kM1 = 4 * game::kBoardSize + 4;
  constexpr int kM2 = 5 * game::kBoardSize + 5;
  constexpr int kM3 = 6 * game::kBoardSize + 6;

  class ScriptedLineEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      std::vector<float> policy(game::kNumActions, 0.0f);
      const game::Color* board = state.get_board(0);
      if (board[kM0] == game::Color::kEmpty) {
        policy[kM0] = 1.0f;
      } else if (board[kM1] == game::Color::kEmpty) {
        policy[kM1] = 1.0f;
      } else if (board[kM2] == game::Color::kEmpty) {
        policy[kM2] = 1.0f;
      } else if (board[kM3] == game::Color::kEmpty) {
        policy[kM3] = 1.0f;
      } else {
        AssignNeutralBoardPolicy(state, &policy, kM0, kM1);
      }
      return {policy, 0.5f, 4.0f / game::kScoreScale};
    }
  };

  auto eval = std::make_shared<ScriptedLineEvaluator>();
  MCTSPlayer player(eval, /*playouts=*/12, /*eval_mode=*/true);

  // Turn 0 search expands depth 4: (3,3) -> (4,4) -> (5,5) -> (6,6).
  const game::GameState s0(0.0f);
  player.get_move(s0);

  // Reach the exact same board state at turn 6 via two passes.
  game::GameState s6(0.0f);
  s6.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  s6.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 4, 4));
  s6.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 3, 3));
  s6.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  s6.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 5, 5));
  s6.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 6, 6));
  ASSERT_EQ(s6.get_num_turns(), 6);

  EXPECT_NO_THROW({
    const game::Action act = player.get_move(s6);
    EXPECT_TRUE(s6.is_legal_action(act));
  });
  EXPECT_NEAR(player.get_wr(s6), 0.75f, 1e-4f);
  EXPECT_NEAR(player.get_score_mean(s6), 4.0f, 1e-4f);
}

TEST(GameTest, MctsHandlesNonFinitePolicyAndRejectsNonFiniteValues) {
  class ConfigurableEvaluator : public Evaluator {
   public:
    ConfigurableEvaluator(std::vector<float> policy, float val, float score)
        : policy_(std::move(policy)), val_(val), score_(score) {}

    Evaluation Evaluate(const game::GameState& /*state*/) override {
      return {policy_, val_, score_};
    }

   private:
    std::vector<float> policy_;
    float val_;
    float score_;
  };

  const game::GameState root(0.0f);
  constexpr float kInf = std::numeric_limits<float>::infinity();
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

  // +Inf and NaN policy slots are zeroed so valid finite legal prior (index 10)
  // wins cleanly even with playouts == 1 (0-visit prior tie-break).
  std::vector<float> mixed_policy(game::kNumActions, 0.0f);
  mixed_policy[0] = kInf;
  mixed_policy[1] = kNan;
  mixed_policy[10] = 0.7f;
  MCTSPlayer mixed_player(
      std::make_shared<ConfigurableEvaluator>(mixed_policy, 0.2f, 0.1f),
      /*playouts=*/1, /*eval_mode=*/true);
  EXPECT_EQ(mixed_player.get_move(root).get_index(), 10);

  // All non-finite legal policy falls back safely to uniform without NaN crash.
  const std::vector<float> bad_policy(game::kNumActions, kInf);
  MCTSPlayer fallback_player(
      std::make_shared<ConfigurableEvaluator>(bad_policy, 0.0f, 0.0f),
      /*playouts=*/10, /*eval_mode=*/true);
  EXPECT_TRUE(root.is_legal_action(fallback_player.get_move(root)));

  // Non-finite win_value or score_mean must throw std::invalid_argument.
  const std::vector<float> ok_policy(game::kNumActions, 1.0f);
  MCTSPlayer nan_win(
      std::make_shared<ConfigurableEvaluator>(ok_policy, kNan, 0.0f),
      /*playouts=*/5, /*eval_mode=*/true);
  EXPECT_THROW(nan_win.get_move(root), std::invalid_argument);

  MCTSPlayer inf_score(
      std::make_shared<ConfigurableEvaluator>(ok_policy, 0.0f, kInf),
      /*playouts=*/5, /*eval_mode=*/true);
  EXPECT_THROW(inf_score.get_move(root), std::invalid_argument);
}

TEST(GameTest, MatchWritesEnvGoSgfHeaderCouponsCommentsAndExactScore) {
  class CouponThenPassEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      std::vector<float> policy(game::kNumActions, 0.0f);
      if (state.get_remaining_coupons() > 0) {
        policy[game::kCouponActionIndex] = 1.0f;
      } else {
        policy[game::kPassActionIndex] = 1.0f;
      }
      return {policy, 0.0f, 0.0f};
    }
  };

  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() /
      ("roost_match_test_" + std::to_string(stamp));
  std::filesystem::create_directories(tmp_dir);

  auto eval = std::make_shared<CouponThenPassEvaluator>();
  auto black = std::make_shared<MCTSPlayer>(eval, /*playouts=*/10,
                                            /*eval_mode=*/true);
  auto white = std::make_shared<MCTSPlayer>(eval, /*playouts=*/10,
                                            /*eval_mode=*/true);

  MatchConfig cfg;
  cfg.komi = 5.5f;
  cfg.coupon_config = game::CouponConfig{6.0f, 0.5f, 4};
  cfg.resign_enabled = false;
  cfg.output_dir = tmp_dir.string();

  Match match(black, white, cfg);
  // Coupons taken alternately: +6.0 - 5.5 + 5.0 - 4.5 = +1.0; komi = 5.5
  // -> exact score = 1.0 - 5.5 = -4.5 (White wins by 4.5).
  const float score = match.run(7);
  EXPECT_NEAR(score, -4.5f, 1e-4f);

  std::ifstream sgf_in(tmp_dir / "7.sgf");
  ASSERT_TRUE(sgf_in.is_open());
  std::ostringstream buffer;
  buffer << sgf_in.rdbuf();
  const std::string sgf = buffer.str();
  std::filesystem::remove_all(tmp_dir);

  EXPECT_NE(sgf.find("SZ[9]KM[5.5]CT[6]CD[0.5]CN[4]"), std::string::npos);
  EXPECT_NE(sgf.find(";B[zz]C["), std::string::npos);
  EXPECT_NE(sgf.find(";W[zz]C["), std::string::npos);
  EXPECT_NE(sgf.find(";B[]C["), std::string::npos);
  EXPECT_NE(sgf.find(";W[]C["), std::string::npos);
  EXPECT_NE(sgf.find("RE[W+4.5])"), std::string::npos);
}

TEST(GameTest, MatchResignationTurnBugFixedAndExactDrawFormatting) {
  class FixedMovePlayer : public AbstractPlayer {
   public:
    FixedMovePlayer(float reported_wr, bool pass_immediately)
        : reported_wr_(reported_wr), pass_immediately_(pass_immediately) {}

    game::Action get_move(game::GameState state,
                          std::string* playout_log) override {
      if (playout_log != nullptr) {
        playout_log->clear();
      }
      if (pass_immediately_) {
        return {state.get_turn(), game::ActionType::kPass};
      }
      for (const int idx : *state.get_legal_action_indexes()) {
        if (idx < game::kNumBoardPoints) {
          return {state.get_turn(), idx};
        }
      }
      return {state.get_turn(), game::ActionType::kPass};
    }

    game::Action get_move(game::GameState state) override {
      return get_move(std::move(state), nullptr);
    }

    float get_wr(game::GameState /*state*/) override { return reported_wr_; }

   private:
    float reported_wr_;
    bool pass_immediately_;
  };

  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() /
      ("roost_match_resign_" + std::to_string(stamp));
  std::filesystem::create_directories(tmp_dir);

  // 1. Exact draw (komi 0.0, empty board pass-pass) must format as RE[0].
  MatchConfig draw_cfg;
  draw_cfg.komi = 0.0f;
  draw_cfg.resign_enabled = false;
  draw_cfg.output_dir = tmp_dir.string();
  Match draw_match(std::make_shared<FixedMovePlayer>(0.5f, true),
                   std::make_shared<FixedMovePlayer>(0.5f, true), draw_cfg);
  EXPECT_NEAR(draw_match.run(1), 0.0f, 1e-4f);
  {
    const std::ifstream sgf_in(tmp_dir / "1.sgf");
    std::ostringstream buf;
    buf << sgf_in.rdbuf();
    EXPECT_NE(buf.str().find("RE[0])"), std::string::npos);
  }

  // 2. Black resignation even with negative komi (-7.5f) must return < 0 and
  // write RE[W+R] (White wins by resignation).
  MatchConfig black_resign_cfg;
  black_resign_cfg.komi = -7.5f;
  black_resign_cfg.resign_enabled = true;
  black_resign_cfg.no_resign_pct = 0.0f;
  black_resign_cfg.output_dir = tmp_dir.string();
  Match black_resign_match(std::make_shared<FixedMovePlayer>(0.01f, false),
                           std::make_shared<FixedMovePlayer>(0.01f, false),
                           black_resign_cfg);
  EXPECT_LT(black_resign_match.run(2), 0.0f);
  {
    const std::ifstream sgf_in(tmp_dir / "2.sgf");
    std::ostringstream buf;
    buf << sgf_in.rdbuf();
    EXPECT_NE(buf.str().find("RE[W+R])"), std::string::npos);
  }

  // 3. White resignation even with positive komi (+7.5f) must return > 0 and
  // write RE[B+R] (Black wins by resignation).
  MatchConfig white_resign_cfg;
  white_resign_cfg.komi = 7.5f;
  white_resign_cfg.resign_enabled = true;
  white_resign_cfg.no_resign_pct = 0.0f;
  white_resign_cfg.output_dir = tmp_dir.string();
  Match white_resign_match(std::make_shared<FixedMovePlayer>(0.99f, false),
                           std::make_shared<FixedMovePlayer>(0.99f, false),
                           white_resign_cfg);
  EXPECT_GT(white_resign_match.run(3), 0.0f);
  {
    const std::ifstream sgf_in(tmp_dir / "3.sgf");
    std::ostringstream buf;
    buf << sgf_in.rdbuf();
    EXPECT_NE(buf.str().find("RE[B+R])"), std::string::npos);
  }
  std::filesystem::remove_all(tmp_dir);
}

TEST(GameTest, MatchRandomizedEnvironmentStaysWithinConfiguredBounds) {
  auto extract_tag = [](const std::string& sgf,
                        const std::string& tag) -> std::string {
    const std::string prefix = tag + "[";
    const std::size_t pos = sgf.find(prefix);
    if (pos == std::string::npos) {
      return {};
    }
    const std::size_t start = pos + prefix.size();
    const std::size_t end = sgf.find(']', start);
    if (end == std::string::npos) {
      return {};
    }
    return sgf.substr(start, end - start);
  };

  // Impossible step range [2.1, 2.4] with step 0.5 must be rejected.
  MatchConfig impossible_cfg;
  impossible_cfg.randomize_environment = true;
  impossible_cfg.min_top_coupon = 2.1f;
  impossible_cfg.max_top_coupon = 2.4f;
  impossible_cfg.coupon_step = 0.5f;
  impossible_cfg.empty_stack_prob = 0.0f;
  EXPECT_THROW(Match(std::make_shared<RandomPlayer>(),
                     std::make_shared<RandomPlayer>(), impossible_cfg),
               std::invalid_argument);

  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() /
      ("roost_match_rand_" + std::to_string(stamp));
  std::filesystem::create_directories(tmp_dir);

  MatchConfig cfg;
  cfg.randomize_environment = true;
  cfg.min_komi = -4.5f;
  cfg.max_komi = 4.5f;
  cfg.min_top_coupon = 2.0f;
  cfg.max_top_coupon = 6.0f;
  cfg.coupon_step = 0.5f;
  cfg.empty_stack_prob = 0.0f;
  cfg.resign_enabled = false;
  cfg.output_dir = tmp_dir.string();

  Match match(std::make_shared<RandomPlayer>(),
              std::make_shared<RandomPlayer>(), cfg);
  for (int i = 0; i < 4; ++i) {
    match.run(i);
    const std::ifstream sgf_in(tmp_dir / (std::to_string(i) + ".sgf"));
    ASSERT_TRUE(sgf_in.is_open());
    std::ostringstream buf;
    buf << sgf_in.rdbuf();
    const std::string sgf = buf.str();

    const float km = std::stof(extract_tag(sgf, "KM"));
    const float ct = std::stof(extract_tag(sgf, "CT"));
    const float cd = std::stof(extract_tag(sgf, "CD"));
    const int cn = std::stoi(extract_tag(sgf, "CN"));
    EXPECT_GE(km, -4.5f);
    EXPECT_LE(km, 4.5f);
    EXPECT_GE(ct, 2.0f);
    EXPECT_LE(ct, 6.0f);
    EXPECT_FLOAT_EQ(cd, 0.5f);
    EXPECT_GE(cn, 4);
    EXPECT_LE(cn, 12);
    EXPECT_NEAR(ct, static_cast<float>(cn) * cd, 1e-4f);
    EXPECT_EQ(sgf.find("+R]"), std::string::npos);
  }
  std::filesystem::remove_all(tmp_dir);
}

TEST(GameTest, GtpHandlesEnvGoCommandsCouponsEvalStateAndFinalScore) {
  class CouponThenPassEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      std::vector<float> policy(game::kNumActions, 0.0f);
      if (state.get_remaining_coupons() > 0) {
        policy[game::kCouponActionIndex] = 1.0f;
        return {policy, 0.5f, 3.0f / game::kScoreScale};
      }
      policy[game::kPassActionIndex] = 1.0f;
      return {policy, -1.0f, 0.0f};
    }
  };

  auto eval = std::make_shared<CouponThenPassEvaluator>();
  auto engine = std::make_shared<MCTSPlayer>(eval, /*playouts=*/10,
                                             /*eval_mode=*/true);
  GTP gtp(engine);

  std::istringstream in(
      "protocol_version\n"
      "name\n"
      "known_command set_coupons\n"
      "known_command nonexistent_cmd\n"
      "boardsize 19\n"
      "boardsize 9\n"
      "komi 5.5\n"
      "set_coupons 6.0 0.5 4\n"
      "show_coupons\n"
      "play b pass\n"
      "10 play b coupon\n"
      "show_coupons\n"
      "genmove b\n"
      "genmove w\n"
      "show_coupons\n"
      "eval_state\n"
      "show_coupons\n"
      "genmove b\n"
      "genmove w\n"
      "genmove b\n"
      "genmove w\n"
      "final_score\n"
      "clear_board\n"
      "komi 0\n"
      "set_coupons 0 0.5 0\n"
      "play b pass\n"
      "play w pass\n"
      "final_score\n"
      "clear_board # reset with comment\n"
      "play b pass\n"
      "set_coupons 6.0 0.5 4\n"
      "list_commands\n"
      "kgs-chat game user wr\n"
      "clear_board\n"
      "komi -7.5\n"
      "play b resign\n"
      "final_score\n"
      "unknown_cmd\n"
      "quit\n");
  std::ostringstream out;
  std::ostringstream err;
  gtp.run(in, out, err);

  const std::string output = out.str();
  // Parse double-newline-separated GTP responses in order.
  std::vector<std::string> responses;
  std::size_t start = 0;
  while (start < output.size()) {
    const std::size_t pos = output.find("\n\n", start);
    if (pos == std::string::npos) {
      break;
    }
    responses.push_back(output.substr(start, pos - start));
    start = pos + 2;
  }

  ASSERT_EQ(responses.size(), 39U);
  EXPECT_EQ(responses[0], "= 2");
  EXPECT_EQ(responses[1], "= Roost-EnvGo");
  EXPECT_EQ(responses[2], "= true");
  EXPECT_EQ(responses[3], "= false");
  EXPECT_EQ(responses[4], "? unacceptable size");
  EXPECT_EQ(responses[5], "=");
  EXPECT_EQ(responses[6], "=");
  EXPECT_EQ(responses[7], "=");
  EXPECT_EQ(responses[8], "= top 6 step 0.5 remaining 4 diff 0");
  // PASS is illegal while positive coupons remain.
  EXPECT_EQ(responses[9], "? illegal move");
  // Command ID 10 echoed on play b coupon.
  EXPECT_EQ(responses[10], "=10");
  EXPECT_EQ(responses[11], "= top 5.5 step 0.5 remaining 3 diff 6");
  // Wrong color to move (White's turn).
  EXPECT_EQ(responses[12], "? wrong color to move");
  EXPECT_EQ(responses[13], "= COUPON");
  EXPECT_EQ(responses[14], "= top 5 step 0.5 remaining 2 diff 0.5");
  // eval_state reports winrate, score_mean, and best_move without mutating.
  EXPECT_NE(responses[15].find("= winrate "), std::string::npos);
  EXPECT_NE(responses[15].find(" score_mean "), std::string::npos);
  EXPECT_NE(responses[15].find(" best_move COUPON"), std::string::npos);
  EXPECT_EQ(responses[16], "= top 5 step 0.5 remaining 2 diff 0.5");
  // Finish remaining 2 coupons + 2 passes -> +6 - 5.5 + 5 - 4.5 - 5.5 = -4.5.
  EXPECT_EQ(responses[17], "= COUPON");
  EXPECT_EQ(responses[18], "= COUPON");
  EXPECT_EQ(responses[19], "= PASS");
  EXPECT_EQ(responses[20], "= PASS");
  EXPECT_EQ(responses[21], "= W+4.5");
  // Exact draw at komi 0 -> final_score = 0.
  EXPECT_EQ(responses[27], "= 0");
  // Comment-stripped clear_board + incompatible set_coupons after PASS.
  EXPECT_EQ(responses[28], "=");
  EXPECT_EQ(responses[29], "=");
  EXPECT_EQ(responses[30],
            "? cannot apply coupon stack to incompatible move history");
  EXPECT_NE(responses[31].find("set_coupons"), std::string::npos);
  EXPECT_NE(responses[31].find("eval_state"), std::string::npos);
  EXPECT_NE(responses[32].find("score_mean"), std::string::npos);
  // Black resignation even with negative komi -> final_score = W+R.
  EXPECT_EQ(responses[36], "= W+R");
  EXPECT_EQ(responses[37], "? unknown command");
  EXPECT_EQ(responses[38], "=");
}

TEST(GameTest, GtpShowboardUpdatesLiveWithStonesAndCouponStack) {
  class ScriptedBoardEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      std::vector<float> policy(game::kNumActions, 0.0f);
      if (state.get_remaining_coupons() > 0) {
        policy[game::kCouponActionIndex] = 1.0f;
      } else {
        policy[game::kPassActionIndex] = 1.0f;
      }
      return {policy, 0.25f, 2.5f / game::kScoreScale};
    }
  };

  auto eval = std::make_shared<ScriptedBoardEvaluator>();
  auto engine = std::make_shared<MCTSPlayer>(eval, /*playouts=*/8,
                                             /*eval_mode=*/true);
  GTP gtp(engine);

  std::istringstream in(
      "known_command showboard\n"
      "komi 5.5\n"
      "set_coupons 6.0 0.5 4\n"
      "42 showboard\n"
      "play b e5\n"
      "showboard\n"
      "genmove w\n"
      "showboard\n"
      "play b j5\n"
      "showboard\n"
      "showboard extra_arg\n"
      "play w resign\n"
      "showboard\n"
      "clear_board\n"
      "showboard\n"
      "quit\n");
  std::ostringstream out;
  std::ostringstream err;
  gtp.run(in, out, err);

  const std::string output = out.str();
  std::vector<std::string> responses;
  std::size_t start = 0;
  while (start < output.size()) {
    const std::size_t pos = output.find("\n\n", start);
    if (pos == std::string::npos) {
      break;
    }
    responses.push_back(output.substr(start, pos - start));
    start = pos + 2;
  }

  ASSERT_EQ(responses.size(), 16U);
  EXPECT_EQ(responses[0], "= true");

  // Initial board with numeric GTP id, aligned pipe columns, and 4 coupons.
  EXPECT_EQ(responses[3].rfind("=42 \n    A B C D E F G H J    |", 0), 0U);
  EXPECT_NE(responses[3].find("Coupons:   4 left (step 0.5)"),
            std::string::npos);
  EXPECT_NE(responses[3].find("Stack:     [6] 5.5 5 4.5"), std::string::npos);
  EXPECT_NE(responses[3].find("PASS:      disabled"), std::string::npos);
  {
    std::istringstream lines(responses[3]);
    std::string line;
    std::getline(lines, line);  // "=42 "
    std::getline(lines, line);  // header
    const std::size_t header_pipe = line.find('|');
    ASSERT_NE(header_pipe, std::string::npos);
    for (int row = 0; row < game::kBoardSize; ++row) {
      ASSERT_TRUE(std::getline(lines, line));
      EXPECT_EQ(line.find('|'), header_pipe);
    }
  }

  // After Black plays E5: stone highlighted as (X) and White to move.
  EXPECT_NE(responses[5].find("(X)"), std::string::npos);
  EXPECT_NE(responses[5].find("Turn:      White (O)"), std::string::npos);
  EXPECT_NE(responses[5].find("Last move: B E5"), std::string::npos);

  // After White genmove COUPON: stack decremented to [5.5] 5 4.5, diff W +6,
  // eval stats populated live.
  EXPECT_EQ(responses[6], "= COUPON");
  EXPECT_NE(responses[7].find("Coupons:   3 left (step 0.5)"),
            std::string::npos);
  EXPECT_NE(responses[7].find("Stack:     [5.5] 5 4.5"), std::string::npos);
  EXPECT_NE(responses[7].find("Diff:      W +6"), std::string::npos);
  EXPECT_NE(responses[7].find("Last move: W COUPON"), std::string::npos);
  EXPECT_NE(responses[7].find("Eval:      B "), std::string::npos);

  // After manual play B J5: stale eval cleared and right-edge (X) keeps pipe
  // aligned across all rows.
  EXPECT_NE(responses[9].find("Last move: B J5"), std::string::npos);
  EXPECT_NE(responses[9].find("(X) 5 |"), std::string::npos);
  EXPECT_NE(responses[9].find("Eval:      (run eval_state or genmove)"),
            std::string::npos);
  {
    std::istringstream lines(responses[9]);
    std::string line;
    std::getline(lines, line);  // "= "
    std::getline(lines, line);  // header
    const std::size_t header_pipe = line.find('|');
    ASSERT_NE(header_pipe, std::string::npos);
    for (int row = 0; row < game::kBoardSize; ++row) {
      ASSERT_TRUE(std::getline(lines, line));
      EXPECT_EQ(line.find('|'), header_pipe);
    }
  }

  // Extra argument rejected cleanly.
  EXPECT_EQ(responses[10], "? showboard takes no arguments");

  // After White resigns: game over and PASS marked n/a.
  EXPECT_NE(responses[12].find("Turn:      Game Over (B+R)"),
            std::string::npos);
  EXPECT_NE(responses[12].find("PASS:      n/a (game over)"),
            std::string::npos);

  // After clear_board: board and stack reset cleanly.
  EXPECT_NE(responses[14].find(" 5  . . . . + . . . .  5 |"),
            std::string::npos);
  EXPECT_NE(responses[14].find("Coupons:   4 left (step 0.5)"),
            std::string::npos);
  EXPECT_NE(responses[14].find("Diff:      0 (even)"), std::string::npos);
  EXPECT_NE(responses[14].find("Last move: none"), std::string::npos);
}

TEST(GameTest, MctsRawNnFpuEscapesHighPriorTerminalBlunder) {
  // Reproduces the pass-collapse failure mode: Black has 1 stone on the board,
  // so White passing allows Black to pass immediately for +81 Chinese area
  // (terminal loss for White). Even when PASS has 43% prior (60x a board move)
  // and even when the parent NN value is already pessimistic, raw-NN FPU +
  // min-utility floor must abandon PASS quickly instead of locking into it.
  class HighPassPriorEvaluator : public Evaluator {
   public:
    explicit HighPassPriorEvaluator(float raw_win) : raw_win_(raw_win) {}

    Evaluation Evaluate(const game::GameState& /*state*/) override {
      std::vector<float> policy(game::kNumActions, 1.0f);
      policy[game::kPassActionIndex] = 60.0f;
      return {policy, raw_win_, 0.0f};
    }

   private:
    float raw_win_;
  };

  game::GameState after_b_e5(/*komi=*/7.5f);
  after_b_e5.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 4, 4));

  for (const float raw_win : {0.0f, 0.95f}) {
    auto eval = std::make_shared<HighPassPriorEvaluator>(raw_win);
    for (const int playouts : {24, 140}) {
      MCTSPlayer white_player(eval, playouts, /*eval_mode=*/true);
      const game::Action move = white_player.get_move(after_b_e5);
      EXPECT_EQ(move.get_type(), game::ActionType::kPlay)
          << "raw_win=" << raw_win << " playouts=" << playouts;
    }
  }
}

TEST(GameTest, MctsMinPassStonesGuardsEarlyPassAndReenablesLater) {
  class PassBiasedEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& /*state*/) override {
      std::vector<float> policy(game::kNumActions,
                                0.01f / static_cast<float>(game::kNumActions));
      policy[game::kPassActionIndex] = 0.99f;
      return {policy, 0.0f, 0.0f};
    }
  };

  auto eval = std::make_shared<PassBiasedEvaluator>();

  // Invalid thresholds must be rejected.
  EXPECT_THROW(MCTSPlayer(eval, 10, true, false, 0, 0,
                          kDefaultScoreUtilityWeight, false, -1),
               std::invalid_argument);
  EXPECT_THROW(
      MCTSPlayer(eval, 10, true, false, 0, 0, kDefaultScoreUtilityWeight, false,
                 game::kNumBoardPoints + 1),
      std::invalid_argument);

  // Below threshold (1 stone < 4): PASS is masked from search and logs.
  game::GameState sparse(/*komi=*/7.5f);
  sparse.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 4, 4));
  MCTSPlayer guarded(eval, /*playouts=*/30, /*eval_mode=*/true, false, 0, 0,
                     kDefaultScoreUtilityWeight, false, /*min_pass_stones=*/4);
  std::string sparse_log;
  const game::Action sparse_move = guarded.get_move(sparse, &sparse_log);
  EXPECT_EQ(sparse_move.get_type(), game::ActionType::kPlay);
  EXPECT_EQ(sparse_log.find("81 "), std::string::npos);

  // At threshold (4 stones >= 4): PASS is re-enabled and chosen.
  game::GameState populated = sparse;
  populated.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 2, 2));
  populated.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 6, 6));
  populated.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 2, 6));
  guarded.reset();
  std::string populated_log;
  const game::Action populated_move =
      guarded.get_move(populated, &populated_log);
  EXPECT_EQ(populated_move.get_type(), game::ActionType::kPass);
  EXPECT_NE(populated_log.find("81 "), std::string::npos);
}

TEST(GameTest, MctsSeesOpponentGameEndingPassBeforeVisitingIt) {
  // Reproduces the self-play collapse: the side to move (Black) believes it is
  // winning (NN says +0.9) and strongly prefers PASS, but if Black passes,
  // White can pass too and win on komi. White's PASS prior is tiny, so with
  // FPU alone White's game-ending pass is never explored inside Black's pass
  // subtree and Black passes into a loss. Exact terminal valuation of the
  // game-ending pass must expose the blunder.
  class OverconfidentBlackPassEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      std::vector<float> policy(game::kNumActions, 1.0f);
      policy[game::kPassActionIndex] =
          state.get_turn() == game::Color::kBlack ? 50.0f : 1e-4f;
      return {policy, 0.9f, 0.05f};
    }
  };

  // No coupons, so PASS is legal. Board area is neutral (both colors reach
  // every empty point), so a double pass scores -komi: White wins.
  game::GameState state(/*komi=*/7.5f);
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 4, 4));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 2, 2));
  ASSERT_EQ(state.get_turn(), game::Color::kBlack);
  ASSERT_EQ(state.get_passes(), 0);

  auto eval = std::make_shared<OverconfidentBlackPassEvaluator>();
  for (const int playouts : {40, 200}) {
    MCTSPlayer black_player(eval, playouts, /*eval_mode=*/true);
    const game::Action move = black_player.get_move(state);
    EXPECT_EQ(move.get_type(), game::ActionType::kPlay)
        << "playouts=" << playouts;
  }

  // Symmetric check: once White has passed, Black's own game-ending pass is
  // valued exactly, so Black does not pass into a terminal loss either.
  game::GameState after_white_pass(/*komi=*/7.5f);
  after_white_pass.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 4, 4));
  after_white_pass.move(
      game::Action(game::Color::kWhite, game::ActionType::kPass));
  ASSERT_EQ(after_white_pass.get_passes(), 1);
  // Black's lone stone owns the whole board (+81 - 7.5): passing wins.
  MCTSPlayer winner(eval, /*playouts=*/40, /*eval_mode=*/true);
  EXPECT_EQ(winner.get_move(after_white_pass).get_type(),
            game::ActionType::kPass);

  // Same position at komi 90 (+81 - 90 = -9): passing now loses, so Black
  // must keep playing despite its overwhelming PASS prior.
  game::GameState losing_pass(/*komi=*/90.0f);
  losing_pass.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 4, 4));
  losing_pass.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  MCTSPlayer loser(eval, /*playouts=*/40, /*eval_mode=*/true);
  EXPECT_EQ(loser.get_move(losing_pass).get_type(), game::ActionType::kPlay);
}

TEST(GameTest, MctsDynamicScoreUtilityKeepsGradientInDecidedGames) {
  // Black is lost by ~40 points (win value saturated at -1, static tanh score
  // term nearly flat). One move (C3) gains 3 points; a decoy (G7) has a 10x
  // prior but gains nothing. Without the root-centered dynamic score utility
  // the prior wins; with it the search must find and prefer C3.
  class DecidedGameEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      std::vector<float> policy(game::kNumActions, 1.0f);
      policy[6 * game::kBoardSize + 6] = 10.0f;
      const game::Color* board = state.get_board(0);
      const bool has_c3 =
          board[2 * game::kBoardSize + 2] == game::Color::kBlack;
      const float remaining = -2.0f + (has_c3 ? 0.15f : 0.0f);
      return {policy, -1.0f, remaining};
    }
  };
  auto eval = std::make_shared<DecidedGameEvaluator>();
  const game::GameState empty(/*komi=*/0.0f);

  EXPECT_THROW(MCTSPlayer(eval, 10, true, false, 0, 0,
                          kDefaultScoreUtilityWeight, false, 0, -0.1f),
               std::invalid_argument);

  MCTSPlayer dynamic_player(eval, /*playouts=*/400, /*eval_mode=*/true, false,
                            0, 0, kDefaultScoreUtilityWeight, false, 0,
                            kDefaultDynamicScoreUtilityWeight);
  std::string log;
  const game::Action move = dynamic_player.get_move(empty, &log);
  EXPECT_EQ(move.get_type(), game::ActionType::kPlay);
  EXPECT_EQ(move.get_x(), 2);
  EXPECT_EQ(move.get_y(), 2);

  // Control: static-only utility is too flat at -40 and follows the decoy.
  MCTSPlayer static_player(eval, /*playouts=*/400, /*eval_mode=*/true, false, 0,
                           0, kDefaultScoreUtilityWeight, false, 0, 0.0f);
  const game::Action static_move = static_player.get_move(empty);
  EXPECT_FALSE(static_move.get_x() == 2 && static_move.get_y() == 2);
}

TEST(GameTest, MctsRootFpuBreaksTurnOscillationPassLockout) {
  // Reproduces the Gen 3 pcr_small lockout: Black is far ahead on komi
  // (win saturated at +1), PASS has a 4.5x prior over board moves, and the
  // young net's score estimate jumps +12 pts upward whenever the turn flips to
  // White. Anchoring FPU to max(raw NN, running mean) lets a 20-playout search
  // escape PASS and explore board siblings, and lets a deeper search choose
  // the genuinely superior board move (E5) over PASS.
  constexpr int kCenter = 4 * game::kBoardSize + 4;
  class TurnOscillationPassEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      std::vector<float> policy(game::kNumActions, 1.0f);
      policy[kCenter] = 1.2f;
      policy[game::kPassActionIndex] = 4.5f;
      const game::Color* board = state.get_board(0);
      const bool has_center = board[kCenter] == game::Color::kBlack;
      const float base =
          (state.get_turn() == game::Color::kWhite) ? -8.0f : -20.0f;
      const float remaining_pts = base + (has_center ? 10.0f : 0.0f);
      return {policy, 1.0f, remaining_pts / game::kScoreScale};
    }
  };

  auto eval = std::make_shared<TurnOscillationPassEvaluator>();
  game::GameState state(/*komi=*/-40.0f);
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 2, 2));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 6, 6));
  ASSERT_EQ(state.get_turn(), game::Color::kBlack);

  // At pcr_small (20 playouts, no Dirichlet noise), PASS must not capture all
  // visits; sibling board moves must be explored.
  MCTSPlayer small_player(eval, /*playouts=*/20, /*eval_mode=*/true, false, 0,
                          0, kDefaultScoreUtilityWeight, false, 0,
                          kDefaultDynamicScoreUtilityWeight);
  std::string small_log;
  small_player.get_move(state, &small_log);
  const std::size_t open = small_log.find("C[");
  const std::size_t close = small_log.find(']', open);
  ASSERT_NE(open, std::string::npos);
  ASSERT_NE(close, std::string::npos);
  const std::string body = small_log.substr(open + 2, close - open - 2);
  int pass_visits = 0;
  int board_visits = 0;
  std::istringstream ss(body);
  std::string token;
  while (std::getline(ss, token, ',')) {
    if (token.empty()) {
      continue;
    }
    int idx = -1;
    int count = 0;
    std::istringstream pair_ss(token);
    ASSERT_TRUE(pair_ss >> idx >> count);
    if (idx == game::kPassActionIndex) {
      pass_visits += count;
    } else if (idx < game::kNumBoardPoints) {
      board_visits += count;
    }
  }
  EXPECT_GT(board_visits, 0) << "log=" << small_log;
  EXPECT_LT(pass_visits, 19) << "log=" << small_log;

  // With enough playouts to sample E5, the superior board move beats PASS.
  MCTSPlayer larger_player(eval, /*playouts=*/300, /*eval_mode=*/true, false, 0,
                           0, kDefaultScoreUtilityWeight, false, 0,
                           kDefaultDynamicScoreUtilityWeight);
  const game::Action move = larger_player.get_move(state);
  EXPECT_EQ(move.get_type(), game::ActionType::kPlay);
  EXPECT_EQ(move.get_index(), kCenter);
}

TEST(GameTest, MultiChainCaptureNoKo) {
  auto zobrist = std::make_shared<Zobrist>(game::kNumBoardPoints * 2 + 1);
  game::GameState state(7.5f, zobrist);

  // Surround two separate 1-stone White chains at (0, 0) and (0, 2) with a
  // single shared liberty at (0, 1).
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 0));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 0));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 2));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 2));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 3));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 1));

  const game::Color* board = state.get_board(0);
  EXPECT_EQ(board[0], game::Color::kEmpty);
  EXPECT_EQ(board[1], game::Color::kBlack);
  EXPECT_EQ(board[2], game::Color::kEmpty);
  EXPECT_EQ(state.get_ko_point(), std::pair(-1, -1));

  // Build the exact same board directly without captures to verify Zobrist XOR.
  game::GameState direct(7.5f, zobrist);
  direct.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 0));
  direct.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  direct.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 2));
  direct.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  direct.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 3));
  direct.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  direct.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 1));
  EXPECT_EQ(state, direct);
  EXPECT_EQ(state.hash(), direct.hash());

  // Capturing a 2-stone chain {(0, 0), (1, 0)} and a 1-stone chain {(0, 2)} in
  // one move sets no ko and leaves (0, 0) immediately legal for White.
  game::GameState two_chains(7.5f);
  two_chains.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 1));
  two_chains.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 0));
  two_chains.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 2, 0));
  two_chains.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 0));
  two_chains.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 2));
  two_chains.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 2));
  two_chains.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 3));
  two_chains.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  two_chains.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 1));
  EXPECT_EQ(two_chains.get_board(0)[0], game::Color::kEmpty);
  EXPECT_EQ(two_chains.get_board(0)[game::kBoardSize], game::Color::kEmpty);
  EXPECT_EQ(two_chains.get_board(0)[2], game::Color::kEmpty);
  EXPECT_EQ(two_chains.get_ko_point(), std::pair(-1, -1));
  EXPECT_TRUE(two_chains.is_legal_action(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 0)));
}

TEST(GameTest, MultiChainRecaptureNoKo) {
  auto zobrist = std::make_shared<Zobrist>(game::kNumBoardPoints * 2 + 1);
  game::GameState state(7.5f, zobrist);

  // Set up a simple ko at (0, 1) where Black at (0, 0) captures White (0, 1).
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 2));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 1));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 0));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 1));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  ASSERT_EQ(state.get_ko_point(), std::pair(0, 1));
  ASSERT_FALSE(state.is_legal_action(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 1)));

  // White lifts ko and puts a second 2-stone Black chain {(0, 2), (0, 3)} in
  // atari at (0, 1) alongside Black (0, 0).
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 2));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 3));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 3));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 8, 0));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 4));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 7, 0));

  // White recaptures at (0, 1), removing both Black chains {(0, 0)} and
  // {(0, 2), (0, 3)}.
  const game::Action recapture(game::Color::kWhite, game::ActionType::kPlay, 0,
                               1);
  ASSERT_TRUE(state.is_legal_action(recapture));
  state.move(recapture);

  const game::Color* board = state.get_board(0);
  EXPECT_EQ(board[0], game::Color::kEmpty);
  EXPECT_EQ(board[1], game::Color::kWhite);
  EXPECT_EQ(board[2], game::Color::kEmpty);
  EXPECT_EQ(board[3], game::Color::kEmpty);
  EXPECT_EQ(state.get_ko_point(), std::pair(-1, -1));
  EXPECT_TRUE(state.is_legal_action(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 2)));
  EXPECT_TRUE(state.is_legal_action(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 3)));
  EXPECT_FALSE(state.is_legal_action(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0)));

  // Verify Zobrist hash against a capture-free board with identical stones.
  game::GameState direct(7.5f, zobrist);
  direct.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 1));
  direct.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 0));
  direct.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 8, 0));
  direct.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  direct.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 7, 0));
  direct.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 2));
  direct.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  direct.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 3));
  direct.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  direct.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 4));
  direct.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  direct.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 1));
  EXPECT_EQ(state, direct);
  EXPECT_EQ(state.hash(), direct.hash());
}

TEST(GameTest, SnapbackNoKo) {
  game::GameState state(7.5f);

  // Corner snapback: Black captures White (0, 1) by playing (0, 0), merging
  // into a 3-stone chain {(0, 0), (1, 0), (1, 1)} with sole liberty (0, 1).
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 0));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 2, 0));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 1));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 2, 1));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 2));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 2));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 8, 8));
  state.move(game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 1));
  state.move(game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));

  EXPECT_EQ(state.get_board(0)[0], game::Color::kBlack);
  EXPECT_EQ(state.get_board(0)[1], game::Color::kEmpty);
  EXPECT_EQ(state.get_ko_point(), std::pair(-1, -1));

  // Immediate snapback recapture by White at (0, 1) must be legal.
  const game::Action snapback(game::Color::kWhite, game::ActionType::kPlay, 0,
                              1);
  ASSERT_TRUE(state.is_legal_action(snapback));
  state.move(snapback);

  const game::Color* board = state.get_board(0);
  EXPECT_EQ(board[0], game::Color::kEmpty);
  EXPECT_EQ(board[game::kBoardSize], game::Color::kEmpty);
  EXPECT_EQ(board[game::kBoardSize + 1], game::Color::kEmpty);
  EXPECT_EQ(board[1], game::Color::kWhite);
  EXPECT_EQ(state.get_ko_point(), std::pair(-1, -1));
  EXPECT_TRUE(state.is_legal_action(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0)));
}

TEST(GameTest, CustomZobristCopyAndMovePreserveHashing) {
  auto zobrist = std::make_shared<Zobrist>(game::kNumBoardPoints * 2 + 1);
  game::GameState custom_orig(7.5f, zobrist);
  custom_orig.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 1));
  custom_orig.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 0));

  game::GameState custom_copied(custom_orig);
  game::GameState custom_copy_assigned(0.0f);
  custom_copy_assigned = custom_orig;
  game::GameState custom_moved(std::move(custom_copied));
  game::GameState custom_move_assigned(0.0f);
  custom_move_assigned = std::move(custom_copy_assigned);

  // Moved-from states remain safely assignable and destructible.
  custom_copied = game::GameState(7.5f);
  EXPECT_FALSE(custom_copied.done());

  // Continue playing a capture on original, move-constructed, and move-assigned
  // states; all must use the same custom Zobrist table.
  const game::Action capture(game::Color::kBlack, game::ActionType::kPlay, 1,
                             0);
  custom_orig.move(capture);
  custom_moved.move(capture);
  custom_move_assigned.move(capture);

  EXPECT_EQ(custom_orig, custom_moved);
  EXPECT_EQ(custom_orig.hash(), custom_moved.hash());
  EXPECT_EQ(custom_orig, custom_move_assigned);
  EXPECT_EQ(custom_orig.hash(), custom_move_assigned.hash());

  // Compare against a capture-free custom-Zobrist state with the same board.
  game::GameState direct_custom(7.5f, zobrist);
  direct_custom.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 1));
  direct_custom.move(
      game::Action(game::Color::kWhite, game::ActionType::kPass));
  direct_custom.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 0));
  EXPECT_EQ(custom_moved, direct_custom);
  EXPECT_EQ(custom_moved.hash(), direct_custom.hash());

  // Verify default-Zobrist copy/move preserves equality and hash parity too.
  game::GameState def_orig(7.5f);
  def_orig.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 1));
  def_orig.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 0));
  game::GameState def_copy(def_orig);
  game::GameState def_moved(std::move(def_copy));
  def_orig.move(capture);
  def_moved.move(capture);
  EXPECT_EQ(def_orig, def_moved);
  EXPECT_EQ(def_orig.hash(), def_moved.hash());
}

TEST(GameTest, FlatGameStateBitForBitParityWithReference) {
  using Board = std::array<game::Color, game::kNumBoardPoints>;

  // Independent brute-force BFS and full-board-copy simple-ko reference.
  struct RefState {
    Board board{};
    Board prev_board{};
    game::Color turn = game::Color::kBlack;
    float top_coupon = 0.0f;
    float coupon_step = 0.0f;
    int remaining_coupons = 0;
    int turns = 0;
    int passes = 0;
    bool done = false;
    std::pair<int, int> ko{-1, -1};
    std::vector<int> legal;

    static bool HasLiberty(const Board& b, int start,
                           std::vector<int>* chain = nullptr) {
      const game::Color color = b[start];
      std::array<bool, game::kNumBoardPoints> visited{};
      std::array<int, game::kNumBoardPoints> stack{};
      int sp = 0;
      stack[sp++] = start;
      visited[start] = true;
      bool has_lib = false;
      while (sp > 0) {
        const int cur = stack[--sp];
        if (chain != nullptr) {
          chain->push_back(cur);
        }
        const int x = cur / game::kBoardSize;
        const int y = cur % game::kBoardSize;
        for (const auto& d : game::kNeighbors) {
          const int nx = x + d[0];
          const int ny = y + d[1];
          if (nx < 0 || nx >= game::kBoardSize || ny < 0 ||
              ny >= game::kBoardSize) {
            continue;
          }
          const int n = nx * game::kBoardSize + ny;
          if (b[n] == game::Color::kEmpty) {
            has_lib = true;
          } else if (b[n] == color && !visited[n]) {
            visited[n] = true;
            stack[sp++] = n;
          }
        }
      }
      return has_lib;
    }

    static void RemoveCapturedAround(Board* b, int idx, game::Color opp) {
      const int x = idx / game::kBoardSize;
      const int y = idx % game::kBoardSize;
      for (const auto& d : game::kNeighbors) {
        const int nx = x + d[0];
        const int ny = y + d[1];
        if (nx < 0 || nx >= game::kBoardSize || ny < 0 ||
            ny >= game::kBoardSize) {
          continue;
        }
        const int n = nx * game::kBoardSize + ny;
        if ((*b)[n] != opp) {
          continue;
        }
        std::vector<int> chain;
        if (!HasLiberty(*b, n, &chain)) {
          for (const int s : chain) {
            (*b)[s] = game::Color::kEmpty;
          }
        }
      }
    }

    void RecomputeLegal() {
      legal.clear();
      ko = {-1, -1};
      const game::Color opp = game::opposite(turn);
      for (int idx = 0; idx < game::kNumBoardPoints; ++idx) {
        if (board[idx] != game::Color::kEmpty) {
          continue;
        }
        Board trial = board;
        trial[idx] = turn;
        RemoveCapturedAround(&trial, idx, opp);
        if (!HasLiberty(trial, idx)) {
          continue;
        }
        if (trial == prev_board) {
          ko = {idx / game::kBoardSize, idx % game::kBoardSize};
          continue;
        }
        legal.push_back(idx);
      }
      if (remaining_coupons <= 0 || top_coupon <= 0.0f) {
        legal.push_back(game::kPassActionIndex);
      }
      if (remaining_coupons > 0) {
        legal.push_back(game::kCouponActionIndex);
      }
    }

    void Init(game::CouponConfig cfg) {
      if (cfg.num_coupons > 0) {
        top_coupon = (cfg.top_coupon < 1e-4f) ? 0.0f : cfg.top_coupon;
        coupon_step = cfg.coupon_step;
        remaining_coupons = cfg.num_coupons;
      }
      RecomputeLegal();
    }

    void Apply(int action_idx) {
      const game::Color mover = turn;
      ++turns;
      turn = game::opposite(turn);
      if (action_idx == game::kPassActionIndex) {
        prev_board = board;
        ++passes;
        if (passes >= 2) {
          done = true;
          ko = {-1, -1};
          legal.clear();
          return;
        }
      } else if (action_idx == game::kCouponActionIndex) {
        --remaining_coupons;
        if (remaining_coupons > 0) {
          top_coupon -= coupon_step;
          if (top_coupon < 1e-4f) {
            top_coupon = 0.0f;
          }
        } else {
          top_coupon = 0.0f;
          coupon_step = 0.0f;
        }
        passes = 0;
        prev_board = board;
      } else {
        passes = 0;
        prev_board = board;
        board[action_idx] = mover;
        RemoveCapturedAround(&board, action_idx, turn);
      }
      if (turns >= game::kMaxGameLength) {
        done = true;
        ko = {-1, -1};
        legal.clear();
        return;
      }
      RecomputeLegal();
    }
  };

  auto check_parity = [](const game::GameState& state,
                         const RefState& ref) -> testing::AssertionResult {
    if (state.done() != ref.done) {
      return testing::AssertionFailure()
             << "done mismatch: actual=" << state.done()
             << " expected=" << ref.done;
    }
    if (state.get_num_turns() != ref.turns) {
      return testing::AssertionFailure()
             << "turns mismatch: actual=" << state.get_num_turns()
             << " expected=" << ref.turns;
    }
    if (state.get_passes() != ref.passes) {
      return testing::AssertionFailure()
             << "passes mismatch: actual=" << state.get_passes()
             << " expected=" << ref.passes;
    }
    if (const std::pair<int, int> ko = state.get_ko_point(); ko != ref.ko) {
      return testing::AssertionFailure()
             << "ko mismatch: actual=(" << ko.first << "," << ko.second
             << ") expected=(" << ref.ko.first << "," << ref.ko.second << ")";
    }
    const game::Color* const cur = state.get_board(0);
    const game::Color* const prev = state.get_board(1);
    for (int i = 0; i < game::kNumBoardPoints; ++i) {
      if (cur[i] != ref.board[i]) {
        return testing::AssertionFailure()
               << "board mismatch at idx=" << i
               << ": actual=" << static_cast<int>(cur[i])
               << " expected=" << static_cast<int>(ref.board[i]);
      }
      if (prev[i] != ref.prev_board[i]) {
        return testing::AssertionFailure()
               << "prev board mismatch at idx=" << i
               << ": actual=" << static_cast<int>(prev[i])
               << " expected=" << static_cast<int>(ref.prev_board[i]);
      }
    }
    if (ref.done) {
      if (state.get_legal_action_indexes() != nullptr) {
        return testing::AssertionFailure()
               << "expected null legal_action_indexes when done";
      }
      return testing::AssertionSuccess();
    }
    if (state.get_turn() != ref.turn) {
      return testing::AssertionFailure()
             << "turn mismatch: actual=" << static_cast<int>(state.get_turn())
             << " expected=" << static_cast<int>(ref.turn);
    }
    const std::vector<int>* const legal = state.get_legal_action_indexes();
    if (legal == nullptr) {
      return testing::AssertionFailure()
             << "expected non-null legal_action_indexes";
    }
    if (*legal != ref.legal) {
      return testing::AssertionFailure()
             << "legal actions mismatch: actual="
             << testing::PrintToString(*legal)
             << " expected=" << testing::PrintToString(ref.legal);
    }
    return testing::AssertionSuccess();
  };

  // Seeded random playout parity covering captures, kos, coupons, and copies.
  std::mt19937 rng(20261225U);
  for (int game_idx = 0; game_idx < 60; ++game_idx) {
    SCOPED_TRACE(testing::Message() << "game_idx=" << game_idx);
    game::CouponConfig cfg{};
    if (game_idx % 3 == 1) {
      cfg = {.top_coupon = 4.0f, .coupon_step = 0.5f, .num_coupons = 8};
    } else if (game_idx % 3 == 2) {
      cfg = {.top_coupon = 1.5f, .coupon_step = 1.0f, .num_coupons = 3};
    }
    game::GameState state(7.5f, cfg);
    RefState ref;
    ref.Init(cfg);
    ASSERT_TRUE(check_parity(state, ref));

    const int max_steps = (game_idx < 10) ? game::kMaxGameLength : 60;
    for (int step = 0; step < max_steps && !ref.done; ++step) {
      SCOPED_TRACE(testing::Message() << "step=" << step);
      const int action_idx = ref.legal[rng() % ref.legal.size()];
      state.move(game::Action(state.get_turn(), action_idx));
      ref.Apply(action_idx);
      ASSERT_TRUE(check_parity(state, ref));

      if (step % 15 == 14) {
        game::GameState copy = state;
        const std::size_t expected_hash = state.hash();
        state = std::move(copy);
        ASSERT_EQ(state.hash(), expected_hash);
        ASSERT_TRUE(check_parity(state, ref));
      }
    }
  }

  // Exercise kMaxGameLength termination landing directly on a ko capture:
  // set up two corner kos and alternate captures with pass lifts until turn
  // kMaxGameLength.
  game::GameState max_state(0.0f);
  RefState max_ref;
  max_ref.Init({});
  auto play_both = [&](int idx) {
    max_state.move(game::Action(max_state.get_turn(), idx));
    max_ref.Apply(idx);
  };
  auto pt = [](int x, int y) { return x * game::kBoardSize + y; };
  // Top-left ko (0,0)/(0,1) and bottom-right ko (8,8)/(8,7), plus 2 neutral
  // stones so turn kMaxGameLength lands on B(8,8) capturing W(8,7).
  const std::array<int, 14> setup = {
      pt(0, 2), pt(0, 1), pt(1, 1), pt(1, 0), pt(8, 6), pt(8, 7), pt(7, 7),
      pt(7, 8), pt(4, 4), pt(4, 5), pt(3, 4), pt(3, 5), pt(5, 4), pt(5, 5),
  };
  for (std::size_t step = 0; step < setup.size(); ++step) {
    SCOPED_TRACE(testing::Message() << "setup step=" << step);
    play_both(setup[step]);
    ASSERT_TRUE(check_parity(max_state, max_ref));
  }
  const std::array<int, 6> cycle = {
      pt(0, 0), game::kPassActionIndex, pt(8, 8),
      pt(0, 1), game::kPassActionIndex, pt(8, 7),
  };
  std::size_t ci = 0;
  while (!max_ref.done) {
    SCOPED_TRACE(testing::Message()
                 << "turn=" << max_ref.turns << " ci=" << ci);
    play_both(cycle[ci]);
    ASSERT_TRUE(check_parity(max_state, max_ref));
    ci = (ci + 1) % cycle.size();
  }
  EXPECT_EQ(max_state.get_num_turns(), game::kMaxGameLength);
  EXPECT_TRUE(max_state.done());
  EXPECT_EQ(max_state.get_ko_point(), std::pair(-1, -1));
  EXPECT_EQ(max_state.get_legal_action_indexes(), nullptr);
}

TEST(GameTest, MctsStateKeyMatchesGameStateEqualityAndHash) {
  static_assert(std::is_trivially_copyable_v<MCTSPlayer::StateKey>);
  EXPECT_LE(sizeof(MCTSPlayer::StateKey), 144U);

  auto zobrist =
      std::make_shared<Zobrist>(game::kBoardSize * game::kBoardSize * 2 + 1);

  // Build representative states across normal Go, transpositions with
  // different turn counts, simple ko, EnvGo coupons, pass_legal edge cases,
  // and done().
  std::vector<game::GameState> states;
  states.emplace_back(7.5f, game::CouponConfig{}, zobrist);  // 0: base empty
  states.emplace_back(6.5f, game::CouponConfig{}, zobrist);  // 1: diff komi

  // 2 & 3: identical position reached at turn 4 vs turn 6 (ignores turns_).
  game::GameState short_line(0.0f, game::CouponConfig{}, zobrist);
  short_line.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 3, 3));
  short_line.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 4, 4));
  short_line.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 5, 5));
  short_line.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 6, 6));
  game::GameState long_line(0.0f, game::CouponConfig{}, zobrist);
  long_line.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  long_line.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 4, 4));
  long_line.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 3, 3));
  long_line.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  long_line.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 5, 5));
  long_line.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 6, 6));
  ASSERT_NE(short_line.get_num_turns(), long_line.get_num_turns());
  states.push_back(short_line);
  states.push_back(long_line);

  // 4: one pass (passes_ == 1, White to move).
  game::GameState one_pass(7.5f, game::CouponConfig{}, zobrist);
  one_pass.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  states.push_back(one_pass);

  // 5 & 6: active simple ko vs identical stones with ko lifted.
  game::GameState with_ko(
      0.0f,
      game::CouponConfig{
          .top_coupon = 4.0f, .coupon_step = 0.5f, .num_coupons = 4},
      zobrist);
  with_ko.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 2));
  with_ko.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 0, 1));
  with_ko.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  with_ko.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 0));
  with_ko.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 1));
  with_ko.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  with_ko.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  ASSERT_EQ(with_ko.get_ko_point(), std::pair(0, 1));
  states.push_back(with_ko);

  game::GameState without_ko(
      0.0f,
      game::CouponConfig{
          .top_coupon = 4.0f, .coupon_step = 0.5f, .num_coupons = 4},
      zobrist);
  without_ko.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 2));
  without_ko.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 1, 0));
  without_ko.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 1, 1));
  without_ko.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  without_ko.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  ASSERT_EQ(without_ko.get_ko_point(), std::pair(-1, -1));
  states.push_back(without_ko);

  // 7-10: EnvGo coupon stack variations.
  states.emplace_back(
      7.5f,
      game::CouponConfig{
          .top_coupon = 5.0f, .coupon_step = 0.5f, .num_coupons = 4},
      zobrist);
  states.emplace_back(
      7.5f,
      game::CouponConfig{
          .top_coupon = 4.5f, .coupon_step = 0.5f, .num_coupons = 4},
      zobrist);
  states.emplace_back(
      7.5f,
      game::CouponConfig{
          .top_coupon = 5.0f, .coupon_step = 1.0f, .num_coupons = 4},
      zobrist);
  states.emplace_back(
      7.5f,
      game::CouponConfig{
          .top_coupon = 5.0f, .coupon_step = 0.5f, .num_coupons = 3},
      zobrist);

  // 11 & 12: exhausted coupon stack with non-zero diff vs zero-coupon config.
  game::GameState exhausted_diff(
      0.0f,
      game::CouponConfig{
          .top_coupon = 4.0f, .coupon_step = 1.0f, .num_coupons = 2},
      zobrist);
  exhausted_diff.move(
      game::Action(game::Color::kBlack, game::ActionType::kCoupon));
  exhausted_diff.move(
      game::Action(game::Color::kWhite, game::ActionType::kCoupon));
  ASSERT_EQ(exhausted_diff.get_remaining_coupons(), 0);
  states.push_back(exhausted_diff);
  states.emplace_back(
      0.0f,
      game::CouponConfig{
          .top_coupon = 5.0f, .coupon_step = 1.0f, .num_coupons = 0},
      zobrist);

  // 13 & 14: pass_legal distinction when QuantizeMillis(top_coupon) == 0.
  const game::GameState tiny_pos(
      0.0f,
      game::CouponConfig{
          .top_coupon = 0.0004f, .coupon_step = 0.0f, .num_coupons = 1},
      zobrist);
  const game::GameState exact_zero(
      0.0f,
      game::CouponConfig{
          .top_coupon = 0.0f, .coupon_step = 0.0f, .num_coupons = 1},
      zobrist);
  states.push_back(tiny_pos);
  states.push_back(exact_zero);

  // 15-21: terminal done() states (draw, duplicate draw, Black win, White win,
  // resignation, even-ply pass end, and odd-ply pass end).
  game::GameState done_draw(0.0f, game::CouponConfig{}, zobrist);
  done_draw.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  done_draw.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  game::GameState done_black_win(-7.5f, game::CouponConfig{}, zobrist);
  done_black_win.move(
      game::Action(game::Color::kBlack, game::ActionType::kPass));
  done_black_win.move(
      game::Action(game::Color::kWhite, game::ActionType::kPass));
  game::GameState done_white_win(7.5f, game::CouponConfig{}, zobrist);
  done_white_win.move(
      game::Action(game::Color::kBlack, game::ActionType::kPass));
  done_white_win.move(
      game::Action(game::Color::kWhite, game::ActionType::kPass));
  game::GameState done_resign(0.0f, game::CouponConfig{}, zobrist);
  done_resign.move(
      game::Action(game::Color::kBlack, game::ActionType::kResign));
  game::GameState done_even_turn(0.0f, game::CouponConfig{}, zobrist);
  done_even_turn.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  done_even_turn.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  done_even_turn.move(
      game::Action(game::Color::kBlack, game::ActionType::kPass));
  done_even_turn.move(
      game::Action(game::Color::kWhite, game::ActionType::kPass));
  game::GameState done_odd_turn(0.0f, game::CouponConfig{}, zobrist);
  done_odd_turn.move(
      game::Action(game::Color::kBlack, game::ActionType::kPass));
  done_odd_turn.move(
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 8, 8));
  done_odd_turn.move(
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 0, 0));
  done_odd_turn.move(
      game::Action(game::Color::kWhite, game::ActionType::kPass));
  done_odd_turn.move(
      game::Action(game::Color::kBlack, game::ActionType::kPass));
  states.push_back(done_draw);
  states.push_back(done_draw);
  states.push_back(done_black_win);
  states.push_back(done_white_win);
  states.push_back(done_resign);
  states.push_back(done_even_turn);
  states.push_back(done_odd_turn);

  std::vector<MCTSPlayer::StateKey> keys;
  for (std::size_t i = 0; i < states.size(); ++i) {
    const MCTSPlayer::StateKey key = MCTSPlayer::MakeStateKey(states[i]);
    EXPECT_EQ(MCTSPlayer::StateKeyHash{}(key), states[i].hash()) << "i=" << i;
    if (states[i].done()) {
      EXPECT_TRUE(key.done) << "i=" << i;
      const game::Color expected_turn = (states[i].get_num_turns() % 2 == 0)
                                            ? game::Color::kBlack
                                            : game::Color::kWhite;
      EXPECT_EQ(key.turn, expected_turn) << "i=" << i;
      EXPECT_EQ(key.winner, states[i].winner()) << "i=" << i;
    } else {
      EXPECT_FALSE(key.done) << "i=" << i;
      EXPECT_EQ(key.turn, states[i].get_turn()) << "i=" << i;
      EXPECT_EQ(key.winner, game::Color::kEmpty) << "i=" << i;
    }
    if (states[i].get_remaining_coupons() <= 0) {
      EXPECT_EQ(key.top_coupon_millis, 0) << "i=" << i;
      EXPECT_EQ(key.coupon_step_millis, 0) << "i=" << i;
    }
    keys.push_back(key);
  }

  // Verify even-ply vs odd-ply terminal states stay distinct with distinct
  // hashes.
  const MCTSPlayer::StateKey even_key =
      MCTSPlayer::MakeStateKey(done_even_turn);
  const MCTSPlayer::StateKey odd_key = MCTSPlayer::MakeStateKey(done_odd_turn);
  EXPECT_FALSE(done_even_turn == done_odd_turn);
  EXPECT_FALSE(even_key == odd_key);
  EXPECT_EQ(even_key.turn, game::Color::kBlack);
  EXPECT_EQ(odd_key.turn, game::Color::kWhite);

  // Verify pass_legal distinction directly.
  const MCTSPlayer::StateKey tiny_key = MCTSPlayer::MakeStateKey(tiny_pos);
  const MCTSPlayer::StateKey zero_key = MCTSPlayer::MakeStateKey(exact_zero);
  EXPECT_FALSE(tiny_key.pass_legal);
  EXPECT_TRUE(zero_key.pass_legal);
  EXPECT_EQ(tiny_key.top_coupon_millis, 0);
  EXPECT_EQ(zero_key.top_coupon_millis, 0);
  EXPECT_FALSE(tiny_key == zero_key);

  // Verify StateKey::operator== excludes cached_hash.
  MCTSPlayer::StateKey mutated_hash = keys[0];
  mutated_hash.cached_hash ^= 0x9e3779b97f4a7c15ULL;
  EXPECT_TRUE(keys[0] == mutated_hash);

  // Verify pairwise equality matches GameState::operator== and obeys
  // equal-keys-have-equal-hashes across all states.
  for (std::size_t i = 0; i < states.size(); ++i) {
    for (std::size_t j = 0; j < states.size(); ++j) {
      EXPECT_EQ(keys[i] == keys[j], states[i] == states[j])
          << "i=" << i << " j=" << j;
      if (keys[i] == keys[j]) {
        EXPECT_EQ(MCTSPlayer::StateKeyHash{}(keys[i]),
                  MCTSPlayer::StateKeyHash{}(keys[j]))
            << "i=" << i << " j=" << j;
      }
    }
  }
}

TEST(GameTest, MctsQueriesOnTerminalStateReturnDefaultsWithoutAssert) {
  auto eval = std::make_shared<UniformEvaluator>();
  MCTSPlayer player(eval, /*playouts=*/16, /*eval_mode=*/true);

  const game::GameState root(7.5f);
  player.get_move(root);

  game::GameState done_pass(0.0f);
  done_pass.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  done_pass.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  ASSERT_TRUE(done_pass.done());

  game::GameState done_resign(7.5f);
  done_resign.move(
      game::Action(game::Color::kBlack, game::ActionType::kResign));
  ASSERT_TRUE(done_resign.done());

  for (const auto& [label, terminal] :
       {std::pair("done_pass", &done_pass),
        std::pair("done_resign", &done_resign)}) {
    SCOPED_TRACE(label);
    EXPECT_FLOAT_EQ(player.get_wr(*terminal), 0.5f);
    EXPECT_FLOAT_EQ(player.get_score_mean(*terminal), 0.0f);
    EXPECT_THROW(player.get_move(*terminal), std::logic_error);
  }
}

TEST(GameTest, MctsTerminalPassUtilityMatchesScoreWinEpsParity) {
  auto make_one_pass_state = [](float score_target, game::Color to_move) {
    // Empty board has area_diff == 0, so score() == -komi exactly.
    if (to_move == game::Color::kWhite) {
      game::GameState state(/*komi=*/-score_target);
      state.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
      return state;
    }
    game::GameState state(
        /*komi=*/-score_target,
        game::CouponConfig{
            .top_coupon = 0.0f, .coupon_step = 0.0f, .num_coupons = 1});
    state.move(game::Action(game::Color::kBlack, game::ActionType::kCoupon));
    state.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
    return state;
  };

  // Direct parity: state.score() and game::kScoreWinEps match cloning and
  // playing the game-ending pass across win, draw-band, and loss scores.
  for (const game::Color to_move : {game::Color::kBlack, game::Color::kWhite}) {
    for (const float target :
         {2.0f, 2e-4f, 5e-5f, 0.0f, -5e-5f, -2e-4f, -2.0f}) {
      SCOPED_TRACE(testing::Message()
                   << "to_move="
                   << (to_move == game::Color::kBlack ? "Black" : "White")
                   << " target=" << target);
      const game::GameState state = make_one_pass_state(target, to_move);
      ASSERT_EQ(state.get_turn(), to_move);
      ASSERT_EQ(state.get_passes(), 1);
      game::GameState terminal = state;
      terminal.move(game::Action(to_move, game::ActionType::kPass));
      ASSERT_TRUE(terminal.done());

      const float direct_score = state.score();
      EXPECT_FLOAT_EQ(direct_score, terminal.score());
      game::Color direct_winner = game::Color::kEmpty;
      if (direct_score > game::kScoreWinEps) {
        direct_winner = game::Color::kBlack;
      } else if (direct_score < -game::kScoreWinEps) {
        direct_winner = game::Color::kWhite;
      }
      EXPECT_EQ(direct_winner, terminal.winner());
    }
  }

  class ConstantPassPriorEvaluator : public Evaluator {
   public:
    explicit ConstantPassPriorEvaluator(float pass_weight, float win_value)
        : pass_weight_(pass_weight), win_value_(win_value) {}

    Evaluation Evaluate(const game::GameState& /*state*/) override {
      std::vector<float> policy(game::kNumActions, 1.0f);
      policy[game::kPassActionIndex] = pass_weight_;
      return {policy, win_value_, 0.0f};
    }

   private:
    float pass_weight_;
    float win_value_;
  };

  // 1. Score just above +kScoreWinEps: Black finds winning pass even with
  // tiny PASS prior when board moves evaluate at +0.2.
  const game::GameState black_win_pass =
      make_one_pass_state(/*score_target=*/2e-4f, game::Color::kBlack);
  MCTSPlayer black_win_player(
      std::make_shared<ConstantPassPriorEvaluator>(1e-4f, 0.2f),
      /*playouts=*/40, /*eval_mode=*/true, /*use_pcr=*/false, 0, 0,
      /*c_score=*/0.0f);
  EXPECT_EQ(black_win_player.get_move(black_win_pass).get_type(),
            game::ActionType::kPass);

  // 2. Score inside [-kScoreWinEps, +kScoreWinEps]: terminal pass is a draw
  // (0.0), so Black rejects high-prior PASS when board moves evaluate at
  // +0.5.
  const game::GameState black_draw_pass =
      make_one_pass_state(/*score_target=*/5e-5f, game::Color::kBlack);
  MCTSPlayer black_draw_player(
      std::make_shared<ConstantPassPriorEvaluator>(50.0f, 0.5f),
      /*playouts=*/40, /*eval_mode=*/true, /*use_pcr=*/false, 0, 0,
      /*c_score=*/0.0f);
  EXPECT_EQ(black_draw_player.get_move(black_draw_pass).get_type(),
            game::ActionType::kPlay);

  // 3. Score just below -kScoreWinEps: terminal pass loses (-1.0), so Black
  // rejects high-prior PASS even when board moves evaluate at -0.2.
  const game::GameState black_loss_pass =
      make_one_pass_state(/*score_target=*/-2e-4f, game::Color::kBlack);
  MCTSPlayer black_loss_player(
      std::make_shared<ConstantPassPriorEvaluator>(50.0f, -0.2f),
      /*playouts=*/40, /*eval_mode=*/true, /*use_pcr=*/false, 0, 0,
      /*c_score=*/0.0f);
  EXPECT_EQ(black_loss_player.get_move(black_loss_pass).get_type(),
            game::ActionType::kPlay);

  // 4. White perspective: score just below -kScoreWinEps is a White win, so
  // White takes PASS even with tiny prior when board moves evaluate at -0.2.
  const game::GameState white_win_pass =
      make_one_pass_state(/*score_target=*/-2e-4f, game::Color::kWhite);
  MCTSPlayer white_win_player(
      std::make_shared<ConstantPassPriorEvaluator>(1e-4f, -0.2f),
      /*playouts=*/40, /*eval_mode=*/true, /*use_pcr=*/false, 0, 0,
      /*c_score=*/0.0f);
  EXPECT_EQ(white_win_player.get_move(white_win_pass).get_type(),
            game::ActionType::kPass);
}

template <typename StateRef>
concept CanGetSearchActions =
    requires(const MCTSPlayer& p, std::array<int, game::kNumActions>* buf) {
      p.GetSearchActions(std::declval<StateRef>(), buf);
    };

TEST(GameTest, MctsGetSearchActionsZeroCopyFilterAndNullGuard) {
  static_assert(CanGetSearchActions<const game::GameState&>);
  static_assert(CanGetSearchActions<game::GameState&>);
  static_assert(!CanGetSearchActions<game::GameState&&>);
  static_assert(!CanGetSearchActions<const game::GameState&&>);

  auto eval = std::make_shared<UniformEvaluator>();
  std::array<int, game::kNumActions> scratch{};

  // 1. PASS allowed: returns a zero-copy span directly into GameState
  // storage.
  const game::GameState initial(7.5f);
  const MCTSPlayer unguarded(eval, /*playouts=*/4, /*eval_mode=*/true);
  const std::span<const int> direct =
      unguarded.GetSearchActions(initial, &scratch);
  const std::vector<int>* raw_legal = initial.get_legal_action_indexes();
  ASSERT_NE(raw_legal, nullptr);
  EXPECT_EQ(direct.data(), raw_legal->data());
  EXPECT_EQ(direct.size(), raw_legal->size());

  // 2. PASS filtered below min_pass_stones: writes into caller scratch
  // buffer.
  const MCTSPlayer guarded(eval, /*playouts=*/4, /*eval_mode=*/true,
                           /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                           /*score_only=*/false, /*min_pass_stones=*/4);
  const std::span<const int> filtered =
      guarded.GetSearchActions(initial, &scratch);
  EXPECT_EQ(filtered.data(), scratch.data());
  EXPECT_EQ(filtered.size(), raw_legal->size() - 1);
  EXPECT_EQ(std::find(filtered.begin(), filtered.end(), game::kPassActionIndex),
            filtered.end());

  // 3. Finished state (get_legal_action_indexes() == nullptr): returns empty.
  game::GameState finished(0.0f);
  finished.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  finished.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  ASSERT_EQ(finished.get_legal_action_indexes(), nullptr);
  EXPECT_TRUE(guarded.GetSearchActions(finished, &scratch).empty());
}

TEST(GameTest, MatchReplaysOpeningMovesAndRejectsIllegalOpenings) {
  class PassImmediatelyPlayer : public AbstractPlayer {
   public:
    game::Action get_move(game::GameState state,
                          std::string* playout_log) override {
      if (playout_log != nullptr) {
        playout_log->clear();
      }
      return {state.get_turn(), game::ActionType::kPass};
    }
    game::Action get_move(game::GameState state) override {
      return get_move(std::move(state), nullptr);
    }
    float get_wr(game::GameState /*state*/) override { return 0.5f; }
  };

  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() /
      ("roost_opening_test_" + std::to_string(stamp));
  std::filesystem::create_directories(tmp_dir);

  auto p1 = std::make_shared<PassImmediatelyPlayer>();
  auto p2 = std::make_shared<PassImmediatelyPlayer>();
  MatchConfig cfg;
  cfg.komi = 0.0f;
  cfg.output_dir = tmp_dir.string();
  cfg.opening_moves = {
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 2, 2),
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 6, 6),
  };
  Match match(p1, p2, cfg);
  EXPECT_NEAR(match.run(0), 0.0f, 1e-4f);
  {
    const std::ifstream sgf_in(tmp_dir / "0.sgf");
    std::ostringstream buf;
    buf << sgf_in.rdbuf();
    const std::string sgf = buf.str();
    EXPECT_NE(sgf.find(";B[cc]\n;W[gg]\n"), std::string::npos);
  }

  // Duplicate square in opening_moves must throw std::invalid_argument.
  MatchConfig bad_cfg = cfg;
  bad_cfg.opening_moves = {
      game::Action(game::Color::kBlack, game::ActionType::kPlay, 4, 4),
      game::Action(game::Color::kWhite, game::ActionType::kPlay, 4, 4),
  };
  Match bad_match(p1, p2, bad_cfg);
  EXPECT_THROW(bad_match.run(1), std::invalid_argument);
  std::filesystem::remove_all(tmp_dir);
}

TEST(GameTest, MctsPcrCountsAddedChildVisitsAndOmitsSmallPlayoutLog) {
  auto sum_logged_visits = [](const std::string& log) -> int {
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
  };

  constexpr int kPcrSmall = 8;
  constexpr int kPcrBig = 24;
  auto eval = std::make_shared<UniformEvaluator>();
  MCTSPlayer player(eval, /*playouts=*/-1, /*eval_mode=*/false,
                    /*use_pcr=*/true, kPcrSmall, kPcrBig);

  // 1. Fresh roots: small PCR omits C[...]; big PCR logs exact kPcrBig visits.
  const game::GameState fresh(7.5f);
  bool saw_fresh_small = false;
  bool saw_fresh_big = false;
  for (int trial = 0; trial < 200 && !(saw_fresh_small && saw_fresh_big);
       ++trial) {
    player.reset();
    std::string log = "stale";
    (void)player.get_move(fresh, &log);
    if (log.empty()) {
      saw_fresh_small = true;
    } else {
      saw_fresh_big = true;
      EXPECT_EQ(sum_logged_visits(log), kPcrBig) << "log=" << log;
    }
  }
  EXPECT_TRUE(saw_fresh_small);
  EXPECT_TRUE(saw_fresh_big);

  // 2. Reused roots with inherited visits > kPcrBig: small PCR still clears
  // playout_log (zero leakage) and big PCR adds kPcrBig child visits.
  class PinMoveZeroEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& /*state*/) override {
      std::vector<float> policy(game::kNumActions, 1e-6f);
      policy[0] = 1.0f;
      return {policy, 0.0f, 0.0f};
    }
  };
  auto pin_eval = std::make_shared<PinMoveZeroEvaluator>();
  MCTSPlayer reused_player(pin_eval, /*playouts=*/-1, /*eval_mode=*/false,
                           /*use_pcr=*/true, kPcrSmall, kPcrBig);
  const game::GameState parent(7.5f);
  game::GameState child = parent;
  child.move(game::Action(game::Color::kBlack, 0));

  bool saw_reused_small = false;
  bool saw_reused_big = false;
  for (int trial = 0; trial < 200 && !(saw_reused_small && saw_reused_big);
       ++trial) {
    reused_player.reset();
    // Seed parent until we get a big search that heavily visits child.
    std::string seed_log;
    for (int s = 0; s < 80 && seed_log.empty(); ++s) {
      reused_player.reset();
      (void)reused_player.get_move(parent, &seed_log);
    }
    ASSERT_FALSE(seed_log.empty());

    std::string child_log = "stale";
    (void)reused_player.get_move(child, &child_log);
    if (child_log.empty()) {
      saw_reused_small = true;
    } else {
      saw_reused_big = true;
      EXPECT_GE(sum_logged_visits(child_log), kPcrBig) << "log=" << child_log;
    }
  }
  EXPECT_TRUE(saw_reused_small);
  EXPECT_TRUE(saw_reused_big);
}

TEST(GameTest, MctsReusedRootAppliesDirichletNoiseBeforeFirstVisit) {
  auto eval = std::make_shared<UniformEvaluator>();
  MCTSPlayer player(eval, /*playouts=*/1, /*eval_mode=*/false);

  const game::GameState parent(7.5f);
  bool saw_non_zero_first_visit = false;
  // Without root noise before visit 1, a reused leaf with uniform priors always
  // selects legal action 0 on its first child visit.
  for (int trial = 0; trial < 30; ++trial) {
    player.reset();
    const game::Action first = player.get_move(parent);
    game::GameState child = parent;
    child.move(first);
    std::string child_log;
    const game::Action child_move = player.get_move(child, &child_log);
    EXPECT_NE(child_log.find("C["), std::string::npos);
    if (child_move.get_index() != 0) {
      saw_non_zero_first_visit = true;
      break;
    }
  }
  EXPECT_TRUE(saw_non_zero_first_visit);
}

TEST(GameTest, GtpEvalStateIsIdempotentAndDoesNotMutateEngine) {
  class DeterministicBoardEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      std::vector<float> policy(game::kNumActions, 0.01f);
      const int preferred = (state.get_num_turns() * 7 + 13) % 81;
      policy[static_cast<std::size_t>(preferred)] = 1.0f;
      const float win =
          (state.get_turn() == game::Color::kBlack) ? 0.25f : -0.15f;
      const float rem = static_cast<float>(state.get_num_turns()) * 0.05f;
      return {std::move(policy), win, rem};
    }
  };

  auto parse_responses = [](const std::string& output) {
    std::vector<std::string> responses;
    std::size_t start = 0;
    while (start < output.size()) {
      const std::size_t pos = output.find("\n\n", start);
      if (pos == std::string::npos) {
        break;
      }
      responses.push_back(output.substr(start, pos - start));
      start = pos + 2;
    }
    return responses;
  };

  auto run_session = [](const std::string& script) {
    auto eval = std::make_shared<DeterministicBoardEvaluator>();
    auto engine = std::make_shared<MCTSPlayer>(
        eval, /*playouts=*/24, /*eval_mode=*/true, /*use_pcr=*/false,
        /*pcr_small=*/0, /*pcr_big=*/0, kDefaultScoreUtilityWeight,
        /*score_only=*/false, /*min_pass_stones=*/0,
        kDefaultDynamicScoreUtilityWeight);
    GTP gtp(engine);
    std::istringstream in(script);
    std::ostringstream out;
    std::ostringstream err;
    gtp.run(in, out, err);
    return out.str();
  };

  const std::vector<std::string> resp_without_eval =
      parse_responses(run_session("komi 6.5\n"
                                  "play b e5\n"
                                  "genmove w\n"
                                  "genmove b\n"
                                  "quit\n"));

  const std::vector<std::string> resp_with_eval =
      parse_responses(run_session("komi 6.5\n"
                                  "play b e5\n"
                                  "genmove w\n"
                                  "eval_state\n"
                                  "eval_state\n"
                                  "genmove b\n"
                                  "quit\n"));

  ASSERT_EQ(resp_without_eval.size(), 5U);
  ASSERT_EQ(resp_with_eval.size(), 7U);
  // Repeated eval_state calls return identical output.
  EXPECT_EQ(resp_with_eval[3], resp_with_eval[4]);
  EXPECT_NE(resp_with_eval[3].find("= winrate "), std::string::npos);
  // Intervening eval_state calls match genmove and do not alter it.
  EXPECT_EQ(resp_with_eval[2], resp_without_eval[2]);
  EXPECT_EQ(resp_with_eval[5], resp_without_eval[3]);
  ASSERT_GT(resp_without_eval[3].size(), 2U);
  EXPECT_NE(
      resp_with_eval[3].find(" best_move " + resp_without_eval[3].substr(2)),
      std::string::npos);
}

TEST(GameTest, BuildPairedOpeningsDeterminismSeedsAndEdgeCases) {
  EXPECT_TRUE(BuildPairedOpenings(/*games=*/0, "out_dir").empty());
  EXPECT_THROW((void)BuildPairedOpenings(/*games=*/-1, "out_dir"),
               std::invalid_argument);
  EXPECT_EQ(BuildPairedOpenings(/*games=*/1, "out_dir").size(), 1U);
  EXPECT_EQ(BuildPairedOpenings(/*games=*/5, "out_dir").size(), 3U);
  EXPECT_EQ(BuildPairedOpenings(/*games=*/6, "out_dir").size(), 3U);

  const std::vector<MatchConfig> default_a =
      BuildPairedOpenings(/*games=*/12, "eval_dir");
  const std::vector<MatchConfig> default_b =
      BuildPairedOpenings(/*games=*/12, "eval_dir", kDefaultOpeningSeed);
  ASSERT_EQ(default_a.size(), 6U);
  ASSERT_EQ(default_b.size(), 6U);

#ifdef __GLIBCXX__
  // Golden first 2 pairs for seed 2026 from libstdc++ mt19937 distributions.
  EXPECT_EQ(default_a[0].coupon_config.num_coupons, 0);
  ASSERT_EQ(default_a[0].opening_moves.size(), 2U);
  EXPECT_EQ(default_a[0].opening_moves[0].get_index(), 49);
  EXPECT_EQ(default_a[0].opening_moves[1].get_index(), 60);
  EXPECT_EQ(default_a[1].coupon_config.num_coupons, 6);
  EXPECT_FLOAT_EQ(default_a[1].coupon_config.top_coupon, 3.0f);
  ASSERT_EQ(default_a[1].opening_moves.size(), 2U);
  EXPECT_EQ(default_a[1].opening_moves[0].get_index(), 49);
  EXPECT_EQ(default_a[1].opening_moves[1].get_index(), 24);
#endif

  for (std::size_t i = 0; i < default_a.size(); ++i) {
    SCOPED_TRACE(i);
    const MatchConfig& cfg_a = default_a[i];
    const MatchConfig& cfg_b = default_b[i];
    EXPECT_FLOAT_EQ(cfg_a.komi, kDefaultMatchKomi);
    EXPECT_FALSE(cfg_a.resign_enabled);
    EXPECT_EQ(cfg_a.output_dir, "eval_dir");
    EXPECT_EQ(cfg_a.coupon_config.num_coupons, cfg_b.coupon_config.num_coupons);
    EXPECT_FLOAT_EQ(cfg_a.coupon_config.top_coupon,
                    cfg_b.coupon_config.top_coupon);
    EXPECT_FLOAT_EQ(cfg_a.coupon_config.coupon_step,
                    cfg_b.coupon_config.coupon_step);
    ASSERT_EQ(cfg_a.opening_moves.size(), 2U);
    ASSERT_EQ(cfg_b.opening_moves.size(), 2U);
    EXPECT_EQ(cfg_a.opening_moves[0].get_index(),
              cfg_b.opening_moves[0].get_index());
    EXPECT_EQ(cfg_a.opening_moves[1].get_index(),
              cfg_b.opening_moves[1].get_index());

    const game::Action& black_move = cfg_a.opening_moves[0];
    const game::Action& white_move = cfg_a.opening_moves[1];
    EXPECT_EQ(black_move.get_color(), game::Color::kBlack);
    EXPECT_EQ(white_move.get_color(), game::Color::kWhite);
    EXPECT_EQ(black_move.get_type(), game::ActionType::kPlay);
    EXPECT_EQ(white_move.get_type(), game::ActionType::kPlay);
    EXPECT_GE(black_move.get_x(), 2);
    EXPECT_LE(black_move.get_x(), 6);
    EXPECT_GE(black_move.get_y(), 2);
    EXPECT_LE(black_move.get_y(), 6);
    EXPECT_GE(white_move.get_x(), 2);
    EXPECT_LE(white_move.get_x(), 6);
    EXPECT_GE(white_move.get_y(), 2);
    EXPECT_LE(white_move.get_y(), 6);
    EXPECT_NE(black_move.get_index(), white_move.get_index());

    game::GameState replay_state(cfg_a.komi, cfg_a.coupon_config);
    EXPECT_TRUE(replay_state.is_legal_action(black_move));
    replay_state.move(black_move);
    EXPECT_TRUE(replay_state.is_legal_action(white_move));
    replay_state.move(white_move);
  }

  const std::vector<MatchConfig> alt_seed =
      BuildPairedOpenings(/*games=*/12, "eval_dir", /*seed=*/7777);
  ASSERT_EQ(alt_seed.size(), default_a.size());
  bool found_diff = false;
  for (std::size_t i = 0; i < default_a.size(); ++i) {
    if (default_a[i].opening_moves[0].get_index() !=
            alt_seed[i].opening_moves[0].get_index() ||
        default_a[i].opening_moves[1].get_index() !=
            alt_seed[i].opening_moves[1].get_index() ||
        default_a[i].coupon_config.num_coupons !=
            alt_seed[i].coupon_config.num_coupons) {
      found_diff = true;
      break;
    }
  }
  EXPECT_TRUE(found_diff);
}

TEST(GameTest, MctsEarlyStopTriggersWhenEnabledAndRespectsGuards) {
  constexpr int kDominantMove = 4 * game::kBoardSize + 4;
  constexpr int kPlayouts = 50;

  class DominantMoveEvaluator : public Evaluator {
   public:
    Evaluation Evaluate(const game::GameState& state) override {
      ++calls_;
      std::vector<float> policy(static_cast<std::size_t>(game::kNumActions),
                                0.0f);
      if (state.get_num_turns() == 0) {
        policy[static_cast<std::size_t>(kDominantMove)] = 0.99f;
        const float tail =
            0.01f / static_cast<float>(game::kNumBoardPoints - 1);
        for (int i = 0; i < game::kNumBoardPoints; ++i) {
          if (i != kDominantMove) {
            policy[static_cast<std::size_t>(i)] = tail;
          }
        }
        return {std::move(policy), 0.2f, 0.0f};
      }
      const float prob = 1.0f / static_cast<float>(game::kNumBoardPoints);
      for (int i = 0; i < game::kNumBoardPoints; ++i) {
        policy[static_cast<std::size_t>(i)] = prob;
      }
      const game::Color* const board = state.get_board(0);
      const float win =
          (board[kDominantMove] == game::Color::kBlack) ? 0.9f : -0.9f;
      return {std::move(policy), win, 0.0f};
    }

    [[nodiscard]] int calls() const { return calls_; }

   private:
    int calls_ = 0;
  };

  const game::GameState root(7.5f);

  // Default (EarlyStop::kDisabled) runs the full playout budget.
  auto ref_eval = std::make_shared<DominantMoveEvaluator>();
  MCTSPlayer ref_player(ref_eval, kPlayouts, /*eval_mode=*/true);
  std::string ref_log;
  const game::Action ref_move = ref_player.get_move(root, &ref_log);
  EXPECT_EQ(ref_move.get_index(), kDominantMove);
  EXPECT_EQ(ref_eval->calls(), kPlayouts + 1);

  // EarlyStop::kEnabled stops early with or without a playout log.
  auto early_eval = std::make_shared<DominantMoveEvaluator>();
  MCTSPlayer early_player(early_eval, kPlayouts, /*eval_mode=*/true,
                          /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                          /*score_only=*/false, /*min_pass_stones=*/0, 0.0f,
                          /*num_search_threads=*/1,
                          MCTSPlayer::EarlyStop::kEnabled);
  std::string early_log;
  const game::Action early_move = early_player.get_move(root, &early_log);
  EXPECT_EQ(early_move.get_index(), ref_move.get_index());
  EXPECT_LT(early_eval->calls(), 35);
  EXPECT_NE(early_log.find("C["), std::string::npos);

  auto early_null_eval = std::make_shared<DominantMoveEvaluator>();
  MCTSPlayer early_null_player(
      early_null_eval, kPlayouts, /*eval_mode=*/true, /*use_pcr=*/false, 0, 0,
      kDefaultScoreUtilityWeight, /*score_only=*/false, /*min_pass_stones=*/0,
      0.0f, /*num_search_threads=*/1, MCTSPlayer::EarlyStop::kEnabled);
  const game::Action early_null_move =
      early_null_player.get_move(root, nullptr);
  EXPECT_EQ(early_null_move.get_index(), ref_move.get_index());
  EXPECT_LT(early_null_eval->calls(), 35);

  // Training mode (!eval_mode) ignores EarlyStop::kEnabled.
  auto train_eval = std::make_shared<DominantMoveEvaluator>();
  MCTSPlayer train_player(train_eval, kPlayouts, /*eval_mode=*/false,
                          /*use_pcr=*/false, 0, 0, kDefaultScoreUtilityWeight,
                          /*score_only=*/false, /*min_pass_stones=*/0, 0.0f,
                          /*num_search_threads=*/1,
                          MCTSPlayer::EarlyStop::kEnabled);
  (void)train_player.get_move(root, nullptr);
  EXPECT_EQ(train_eval->calls(), kPlayouts + 1);

  // eval_state runs the full budget even when EarlyStop::kEnabled is set.
  auto state_eval = std::make_shared<DominantMoveEvaluator>();
  MCTSPlayer eval_state_player(
      state_eval, kPlayouts, /*eval_mode=*/true, /*use_pcr=*/false, 0, 0,
      kDefaultScoreUtilityWeight, /*score_only=*/false, /*min_pass_stones=*/0,
      0.0f, /*num_search_threads=*/1, MCTSPlayer::EarlyStop::kEnabled);
  const AbstractPlayer::EvalResult result =
      eval_state_player.eval_state(root, nullptr);
  EXPECT_EQ(result.best_move.get_index(), kDominantMove);
  EXPECT_EQ(state_eval->calls(), kPlayouts + 1);
}

TEST(GameTest, GtpUndoAndSetPlayoutsCommands) {
  auto eval = std::make_shared<UniformEvaluator>();
  auto engine = std::make_shared<MCTSPlayer>(eval, /*playouts=*/8,
                                             /*eval_mode=*/true);
  EXPECT_THROW(engine->set_playouts(0), std::invalid_argument);
  EXPECT_THROW(engine->set_playouts(-3), std::invalid_argument);

  GTP gtp(engine);
  std::istringstream in(
      "known_command undo\n"
      "known_command set_playouts\n"
      "list_commands\n"
      "undo\n"
      "undo extra\n"
      "set_coupons 6.0 0.5 4\n"
      "play b e5\n"
      "play w coupon\n"
      "show_coupons\n"
      "undo\n"
      "show_coupons\n"
      "showboard\n"
      "play w resign\n"
      "undo\n"
      "undo\n"
      "undo\n"
      "set_playouts\n"
      "set_playouts 0\n"
      "set_playouts -4\n"
      "set_playouts abc\n"
      "set_playouts 15\n"
      "genmove b\n"
      "quit\n");
  std::ostringstream out;
  std::ostringstream err;
  gtp.run(in, out, err);

  const std::string output = out.str();
  std::vector<std::string> responses;
  std::size_t start = 0;
  while (start < output.size()) {
    const std::size_t pos = output.find("\n\n", start);
    if (pos == std::string::npos) {
      break;
    }
    responses.push_back(output.substr(start, pos - start));
    start = pos + 2;
  }
  ASSERT_EQ(responses.size(), 23U);
  EXPECT_EQ(responses[0], "= true");
  EXPECT_EQ(responses[1], "= true");
  EXPECT_NE(responses[2].find("\nundo\n"), std::string::npos);
  EXPECT_NE(responses[2].find("\nset_playouts\n"), std::string::npos);
  EXPECT_EQ(responses[3], "? cannot undo");
  EXPECT_EQ(responses[4], "? undo takes no arguments");
  EXPECT_EQ(responses[5], "=");
  EXPECT_EQ(responses[6], "=");
  EXPECT_EQ(responses[7], "=");
  EXPECT_EQ(responses[8], "= top 5.5 step 0.5 remaining 3 diff -6");
  // Undo coupon restores stack and diff.
  EXPECT_EQ(responses[9], "=");
  EXPECT_EQ(responses[10], "= top 6 step 0.5 remaining 4 diff 0");
  EXPECT_NE(responses[11].find("Turn:      White (O)"), std::string::npos);
  EXPECT_NE(responses[11].find("Last move: B E5"), std::string::npos);
  // Undo after resign restores live game, then undo back to empty history.
  EXPECT_EQ(responses[12], "=");
  EXPECT_EQ(responses[13], "=");
  EXPECT_EQ(responses[14], "=");
  EXPECT_EQ(responses[15], "? cannot undo");
  // Invalid and valid set_playouts commands.
  EXPECT_EQ(responses[16], "? invalid playouts");
  EXPECT_EQ(responses[17], "? invalid playouts");
  EXPECT_EQ(responses[18], "? invalid playouts");
  EXPECT_EQ(responses[19], "? invalid playouts");
  EXPECT_EQ(responses[20], "=");
  EXPECT_EQ(responses[21].rfind("= ", 0), 0U);
  EXPECT_EQ(responses[22], "=");

  // Confirm genmove ran 15 playouts after set_playouts 15.
  const std::string err_text = err.str();
  const std::size_t open = err_text.find("C[");
  const std::size_t close = err_text.find(']', open);
  ASSERT_NE(open, std::string::npos);
  ASSERT_NE(close, std::string::npos);
  int logged_visits = 0;
  std::istringstream ss(err_text.substr(open + 2, close - open - 2));
  std::string token;
  while (std::getline(ss, token, ',')) {
    int idx = -1;
    int count = 0;
    std::istringstream pair_ss(token);
    if (pair_ss >> idx >> count) {
      logged_visits += count;
    }
  }
  EXPECT_EQ(logged_visits, 15);

  // Engines that do not override set_playouts return a GTP error.
  auto random_engine = std::make_shared<RandomPlayer>();
  GTP random_gtp(random_engine);
  std::istringstream rand_in("set_playouts 10\nquit\n");
  std::ostringstream rand_out;
  std::ostringstream rand_err;
  random_gtp.run(rand_in, rand_out, rand_err);
  EXPECT_NE(rand_out.str().find("? set_playouts is not supported\n\n"),
            std::string::npos);
}

TEST(GameTest, MatchConfigRejectsSnappedCouponGapAndResignOpening) {
  auto p1 = std::make_shared<RandomPlayer>();
  auto p2 = std::make_shared<RandomPlayer>();

  MatchConfig snapped_bad;
  snapped_bad.randomize_environment = true;
  snapped_bad.empty_stack_prob = 0.0f;
  snapped_bad.coupon_step = 0.33336f;
  snapped_bad.min_top_coupon = 1.0f;
  snapped_bad.max_top_coupon = 1.00009f;
  EXPECT_THROW((void)Match(p1, p2, snapped_bad), std::invalid_argument);

  MatchConfig resign_opening;
  resign_opening.opening_moves = {
      game::Action(game::Color::kBlack, game::ActionType::kResign),
  };
  EXPECT_THROW((void)Match(p1, p2, resign_opening), std::invalid_argument);
}

TEST(GameTest, GameStateAndMatchRejectOutOfRangeKomiAndCoupons) {
  EXPECT_THROW((void)game::GameState(2e6f), std::invalid_argument);
  EXPECT_THROW((void)game::GameState(-2e6f), std::invalid_argument);
  EXPECT_THROW((void)game::GameState(0.0f, game::CouponConfig{2e6f, 0.5f, 1}),
               std::invalid_argument);
  EXPECT_THROW((void)game::GameState(0.0f, game::CouponConfig{1.0f, 2e6f, 1}),
               std::invalid_argument);
  EXPECT_NO_THROW((void)game::GameState(game::kMaxConfigMagnitude));

  auto p1 = std::make_shared<RandomPlayer>();
  auto p2 = std::make_shared<RandomPlayer>();
  MatchConfig huge_komi;
  huge_komi.komi = 2e6f;
  EXPECT_THROW((void)Match(p1, p2, huge_komi), std::invalid_argument);
}

TEST(GameTest, AtomicSgfWriteProducesTargetAndLeavesNoTempFile) {
  auto p1 = std::make_shared<RandomPlayer>();
  auto p2 = std::make_shared<RandomPlayer>();
  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() /
      ("roost_atomic_sgf_" + std::to_string(stamp));
  MatchConfig atomic_cfg;
  atomic_cfg.output_dir = tmp_dir.string();
  Match atomic_match(p1, p2, atomic_cfg);
  (void)atomic_match.run(7);

  EXPECT_TRUE(std::filesystem::exists(tmp_dir / "7.sgf"));
  int entry_count = 0;
  for (const std::filesystem::directory_entry& entry :
       std::filesystem::directory_iterator(tmp_dir)) {
    EXPECT_EQ(entry.path().filename(), "7.sgf");
    ++entry_count;
  }
  EXPECT_EQ(entry_count, 1);
  std::filesystem::remove_all(tmp_dir);
}

TEST(GameTest, ZobristRejectsInvalidSizesAndUsesSixtyFourBitEntropy) {
  EXPECT_THROW((void)Zobrist(-1), std::invalid_argument);
  auto small_zobrist = std::make_shared<Zobrist>(10);
  EXPECT_THROW((void)game::GameState(7.5f, small_zobrist),
               std::invalid_argument);
  const Zobrist full_zobrist(game::kNumBoardPoints * 2 + 1);
  if constexpr (sizeof(std::size_t) >= 8) {
    bool saw_high_bits = false;
    for (std::size_t i = 0; i < full_zobrist.size(); ++i) {
      if ((full_zobrist.get_value(i) >> 32U) != 0U) {
        saw_high_bits = true;
        break;
      }
    }
    EXPECT_TRUE(saw_high_bits);
  }
}

TEST(GameTest, RandomPlayerThrowsOnFinishedGame) {
  RandomPlayer player;
  game::GameState finished(7.5f);
  finished.move(game::Action(game::Color::kBlack, game::ActionType::kPass));
  finished.move(game::Action(game::Color::kWhite, game::ActionType::kPass));
  ASSERT_TRUE(finished.done());
  EXPECT_THROW((void)player.get_move(finished), std::logic_error);
}

TEST(GameTest, ActionToStringUsesGoCoordinates) {
  EXPECT_EQ(game::Action::from_action("play b d4").to_string(), "PLAY B D4");
  EXPECT_EQ(game::Action::from_action("play w j9").to_string(), "PLAY W J9");
  EXPECT_EQ(game::Action::from_action("play b a1").to_string(), "PLAY B A1");
}

}  // namespace
