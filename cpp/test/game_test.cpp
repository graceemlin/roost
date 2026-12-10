#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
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

}  // namespace
