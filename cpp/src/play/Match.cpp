#include "play/Match.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ios>
#include <limits>
#include <locale>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/AbstractPlayer.h"

namespace {

constexpr float kScoreDrawEps = 1e-4f;
constexpr float kSgfPrecisionScale = 10000.0f;

float SnapForSgf(float value) {
  const float rounded =
      std::round(value * kSgfPrecisionScale) / kSgfPrecisionScale;
  return std::abs(rounded) < 1e-6f ? 0.0f : rounded;
}

std::string FormatSgfFloat(float value) {
  if (std::abs(value) < 1e-6f) {
    return "0";
  }
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << std::fixed << std::setprecision(4) << value;
  std::string str = oss.str();
  while (!str.empty() && str.back() == '0') {
    str.pop_back();
  }
  if (!str.empty() && str.back() == '.') {
    str.pop_back();
  }
  if (str == "-0" || str.empty()) {
    return "0";
  }
  return str;
}

std::string FormatSgfResult(const game::GameState& state, bool resigned) {
  if (resigned) {
    return state.winner() == game::Color::kBlack ? "RE[B+R]" : "RE[W+R]";
  }
  const float score = state.score();
  if (state.winner() == game::Color::kEmpty ||
      std::abs(score) <= kScoreDrawEps) {
    return "RE[0]";
  }
  if (state.winner() == game::Color::kBlack) {
    return "RE[B+" + FormatSgfFloat(std::abs(score)) + "]";
  }
  return "RE[W+" + FormatSgfFloat(std::abs(score)) + "]";
}

bool IsBoundedFinite(const float value) {
  return std::isfinite(value) && std::abs(value) <= game::kMaxConfigMagnitude;
}

std::pair<double, double> CouponCountBounds(const float min_top_coupon,
                                            const float max_top_coupon,
                                            const float snapped_step) {
  const auto d_step = static_cast<double>(snapped_step);
  const double lo_d = std::max(
      1.0, std::ceil(static_cast<double>(min_top_coupon) / d_step - 1e-9));
  const double hi_d =
      std::min(static_cast<double>(game::kMaxCoupons),
               std::floor(static_cast<double>(max_top_coupon) / d_step + 1e-9));
  return {lo_d, hi_d};
}

std::uint64_t NextTempSuffix() {
  static const std::uint64_t kProcessNonce = []() {
    std::random_device rd;
    return (static_cast<std::uint64_t>(rd()) << 32U) ^
           static_cast<std::uint64_t>(rd());
  }();
  static std::atomic<std::uint64_t> counter{0};
  return kProcessNonce ^ counter.fetch_add(1, std::memory_order_relaxed);
}

void ValidateMatchConfig(const MatchConfig& cfg) {
  if (!IsBoundedFinite(cfg.komi)) {
    throw std::invalid_argument(
        "MatchConfig komi must be finite and within [-1e6, 1e6]");
  }
  if (!IsBoundedFinite(cfg.coupon_config.top_coupon) ||
      cfg.coupon_config.top_coupon < 0.0f ||
      !IsBoundedFinite(cfg.coupon_config.coupon_step) ||
      cfg.coupon_config.coupon_step < 0.0f ||
      cfg.coupon_config.num_coupons < 0 ||
      cfg.coupon_config.num_coupons > game::kMaxCoupons) {
    throw std::invalid_argument("MatchConfig has invalid CouponConfig");
  }
  for (const game::Action& opening_move : cfg.opening_moves) {
    if (opening_move.get_type() == game::ActionType::kResign) {
      throw std::invalid_argument(
          "MatchConfig opening_moves cannot contain resign");
    }
  }
  if (!std::isfinite(cfg.no_resign_pct) || cfg.no_resign_pct < 0.0f ||
      cfg.no_resign_pct > 1.0f) {
    throw std::invalid_argument("MatchConfig no_resign_pct must be in [0, 1]");
  }
  if (cfg.randomize_environment) {
    if (!IsBoundedFinite(cfg.min_komi) || !IsBoundedFinite(cfg.max_komi) ||
        cfg.min_komi > cfg.max_komi) {
      throw std::invalid_argument("MatchConfig komi range is invalid");
    }
    if (!IsBoundedFinite(cfg.min_top_coupon) ||
        !IsBoundedFinite(cfg.max_top_coupon) || cfg.min_top_coupon < 0.0f ||
        cfg.min_top_coupon > cfg.max_top_coupon) {
      throw std::invalid_argument("MatchConfig top_coupon range is invalid");
    }
    if (!IsBoundedFinite(cfg.coupon_step) || cfg.coupon_step < 0.0f) {
      throw std::invalid_argument("MatchConfig coupon_step must be >= 0");
    }
    if (!std::isfinite(cfg.empty_stack_prob) || cfg.empty_stack_prob < 0.0f ||
        cfg.empty_stack_prob > 1.0f) {
      throw std::invalid_argument(
          "MatchConfig empty_stack_prob must be in [0, 1]");
    }
    const float snapped_step = SnapForSgf(cfg.coupon_step);
    if (cfg.empty_stack_prob < 1.0f && cfg.max_top_coupon > 0.0f &&
        snapped_step > 0.0f) {
      const auto [lo_d, hi_d] = CouponCountBounds(
          cfg.min_top_coupon, cfg.max_top_coupon, snapped_step);
      if (lo_d > hi_d) {
        throw std::invalid_argument(
            "MatchConfig has no valid coupon stack multiple in "
            "[min_top_coupon, max_top_coupon]");
      }
    }
  }
}

}  // namespace

std::vector<MatchConfig> BuildPairedOpenings(const int games,
                                             const std::string& save_dir,
                                             const std::uint32_t seed) {
  if (games < 0) {
    throw std::invalid_argument("BuildPairedOpenings games must be >= 0");
  }
  const int num_pairs = (games / 2) + (games % 2);
  std::vector<MatchConfig> pair_configs;
  pair_configs.reserve(static_cast<std::size_t>(num_pairs));
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> coord_dist(2, 6);
  std::uniform_int_distribution<int> stack_steps_dist(4, 28);
  std::uniform_real_distribution<float> unit_dist(0.0f, 1.0f);
  for (int p = 0; p < num_pairs; ++p) {
    MatchConfig cfg;
    cfg.komi = kDefaultMatchKomi;
    cfg.resign_enabled = false;
    cfg.output_dir = save_dir;
    if (unit_dist(rng) >= 0.25f) {
      const int steps = stack_steps_dist(rng);
      cfg.coupon_config =
          game::CouponConfig{static_cast<float>(steps) * 0.5f, 0.5f, steps};
    }
    const int bx = coord_dist(rng);
    const int by = coord_dist(rng);
    int wx = coord_dist(rng);
    int wy = coord_dist(rng);
    while (wx == bx && wy == by) {
      wx = coord_dist(rng);
      wy = coord_dist(rng);
    }
    cfg.opening_moves = {
        game::Action(game::Color::kBlack, game::ActionType::kPlay, bx, by),
        game::Action(game::Color::kWhite, game::ActionType::kPlay, wx, wy),
    };
    pair_configs.push_back(std::move(cfg));
  }
  return pair_configs;
}

Match::Match(std::shared_ptr<AbstractPlayer> black,
             std::shared_ptr<AbstractPlayer> white, MatchConfig config)
    : players_{std::move(white), std::move(black)},
      config_(std::move(config)),
      gen_(rd_()) {
  if (players_[0] == nullptr || players_[1] == nullptr) {
    throw std::invalid_argument("Match requires non-null black and white");
  }
  ValidateMatchConfig(config_);
}

void Match::SampleEnvironment(float* komi, game::CouponConfig* coupon_config) {
  if (!config_.randomize_environment) {
    *komi = SnapForSgf(config_.komi);
    *coupon_config =
        game::CouponConfig{SnapForSgf(config_.coupon_config.top_coupon),
                           SnapForSgf(config_.coupon_config.coupon_step),
                           config_.coupon_config.num_coupons};
    return;
  }

  // Sample komi on half-point increments within [min_komi, max_komi] when safe.
  const double min_half_d =
      std::ceil(static_cast<double>(config_.min_komi) * 2.0);
  const double max_half_d =
      std::floor(static_cast<double>(config_.max_komi) * 2.0);
  const auto int_min_d = static_cast<double>(std::numeric_limits<int>::min());
  const auto int_max_d = static_cast<double>(std::numeric_limits<int>::max());
  if (min_half_d <= max_half_d && min_half_d >= int_min_d &&
      max_half_d <= int_max_d) {
    std::uniform_int_distribution<int> komi_dist(static_cast<int>(min_half_d),
                                                 static_cast<int>(max_half_d));
    *komi = SnapForSgf(static_cast<float>(komi_dist(gen_)) * 0.5f);
  } else {
    std::uniform_real_distribution<float> komi_dist(config_.min_komi,
                                                    config_.max_komi);
    *komi = SnapForSgf(komi_dist(gen_));
  }

  std::uniform_real_distribution<float> unit_dist(0.0f, 1.0f);
  if (unit_dist(gen_) < config_.empty_stack_prob ||
      config_.max_top_coupon <= 0.0f) {
    *coupon_config =
        game::CouponConfig{0.0f, SnapForSgf(config_.coupon_step), 0};
    return;
  }

  const float step = SnapForSgf(config_.coupon_step);
  float top = 0.0f;
  int count = 0;
  if (step > 0.0f) {
    const auto [lo_d, hi_d] =
        CouponCountBounds(config_.min_top_coupon, config_.max_top_coupon, step);
    std::uniform_int_distribution<int> step_dist(static_cast<int>(lo_d),
                                                 static_cast<int>(hi_d));
    count = step_dist(gen_);
    top = SnapForSgf(static_cast<float>(count) * step);
  } else {
    std::uniform_real_distribution<float> top_dist(config_.min_top_coupon,
                                                   config_.max_top_coupon);
    std::uniform_int_distribution<int> count_dist(1, game::kMaxCoupons);
    top = SnapForSgf(top_dist(gen_));
    count = count_dist(gen_);
  }
  *coupon_config = game::CouponConfig{top, step, count};
}

float Match::run(int game_id) {
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  const float random_pct = dist(gen_);

  float game_komi = config_.komi;
  game::CouponConfig game_coupons = config_.coupon_config;
  SampleEnvironment(&game_komi, &game_coupons);

  // Construct GameState before serializing SGF metadata so header values match
  // GameState's internal zero-snapping and precision bit-for-bit on replay.
  game::GameState state(game_komi, game_coupons);

  std::string sgf_string = "(;GM[1]FF[4]CA[UTF-8]AP[Roost:EnvGo]ST[2]\n";
  sgf_string += "RU[Chinese]SZ[" + std::to_string(game::kBoardSize) + "]KM[" +
                FormatSgfFloat(state.get_komi()) + "]CT[" +
                FormatSgfFloat(state.get_top_coupon()) + "]CD[" +
                FormatSgfFloat(state.get_coupon_step()) + "]CN[" +
                std::to_string(state.get_remaining_coupons()) + "]\n";
  sgf_string += "PW[White]PB[Black]\n";

  for (const game::Action& opening_move : config_.opening_moves) {
    if (state.done() || !state.is_legal_action(opening_move)) {
      throw std::invalid_argument("MatchConfig contains illegal opening move");
    }
    state.move(opening_move);
    sgf_string += opening_move.to_sgf_string() + "\n";
  }

  std::string temp_string;
  int black_resign_moves = 0;
  int white_resign_moves = 0;
  bool resigned = false;

  while (!state.done()) {
    const game::Color turn = state.get_turn();
    const int turn_index = (turn == game::Color::kBlack) ? 1 : 0;

    const bool should_resign =
        config_.resign_enabled && random_pct > config_.no_resign_pct &&
        ((turn == game::Color::kBlack &&
          black_resign_moves >= kResignConsecutiveMoves) ||
         (turn == game::Color::kWhite &&
          white_resign_moves >= kResignConsecutiveMoves));

    if (should_resign) {
      state.move(game::Action(turn, game::ActionType::kResign));
      resigned = true;
    } else {
      temp_string.clear();
      const game::Action move =
          players_[turn_index]->get_move(state, &temp_string);
      const float winrate = players_[turn_index]->get_wr(state);
      if (winrate > (1.0f - kResignThreshold)) {
        ++white_resign_moves;
      } else {
        white_resign_moves = 0;
      }
      if (winrate < kResignThreshold) {
        ++black_resign_moves;
      } else {
        black_resign_moves = 0;
      }
      if (move.get_type() == game::ActionType::kResign) {
        resigned = true;
      }
      state.move(move);
      if (!resigned) {
        sgf_string += move.to_sgf_string() + temp_string;
        if (sgf_string.back() != '\n') {
          sgf_string.push_back('\n');
        }
      }
    }
  }

  sgf_string += FormatSgfResult(state, resigned) + ")\n";
  players_[0]->reset();
  players_[1]->reset();

  const std::filesystem::path out_dir =
      config_.output_dir.empty() ? std::filesystem::path(".")
                                 : std::filesystem::path(config_.output_dir);
  std::filesystem::create_directories(out_dir);
  const std::filesystem::path out_path =
      out_dir / (std::to_string(game_id) + ".sgf");
  const std::filesystem::path tmp_path =
      out_dir / (std::to_string(game_id) + ".sgf." +
                 std::to_string(NextTempSuffix()) + ".tmp");
  auto cleanup_tmp = [&tmp_path]() noexcept {
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
  };
  {
    std::ofstream outfile(tmp_path, std::ios::binary | std::ios::trunc);
    if (!outfile) {
      throw std::runtime_error("Failed to open SGF output file: " +
                               tmp_path.string());
    }
    outfile << sgf_string;
    outfile.flush();
    const bool write_ok = outfile.good();
    outfile.close();
    if (!write_ok || !outfile) {
      cleanup_tmp();
      throw std::runtime_error("Failed to write SGF output file: " +
                               tmp_path.string());
    }
  }
  std::error_code rename_ec;
  std::filesystem::rename(tmp_path, out_path, rename_ec);
  if (rename_ec) {
    cleanup_tmp();
    throw std::runtime_error(
        "Failed to rename SGF output file: " + out_path.string() + " (" +
        rename_ec.message() + ")");
  }

  if (resigned) {
    return state.winner() == game::Color::kBlack ? 1.0f : -1.0f;
  }
  return state.score();
}
