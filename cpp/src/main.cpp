#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "game/Action.h"
#include "game/game_defs.h"
#include "play/GTP.h"
#include "play/Match.h"
#include "player/AbstractPlayer.h"
#include "player/Evaluator.h"
#include "player/MCTSPlayer.h"
#include "player/MCTS_defs.h"
#include "player/NNEvaluator.h"

namespace {

namespace fs = std::filesystem;

MatchConfig BuildSelfPlayConfig(const std::string& save_dir,
                                bool randomize_env) {
  MatchConfig cfg;
  cfg.randomize_environment = randomize_env;
  cfg.resign_enabled = false;
  cfg.output_dir = save_dir;
  return cfg;
}

void GenerateData(int num_threads, int games, int playouts,
                  const std::string& model_file, const std::string& save_dir,
                  bool randomize_env, int min_pass_stones) {
  std::shared_ptr<Evaluator> eval = std::make_shared<NNEvaluator>(
      model_file,
      NNEvaluator::Options{.max_batch_size = std::clamp(num_threads, 1, 32)});
  auto win_counter = std::make_shared<std::atomic<int>>(0);
  auto game_counter = std::make_shared<std::atomic<int>>(0);
  const auto start = std::chrono::system_clock::now();
  const MatchConfig match_cfg = BuildSelfPlayConfig(save_dir, randomize_env);
  fs::create_directories(save_dir);

  auto task = [eval, num_threads, playouts, match_cfg, min_pass_stones,
               win_counter, game_counter, start](int tid, int total_games) {
    std::shared_ptr<AbstractPlayer> black = std::make_shared<MCTSPlayer>(
        eval, playouts, /*eval_mode=*/false, /*use_pcr=*/false, /*pcr_small=*/0,
        /*pcr_big=*/0, kDefaultScoreUtilityWeight, /*score_only=*/false,
        min_pass_stones, kDefaultDynamicScoreUtilityWeight);
    std::shared_ptr<AbstractPlayer> white = std::make_shared<MCTSPlayer>(
        eval, playouts, /*eval_mode=*/false, /*use_pcr=*/false, /*pcr_small=*/0,
        /*pcr_big=*/0, kDefaultScoreUtilityWeight, /*score_only=*/false,
        min_pass_stones, kDefaultDynamicScoreUtilityWeight);
    Match m(black, white, match_cfg);

    for (int i = tid; i < total_games; i += num_threads) {
      const float res = m.run(i);
      const int done_games = game_counter->fetch_add(1) + 1;
      if (res > 0.0f) {
        win_counter->fetch_add(1);
      }
      const auto end = std::chrono::system_clock::now();
      const std::chrono::duration<double> elapsed_seconds = end - start;
      std::cout << black->get_eval_time() + white->get_eval_time() << " Game "
                << i << ": " << res << "; " << win_counter->load() << "/"
                << done_games << "; " << (elapsed_seconds.count() / done_games)
                << std::endl;
    }
  };
  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int i = 0; i < num_threads; ++i) {
    threads.emplace_back(task, i, games);
  }
  for (auto& worker : threads) {
    worker.join();
  }
}

void GenerateDataPcr(int num_threads, int games, int small, int big,
                     const std::string& model_file, const std::string& save_dir,
                     bool randomize_env, int min_pass_stones) {
  std::shared_ptr<Evaluator> eval = std::make_shared<NNEvaluator>(
      model_file,
      NNEvaluator::Options{.max_batch_size = std::clamp(num_threads, 1, 96)});
  auto win_counter = std::make_shared<std::atomic<int>>(0);
  auto game_counter = std::make_shared<std::atomic<int>>(0);
  const auto start = std::chrono::system_clock::now();
  const MatchConfig match_cfg = BuildSelfPlayConfig(save_dir, randomize_env);
  fs::create_directories(save_dir);

  auto task = [eval, num_threads, small, big, match_cfg, min_pass_stones,
               win_counter, game_counter, start](int tid, int total_games) {
    std::shared_ptr<AbstractPlayer> black = std::make_shared<MCTSPlayer>(
        eval, -1, /*eval_mode=*/false, /*use_pcr=*/true, small, big,
        kDefaultScoreUtilityWeight, /*score_only=*/false, min_pass_stones,
        kDefaultDynamicScoreUtilityWeight);
    std::shared_ptr<AbstractPlayer> white = std::make_shared<MCTSPlayer>(
        eval, -1, /*eval_mode=*/false, /*use_pcr=*/true, small, big,
        kDefaultScoreUtilityWeight, /*score_only=*/false, min_pass_stones,
        kDefaultDynamicScoreUtilityWeight);
    Match m(black, white, match_cfg);

    for (int i = tid; i < total_games; i += num_threads) {
      const float res = m.run(i);
      const int done_games = game_counter->fetch_add(1) + 1;
      if (res > 0.0f) {
        win_counter->fetch_add(1);
      }
      const auto end = std::chrono::system_clock::now();
      const std::chrono::duration<double> elapsed_seconds = end - start;
      std::cout << black->get_eval_time() + white->get_eval_time() << " "
                << elapsed_seconds.count() << "\n"
                << "Game " << i << ": " << res << "; " << win_counter->load()
                << "/" << done_games << "; "
                << (elapsed_seconds.count() / done_games) << std::endl;
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int i = 0; i < num_threads; ++i) {
    threads.emplace_back(task, i, games);
  }
  for (auto& worker : threads) {
    worker.join();
  }
}

bool ParseSelfPlayFlags(int argc, char* argv[], int start_idx, bool* randomize,
                        int* min_pass_stones) {
  for (int i = start_idx; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--no-randomize") {
      *randomize = false;
    } else if (arg == "--min-pass-stones") {
      if (i + 1 >= argc) {
        std::cout << "--min-pass-stones requires an integer argument\n";
        return false;
      }
      const std::string val_str = argv[++i];
      try {
        std::size_t pos = 0;
        const int parsed = std::stoi(val_str, &pos);
        if (pos != val_str.size() || parsed < 0 ||
            parsed > game::kNumBoardPoints) {
          std::cout << "Invalid --min-pass-stones value: " << val_str << "\n";
          return false;
        }
        *min_pass_stones = parsed;
      } catch (const std::exception&) {
        std::cout << "Invalid --min-pass-stones value: " << val_str << "\n";
        return false;
      }
    } else {
      std::cout << "Unknown flag: " << arg << "\n";
      return false;
    }
  }
  return true;
}

int TestStrength(const std::string& model1_file, const std::string& model2_file,
                 int num_threads, int games, int playouts,
                 const std::string& save_dir) {
  const int eval_batch_size = std::clamp(num_threads, 1, 16);
  std::shared_ptr<Evaluator> model1_eval = std::make_shared<NNEvaluator>(
      model1_file, NNEvaluator::Options{.max_batch_size = eval_batch_size});
  std::shared_ptr<Evaluator> model2_eval = std::make_shared<NNEvaluator>(
      model2_file, NNEvaluator::Options{.max_batch_size = eval_batch_size});
  auto win_counter = std::make_shared<std::atomic<int>>(0);
  auto game_counter = std::make_shared<std::atomic<int>>(0);
  const auto start = std::chrono::system_clock::now();
  fs::create_directories(save_dir);

  // Build deterministic, color-paired Environmental Go opening setups so every
  // pair (2p, 2p+1) tests both models on the exact same coupon stack and 2-ply
  // inner-5x5 opening with swapped colors (avoiding duplicate deterministic
  // games while keeping full-strength argmax eval_mode=true).
  const int num_pairs = (games + 1) / 2;
  std::vector<MatchConfig> pair_configs;
  pair_configs.reserve(static_cast<std::size_t>(num_pairs));
  std::mt19937 rng(2026);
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

  auto task = [model1_eval, model2_eval, num_threads, &pair_configs,
               win_counter, game_counter,
               start](int tid, int total_games, int num_playouts) {
    std::shared_ptr<AbstractPlayer> player1 = std::make_shared<MCTSPlayer>(
        model1_eval, num_playouts, /*eval_mode=*/true, /*use_pcr=*/false,
        /*pcr_small=*/0, /*pcr_big=*/0, kDefaultScoreUtilityWeight,
        /*score_only=*/false, /*min_pass_stones=*/0,
        kDefaultDynamicScoreUtilityWeight);
    std::shared_ptr<AbstractPlayer> player2 = std::make_shared<MCTSPlayer>(
        model2_eval, num_playouts, /*eval_mode=*/true, /*use_pcr=*/false,
        /*pcr_small=*/0, /*pcr_big=*/0, kDefaultScoreUtilityWeight,
        /*score_only=*/false, /*min_pass_stones=*/0,
        kDefaultDynamicScoreUtilityWeight);
    for (int i = tid; i < total_games; i += num_threads) {
      const MatchConfig& cfg = pair_configs[static_cast<std::size_t>(i / 2)];
      const float res = (i % 2 == 0) ? Match(player1, player2, cfg).run(i)
                                     : Match(player2, player1, cfg).run(i);
      const int done_games = game_counter->fetch_add(1) + 1;
      if ((i % 2 == 0 && res > 0.0f) || (i % 2 == 1 && res < 0.0f)) {
        win_counter->fetch_add(1);
      }
      const auto end = std::chrono::system_clock::now();
      const std::chrono::duration<double> elapsed_seconds = end - start;
      std::cout << res << "; " << win_counter->load() << "/" << done_games
                << "; " << (elapsed_seconds.count() / done_games) << std::endl;
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int i = 0; i < num_threads; ++i) {
    threads.emplace_back(task, i, games, playouts);
  }
  for (auto& worker : threads) {
    worker.join();
  }
  return win_counter->load();
}

void RunGtp(const std::string& model_file, int playouts, float c_score,
            bool score_only) {
  std::shared_ptr<Evaluator> eval = std::make_shared<NNEvaluator>(
      model_file, NNEvaluator::Options{.max_batch_size = 1});
  std::shared_ptr<AbstractPlayer> engine = std::make_shared<MCTSPlayer>(
      eval, playouts, /*eval_mode=*/true, /*use_pcr=*/false, /*pcr_small=*/0,
      /*pcr_big=*/0, c_score, score_only, /*min_pass_stones=*/0,
      kDefaultDynamicScoreUtilityWeight);
  GTP gtp_runner(engine);
  gtp_runner.run();
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc < 3) {
    std::cout << "Incorrect usage\n";
    return -1;
  }
  const std::string command = argv[1];
  if (command == "generate_data") {
    if (argc < 7) {
      std::cout << "generate_data usage: ./roost generate_data <model_file> "
                   "<num_games> <num_threads> <playouts> <save_directory> "
                   "[--no-randomize] [--min-pass-stones <int>]\n";
      return -1;
    }
    bool randomize = true;
    int min_pass_stones = kDefaultSelfPlayMinPassStones;
    if (!ParseSelfPlayFlags(argc, argv, 7, &randomize, &min_pass_stones)) {
      return -1;
    }
    GenerateData(std::stoi(argv[4]), std::stoi(argv[3]), std::stoi(argv[5]),
                 argv[2], argv[6], randomize, min_pass_stones);
    return 0;
  }
  if (command == "generate_data_pcr") {
    if (argc < 8) {
      std::cout << "generate_data_pcr usage: ./roost generate_data_pcr "
                   "<model_file> <num_games> <num_threads> <n> <N> "
                   "<save_directory> [--no-randomize] "
                   "[--min-pass-stones <int>]\n";
      return -1;
    }
    bool randomize = true;
    int min_pass_stones = kDefaultSelfPlayMinPassStones;
    if (!ParseSelfPlayFlags(argc, argv, 8, &randomize, &min_pass_stones)) {
      return -1;
    }
    GenerateDataPcr(std::stoi(argv[4]), std::stoi(argv[3]), std::stoi(argv[5]),
                    std::stoi(argv[6]), argv[2], argv[7], randomize,
                    min_pass_stones);
    return 0;
  }
  if (command == "test_strength") {
    if (argc < 7) {
      std::cout << "test_strength usage: ./roost test_strength <model_1_file> "
                   "<model_2_file> <num_games> <num_threads> <num_playouts>\n";
      return -1;
    }
    std::cout << TestStrength(argv[2], argv[3], std::stoi(argv[5]),
                              std::stoi(argv[4]), std::stoi(argv[6]),
                              "test_strength")
              << std::endl;
    return 0;
  }
  if (command == "gtp") {
    if (argc < 4) {
      std::cout << "gtp usage: ./roost gtp <model_file> <playouts> "
                   "[--c-score <float>] [--score-only]\n";
      return -1;
    }
    int playouts = 0;
    try {
      std::size_t pos = 0;
      const std::string playouts_str = argv[3];
      playouts = std::stoi(playouts_str, &pos);
      if (pos != playouts_str.size() || playouts < 1) {
        std::cout << "Invalid playouts value: " << playouts_str << "\n";
        return -1;
      }
    } catch (const std::exception&) {
      std::cout << "Invalid playouts value: " << argv[3] << "\n";
      return -1;
    }
    float c_score = kDefaultScoreUtilityWeight;
    bool score_only = false;
    for (int i = 4; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--score-only") {
        score_only = true;
      } else if (arg == "--c-score") {
        if (i + 1 >= argc) {
          std::cout << "--c-score requires a float argument\n";
          return -1;
        }
        const std::string val_str = argv[++i];
        try {
          std::size_t pos = 0;
          c_score = std::stof(val_str, &pos);
          if (pos != val_str.size() || !std::isfinite(c_score) ||
              c_score < 0.0f) {
            std::cout << "Invalid --c-score value: " << val_str << "\n";
            return -1;
          }
        } catch (const std::exception&) {
          std::cout << "Invalid --c-score value: " << val_str << "\n";
          return -1;
        }
      } else {
        std::cout << "Unknown flag: " << arg << "\n";
        return -1;
      }
    }
    RunGtp(argv[2], playouts, c_score, score_only);
    return 0;
  }
  return -1;
}
