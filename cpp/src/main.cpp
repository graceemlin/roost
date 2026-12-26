#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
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
#include "player/SymmetryEvaluator.h"

#ifdef ROOST_HAS_LIBTORCH
#include "player/NNEvaluator.h"
#endif

#ifdef ROOST_HAS_ONNXRUNTIME
#include "player/OnnxEvaluator.h"
#endif

#if !defined(ROOST_HAS_LIBTORCH) && !defined(ROOST_HAS_ONNXRUNTIME)
#error "roost requires ROOST_HAS_LIBTORCH or ROOST_HAS_ONNXRUNTIME"
#endif

namespace {

namespace fs = std::filesystem;

constexpr int kMaxInt = std::numeric_limits<int>::max();

enum class ModelPrecision {
  kFloat32,
  kFloat16,
};

std::shared_ptr<Evaluator> CreateModelEvaluator(
    const std::string& model_file, const int max_batch_size,
    const ModelPrecision precision) {
  if (model_file.ends_with(".onnx")) {
#ifdef ROOST_HAS_ONNXRUNTIME
    const OnnxEvaluator::Precision ort_precision =
        (precision == ModelPrecision::kFloat16)
            ? OnnxEvaluator::Precision::kFloat16
            : OnnxEvaluator::Precision::kFloat32;
    return std::make_shared<OnnxEvaluator>(
        model_file, OnnxEvaluator::Options{.max_batch_size = max_batch_size,
                                           .precision = ort_precision});
#else
    (void)max_batch_size;
    (void)precision;
    throw std::runtime_error(
        "ONNX model '" + model_file +
        "' requires ONNX Runtime; rebuild with -DROOST_ENABLE_ONNXRUNTIME=ON");
#endif
  }
#ifdef ROOST_HAS_LIBTORCH
  const NNEvaluator::Precision torch_precision =
      (precision == ModelPrecision::kFloat16)
          ? NNEvaluator::Precision::kFloat16
          : NNEvaluator::Precision::kFloat32;
  return std::make_shared<NNEvaluator>(
      model_file, NNEvaluator::Options{.max_batch_size = max_batch_size,
                                       .precision = torch_precision});
#else
  (void)max_batch_size;
  (void)precision;
  throw std::runtime_error(
      "TorchScript model '" + model_file +
      "' requires LibTorch; rebuild with LibTorch or export to .onnx");
#endif
}

std::optional<int> ParseStrictInt(const std::string_view text,
                                  const int min_value, const int max_value) {
  if (text.empty()) {
    return std::nullopt;
  }
  int parsed = 0;
  const char* const begin = text.data();
  const char* const end = begin + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, parsed);
  if (ec != std::errc{} || ptr != end || parsed < min_value ||
      parsed > max_value) {
    return std::nullopt;
  }
  return parsed;
}

std::optional<int> ParseRequiredIntArg(const std::string_view name,
                                       const std::string_view raw,
                                       const int min_value,
                                       const int max_value) {
  const std::optional<int> parsed = ParseStrictInt(raw, min_value, max_value);
  if (!parsed.has_value()) {
    std::cerr << "Invalid " << name << " value: " << raw << '\n';
    return std::nullopt;
  }
  return parsed;
}

std::optional<std::uint32_t> ParseStrictUint32(const std::string_view text) {
  if (text.empty()) {
    return std::nullopt;
  }
  std::uint32_t parsed = 0;
  const char* const begin = text.data();
  const char* const end = begin + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, parsed);
  if (ec != std::errc{} || ptr != end) {
    return std::nullopt;
  }
  return parsed;
}

std::optional<std::uint32_t> ParseRequiredUint32Arg(
    const std::string_view name, const std::string_view raw) {
  const std::optional<std::uint32_t> parsed = ParseStrictUint32(raw);
  if (!parsed.has_value()) {
    std::cerr << "Invalid " << name << " value: " << raw << '\n';
    return std::nullopt;
  }
  return parsed;
}

class ThreadJoinGuard {
 public:
  explicit ThreadJoinGuard(std::vector<std::thread>* const threads)
      : threads_(threads) {}
  ThreadJoinGuard(const ThreadJoinGuard&) = delete;
  ThreadJoinGuard& operator=(const ThreadJoinGuard&) = delete;
  ~ThreadJoinGuard() {
    if (threads_ == nullptr) {
      return;
    }
    for (std::thread& worker : *threads_) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

 private:
  std::vector<std::thread>* threads_ = nullptr;
};

template <typename WorkerFn>
bool RunWorkers(const int num_threads, WorkerFn&& worker_fn) {
  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(num_threads));
  std::vector<std::exception_ptr> errors(static_cast<std::size_t>(num_threads));
  std::atomic<bool> stop_requested{false};
  {
    const ThreadJoinGuard join_guard(&threads);
    for (int i = 0; i < num_threads; ++i) {
      threads.push_back(
          std::thread([&worker_fn, &errors, &stop_requested, i]() {
            try {
              worker_fn(i, stop_requested);
            } catch (...) {
              errors[static_cast<std::size_t>(i)] = std::current_exception();
              stop_requested.store(true, std::memory_order_relaxed);
            }
          }));
    }
  }
  for (int i = 0; i < num_threads; ++i) {
    const std::exception_ptr& err = errors[static_cast<std::size_t>(i)];
    if (err != nullptr) {
      try {
        std::rethrow_exception(err);
      } catch (const std::exception& ex) {
        std::cerr << "Worker " << i << " failed: " << ex.what() << '\n';
      } catch (...) {
        std::cerr << "Worker " << i << " failed with unknown exception\n";
      }
      return false;
    }
  }
  return true;
}

MatchConfig BuildSelfPlayConfig(const std::string& save_dir,
                                bool randomize_env) {
  MatchConfig cfg;
  cfg.randomize_environment = randomize_env;
  cfg.resign_enabled = false;
  cfg.output_dir = save_dir;
  return cfg;
}

bool GenerateData(const int num_threads, const int games, const int playouts,
                  const std::string& model_file, const std::string& save_dir,
                  const bool randomize_env, const int min_pass_stones,
                  const ModelPrecision precision) {
  std::shared_ptr<Evaluator> eval = CreateModelEvaluator(
      model_file, std::clamp(num_threads, 1, 32), precision);
  auto win_counter = std::make_shared<std::atomic<int>>(0);
  auto game_counter = std::make_shared<std::atomic<int>>(0);
  const auto start = std::chrono::steady_clock::now();
  const MatchConfig match_cfg = BuildSelfPlayConfig(save_dir, randomize_env);
  fs::create_directories(save_dir);

  auto task = [eval, num_threads, games, playouts, match_cfg, min_pass_stones,
               win_counter, game_counter,
               start](const int tid, const std::atomic<bool>& stop_requested) {
    std::shared_ptr<AbstractPlayer> black = std::make_shared<MCTSPlayer>(
        eval, playouts, /*eval_mode=*/false, /*use_pcr=*/false, /*pcr_small=*/0,
        /*pcr_big=*/0, kDefaultScoreUtilityWeight, /*score_only=*/false,
        min_pass_stones, kDefaultDynamicScoreUtilityWeight);
    std::shared_ptr<AbstractPlayer> white = std::make_shared<MCTSPlayer>(
        eval, playouts, /*eval_mode=*/false, /*use_pcr=*/false, /*pcr_small=*/0,
        /*pcr_big=*/0, kDefaultScoreUtilityWeight, /*score_only=*/false,
        min_pass_stones, kDefaultDynamicScoreUtilityWeight);
    Match m(black, white, match_cfg);

    for (int i = tid;
         i < games && !stop_requested.load(std::memory_order_relaxed);
         i += num_threads) {
      const float res = m.run(i);
      const int done_games = game_counter->fetch_add(1) + 1;
      if (res > 0.0f) {
        win_counter->fetch_add(1);
      }
      const auto end = std::chrono::steady_clock::now();
      const std::chrono::duration<double> elapsed_seconds = end - start;
      std::cout << black->get_eval_time() + white->get_eval_time() << " Game "
                << i << ": " << res << "; " << win_counter->load() << "/"
                << done_games << "; " << (elapsed_seconds.count() / done_games)
                << std::endl;
    }
  };
  return RunWorkers(num_threads, task);
}

bool GenerateDataPcr(const int num_threads, const int games, const int small,
                     const int big, const std::string& model_file,
                     const std::string& save_dir, const bool randomize_env,
                     const int min_pass_stones,
                     const ModelPrecision precision) {
  std::shared_ptr<Evaluator> eval = CreateModelEvaluator(
      model_file, std::clamp(num_threads, 1, 96), precision);
  auto win_counter = std::make_shared<std::atomic<int>>(0);
  auto game_counter = std::make_shared<std::atomic<int>>(0);
  const auto start = std::chrono::steady_clock::now();
  const MatchConfig match_cfg = BuildSelfPlayConfig(save_dir, randomize_env);
  fs::create_directories(save_dir);

  auto task = [eval, num_threads, games, small, big, match_cfg, min_pass_stones,
               win_counter, game_counter,
               start](const int tid, const std::atomic<bool>& stop_requested) {
    std::shared_ptr<AbstractPlayer> black = std::make_shared<MCTSPlayer>(
        eval, -1, /*eval_mode=*/false, /*use_pcr=*/true, small, big,
        kDefaultScoreUtilityWeight, /*score_only=*/false, min_pass_stones,
        kDefaultDynamicScoreUtilityWeight);
    std::shared_ptr<AbstractPlayer> white = std::make_shared<MCTSPlayer>(
        eval, -1, /*eval_mode=*/false, /*use_pcr=*/true, small, big,
        kDefaultScoreUtilityWeight, /*score_only=*/false, min_pass_stones,
        kDefaultDynamicScoreUtilityWeight);
    Match m(black, white, match_cfg);

    for (int i = tid;
         i < games && !stop_requested.load(std::memory_order_relaxed);
         i += num_threads) {
      const float res = m.run(i);
      const int done_games = game_counter->fetch_add(1) + 1;
      if (res > 0.0f) {
        win_counter->fetch_add(1);
      }
      const auto end = std::chrono::steady_clock::now();
      const std::chrono::duration<double> elapsed_seconds = end - start;
      std::cout << black->get_eval_time() + white->get_eval_time() << " "
                << elapsed_seconds.count() << "\n"
                << "Game " << i << ": " << res << "; " << win_counter->load()
                << "/" << done_games << "; "
                << (elapsed_seconds.count() / done_games) << std::endl;
    }
  };
  return RunWorkers(num_threads, task);
}

bool ParseSelfPlayFlags(const int argc, char* argv[], const int start_idx,
                        bool* const randomize, int* const min_pass_stones,
                        ModelPrecision* const precision) {
  for (int i = start_idx; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--no-randomize") {
      *randomize = false;
    } else if (arg == "--fp16") {
      *precision = ModelPrecision::kFloat16;
    } else if (arg == "--min-pass-stones") {
      if (i + 1 >= argc) {
        std::cerr << "--min-pass-stones requires an integer argument\n";
        return false;
      }
      const std::optional<int> parsed = ParseRequiredIntArg(
          "--min-pass-stones", argv[++i], 0, game::kNumBoardPoints);
      if (!parsed.has_value()) {
        return false;
      }
      *min_pass_stones = *parsed;
    } else {
      std::cerr << "Unknown flag: " << arg << '\n';
      return false;
    }
  }
  return true;
}

bool ParseSymmetryFlag(const int argc, char* argv[], int* const index,
                       SymmetryEvaluator::Mode* const symmetry_mode) {
  if (*index + 1 >= argc) {
    std::cerr << "--symmetry requires a mode (none, random, average)\n";
    return false;
  }
  const std::string_view raw = argv[++(*index)];
  const std::optional<SymmetryEvaluator::Mode> parsed = ParseSymmetryMode(raw);
  if (!parsed.has_value()) {
    std::cerr << "Invalid --symmetry value: " << raw << '\n';
    return false;
  }
  *symmetry_mode = *parsed;
  return true;
}

std::shared_ptr<Evaluator> MaybeWrapSymmetry(
    std::shared_ptr<Evaluator> eval, const SymmetryEvaluator::Mode mode,
    const std::optional<std::uint32_t> seed = std::nullopt) {
  if (mode == SymmetryEvaluator::Mode::kNone) {
    return eval;
  }
  return std::make_shared<SymmetryEvaluator>(std::move(eval), mode, seed);
}

int ResolveEvalBatchSize(const int num_threads,
                         const SymmetryEvaluator::Mode symmetry_mode) {
  const int min_batch = (symmetry_mode == SymmetryEvaluator::Mode::kAverage)
                            ? kNumDihedralSymmetries
                            : 1;
  return std::clamp(std::max(num_threads, min_batch), 1, 16);
}

std::optional<int> TestStrength(const std::string& model1_file,
                                const std::string& model2_file,
                                const int num_threads, const int games,
                                const int playouts, const std::string& save_dir,
                                const ModelPrecision precision,
                                const std::uint32_t opening_seed,
                                const SymmetryEvaluator::Mode symmetry_mode) {
  const int eval_batch_size = ResolveEvalBatchSize(num_threads, symmetry_mode);
  constexpr std::uint32_t kSecondModelSeedMix = 0x9e3779b9U;
  std::shared_ptr<Evaluator> model1_eval = MaybeWrapSymmetry(
      CreateModelEvaluator(model1_file, eval_batch_size, precision),
      symmetry_mode, opening_seed);
  std::shared_ptr<Evaluator> model2_eval = MaybeWrapSymmetry(
      CreateModelEvaluator(model2_file, eval_batch_size, precision),
      symmetry_mode, opening_seed ^ kSecondModelSeedMix);
  auto win_counter = std::make_shared<std::atomic<int>>(0);
  auto game_counter = std::make_shared<std::atomic<int>>(0);
  const auto start = std::chrono::steady_clock::now();
  fs::create_directories(save_dir);

  // Build deterministic, color-paired opening setups so each pair (2p, 2p+1)
  // tests both models on the same coupon stack and 2-ply opening with swapped
  // colors.
  const std::vector<MatchConfig> pair_configs =
      BuildPairedOpenings(games, save_dir, opening_seed);

  auto task = [model1_eval, model2_eval, num_threads, games, playouts,
               &pair_configs, win_counter, game_counter,
               start](const int tid, const std::atomic<bool>& stop_requested) {
    std::shared_ptr<AbstractPlayer> player1 = std::make_shared<MCTSPlayer>(
        model1_eval, playouts, /*eval_mode=*/true, /*use_pcr=*/false,
        /*pcr_small=*/0, /*pcr_big=*/0, kDefaultScoreUtilityWeight,
        /*score_only=*/false, /*min_pass_stones=*/0,
        kDefaultDynamicScoreUtilityWeight, /*num_search_threads=*/1,
        MCTSPlayer::EarlyStop::kEnabled);
    std::shared_ptr<AbstractPlayer> player2 = std::make_shared<MCTSPlayer>(
        model2_eval, playouts, /*eval_mode=*/true, /*use_pcr=*/false,
        /*pcr_small=*/0, /*pcr_big=*/0, kDefaultScoreUtilityWeight,
        /*score_only=*/false, /*min_pass_stones=*/0,
        kDefaultDynamicScoreUtilityWeight, /*num_search_threads=*/1,
        MCTSPlayer::EarlyStop::kEnabled);
    for (int i = tid;
         i < games && !stop_requested.load(std::memory_order_relaxed);
         i += num_threads) {
      const MatchConfig& cfg = pair_configs[static_cast<std::size_t>(i / 2)];
      const float res = (i % 2 == 0) ? Match(player1, player2, cfg).run(i)
                                     : Match(player2, player1, cfg).run(i);
      const int done_games = game_counter->fetch_add(1) + 1;
      if ((i % 2 == 0 && res > 0.0f) || (i % 2 == 1 && res < 0.0f)) {
        win_counter->fetch_add(1);
      }
      const auto end = std::chrono::steady_clock::now();
      const std::chrono::duration<double> elapsed_seconds = end - start;
      std::cout << res << "; " << win_counter->load() << "/" << done_games
                << "; " << (elapsed_seconds.count() / done_games) << std::endl;
    }
  };

  if (!RunWorkers(num_threads, task)) {
    return std::nullopt;
  }
  return win_counter->load();
}

void RunGtp(const std::string& model_file, const int playouts,
            const float c_score, const bool score_only,
            const ModelPrecision precision, const int num_threads,
            const SymmetryEvaluator::Mode symmetry_mode) {
  const int eval_batch_size = ResolveEvalBatchSize(num_threads, symmetry_mode);
  std::shared_ptr<Evaluator> eval = MaybeWrapSymmetry(
      CreateModelEvaluator(model_file, eval_batch_size, precision),
      symmetry_mode);
  std::shared_ptr<AbstractPlayer> engine = std::make_shared<MCTSPlayer>(
      eval, playouts, /*eval_mode=*/true, /*use_pcr=*/false, /*pcr_small=*/0,
      /*pcr_big=*/0, c_score, score_only, /*min_pass_stones=*/0,
      kDefaultDynamicScoreUtilityWeight, num_threads,
      MCTSPlayer::EarlyStop::kEnabled);
  GTP gtp_runner(engine);
  gtp_runner.run();
}

int RunMain(const int argc, char* argv[]) {
  if (argc < 3) {
    std::cerr << "Incorrect usage\n";
    return 1;
  }
  const std::string_view command = argv[1];
  if (command == "generate_data") {
    if (argc < 7) {
      std::cerr << "generate_data usage: ./roost generate_data <model_file> "
                   "<num_games> <num_threads> <playouts> <save_directory> "
                   "[--no-randomize] [--min-pass-stones <int>] [--fp16]\n";
      return 1;
    }
    const std::optional<int> num_games =
        ParseRequiredIntArg("num_games", argv[3], 0, kMaxInt);
    const std::optional<int> num_threads =
        ParseRequiredIntArg("num_threads", argv[4], 1, kMaxInt);
    const std::optional<int> playouts =
        ParseRequiredIntArg("playouts", argv[5], 1, kMaxInt);
    if (!num_games.has_value() || !num_threads.has_value() ||
        !playouts.has_value()) {
      return 1;
    }
    bool randomize = true;
    int min_pass_stones = kDefaultSelfPlayMinPassStones;
    ModelPrecision precision = ModelPrecision::kFloat32;
    if (!ParseSelfPlayFlags(argc, argv, 7, &randomize, &min_pass_stones,
                            &precision)) {
      return 1;
    }
    return GenerateData(*num_threads, *num_games, *playouts, argv[2], argv[6],
                        randomize, min_pass_stones, precision)
               ? 0
               : 1;
  }
  if (command == "generate_data_pcr") {
    if (argc < 8) {
      std::cerr << "generate_data_pcr usage: ./roost generate_data_pcr "
                   "<model_file> <num_games> <num_threads> <n> <N> "
                   "<save_directory> [--no-randomize] "
                   "[--min-pass-stones <int>] [--fp16]\n";
      return 1;
    }
    const std::optional<int> num_games =
        ParseRequiredIntArg("num_games", argv[3], 0, kMaxInt);
    const std::optional<int> num_threads =
        ParseRequiredIntArg("num_threads", argv[4], 1, kMaxInt);
    const std::optional<int> pcr_small =
        ParseRequiredIntArg("pcr_small", argv[5], 1, kMaxInt);
    const std::optional<int> pcr_big =
        ParseRequiredIntArg("pcr_big", argv[6], 1, kMaxInt);
    if (!num_games.has_value() || !num_threads.has_value() ||
        !pcr_small.has_value() || !pcr_big.has_value()) {
      return 1;
    }
    bool randomize = true;
    int min_pass_stones = kDefaultSelfPlayMinPassStones;
    ModelPrecision precision = ModelPrecision::kFloat32;
    if (!ParseSelfPlayFlags(argc, argv, 8, &randomize, &min_pass_stones,
                            &precision)) {
      return 1;
    }
    return GenerateDataPcr(*num_threads, *num_games, *pcr_small, *pcr_big,
                           argv[2], argv[7], randomize, min_pass_stones,
                           precision)
               ? 0
               : 1;
  }
  if (command == "test_strength") {
    if (argc < 7) {
      std::cerr << "test_strength usage: ./roost test_strength "
                   "<model_1_file> <model_2_file> <num_games> <num_threads> "
                   "<num_playouts> [--fp16] [--opening-seed <uint32>] "
                   "[--output-dir <path>] "
                   "[--symmetry <none|random|average>]\n";
      return 1;
    }
    const std::optional<int> num_games =
        ParseRequiredIntArg("num_games", argv[4], 0, kMaxInt);
    const std::optional<int> num_threads =
        ParseRequiredIntArg("num_threads", argv[5], 1, kMaxInt);
    const std::optional<int> num_playouts =
        ParseRequiredIntArg("num_playouts", argv[6], 1, kMaxInt);
    if (!num_games.has_value() || !num_threads.has_value() ||
        !num_playouts.has_value()) {
      return 1;
    }
    ModelPrecision precision = ModelPrecision::kFloat32;
    std::uint32_t opening_seed = kDefaultOpeningSeed;
    std::string output_dir = "test_strength";
    SymmetryEvaluator::Mode symmetry_mode = SymmetryEvaluator::Mode::kNone;
    for (int i = 7; i < argc; ++i) {
      const std::string_view arg = argv[i];
      if (arg == "--fp16") {
        precision = ModelPrecision::kFloat16;
      } else if (arg == "--opening-seed") {
        if (i + 1 >= argc) {
          std::cerr << "--opening-seed requires an integer argument\n";
          return 1;
        }
        const std::optional<std::uint32_t> parsed =
            ParseRequiredUint32Arg("--opening-seed", argv[++i]);
        if (!parsed.has_value()) {
          return 1;
        }
        opening_seed = *parsed;
      } else if (arg == "--output-dir") {
        if (i + 1 >= argc || std::string_view(argv[i + 1]).empty()) {
          std::cerr << "--output-dir requires a non-empty path argument\n";
          return 1;
        }
        output_dir = argv[++i];
      } else if (arg == "--symmetry") {
        if (!ParseSymmetryFlag(argc, argv, &i, &symmetry_mode)) {
          return 1;
        }
      } else {
        std::cerr << "Unknown flag: " << arg << '\n';
        return 1;
      }
    }
    const std::optional<int> wins =
        TestStrength(argv[2], argv[3], *num_threads, *num_games, *num_playouts,
                     output_dir, precision, opening_seed, symmetry_mode);
    if (!wins.has_value()) {
      return 1;
    }
    std::cout << *wins << std::endl;
    return 0;
  }
  if (command == "gtp") {
    if (argc < 4) {
      std::cerr << "gtp usage: ./roost gtp <model_file> <playouts> "
                   "[--c-score <float>] [--score-only] [--fp16] "
                   "[--threads <1.."
                << kMaxSearchThreads
                << ">] [--symmetry <none|random|average>]\n";
      return 1;
    }
    const std::optional<int> playouts =
        ParseRequiredIntArg("playouts", argv[3], 1, kMaxInt);
    if (!playouts.has_value()) {
      return 1;
    }
    float c_score = kDefaultScoreUtilityWeight;
    bool score_only = false;
    ModelPrecision precision = ModelPrecision::kFloat32;
    int num_threads = 1;
    SymmetryEvaluator::Mode symmetry_mode = SymmetryEvaluator::Mode::kNone;
    for (int i = 4; i < argc; ++i) {
      const std::string_view arg = argv[i];
      if (arg == "--score-only") {
        score_only = true;
      } else if (arg == "--fp16") {
        precision = ModelPrecision::kFloat16;
      } else if (arg == "--threads") {
        if (i + 1 >= argc) {
          std::cerr << "--threads requires an integer argument\n";
          return 1;
        }
        const std::optional<int> parsed =
            ParseRequiredIntArg("--threads", argv[++i], 1, kMaxSearchThreads);
        if (!parsed.has_value()) {
          return 1;
        }
        num_threads = *parsed;
      } else if (arg == "--symmetry") {
        if (!ParseSymmetryFlag(argc, argv, &i, &symmetry_mode)) {
          return 1;
        }
      } else if (arg == "--c-score") {
        if (i + 1 >= argc) {
          std::cerr << "--c-score requires a float argument\n";
          return 1;
        }
        const std::string val_str = argv[++i];
        try {
          std::size_t pos = 0;
          c_score = std::stof(val_str, &pos);
          if (pos != val_str.size() || !std::isfinite(c_score) ||
              c_score < 0.0f) {
            std::cerr << "Invalid --c-score value: " << val_str << '\n';
            return 1;
          }
        } catch (const std::exception&) {
          std::cerr << "Invalid --c-score value: " << val_str << '\n';
          return 1;
        }
      } else {
        std::cerr << "Unknown flag: " << arg << '\n';
        return 1;
      }
    }
    RunGtp(argv[2], *playouts, c_score, score_only, precision, num_threads,
           symmetry_mode);
    return 0;
  }
  std::cerr << "Unknown command: " << command << '\n';
  return 1;
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    return RunMain(argc, argv);
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << '\n';
    return 1;
  }
}
