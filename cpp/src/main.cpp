#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "play/GTP.h"
#include "play/Match.h"
#include "player/AbstractPlayer.h"
#include "player/Evaluator.h"
#include "player/MCTSPlayer.h"
#include "player/NNEvaluator.h"

namespace {

namespace fs = std::filesystem;

void GenerateData(int num_threads, int games, int playouts,
                  const std::string& model_file, const std::string& save_dir) {
  std::shared_ptr<Evaluator> eval =
      std::make_shared<NNEvaluator<32>>(model_file);
  auto win_counter = std::make_shared<std::atomic<int>>(0);
  auto game_counter = std::make_shared<std::atomic<int>>(0);
  const auto start = std::chrono::system_clock::now();
  auto task = [&, eval, num_threads, playouts, win_counter, game_counter](
                  int tid, int total_games) {
    std::shared_ptr<AbstractPlayer> black =
        std::make_shared<MCTSPlayer>(eval, playouts);
    std::shared_ptr<AbstractPlayer> white =
        std::make_shared<MCTSPlayer>(eval, playouts);
    Match m(black, white);

    for (int i = tid; i < total_games; i += num_threads) {
      const float res = m.run(i);
      game_counter->fetch_add(1);
      if (res > 0) {
        win_counter->fetch_add(1);
      }
      const auto end = std::chrono::system_clock::now();
      const std::chrono::duration<double> elapsed_seconds = end - start;
      std::cout << black->get_eval_time() + white->get_eval_time();
      std::cout << "Game " << i << ": " << res << "; " << *win_counter << "/"
                << *game_counter << "; "
                << (elapsed_seconds.count() / *game_counter) << std::endl;
    }
  };
  const auto starting_path = fs::current_path();
  fs::create_directory(save_dir);
  fs::current_path(save_dir);
  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int i = 0; i < num_threads; ++i) {
    threads.emplace_back(task, i, games);
  }
  for (auto& worker : threads) {
    worker.join();
  }
  fs::current_path(starting_path);
}

void GenerateDataPcr(int num_threads, int games, int small, int big,
                     const std::string& model_file,
                     const std::string& save_dir) {
  std::shared_ptr<Evaluator> eval =
      std::make_shared<NNEvaluator<96>>(model_file);
  auto win_counter = std::make_shared<std::atomic<int>>(0);
  auto game_counter = std::make_shared<std::atomic<int>>(0);
  const auto start = std::chrono::system_clock::now();

  auto task = [&, eval, num_threads, small, big, win_counter, game_counter](
                  int tid, int total_games) {
    std::shared_ptr<AbstractPlayer> black =
        std::make_shared<MCTSPlayer>(eval, -1, false, true, small, big);
    std::shared_ptr<AbstractPlayer> white =
        std::make_shared<MCTSPlayer>(eval, -1, false, true, small, big);
    Match m(black, white);

    for (int i = tid; i < total_games; i += num_threads) {
      const float res = m.run(i);
      game_counter->fetch_add(1);
      if (res > 0) {
        win_counter->fetch_add(1);
      }
      const auto end = std::chrono::system_clock::now();
      const std::chrono::duration<double> elapsed_seconds = end - start;
      std::cout << black->get_eval_time() + white->get_eval_time() << " "
                << elapsed_seconds.count() << std::endl;
      std::cout << "Game " << i << ": " << res << "; " << *win_counter << "/"
                << *game_counter << "; "
                << (elapsed_seconds.count() / *game_counter) << std::endl;
    }
  };

  const auto starting_path = fs::current_path();
  fs::create_directory(save_dir);
  fs::current_path(save_dir);
  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int i = 0; i < num_threads; ++i) {
    threads.emplace_back(task, i, games);
  }
  for (auto& worker : threads) {
    worker.join();
  }
  fs::current_path(starting_path);
}

int TestStrength(const std::string& model1_file, const std::string& model2_file,
                 int num_threads, int games, int playouts,
                 const std::string& save_dir) {
  std::shared_ptr<Evaluator> model1_eval =
      std::make_shared<NNEvaluator<48>>(model1_file);
  std::shared_ptr<Evaluator> model2_eval =
      std::make_shared<NNEvaluator<48>>(model2_file);
  auto win_counter = std::make_shared<std::atomic<int>>(0);
  auto game_counter = std::make_shared<std::atomic<int>>(0);
  const auto start = std::chrono::system_clock::now();

  auto task = [&, model1_eval, model2_eval, num_threads, win_counter,
               game_counter](int tid, int total_games, int num_playouts) {
    std::shared_ptr<AbstractPlayer> player1 =
        std::make_shared<MCTSPlayer>(model1_eval, num_playouts, true);
    std::shared_ptr<AbstractPlayer> player2 =
        std::make_shared<MCTSPlayer>(model2_eval, num_playouts, true);
    Match m(player1, player2);
    Match m2(player2, player1);
    for (int i = tid; i < total_games; i += num_threads) {
      const float res = (i % 2 == 0) ? m.run(i) : m2.run(i);
      game_counter->fetch_add(1);
      if ((i % 2 == 0 && res > 0) || (i % 2 == 1 && res < 0)) {
        win_counter->fetch_add(1);
      }
      const auto end = std::chrono::system_clock::now();
      const std::chrono::duration<double> elapsed_seconds = end - start;
      std::cout << res << "; " << *win_counter << "/" << *game_counter << "; "
                << (elapsed_seconds.count() / *game_counter) << std::endl;
    }
  };

  const auto starting_path = fs::current_path();
  fs::create_directory(save_dir);
  fs::current_path(save_dir);
  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int i = 0; i < num_threads; ++i) {
    threads.emplace_back(task, i, games, playouts);
  }
  for (auto& worker : threads) {
    worker.join();
  }
  fs::current_path(starting_path);
  return *win_counter;
}

void RunGtp(const std::string& model_file, int playouts) {
  std::shared_ptr<Evaluator> eval =
      std::make_shared<NNEvaluator<1>>(model_file);
  std::shared_ptr<AbstractPlayer> engine =
      std::make_shared<MCTSPlayer>(eval, playouts, true);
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
                   "<num_games> <num_threads> <playouts> <save_directory>\n";
      return -1;
    }
    GenerateData(std::stoi(argv[4]), std::stoi(argv[3]), std::stoi(argv[5]),
                 argv[2], argv[6]);
    return 0;
  }
  if (command == "generate_data_pcr") {
    if (argc < 8) {
      std::cout << "generate_data_pcr usage: ./roost generate_data_pcr "
                   "<model_file> <num_games> <num_threads> <n> <N> "
                   "<save_directory>\n";
      return -1;
    }
    GenerateDataPcr(std::stoi(argv[4]), std::stoi(argv[3]), std::stoi(argv[5]),
                    std::stoi(argv[6]), argv[2], argv[7]);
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
      std::cout << "gtp usage: ./roost gtp <model_file> <playouts>\n";
      return -1;
    }
    RunGtp(argv[2], std::stoi(argv[3]));
    return 0;
  }
  return -1;
}
