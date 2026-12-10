#ifndef ROOST_PLAYER_NNEVALUATOR_H_
#define ROOST_PLAYER_NNEVALUATOR_H_

#include <torch/script.h>
#include <torch/torch.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/Evaluator.h"

template <int threads>
class NNEvaluator : public Evaluator {
 public:
  class Batch {
   public:
    explicit Batch(std::shared_ptr<torch::jit::script::Module> module)
        : module_(std::move(module)),
          loaded_threads_(0),
          threads_(threads),
          done_processing_(false) {
      std::memset(input_, 0, sizeof(input_));
    }

    // Caller must ensure no duplicate slots within a batch.
    Evaluation Evaluate(const game::GameState& state, int slot) {
      torch::NoGradGuard no_grad;
      const game::Color* index_0 = state.get_board(0);
      constexpr int kArea = game::kBoardSize * game::kBoardSize;
      if (state.get_turn() == game::Color::kBlack) {
        for (int i = 0; i < kArea; ++i) {
          const int row = i / game::kBoardSize;
          const int col = i % game::kBoardSize;
          if (*(index_0 + i) == game::Color::kBlack) {
            input_[slot][0][row][col] = 1.0f;
          } else if (*(index_0 + i) == game::Color::kWhite) {
            input_[slot][1][row][col] = 1.0f;
          }
          if (*(index_0 + i + kArea) == game::Color::kBlack) {
            input_[slot][2][row][col] = 1.0f;
          } else if (*(index_0 + i + kArea) == game::Color::kWhite) {
            input_[slot][3][row][col] = 1.0f;
          }
          input_[slot][4][row][col] = 1.0f;
        }
      } else {
        for (int i = 0; i < kArea; ++i) {
          const int row = i / game::kBoardSize;
          const int col = i % game::kBoardSize;
          if (*(index_0 + i) == game::Color::kBlack) {
            input_[slot][1][row][col] = 1.0f;
          } else if (*(index_0 + i) == game::Color::kWhite) {
            input_[slot][0][row][col] = 1.0f;
          }
          if (*(index_0 + i + kArea) == game::Color::kBlack) {
            input_[slot][3][row][col] = 1.0f;
          } else if (*(index_0 + i + kArea) == game::Color::kWhite) {
            input_[slot][2][row][col] = 1.0f;
          }
        }
      }

      if (loaded_threads_.fetch_add(1) == threads_ - 1) {
        RunForwardPass_();
      } else {
        auto now = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> ul(mtx_);
        cv_.wait_until(ul, now + std::chrono::milliseconds(250),
                       [this] { return done_processing_; });
        if (!done_processing_) {
          RunForwardPass_();
        }
      }
      std::shared_lock<std::shared_mutex> lock(policy_mtx_);
      constexpr int kPolicyLen = kArea + 1;
      std::vector<float> policy(
          policy_output_.data_ptr<float>() + (slot * kPolicyLen),
          policy_output_.data_ptr<float>() + ((slot + 1) * kPolicyLen));
      return {policy, value_output_[slot].item<float>()};
    }

   private:
    void RunForwardPass_() {
      torch::Tensor input_tensor = torch::from_blob(
          input_, {threads_, 5, game::kBoardSize, game::kBoardSize},
          torch::TensorOptions().dtype(torch::kFloat));
      std::vector<torch::jit::IValue> inputs;
#ifdef USE_CPU_ONLY
      inputs.emplace_back(input_tensor);
#else
      inputs.emplace_back(input_tensor.to(at::kCUDA));
#endif
      auto output = module_->forward(inputs).toTuple()->elements();
      auto probs = torch::nn::functional::softmax(
          output[0].toTensor(), torch::nn::functional::SoftmaxFuncOptions(1));
      {
        std::unique_lock<std::shared_mutex> lock(policy_mtx_);
#ifdef USE_CPU_ONLY
        policy_output_ = probs;
#else
        policy_output_ = probs.to(torch::kCPU);
#endif
      }
#ifdef USE_CPU_ONLY
      value_output_ = output[1].toTensor();
#else
      value_output_ = output[1].toTensor().to(torch::kCPU);
#endif
      done_processing_ = true;
      cv_.notify_all();
    }

    std::shared_ptr<torch::jit::script::Module> module_;
    float input_[threads][5][game::kBoardSize][game::kBoardSize];
    torch::Tensor policy_output_;
    torch::Tensor value_output_;
    std::atomic<int> loaded_threads_{0};
    int threads_;
    std::shared_mutex policy_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_;
    bool done_processing_ = false;
  };

  explicit NNEvaluator(const std::string& input_file = "");
  Evaluation Evaluate(const game::GameState& state) override;

 private:
  std::shared_ptr<torch::jit::script::Module> module_;
  int batch_size_;
  int global_counter_ = 0;
  std::unordered_map<int, int> counters_;
  std::unordered_map<int, std::shared_ptr<Batch>> batch_map_;
  std::mutex mtx_;
};

template <int threads>
NNEvaluator<threads>::NNEvaluator(const std::string& input_file)
    : batch_size_(threads) {
  try {
    std::cerr << "loading model " + input_file + "\n";
    module_ = std::make_shared<torch::jit::script::Module>();
#ifdef USE_CPU_ONLY
    *module_ = torch::jit::load(input_file);
#else
    *module_ = torch::jit::load(input_file, torch::kCUDA);
#endif
    module_->eval();
    std::cerr << "model " + input_file + " loaded successfully\n";
  } catch (const c10::Error& e) {
    std::cerr << "error loading model " + input_file + "\n";
    std::cerr << e.what() << '\n';
    assert(false);
  }
}

template <int threads>
Evaluator::Evaluation NNEvaluator<threads>::Evaluate(
    const game::GameState& state) {
  if (state.done()) {
    float terminal_value = 0.0f;
    if (state.winner() == game::Color::kBlack) {
      terminal_value = 1.0f;
    } else if (state.winner() == game::Color::kWhite) {
      terminal_value = -1.0f;
    }
    return {{}, terminal_value};
  }
  mtx_.lock();
  const int counter = global_counter_;
  ++global_counter_;
  if (global_counter_ == batch_size_ * 10000000) {
    global_counter_ = 0;
  }
  const int batch_idx = counter / batch_size_;
  if (counter % batch_size_ == 0) {
    counters_[batch_idx] = 0;
    batch_map_[batch_idx] = std::make_shared<Batch>(module_);
  }
  std::shared_ptr<Batch> batch = batch_map_[batch_idx];
  mtx_.unlock();

  Evaluation return_eval = batch->Evaluate(state, counter % batch_size_);

  mtx_.lock();
  if (++counters_[batch_idx] < batch_size_) {
    mtx_.unlock();
    return return_eval;
  }
  batch_map_.erase(batch_idx);
  counters_.erase(batch_idx);
  mtx_.unlock();
  return return_eval;
}

#endif  // ROOST_PLAYER_NNEVALUATOR_H_
