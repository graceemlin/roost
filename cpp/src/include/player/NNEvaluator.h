#ifndef ROOST_PLAYER_NNEVALUATOR_H_
#define ROOST_PLAYER_NNEVALUATOR_H_

#include <torch/script.h>
#include <torch/torch.h>

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/Evaluator.h"

template <int threads>
class NNEvaluator : public Evaluator {
  static_assert(threads > 0, "NNEvaluator template threads must be > 0");

 public:
  class Batch {
   public:
    Batch(std::shared_ptr<torch::jit::script::Module> module,
          std::shared_ptr<std::mutex> forward_mtx)
        : module_(std::move(module)),
          forward_mtx_(std::move(forward_mtx)),
          threads_(threads) {
      input_.fill(0.0f);
    }

    // Caller must ensure no duplicate slots within a batch.
    Evaluation Evaluate(const game::GameState& state, int slot) {
      if (slot < 0 || slot >= threads_) {
        throw std::out_of_range("NNEvaluator::Batch slot index out of range");
      }
      torch::NoGradGuard no_grad;
      constexpr auto kSlotStride =
          static_cast<std::size_t>(game::kInputChannels) *
          static_cast<std::size_t>(game::kNumBoardPoints);
      constexpr auto kPolicyLen = static_cast<std::size_t>(game::kNumActions);

      std::unique_lock<std::mutex> lock(mtx_);
      if (done_processing_) {
        // Batch already timed out before this thread arrived; run a
        // standalone single-state inference outside the shared batch lock.
        lock.unlock();
        return EvaluateSingle(state);
      }

      EncodeFeatures(
          state, input_.data() + static_cast<std::size_t>(slot) * kSlotStride);
      ++loaded_threads_;
      if (loaded_threads_ == threads_) {
        RunForwardPass();
      } else {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
        cv_.wait_until(lock, deadline, [this] { return done_processing_; });
        if (!done_processing_) {
          RunForwardPass();
        }
      }
      // Output tensors are immutable once done_processing_ is true.
      lock.unlock();

      const float* policy_base = policy_output_.data_ptr<float>() +
                                 (static_cast<std::size_t>(slot) * kPolicyLen);
      std::vector<float> policy(policy_base, policy_base + kPolicyLen);
      const float win_value = value_output_.data_ptr<float>()[slot];
      const float score_mean = score_output_.data_ptr<float>()[slot];
      return {std::move(policy), win_value, score_mean};
    }

   private:
    static void UnpackOutputs(const c10::IValue& raw_output, int expected_batch,
                              torch::Tensor* policy_out, torch::Tensor* win_out,
                              torch::Tensor* score_out) {
      if (!raw_output.isTuple()) {
        throw std::runtime_error(
            "TorchScript model must return a 3-tuple (policy, win, score)");
      }
      const auto& elements = raw_output.toTuple()->elements();
      if (elements.size() != 3) {
        throw std::runtime_error(
            "TorchScript model output tuple must have exactly 3 elements");
      }
      torch::Tensor probs = torch::nn::functional::softmax(
          elements[0].toTensor(), torch::nn::functional::SoftmaxFuncOptions(1));
      torch::Tensor policy_cpu =
          probs.to(torch::kCPU, torch::kFloat).contiguous();
      torch::Tensor win_cpu =
          elements[1].toTensor().to(torch::kCPU, torch::kFloat).contiguous();
      torch::Tensor score_cpu =
          elements[2].toTensor().to(torch::kCPU, torch::kFloat).contiguous();

      if (policy_cpu.dim() != 2 || policy_cpu.size(0) != expected_batch ||
          policy_cpu.size(1) != game::kNumActions) {
        throw std::runtime_error("Unexpected policy tensor shape from model");
      }
      if (win_cpu.numel() != expected_batch ||
          score_cpu.numel() != expected_batch) {
        throw std::runtime_error(
            "Unexpected value/score tensor shape from model");
      }
      *policy_out = std::move(policy_cpu);
      *win_out = win_cpu.reshape({expected_batch});
      *score_out = score_cpu.reshape({expected_batch});
    }

    Evaluation EvaluateSingle(const game::GameState& state) {
      constexpr auto kSlotStride =
          static_cast<std::size_t>(game::kInputChannels) *
          static_cast<std::size_t>(game::kNumBoardPoints);
      constexpr auto kPolicyLen = static_cast<std::size_t>(game::kNumActions);
      std::array<float, kSlotStride> single_input{};
      EncodeFeatures(state, single_input.data());
      torch::Tensor input_tensor = torch::from_blob(
          single_input.data(),
          {1, game::kInputChannels, game::kBoardSize, game::kBoardSize},
          torch::TensorOptions().dtype(torch::kFloat));
      std::vector<torch::jit::IValue> inputs;
#ifdef USE_CPU_ONLY
      inputs.emplace_back(input_tensor);
#else
      inputs.emplace_back(input_tensor.to(at::kCUDA));
#endif
      c10::IValue raw_output;
      {
        std::unique_lock<std::mutex> fwd_lock(*forward_mtx_);
        raw_output = module_->forward(inputs);
      }
      torch::Tensor policy_cpu;
      torch::Tensor win_cpu;
      torch::Tensor score_cpu;
      UnpackOutputs(raw_output, /*expected_batch=*/1, &policy_cpu, &win_cpu,
                    &score_cpu);
      const float* policy_base = policy_cpu.data_ptr<float>();
      std::vector<float> policy(policy_base, policy_base + kPolicyLen);
      return {std::move(policy), win_cpu.data_ptr<float>()[0],
              score_cpu.data_ptr<float>()[0]};
    }

    // Must be called with mtx_ held. Lock order: Batch::mtx_ -> forward_mtx_.
    void RunForwardPass() {
      torch::Tensor input_tensor = torch::from_blob(
          input_.data(),
          {threads_, game::kInputChannels, game::kBoardSize, game::kBoardSize},
          torch::TensorOptions().dtype(torch::kFloat));
      std::vector<torch::jit::IValue> inputs;
#ifdef USE_CPU_ONLY
      inputs.emplace_back(input_tensor);
#else
      inputs.emplace_back(input_tensor.to(at::kCUDA));
#endif
      c10::IValue raw_output;
      {
        std::unique_lock<std::mutex> fwd_lock(*forward_mtx_);
        raw_output = module_->forward(inputs);
      }
      UnpackOutputs(raw_output, threads_, &policy_output_, &value_output_,
                    &score_output_);
      done_processing_ = true;
      cv_.notify_all();
    }

    static constexpr std::size_t kTotalInputFloats =
        static_cast<std::size_t>(threads) *
        static_cast<std::size_t>(game::kInputChannels) *
        static_cast<std::size_t>(game::kNumBoardPoints);

    std::shared_ptr<torch::jit::script::Module> module_;
    std::shared_ptr<std::mutex> forward_mtx_;
    std::array<float, kTotalInputFloats> input_;
    torch::Tensor policy_output_;
    torch::Tensor value_output_;
    torch::Tensor score_output_;
    int loaded_threads_ = 0;
    int threads_;
    std::mutex mtx_;
    std::condition_variable cv_;
    bool done_processing_ = false;
  };

  explicit NNEvaluator(const std::string& input_file = "");
  Evaluation Evaluate(const game::GameState& state) override;

 private:
  std::shared_ptr<torch::jit::script::Module> module_;
  std::shared_ptr<std::mutex> forward_mtx_;
  int batch_size_;
  std::int64_t next_batch_id_ = 0;
  int slot_in_batch_ = 0;
  std::unordered_map<std::int64_t, int> counters_;
  std::unordered_map<std::int64_t, std::shared_ptr<Batch>> batch_map_;
  std::mutex mtx_;
};

template <int threads>
NNEvaluator<threads>::NNEvaluator(const std::string& input_file)
    : forward_mtx_(std::make_shared<std::mutex>()), batch_size_(threads) {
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
    throw std::runtime_error("Failed to load TorchScript model: " + input_file);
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
    const float remaining_score =
        (state.score() - (state.get_coupon_score_diff() - state.get_komi())) /
        game::kScoreScale;
    return {{}, terminal_value, remaining_score};
  }
  std::int64_t batch_idx = 0;
  int slot = 0;
  std::shared_ptr<Batch> batch;
  {
    std::unique_lock<std::mutex> lock(mtx_);
    batch_idx = next_batch_id_;
    slot = slot_in_batch_;
    if (slot == 0) {
      counters_[batch_idx] = 0;
      batch_map_[batch_idx] = std::make_shared<Batch>(module_, forward_mtx_);
    }
    batch = batch_map_[batch_idx];
    ++slot_in_batch_;
    if (slot_in_batch_ == batch_size_) {
      slot_in_batch_ = 0;
      ++next_batch_id_;
    }
  }

  struct BatchCleanupGuard {
    NNEvaluator* owner;
    std::int64_t id;
    ~BatchCleanupGuard() {
      std::unique_lock<std::mutex> lock(owner->mtx_);
      if (++owner->counters_[id] >= owner->batch_size_) {
        owner->batch_map_.erase(id);
        owner->counters_.erase(id);
      }
    }
  } cleanup_guard{this, batch_idx};

  return batch->Evaluate(state, slot);
}

#endif  // ROOST_PLAYER_NNEVALUATOR_H_
