#ifndef ROOST_PLAYER_NNEVALUATOR_H_
#define ROOST_PLAYER_NNEVALUATOR_H_

#include <torch/script.h>
#include <torch/torch.h>

#include <chrono>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/BatchingEvaluator.h"
#include "player/Evaluator.h"

// Evaluates GameStates with a TorchScript model through BatchingEvaluator.
// Safe for concurrent Evaluate calls.
class NNEvaluator : public Evaluator {
 public:
  static constexpr int kDefaultMaxBatchSize = 16;
  static constexpr std::chrono::milliseconds kDefaultBatchTimeout{1};

  struct Options {
    int max_batch_size = kDefaultMaxBatchSize;
    std::chrono::nanoseconds timeout = kDefaultBatchTimeout;
  };

  explicit NNEvaluator(const std::string& input_file)
      : NNEvaluator(input_file, Options{}) {}

  explicit NNEvaluator(const std::string& input_file, const Options options)
      : device_(SelectDevice()),
        module_(LoadModule(input_file, device_, options)),
        // batcher_ is destroyed before module_, so [this] stays valid.
        batcher_(
            [this](float* input, int batch_size,
                   std::vector<Evaluation>* outputs) {
              RunForward(input, batch_size, outputs);
            },
            options.max_batch_size, options.timeout) {}

  NNEvaluator(const NNEvaluator&) = delete;
  NNEvaluator& operator=(const NNEvaluator&) = delete;
  NNEvaluator(NNEvaluator&&) = delete;
  NNEvaluator& operator=(NNEvaluator&&) = delete;

  Evaluation Evaluate(const game::GameState& state) override {
    return batcher_.Evaluate(state);
  }

 private:
  static torch::Device SelectDevice() {
#ifdef USE_CPU_ONLY
    return torch::Device(torch::kCPU);
#else
    return torch::cuda::is_available() ? torch::Device(torch::kCUDA)
                                       : torch::Device(torch::kCPU);
#endif
  }

  static torch::jit::script::Module LoadModule(const std::string& input_file,
                                               const torch::Device device,
                                               const Options options) {
    if (options.max_batch_size <= 0) {
      throw std::invalid_argument("NNEvaluator max_batch_size must be > 0");
    }
    if (options.timeout < std::chrono::nanoseconds::zero()) {
      throw std::invalid_argument("NNEvaluator timeout must be >= 0");
    }
    try {
      std::cerr << "loading model " << input_file << '\n';
      torch::jit::script::Module loaded = torch::jit::load(input_file, device);
      loaded.eval();
      std::cerr << "model " << input_file << " loaded successfully\n";
      return loaded;
    } catch (const c10::Error& err) {
      std::cerr << "error loading model " << input_file << '\n';
      std::cerr << err.what() << '\n';
      throw std::runtime_error("Failed to load TorchScript model: " +
                               input_file);
    }
  }

  // Serialized by BatchingEvaluator::forward_mtx_.
  void RunForward(float* const input, const int batch_size,
                  std::vector<Evaluation>* const outputs) {
    const torch::NoGradGuard no_grad;
    torch::Tensor input_tensor = torch::from_blob(
        input,
        {batch_size, game::kInputChannels, game::kBoardSize, game::kBoardSize},
        torch::TensorOptions().dtype(torch::kFloat));
    if (device_.is_cuda()) {
      input_tensor = input_tensor.to(device_);
    }
    const c10::IValue raw_output = module_.forward({input_tensor});

    if (!raw_output.isTuple()) {
      throw std::runtime_error(
          "TorchScript model must return a 3-tuple (policy, win, score)");
    }
    const auto& elements = raw_output.toTuple()->elements();
    if (elements.size() != 3 || !elements[0].isTensor() ||
        !elements[1].isTensor() || !elements[2].isTensor()) {
      throw std::runtime_error(
          "TorchScript model output tuple must have 3 tensor elements");
    }

    const torch::Tensor probs = torch::nn::functional::softmax(
        elements[0].toTensor(), torch::nn::functional::SoftmaxFuncOptions(1));
    const torch::Tensor policy_cpu =
        probs.to(torch::kCPU, torch::kFloat).contiguous();
    const torch::Tensor win_cpu =
        elements[1].toTensor().to(torch::kCPU, torch::kFloat).contiguous();
    const torch::Tensor score_cpu =
        elements[2].toTensor().to(torch::kCPU, torch::kFloat).contiguous();

    if (policy_cpu.dim() != 2 || policy_cpu.size(0) != batch_size ||
        policy_cpu.size(1) != game::kNumActions) {
      throw std::runtime_error("Unexpected policy tensor shape from model");
    }
    if (win_cpu.numel() != batch_size || score_cpu.numel() != batch_size) {
      throw std::runtime_error(
          "Unexpected value/score tensor shape from model");
    }

    constexpr std::size_t kPolicyLen =
        static_cast<std::size_t>(game::kNumActions);
    const float* const policy_data = policy_cpu.data_ptr<float>();
    const float* const win_data = win_cpu.data_ptr<float>();
    const float* const score_data = score_cpu.data_ptr<float>();
    outputs->clear();
    outputs->reserve(static_cast<std::size_t>(batch_size));
    for (int i = 0; i < batch_size; ++i) {
      const float* const row_base =
          policy_data + static_cast<std::size_t>(i) * kPolicyLen;
      std::vector<float> policy(row_base, row_base + kPolicyLen);
      outputs->push_back(
          Evaluation(std::move(policy), win_data[i], score_data[i]));
    }
  }

  torch::Device device_;
  torch::jit::script::Module module_;
  BatchingEvaluator batcher_;
};

#endif  // ROOST_PLAYER_NNEVALUATOR_H_
