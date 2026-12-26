#ifndef ROOST_PLAYER_NNEVALUATOR_H_
#define ROOST_PLAYER_NNEVALUATOR_H_

#include <c10/core/InferenceMode.h>
#include <torch/script.h>
#include <torch/torch.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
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
  enum class Precision {
    kFloat32,
    kFloat16,
  };

  static constexpr int kDefaultMaxBatchSize = 16;
  static constexpr std::chrono::milliseconds kDefaultBatchTimeout{1};

  struct Options {
    int max_batch_size = kDefaultMaxBatchSize;
    std::chrono::nanoseconds timeout = kDefaultBatchTimeout;
    Precision precision = Precision::kFloat32;
  };

  explicit NNEvaluator(const std::string& input_file)
      : NNEvaluator(input_file, Options{}) {}

  explicit NNEvaluator(const std::string& input_file, const Options options)
      : device_(SelectDevice()),
        use_fp16_(ResolveFp16(options.precision, device_)),
        max_batch_size_(options.max_batch_size),
        module_(LoadModule(input_file, device_, use_fp16_, options)),
        // batcher_ is destroyed before host_output_ and module_, so [this]
        // stays valid for every callback call.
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

  [[nodiscard]] bool uses_fp16() const noexcept { return use_fp16_; }

  Evaluation Evaluate(const game::GameState& state) override {
    return batcher_.Evaluate(state);
  }

  Evaluation EvaluateFeatures(
      std::span<const float, kFeatureSize> features) override {
    return batcher_.EvaluateFeatures(features);
  }

  std::vector<Evaluation> EvaluateFeaturesBatch(
      std::span<const float> flat_features, int count) override {
    return batcher_.EvaluateFeaturesBatch(flat_features, count);
  }

 private:
  static constexpr std::int64_t kPackedOutputCols =
      static_cast<std::int64_t>(game::kNumActions) + 2;

  static torch::Device SelectDevice() {
#ifdef USE_CPU_ONLY
    return torch::Device(torch::kCPU);
#else
    return torch::cuda::is_available() ? torch::Device(torch::kCUDA)
                                       : torch::Device(torch::kCPU);
#endif
  }

  static bool ResolveFp16(const Precision precision,
                          const torch::Device device) {
    if (precision != Precision::kFloat16) {
      return false;
    }
    if (!device.is_cuda()) {
      std::cerr << "Warning: --fp16 requested without CUDA; using float32.\n";
      return false;
    }
    return true;
  }

  static torch::jit::script::Module LoadModule(const std::string& input_file,
                                               const torch::Device device,
                                               const bool use_fp16,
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
      loaded.to(device);
      if (use_fp16) {
        loaded.to(torch::kHalf);
      }
      loaded = torch::jit::optimize_for_inference(loaded);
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
    const c10::InferenceMode inference_mode;
    const auto batch_i64 = static_cast<std::int64_t>(batch_size);
    torch::Tensor input_tensor = torch::from_blob(
        input,
        {batch_i64, static_cast<std::int64_t>(game::kInputChannels),
         static_cast<std::int64_t>(game::kBoardSize),
         static_cast<std::int64_t>(game::kBoardSize)},
        torch::TensorOptions().dtype(torch::kFloat32));
    if (device_.is_cuda()) {
      input_tensor =
          input_tensor.to(device_, use_fp16_ ? torch::kHalf : torch::kFloat32);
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

    const torch::Tensor policy_tensor = elements[0].toTensor();
    const torch::Tensor win_tensor = elements[1].toTensor();
    const torch::Tensor score_tensor = elements[2].toTensor();
    if (policy_tensor.dim() != 2 || policy_tensor.size(0) != batch_i64 ||
        policy_tensor.size(1) != static_cast<std::int64_t>(game::kNumActions)) {
      throw std::runtime_error("Unexpected policy tensor shape from model");
    }
    if (win_tensor.numel() != batch_i64 || score_tensor.numel() != batch_i64) {
      throw std::runtime_error(
          "Unexpected value/score tensor shape from model");
    }

    // Pack policy, win, and score into one [B, 85] float32 tensor so CUDA runs
    // a single device-to-host copy into the reusable pinned host buffer.
    const torch::Tensor probs = torch::nn::functional::softmax(
        policy_tensor.to(torch::kFloat32),
        torch::nn::functional::SoftmaxFuncOptions(1));
    const torch::Tensor win_col =
        win_tensor.to(torch::kFloat32).reshape({batch_i64, 1});
    const torch::Tensor score_col =
        score_tensor.to(torch::kFloat32).reshape({batch_i64, 1});
    const torch::Tensor packed = torch::cat({probs, win_col, score_col}, 1);

    torch::Tensor cpu_packed;
    if (device_.is_cuda()) {
      if (!host_output_.defined() || host_output_.size(0) < batch_i64) {
        const torch::TensorOptions host_opts = torch::TensorOptions()
                                                   .dtype(torch::kFloat32)
                                                   .device(torch::kCPU)
                                                   .pinned_memory(true);
        host_output_ = torch::empty(
            {static_cast<std::int64_t>(max_batch_size_), kPackedOutputCols},
            host_opts);
      }
      cpu_packed = host_output_.narrow(0, 0, batch_i64);
      cpu_packed.copy_(packed, /*non_blocking=*/false);
    } else {
      cpu_packed = packed.contiguous();
    }

    constexpr std::size_t kPolicyLen =
        static_cast<std::size_t>(game::kNumActions);
    constexpr std::size_t kRowStride =
        static_cast<std::size_t>(kPackedOutputCols);
    const float* const packed_data = cpu_packed.data_ptr<float>();
    outputs->clear();
    outputs->reserve(static_cast<std::size_t>(batch_size));
    for (int i = 0; i < batch_size; ++i) {
      const float* const row_base =
          packed_data + static_cast<std::size_t>(i) * kRowStride;
      std::vector<float> policy(row_base, row_base + kPolicyLen);
      outputs->push_back(Evaluation(std::move(policy), row_base[kPolicyLen],
                                    row_base[kPolicyLen + 1]));
    }
  }

  torch::Device device_;
  bool use_fp16_ = false;
  int max_batch_size_ = kDefaultMaxBatchSize;
  torch::jit::script::Module module_;
  torch::Tensor host_output_;
  BatchingEvaluator batcher_;
};

#endif  // ROOST_PLAYER_NNEVALUATOR_H_
