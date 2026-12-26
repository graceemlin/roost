#ifndef ROOST_PLAYER_ONNXEVALUATOR_H_
#define ROOST_PLAYER_ONNXEVALUATOR_H_

#ifdef ROOST_HAS_ONNXRUNTIME

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "game/GameState.h"
#include "game/game_defs.h"
#include "player/BatchingEvaluator.h"
#include "player/Evaluator.h"

// Evaluates GameStates with an ONNX Runtime session through BatchingEvaluator.
// Safe for concurrent Evaluate, EvaluateFeatures, and batch calls.
class OnnxEvaluator : public Evaluator {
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

  explicit OnnxEvaluator(const std::string& input_file)
      : OnnxEvaluator(input_file, Options{}) {}

  explicit OnnxEvaluator(const std::string& input_file, const Options options)
      : memory_info_(
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
        session_(CreateSession(input_file, options, &using_cuda_)),
        // batcher_ is destroyed before session_ and memory_info_, so [this]
        // stays valid for every callback call.
        batcher_(
            [this](float* input, int batch_size,
                   std::vector<Evaluation>* outputs) {
              RunForward(input, batch_size, outputs);
            },
            options.max_batch_size, options.timeout) {}

  OnnxEvaluator(const OnnxEvaluator&) = delete;
  OnnxEvaluator& operator=(const OnnxEvaluator&) = delete;
  OnnxEvaluator(OnnxEvaluator&&) = delete;
  OnnxEvaluator& operator=(OnnxEvaluator&&) = delete;

  [[nodiscard]] bool uses_cuda() const noexcept { return using_cuda_; }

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
  static Ort::Env& SharedEnv() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "roost");
    return env;
  }

  static Ort::Session CreateSession(const std::string& input_file,
                                    const Options options,
                                    bool* const using_cuda) {
    if (options.max_batch_size <= 0) {
      throw std::invalid_argument("OnnxEvaluator max_batch_size must be > 0");
    }
    if (options.timeout < std::chrono::nanoseconds::zero()) {
      throw std::invalid_argument("OnnxEvaluator timeout must be >= 0");
    }
    if (options.precision == Precision::kFloat16) {
      std::cerr << "Warning: --fp16 requested for OnnxEvaluator; ONNX Runtime "
                   "uses the precision stored in the .onnx model with float32 "
                   "inputs.\n";
    }

    Ort::SessionOptions session_opts;
    session_opts.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_opts.SetInterOpNumThreads(1);
    *using_cuda = false;

#ifndef USE_CPU_ONLY
    const std::vector<std::string> providers = Ort::GetAvailableProviders();
    if (std::find(providers.begin(), providers.end(),
                  "CUDAExecutionProvider") != providers.end()) {
      try {
        OrtCUDAProviderOptions cuda_opts;
        cuda_opts.device_id = 0;
        session_opts.AppendExecutionProvider_CUDA(cuda_opts);
        *using_cuda = true;
      } catch (const Ort::Exception& err) {
        std::cerr << "Warning: CUDAExecutionProvider setup failed ("
                  << err.what() << "); falling back to CPU.\n";
      }
    } else {
      std::cerr << "Warning: CUDAExecutionProvider not available in ONNX "
                   "Runtime; using CPU.\n";
    }
#endif

    try {
      std::cerr << "loading ONNX model " << input_file << '\n';
      const std::filesystem::path model_path(input_file);
      Ort::Session loaded(SharedEnv(), model_path.c_str(), session_opts);
      std::cerr << "ONNX model " << input_file << " loaded ("
                << (*using_cuda ? "CUDA" : "CPU") << ")\n";
      return loaded;
    } catch (const Ort::Exception& err) {
      std::cerr << "error loading ONNX model " << input_file << '\n';
      std::cerr << err.what() << '\n';
      throw std::runtime_error("Failed to load ONNX model: " + input_file);
    }
  }

  // Serialized by BatchingEvaluator::forward_mtx_.
  void RunForward(float* const input, const int batch_size,
                  std::vector<Evaluation>* const outputs) {
    const auto batch_i64 = static_cast<std::int64_t>(batch_size);
    const std::array<std::int64_t, 4> input_shape = {
        batch_i64,
        static_cast<std::int64_t>(game::kInputChannels),
        static_cast<std::int64_t>(game::kBoardSize),
        static_cast<std::int64_t>(game::kBoardSize),
    };
    const std::size_t input_count =
        static_cast<std::size_t>(batch_size) * kFeatureSize;
    Ort::Value input_tensor =
        Ort::Value::CreateTensor<float>(memory_info_, input, input_count,
                                        input_shape.data(), input_shape.size());

    constexpr std::array<const char*, 1> kInputNames = {"state"};
    constexpr std::array<const char*, 3> kOutputNames = {"policy", "value",
                                                         "score"};
    std::vector<Ort::Value> ort_outputs;
    try {
      ort_outputs = session_.Run(Ort::RunOptions{nullptr}, kInputNames.data(),
                                 &input_tensor, kInputNames.size(),
                                 kOutputNames.data(), kOutputNames.size());
    } catch (const Ort::Exception& err) {
      throw std::runtime_error(std::string("ONNX Runtime inference failed: ") +
                               err.what());
    }

    if (ort_outputs.size() != 3 || !ort_outputs[0].IsTensor() ||
        !ort_outputs[1].IsTensor() || !ort_outputs[2].IsTensor()) {
      throw std::runtime_error(
          "ONNX model must return 3 tensor outputs (policy, value, score)");
    }
    const Ort::TensorTypeAndShapeInfo policy_info =
        ort_outputs[0].GetTensorTypeAndShapeInfo();
    const Ort::TensorTypeAndShapeInfo value_info =
        ort_outputs[1].GetTensorTypeAndShapeInfo();
    const Ort::TensorTypeAndShapeInfo score_info =
        ort_outputs[2].GetTensorTypeAndShapeInfo();
    if (policy_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        value_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        score_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      throw std::runtime_error("ONNX model outputs must have float32 dtype");
    }
    const std::vector<std::int64_t> policy_shape = policy_info.GetShape();
    if (policy_shape.size() != 2 || policy_shape[0] != batch_i64 ||
        policy_shape[1] != static_cast<std::int64_t>(game::kNumActions)) {
      throw std::runtime_error(
          "Unexpected policy tensor shape from ONNX model");
    }
    if (value_info.GetElementCount() != static_cast<std::size_t>(batch_size) ||
        score_info.GetElementCount() != static_cast<std::size_t>(batch_size)) {
      throw std::runtime_error(
          "Unexpected value/score tensor shape from ONNX model");
    }

    constexpr std::size_t kPolicyLen =
        static_cast<std::size_t>(game::kNumActions);
    const float* const policy_data = ort_outputs[0].GetTensorData<float>();
    const float* const value_data = ort_outputs[1].GetTensorData<float>();
    const float* const score_data = ort_outputs[2].GetTensorData<float>();

    outputs->clear();
    outputs->reserve(static_cast<std::size_t>(batch_size));
    for (int b = 0; b < batch_size; ++b) {
      const float* const logits =
          policy_data + static_cast<std::size_t>(b) * kPolicyLen;
      float max_logit = -std::numeric_limits<float>::infinity();
      for (std::size_t a = 0; a < kPolicyLen; ++a) {
        if (!std::isfinite(logits[a])) {
          throw std::runtime_error(
              "ONNX model returned non-finite policy logits");
        }
        if (logits[a] > max_logit) {
          max_logit = logits[a];
        }
      }
      std::vector<float> probs(kPolicyLen, 0.0f);
      double exp_sum = 0.0;
      for (std::size_t a = 0; a < kPolicyLen; ++a) {
        const float weight = std::exp(logits[a] - max_logit);
        probs[a] = weight;
        exp_sum += static_cast<double>(weight);
      }
      if (!std::isfinite(exp_sum) || exp_sum <= 0.0) {
        throw std::runtime_error(
            "ONNX model policy softmax sum is non-finite or zero");
      }
      const float inv_sum = static_cast<float>(1.0 / exp_sum);
      for (float& prob : probs) {
        prob *= inv_sum;
      }
      outputs->push_back(
          Evaluation(std::move(probs), value_data[b], score_data[b]));
    }
  }

  bool using_cuda_ = false;
  Ort::MemoryInfo memory_info_;
  Ort::Session session_;
  BatchingEvaluator batcher_;
};

#endif  // ROOST_HAS_ONNXRUNTIME

#endif  // ROOST_PLAYER_ONNXEVALUATOR_H_
