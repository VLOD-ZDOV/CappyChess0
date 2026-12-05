// ONNX Runtime inference: one session, batched evaluation of policy/value/draw.

#pragma once

#include <memory>
#include <string>
#include <vector>

namespace Ort {
class Session;
class Env;
class SessionOptions;
}  // namespace Ort

constexpr int POLICY_SIZE = 7000;
constexpr int INPUT_PLANES = 139;
constexpr int BOARD_H = 8;
constexpr int BOARD_W = 10;

class Net {
public:
    Net();
    ~Net();

    // device: "auto" (CUDA → Intel NPU → AMD NPU → CPU), "cuda", "npu", "npu-intel", "npu-amd", "cpu".
    bool load(const std::string& path, const std::string& device, std::string* error);
    bool loaded() const { return session_ != nullptr; }
    bool on_gpu() const { return gpu_; }
    bool on_npu() const { return npu_; }
    int fixed_batch() const { return fixed_batch_; }
    int recommended_batch_size() const { return fixed_batch_ > 0 ? fixed_batch_ : (gpu_ ? 96 : 8); }
    const std::string& description() const { return description_; }

    // Batch inference. `batch` is n * INPUT_PLANES * 80 floats, row-major.
    // Outputs match the exported graph: softmaxed policy, Q, draw probability,
    // moves-left.
    void infer(const float* batch, int n, std::vector<float>& policy,
               std::vector<float>& q, std::vector<float>& d, std::vector<float>& m);

    void set_batch_size(int n) { batch_size_ = n; }
    int batch_size() const { return batch_size_; }

private:
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_;
    std::vector<std::string> output_names_;
    bool gpu_ = false;
    bool npu_ = false;
    int fixed_batch_ = 0;
    int batch_size_ = 96;
    std::string description_;
};
