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

struct CudaDiagnostics {
    bool has_nvidia_driver = false;
    bool has_nvidia_gpu = false;
    std::string gpu_name;
    std::string driver_version;

    bool has_cuda12_runtime = false;
    bool has_cuda13_only = false;
    std::string cuda12_dir;
    std::vector<std::string> cuda12_lib_paths;
    std::vector<std::string> missing_cuda12_libs;

    bool has_cudnn9 = false;
    std::string cudnn9_path;
    std::vector<std::string> cudnn9_companion_paths;

    bool has_ort_cuda_provider = false;
    std::string ort_cuda_path;
    std::string ort_shared_path;

    std::vector<std::string> searched_dirs;

    bool ready() const {
        return has_nvidia_driver && has_cuda12_runtime && has_cudnn9 && has_ort_cuda_provider;
    }
};

class Net {
public:
    Net();
    ~Net();

    // Extra directories searched during CUDA discovery and session initialization
    // (app data cache, user-chosen folder, Python site-packages, etc.).
    static void set_cuda_search_dirs(const std::vector<std::string>& dirs);
    static std::vector<std::string> cuda_search_dirs();

    // Read-only deep probe for NVIDIA driver, CUDA 12, cuDNN 9, and ORT CUDA EP.
    static CudaDiagnostics probe_cuda(const std::vector<std::string>& extra_dirs = {},
                                      bool force_refresh = false);

    // Preload discovered CUDA 12 / cuDNN 9 / ORT provider shared libraries into
    // the current process before creating a CUDA session.
    static bool prepare_cuda_runtime(const CudaDiagnostics& diag, std::string* error = nullptr);

    // Directory containing the active libonnxruntime.so / onnxruntime.dll, if known.
    static std::string ort_library_dir();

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
