#include "net.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string_view>

#include <onnxruntime_cxx_api.h>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace {

// The CUDA execution provider lives in a separate shared library. When it or its
// CUDA dependencies are missing, onnxruntime only prints an error and quietly
// runs on CPU — the GUI would then claim "CUDA" while crawling. Probe the
// library first so the status line tells the truth.
bool cuda_provider_loadable() {
#if defined(_WIN32)
    return true;
#else
    static int cached = -1;
    if (cached < 0) {
        void* h = dlopen("libonnxruntime_providers_cuda.so", RTLD_NOW | RTLD_LOCAL);
        cached = h ? 1 : 0;
        // Keep the handle: unloading it while a session may use it is worse than
        // leaking one reference.
    }
    return cached == 1;
#endif
}

}  // namespace

Net::Net() {}

Net::~Net() = default;

bool Net::load(const std::string& path, const std::string& device, std::string* error) {
    try {
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "capablanca-gui");

        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        // The GUI searches from a worker thread and every new search would take
        // its own set of preallocated buffers; with memory patterns on, video
        // memory grew to 15 GB over 60 searches. Off: 1 GB, same speed.
        opts.DisableMemPattern();
        opts.SetInterOpNumThreads(1);
        opts.SetIntraOpNumThreads(2);

        gpu_ = false;
        if (device != "cpu") {
            if (!cuda_provider_loadable()) {
                if (device == "cuda") {
                    if (error) *error = "CUDA-провайдер не загрузился (нужны CUDA 12.x и cuDNN 9.x, либо выберите CPU)";
                    return false;
                }
            } else {
                try {
                    OrtCUDAProviderOptions cuda{};
                    cuda.device_id = 0;
                    // The default power-of-two arena never gives memory back; this
                    // keeps the CUDA arena at the requested size.
                    cuda.arena_extend_strategy = 1;  // kSameAsRequested
                    opts.AppendExecutionProvider_CUDA(cuda);
                    gpu_ = true;
                } catch (const std::exception& e) {
                    gpu_ = false;
                    if (device == "cuda") {
                        if (error) *error = std::string("CUDA недоступна (нужны CUDA 12.x + cuDNN 9.x): ") + e.what();
                        return false;
                    }
                }
            }
        }

        const std::filesystem::path model_path(
            std::u8string_view(reinterpret_cast<const char8_t*>(path.data()), path.size()));
        session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), opts);

        Ort::AllocatorWithDefaultOptions alloc;
        input_name_ = session_->GetInputNameAllocated(0, alloc).get();
        size_t n_out = session_->GetOutputCount();
        output_names_.clear();
        for (size_t i = 0; i < n_out; ++i) {
            output_names_.push_back(session_->GetOutputNameAllocated(i, alloc).get());
        }

        // A stale .onnx (wrong plane count, wrong policy size) would reshape
        // silently and the GUI would analyse garbage.
        auto in_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (in_shape.size() == 4) {
            bool ok = in_shape[1] == INPUT_PLANES && in_shape[2] == BOARD_H && in_shape[3] == BOARD_W;
            if (!ok) {
                if (error) *error = "сеть ждёт другой вход, пересоберите .onnx";
                session_.reset();
                return false;
            }
        }
        if (n_out < 4) {
            if (error) *error = "в графе меньше четырёх выходов (policy, q, d, m)";
            session_.reset();
            return false;
        }
        auto pol_shape = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (pol_shape.size() == 2 && pol_shape[1] > 0 && pol_shape[1] != POLICY_SIZE) {
            if (error) *error = "неверный размер policy-выхода, пересоберите .onnx";
            session_.reset();
            return false;
        }

        description_ = gpu_ ? "CUDA" : "CPU";
        return true;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        session_.reset();
        return false;
    }
}

void Net::infer(const float* batch, int n, std::vector<float>& policy, std::vector<float>& q,
                std::vector<float>& d, std::vector<float>& m) {
    policy.assign(static_cast<size_t>(n) * POLICY_SIZE, 0.0f);
    q.assign(static_cast<size_t>(n), 0.0f);
    d.assign(static_cast<size_t>(n), 0.0f);
    m.assign(static_cast<size_t>(n), 0.0f);
    if (!session_ || n <= 0) return;

    std::array<int64_t, 4> shape{n, INPUT_PLANES, BOARD_H, BOARD_W};
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(
        mem, const_cast<float*>(batch), static_cast<size_t>(n) * INPUT_PLANES * 80,
        shape.data(), shape.size());

    const char* in_names[] = {input_name_.c_str()};
    std::vector<const char*> out_names;
    out_names.reserve(output_names_.size());
    for (const auto& s : output_names_) out_names.push_back(s.c_str());

    auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names.data(),
                                 output_names_.size());

    const float* p = outputs[0].GetTensorData<float>();
    policy.assign(p, p + static_cast<size_t>(n) * POLICY_SIZE);
    for (float& x : policy)
        if (!std::isfinite(x)) x = 0.0f;
    const float* qq = outputs[1].GetTensorData<float>();
    q.assign(qq, qq + n);
    for (float& x : q)
        if (!std::isfinite(x)) x = 0.0f;
    const float* dd = outputs[2].GetTensorData<float>();
    d.assign(dd, dd + n);
    for (float& x : d)
        if (!std::isfinite(x)) x = 0.0f;
    const float* mm = outputs[3].GetTensorData<float>();
    m.assign(mm, mm + n);
    for (float& x : m)
        if (!std::isfinite(x)) x = 0.0f;
}
