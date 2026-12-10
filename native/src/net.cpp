#include "net.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#include <onnxruntime_cxx_api.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

bool has_provider(const std::string& name) {
    try {
        for (const auto& p : Ort::GetAvailableProviders()) {
            if (p == name) return true;
        }
    } catch (...) {
    }
    return false;
}

// Execution providers live in separate shared libraries. Probe before loading so
// we never claim hardware acceleration while silently falling back to CPU.
bool shared_lib_loadable(const char* so_name) {
    static std::unordered_map<std::string, bool> cache;
    auto it = cache.find(so_name);
    if (it != cache.end()) return it->second;
#if defined(_WIN32)
    std::string dll_name(so_name);
    if (dll_name.rfind("lib", 0) == 0) dll_name.erase(0, 3);
    if (dll_name.size() > 3 && dll_name.compare(dll_name.size() - 3, 3, ".so") == 0) {
        dll_name.replace(dll_name.size() - 3, 3, ".dll");
    }
    DWORD old_mode = 0;
    SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &old_mode);
    HMODULE h = LoadLibraryA(dll_name.c_str());
    const bool ok = (h != nullptr);
    if (h) FreeLibrary(h);
    SetThreadErrorMode(old_mode, nullptr);
#else
    void* h = dlopen(so_name, RTLD_NOW | RTLD_LOCAL);
    const bool ok = (h != nullptr);
#endif
    cache.emplace(so_name, ok);
    return ok;
}

int npu_batch_size() {
    if (const char* env = std::getenv("CAPABLANCA_NPU_BATCH")) {
        char* end = nullptr;
        long val = std::strtol(env, &end, 10);
        if (end != env && val > 0) {
            return static_cast<int>(std::clamp<long>(val, 1, 128));
        }
    }
    return 16;
}

std::string npu_cache_dir(const char* vendor) {
    std::filesystem::path base;
    if (const char* env = std::getenv("CAPABLANCA_NPU_CACHE")) {
        if (*env) base = env;
    }
    if (base.empty()) {
#if defined(_WIN32)
        if (const char* appdata = std::getenv("LOCALAPPDATA")) {
            if (*appdata) base = std::filesystem::path(appdata) / "capablanca_lc0" / "npu_cache";
        }
#else
        if (const char* xdg = std::getenv("XDG_CACHE_HOME")) {
            if (*xdg) base = std::filesystem::path(xdg) / "capablanca_lc0" / "npu_cache";
        } else if (const char* home = std::getenv("HOME")) {
            if (*home) base = std::filesystem::path(home) / ".cache" / "capablanca_lc0" / "npu_cache";
        }
#endif
    }
    if (base.empty()) base = std::filesystem::temp_directory_path() / "capablanca_lc0_npu_cache";
    std::filesystem::path dir = base / vendor;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return dir.string();
}

std::string find_vaip_config(const std::filesystem::path& model_path) {
    auto existing_file = [](const std::filesystem::path& p) -> std::string {
        if (p.empty()) return {};
        std::error_code ec;
        if (std::filesystem::is_regular_file(p, ec)) return p.string();
        return {};
    };
    if (const char* env = std::getenv("CAPABLANCA_VAIP_CONFIG")) {
        if (auto s = existing_file(env); !s.empty()) return s;
    }
    if (const char* env = std::getenv("VAIP_CONFIG")) {
        if (auto s = existing_file(env); !s.empty()) return s;
    }
    if (const char* rai = std::getenv("RYZEN_AI_INSTALLATION_PATH")) {
        if (*rai) {
            std::filesystem::path base(rai);
            if (auto s = existing_file(base / "voe-4.0-win_amd64" / "vaip_config.json"); !s.empty())
                return s;
            if (auto s = existing_file(base / "vaip_config.json"); !s.empty()) return s;
        }
    }
    if (auto s = existing_file(model_path.parent_path() / "vaip_config.json"); !s.empty()) return s;
    std::error_code ec;
    if (auto s = existing_file(std::filesystem::current_path(ec) / "vaip_config.json"); !s.empty())
        return s;
    return {};
}

std::string model_cache_key(const std::filesystem::path& model_path) {
    std::string raw = model_path.stem().string();
    std::string key;
    key.reserve(raw.size() + 24);
    for (unsigned char ch : raw) {
        if (std::isalnum(ch) || ch == '_' || ch == '-') {
            key.push_back(static_cast<char>(ch));
        } else {
            key.push_back('_');
        }
    }
    if (key.empty()) key = "capablanca_net";
    std::error_code ec;
    auto sz = std::filesystem::file_size(model_path, ec);
    if (!ec) {
        key += "_" + std::to_string(sz);
    }
    return key;
}

#if defined(_WIN32)
struct DllDirGuard {
    explicit DllDirGuard(const std::filesystem::path& dir) {
        if (!dir.empty()) {
            SetDllDirectoryW(dir.c_str());
            active_ = true;
        }
    }
    ~DllDirGuard() {
        if (active_) SetDllDirectoryW(nullptr);
    }
    DllDirGuard(const DllDirGuard&) = delete;
    DllDirGuard& operator=(const DllDirGuard&) = delete;
    bool active_ = false;
};
#else
struct DllDirGuard {
    explicit DllDirGuard(const std::filesystem::path&) {}
};
#endif

std::vector<std::filesystem::path> find_plugin_ep_dlls(
    const std::vector<const char*>& env_vars,
    const std::vector<std::string>& pkg_prefixes,
    const std::vector<std::string>& dll_names) {
    std::vector<std::filesystem::path> out;
    auto push_if_file = [&](const std::filesystem::path& p) {
        if (p.empty()) return;
        std::error_code ec;
        if (std::filesystem::is_regular_file(p, ec)) {
            if (std::find(out.begin(), out.end(), p) == out.end()) {
                out.push_back(p);
            }
        }
    };

    for (const char* var : env_vars) {
        if (const char* val = std::getenv(var)) {
            if (*val) push_if_file(std::filesystem::path(val));
        }
    }

    std::error_code ec;
    const auto cwd = std::filesystem::current_path(ec);
    if (!ec) {
        for (const auto& dll : dll_names) {
            push_if_file(cwd / dll);
        }
    }

#if defined(_WIN32)
    wchar_t mod_buf[MAX_PATH] = {};
    DWORD mod_len = GetModuleFileNameW(nullptr, mod_buf, MAX_PATH);
    if (mod_len > 0 && mod_len < MAX_PATH) {
        const auto exe_dir = std::filesystem::path(mod_buf).parent_path();
        for (const auto& dll : dll_names) {
            push_if_file(exe_dir / dll);
            push_if_file(exe_dir / "lib" / dll);
        }
    }

    std::filesystem::path winapps;
    if (const char* pf = std::getenv("ProgramFiles")) {
        if (*pf) winapps = std::filesystem::path(pf) / "WindowsApps";
    }
    if (winapps.empty()) {
        winapps = std::filesystem::path("C:\\Program Files\\WindowsApps");
    }
    std::vector<std::filesystem::path> matched_pkgs;
    for (auto it = std::filesystem::directory_iterator(winapps, ec);
         !ec && it != std::filesystem::directory_iterator(); ++it) {
        if (!it->is_directory(ec)) continue;
        const std::string name = it->path().filename().string();
        for (const auto& prefix : pkg_prefixes) {
            if (name.rfind(prefix, 0) == 0) {
                matched_pkgs.push_back(it->path());
                break;
            }
        }
    }
    std::sort(matched_pkgs.begin(), matched_pkgs.end(), [](const auto& a, const auto& b) {
        return a.filename().string() > b.filename().string();
    });
    for (const auto& pkg : matched_pkgs) {
        for (const auto& dll : dll_names) {
            push_if_file(pkg / "ExecutionProvider" / dll);
            push_if_file(pkg / dll);
        }
    }
#else
    (void)pkg_prefixes;
#endif
    return out;
}

bool try_plugin_ep(Ort::Env& env,
                   Ort::SessionOptions& opts,
                   const std::string& reg_name,
                   const std::string& ep_name_match,
                   const std::vector<std::filesystem::path>& dll_candidates,
                   const std::unordered_map<std::string, std::string>& ep_opts,
                   bool prefer_npu_hw,
                   std::filesystem::path* loaded_dir_out,
                   std::string* err_out) {
    auto select_devices = [&](std::vector<Ort::ConstEpDevice>& selected) {
        selected.clear();
        const auto devices = env.GetEpDevices();
        if (prefer_npu_hw) {
            for (const auto& dev : devices) {
                if (dev.EpName() && ep_name_match == dev.EpName() &&
                    dev.Device().Type() == OrtHardwareDeviceType_NPU) {
                    selected.push_back(dev);
                }
            }
        }
        if (selected.empty()) {
            for (const auto& dev : devices) {
                if (dev.EpName() && ep_name_match == dev.EpName()) {
                    selected.push_back(dev);
                }
            }
        }
    };

    std::vector<Ort::ConstEpDevice> selected;
    select_devices(selected);
    std::string last_err;

    for (const auto& dll : dll_candidates) {
        if (!selected.empty()) break;
        try {
            DllDirGuard dll_guard(dll.parent_path());
            env.RegisterExecutionProviderLibrary(reg_name.c_str(), dll.native());
            if (loaded_dir_out) *loaded_dir_out = dll.parent_path();
        } catch (const Ort::Exception& e) {
            const std::string msg = e.what();
            if (msg.find("already registered") == std::string::npos) {
                last_err = msg;
                continue;
            }
        } catch (const std::exception& e) {
            last_err = e.what();
            continue;
        }
        select_devices(selected);
    }

    if (selected.empty()) {
        if (err_out && !last_err.empty()) *err_out = last_err;
        return false;
    }

    try {
        opts.AppendExecutionProvider_V2(env, selected, ep_opts);
        return true;
    } catch (const std::exception& e) {
        if (err_out) *err_out = e.what();
        return false;
    }
}

}  // namespace

Net::Net() {}

Net::~Net() = default;

bool Net::load(const std::string& path, const std::string& device, std::string* error) {
    try {
        const bool is_auto = (device != "cpu" && device != "cuda" &&
                              device != "npu-intel" && device != "npu-amd" && device != "npu");
        const OrtLoggingLevel log_level =
            (is_auto || device == "npu") ? ORT_LOGGING_LEVEL_FATAL : ORT_LOGGING_LEVEL_WARNING;
        auto reset_env = [&]() {
            session_.reset();
            env_.reset();
            env_ = std::make_unique<Ort::Env>(log_level, "capablanca-gui");
        };
        reset_env();
        gpu_ = false;
        npu_ = false;
        fixed_batch_ = 0;
        description_.clear();

        const std::filesystem::path model_path(
            std::u8string_view(reinterpret_cast<const char8_t*>(path.data()), path.size()));
        const int npu_batch = npu_batch_size();

        auto base_opts = []() {
            Ort::SessionOptions opts;
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            // Keep video/device memory from ratcheting across repeated searches.
            opts.DisableMemPattern();
            opts.SetInterOpNumThreads(1);
            opts.SetIntraOpNumThreads(2);
            return opts;
        };

        enum class Backend { Cpu, Cuda, IntelNpu, AmdNpu };
        auto try_backend = [&](Backend b, std::string* err_out) -> bool {
            try {
                if (b == Backend::Cuda) {
#if defined(_WIN32)
                    const bool has_nv_driver = shared_lib_loadable("nvcuda.dll");
#else
                    const bool has_nv_driver = shared_lib_loadable("libcuda.so.1");
#endif
                    if (!has_nv_driver || !shared_lib_loadable("libonnxruntime_providers_cuda.so")) {
                        if (err_out)
                            *err_out = "CUDA-провайдер не загрузился (нужны драйвер NVIDIA, CUDA 12.x и cuDNN 9.x, либо выберите другой режим)";
                        return false;
                    }
                    Ort::SessionOptions opts = base_opts();
                    OrtCUDAProviderOptions cuda{};
                    cuda.device_id = 0;
                    cuda.arena_extend_strategy = 1;  // kSameAsRequested
                    opts.AppendExecutionProvider_CUDA(cuda);
                    session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), opts);
                    gpu_ = true;
                    npu_ = false;
                    fixed_batch_ = 0;
                    description_ = "CUDA";
                    return true;
                }

                if (b == Backend::IntelNpu) {
                    const std::string cache_dir = npu_cache_dir("openvino");
                    const std::string reshape_spec =
                        "board[" + std::to_string(npu_batch) + "," +
                        std::to_string(INPUT_PLANES) + "," +
                        std::to_string(BOARD_H) + "," + std::to_string(BOARD_W) + "]";
                    const auto dlls = find_plugin_ep_dlls(
                        {"CAPABLANCA_INTEL_EP_DLL", "CAPABLANCA_NPU_EP_DLL"},
                        {"WindowsWorkload.EP.Intel.OpenVINO.Framework.", "WindowsWorkload.EP.Intel.OpenVINO."},
                        {"onnxruntime_providers_openvino_plugin.dll", "onnxruntime_providers_openvino.dll"});

                    for (int pass = 0; pass < 2; ++pass) {
                        Ort::SessionOptions opts = base_opts();
                        std::unordered_map<std::string, std::string> ov_opts{
                            {"device_type", "NPU"},
                            {"precision", "FP16"},
                            {"cache_dir", cache_dir},
                        };
                        if (pass == 0) {
                            ov_opts.emplace("reshape_input", reshape_spec);
                        }
                        std::filesystem::path ep_dir;
                        std::string plugin_err;
                        if (try_plugin_ep(*env_, opts, "OpenVINOExecutionProvider",
                                          "OpenVINOExecutionProvider", dlls, ov_opts,
                                          true, &ep_dir, &plugin_err)) {
                            try {
                                DllDirGuard dll_guard(ep_dir);
                                session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), opts);
                                gpu_ = false;
                                npu_ = true;
                                fixed_batch_ = npu_batch;
                                description_ = "Intel NPU (OpenVINO)";
                                return true;
                            } catch (const std::exception& e) {
                                session_.reset();
                                if (pass == 1 && err_out) *err_out = e.what();
                            }
                        }
                    }

                    if (!has_provider("OpenVINOExecutionProvider") &&
                        !shared_lib_loadable("libonnxruntime_providers_openvino.so")) {
                        if (err_out)
                            *err_out = "OpenVINO EP не найден (нужен драйвер Intel NPU / WinML OpenVINO EP или сборка ORT с OpenVINO)";
                        return false;
                    }
                    for (int pass = 0; pass < 2; ++pass) {
                        try {
                            Ort::SessionOptions opts = base_opts();
                            std::unordered_map<std::string, std::string> ov_opts{
                                {"device_type", "NPU"},
                                {"precision", "FP16"},
                                {"cache_dir", cache_dir},
                            };
                            if (pass == 0) {
                                ov_opts.emplace("reshape_input", reshape_spec);
                            }
                            opts.AppendExecutionProvider("OpenVINO", ov_opts);
                            session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), opts);
                            gpu_ = false;
                            npu_ = true;
                            fixed_batch_ = npu_batch;
                            description_ = "Intel NPU (OpenVINO)";
                            return true;
                        } catch (const std::exception& e) {
                            session_.reset();
                            if (pass == 1) {
                                if (err_out)
                                    *err_out = std::string("Intel NPU (OpenVINO) недоступен: ") + e.what();
                                return false;
                            }
                        }
                    }
                    return false;
                }

                if (b == Backend::AmdNpu) {
                    std::unordered_map<std::string, std::string> vaip_opts{
                        {"cacheDir", npu_cache_dir("vitisai")},
                        {"cacheKey", model_cache_key(model_path)},
                        {"enable_cache_file_io_in_mem", "0"},
                    };
                    const std::string vaip_cfg = find_vaip_config(model_path);
                    if (!vaip_cfg.empty()) {
                        vaip_opts.emplace("config_file", vaip_cfg);
                    }
                    const auto dlls = find_plugin_ep_dlls(
                        {"CAPABLANCA_AMD_EP_DLL", "CAPABLANCA_NPU_EP_DLL"},
                        {"WindowsWorkload.EP.AMD.VitisAI.Framework.", "WindowsWorkload.EP.AMD.VitisAI."},
                        {"onnxruntime_vitisai_ep.dll", "onnxruntime_providers_vitisai.dll"});

                    std::filesystem::path ep_dir;
                    std::string plugin_err;
                    Ort::SessionOptions plugin_opts = base_opts();
                    if (try_plugin_ep(*env_, plugin_opts, "VitisAIExecutionProvider",
                                      "VitisAIExecutionProvider", dlls, vaip_opts,
                                      true, &ep_dir, &plugin_err)) {
                        try {
                            DllDirGuard dll_guard(ep_dir);
                            session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), plugin_opts);
                            gpu_ = false;
                            npu_ = true;
                            fixed_batch_ = npu_batch;
                            description_ = "AMD NPU (VitisAI)";
                            return true;
                        } catch (const std::exception& e) {
                            session_.reset();
                            if (err_out) *err_out = std::string("AMD NPU (VitisAI) ошибка сессии: ") + e.what();
                            return false;
                        }
                    }

                    if (!has_provider("VitisAIExecutionProvider") &&
                        !shared_lib_loadable("libonnxruntime_providers_vitisai.so")) {
                        if (err_out) {
                            *err_out = plugin_err.empty()
                                           ? "VitisAI EP не найден (нужен AMD Ryzen AI / WinML VitisAI EP или сборка ORT с VitisAI EP)"
                                           : std::string("VitisAI Plugin EP: ") + plugin_err;
                        }
                        return false;
                    }
                    Ort::SessionOptions opts = base_opts();
                    opts.AppendExecutionProvider("VitisAI", vaip_opts);
                    session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), opts);
                    gpu_ = false;
                    npu_ = true;
                    fixed_batch_ = npu_batch;
                    description_ = "AMD NPU (VitisAI)";
                    return true;
                }

                Ort::SessionOptions opts = base_opts();
                session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), opts);
                gpu_ = false;
                npu_ = false;
                fixed_batch_ = 0;
                description_ = "CPU";
                return true;
            } catch (const std::exception& e) {
                session_.reset();
                gpu_ = false;
                npu_ = false;
                fixed_batch_ = 0;
                if (err_out) *err_out = e.what();
                return false;
            }
        };

        bool ok = false;
        std::string backend_err;
        if (device == "cpu") {
            ok = try_backend(Backend::Cpu, &backend_err);
        } else if (device == "cuda") {
            ok = try_backend(Backend::Cuda, &backend_err);
            if (!ok && error) {
                *error = backend_err.empty()
                             ? "CUDA недоступна (нужны CUDA 12.x + cuDNN 9.x)"
                             : backend_err;
            }
        } else if (device == "npu-intel") {
            ok = try_backend(Backend::IntelNpu, &backend_err);
            if (!ok && error) *error = backend_err;
        } else if (device == "npu-amd") {
            ok = try_backend(Backend::AmdNpu, &backend_err);
            if (!ok && error) *error = backend_err;
        } else if (device == "npu") {
            std::string err_intel, err_amd;
            ok = try_backend(Backend::IntelNpu, &err_intel);
            if (!ok) {
                reset_env();
                ok = try_backend(Backend::AmdNpu, &err_amd);
            }
            if (!ok && error) {
                *error = "NPU недоступен:\n• Intel: " + err_intel + "\n• AMD: " + err_amd;
            }
        } else {
            // auto: CUDA → Intel NPU → AMD NPU → CPU (silent fallback, never fails on missing CUDA/NPU)
            ok = try_backend(Backend::Cuda, nullptr);
            if (!ok) {
                reset_env();
                ok = try_backend(Backend::IntelNpu, nullptr);
            }
            if (!ok) {
                reset_env();
                ok = try_backend(Backend::AmdNpu, nullptr);
            }
            if (!ok) {
                reset_env();
                ok = try_backend(Backend::Cpu, &backend_err);
            }
            if (!ok && error) *error = backend_err;
        }
        if (!ok || !session_) {
            if (error && error->empty() && !backend_err.empty()) *error = backend_err;
            return false;
        }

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
            bool shape_ok =
                in_shape[1] == INPUT_PLANES && in_shape[2] == BOARD_H && in_shape[3] == BOARD_W;
            if (!shape_ok) {
                if (error) *error = "сеть ждёт другой вход, пересоберите .onnx";
                session_.reset();
                return false;
            }
            if (in_shape[0] > 0) {
                fixed_batch_ = static_cast<int>(in_shape[0]);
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

        return true;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        session_.reset();
        return false;
    }
}

void Net::infer(const float* batch, int n, std::vector<float>& policy, std::vector<float>& q,
                std::vector<float>& d, std::vector<float>& m) {
    policy.assign(static_cast<size_t>(std::max(0, n)) * POLICY_SIZE, 0.0f);
    q.assign(static_cast<size_t>(std::max(0, n)), 0.0f);
    d.assign(static_cast<size_t>(std::max(0, n)), 0.0f);
    m.assign(static_cast<size_t>(std::max(0, n)), 0.0f);
    if (!session_ || n <= 0) return;

    const size_t plane_floats = static_cast<size_t>(INPUT_PLANES) * BOARD_H * BOARD_W;
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char* in_names[] = {input_name_.c_str()};
    std::vector<const char*> out_names;
    out_names.reserve(output_names_.size());
    for (const auto& s : output_names_) out_names.push_back(s.c_str());

    auto sanitize_copy = [](const float* src, float* dst, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            const float x = src[i];
            dst[i] = std::isfinite(x) ? x : 0.0f;
        }
    };

    const int run_batch = (fixed_batch_ > 0 && n != fixed_batch_) ? fixed_batch_ : n;
    std::vector<float> pad_buf;
    if (fixed_batch_ > 0 && n != fixed_batch_) {
        pad_buf.assign(static_cast<size_t>(run_batch) * plane_floats, 0.0f);
    }

    for (int offset = 0; offset < n; offset += run_batch) {
        const int chunk = std::min(run_batch, n - offset);
        const float* ptr = batch + static_cast<size_t>(offset) * plane_floats;
        if (chunk < run_batch) {
            std::copy_n(ptr, static_cast<size_t>(chunk) * plane_floats, pad_buf.begin());
            std::fill(pad_buf.begin() + static_cast<size_t>(chunk) * plane_floats, pad_buf.end(), 0.0f);
            ptr = pad_buf.data();
        }

        std::array<int64_t, 4> shape{run_batch, INPUT_PLANES, BOARD_H, BOARD_W};
        Ort::Value input = Ort::Value::CreateTensor<float>(
            mem, const_cast<float*>(ptr), static_cast<size_t>(run_batch) * plane_floats,
            shape.data(), shape.size());

        auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1,
                                     out_names.data(), output_names_.size());

        sanitize_copy(outputs[0].GetTensorData<float>(),
                      policy.data() + static_cast<size_t>(offset) * POLICY_SIZE,
                      static_cast<size_t>(chunk) * POLICY_SIZE);
        sanitize_copy(outputs[1].GetTensorData<float>(), q.data() + offset, static_cast<size_t>(chunk));
        sanitize_copy(outputs[2].GetTensorData<float>(), d.data() + offset, static_cast<size_t>(chunk));
        sanitize_copy(outputs[3].GetTensorData<float>(), m.data() + offset, static_cast<size_t>(chunk));
    }
}
