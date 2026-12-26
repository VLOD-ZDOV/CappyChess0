#include "net.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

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
#include <unistd.h>
#endif

namespace {

std::mutex g_cuda_dirs_mu;
std::vector<std::string> g_cuda_search_dirs;

std::mutex g_lib_cache_mu;
std::unordered_map<std::string, bool> g_lib_cache;

void clear_lib_probe_cache() {
    std::lock_guard<std::mutex> lk(g_lib_cache_mu);
    g_lib_cache.clear();
}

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
bool shared_lib_loadable(const char* so_name, bool force_refresh = false) {
    {
        std::lock_guard<std::mutex> lk(g_lib_cache_mu);
        if (!force_refresh) {
            auto it = g_lib_cache.find(so_name);
            if (it != g_lib_cache.end()) return it->second;
        }
    }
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
    {
        std::lock_guard<std::mutex> lk(g_lib_cache_mu);
        g_lib_cache[so_name] = ok;
    }
    return ok;
}

std::filesystem::path current_exe_dir() {
#if defined(_WIN32)
    wchar_t mod_buf[MAX_PATH] = {};
    DWORD mod_len = GetModuleFileNameW(nullptr, mod_buf, MAX_PATH);
    if (mod_len > 0 && mod_len < MAX_PATH) {
        return std::filesystem::path(mod_buf).parent_path();
    }
    return {};
#else
    std::error_code ec;
    auto p = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && !p.empty()) return p.parent_path();
    return {};
#endif
}

std::filesystem::path detect_ort_dir() {
#if defined(_WIN32)
    HMODULE mod = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&OrtGetApiBase), &mod) &&
        mod) {
        wchar_t buf[MAX_PATH] = {};
        DWORD len = GetModuleFileNameW(mod, buf, MAX_PATH);
        if (len > 0 && len < MAX_PATH) {
            return std::filesystem::path(buf).parent_path();
        }
    }
    return {};
#else
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&OrtGetApiBase), &info) != 0 && info.dli_fname) {
        std::error_code ec;
        auto p = std::filesystem::weakly_canonical(info.dli_fname, ec);
        if (!ec && !p.empty()) return p.parent_path();
        return std::filesystem::path(info.dli_fname).parent_path();
    }
    return {};
#endif
}

std::string trim_copy(std::string s) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

std::vector<std::filesystem::path> collect_cuda_search_dirs(
    const std::vector<std::string>& extra_dirs) {
    std::vector<std::filesystem::path> out;
    std::unordered_set<std::string> seen;

    auto add_dir = [&](const std::filesystem::path& raw) {
        if (raw.empty()) return;
        std::error_code ec;
        if (!std::filesystem::is_directory(raw, ec)) return;
        auto canon = std::filesystem::weakly_canonical(raw, ec);
        const std::filesystem::path p = ec ? raw : canon;
        const std::string key = p.string();
        if (seen.insert(key).second) out.push_back(p);
    };

    auto add_dir_and_subdirs = [&](const std::filesystem::path& base) {
        if (base.empty()) return;
        add_dir(base);
#if defined(_WIN32)
        add_dir(base / "bin");
        add_dir(base / "lib");
        add_dir(base / "lib" / "x64");
        add_dir(base / "onnxruntime" / "capi");
#else
        add_dir(base / "lib");
        add_dir(base / "lib64");
        add_dir(base / "targets" / "x86_64-linux" / "lib");
        add_dir(base / "onnxruntime" / "capi");
#endif
        // If this looks like a Python site-packages or nvidia root, include nvidia/*/{lib,bin}.
        std::error_code ec;
        const auto nv_root = (base.filename() == "nvidia") ? base : (base / "nvidia");
        if (std::filesystem::is_directory(nv_root, ec)) {
            for (auto it = std::filesystem::directory_iterator(nv_root, ec);
                 !ec && it != std::filesystem::directory_iterator(); ++it) {
                if (!it->is_directory(ec)) continue;
                const std::string sub = it->path().filename().string();
                if (sub == "cu13") continue;  // Prefer CUDA 12 packages over CUDA 13.
#if defined(_WIN32)
                add_dir(it->path() / "bin");
#else
                add_dir(it->path() / "lib");
#endif
            }
        }
    };

    // 1. Caller-provided & app-configured dirs (custom folder, app cache, venv site-packages).
    for (const auto& d : extra_dirs) add_dir_and_subdirs(std::filesystem::path(d));
    {
        std::lock_guard<std::mutex> lk(g_cuda_dirs_mu);
        for (const auto& d : g_cuda_search_dirs) add_dir_and_subdirs(std::filesystem::path(d));
    }

    // 2. Active ORT library dir & executable dir.
    const auto ort_dir = detect_ort_dir();
    if (!ort_dir.empty()) add_dir(ort_dir);
    const auto exe_dir = current_exe_dir();
    if (!exe_dir.empty()) {
        add_dir(exe_dir);
        add_dir(exe_dir / "lib");
    }

    // 3. Environment variables.
    const char* env_dirs[] = {
        "CAPABLANCA_CUDA_DIR",
        "CUDA_PATH",
        "CUDA_HOME",
        "CUDA_ROOT",
        "CUDA_PATH_V12_9",
        "CUDA_PATH_V12_8",
        "CUDA_PATH_V12_6",
        "CUDA_PATH_V12_5",
        "CUDA_PATH_V12_4",
        "CUDA_PATH_V12_3",
        "CUDA_PATH_V12_2",
        "CUDA_PATH_V12_1",
        "CUDA_PATH_V12_0",
        "CUDNN_PATH",
        "CUDNN_HOME",
    };
    for (const char* var : env_dirs) {
        if (const char* val = std::getenv(var)) {
            if (*val) add_dir_and_subdirs(std::filesystem::path(val));
        }
    }

    // 4. Entries from LD_LIBRARY_PATH (Linux) / PATH (Windows) that look CUDA-related.
#if defined(_WIN32)
    constexpr char kPathSep = ';';
    const char* path_env = std::getenv("PATH");
#else
    constexpr char kPathSep = ':';
    const char* path_env = std::getenv("LD_LIBRARY_PATH");
#endif
    if (path_env && *path_env) {
        std::string all(path_env);
        size_t pos = 0;
        while (pos <= all.size()) {
            size_t next = all.find(kPathSep, pos);
            if (next == std::string::npos) next = all.size();
            std::string entry = all.substr(pos, next - pos);
            if (!entry.empty()) {
                std::string low = entry;
                std::transform(low.begin(), low.end(), low.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (low.find("cuda") != std::string::npos ||
                    low.find("cudnn") != std::string::npos ||
                    low.find("nvidia") != std::string::npos ||
                    low.find("onnx") != std::string::npos) {
                    add_dir(std::filesystem::path(entry));
                }
            }
            if (next == all.size()) break;
            pos = next + 1;
        }
    }

    // 5. Standard OS CUDA 12 / cuDNN 9 installation locations.
#if defined(_WIN32)
    std::filesystem::path pf("C:\\Program Files");
    if (const char* env_pf = std::getenv("ProgramFiles")) {
        if (*env_pf) pf = env_pf;
    }
    auto scan_versioned = [&](const std::filesystem::path& root, const std::string& prefix,
                              auto&& on_ver) {
        std::error_code ec;
        std::vector<std::filesystem::path> dirs;
        for (auto it = std::filesystem::directory_iterator(root, ec);
             !ec && it != std::filesystem::directory_iterator(); ++it) {
            if (!it->is_directory(ec)) continue;
            const std::string name = it->path().filename().string();
            if (name.rfind(prefix, 0) == 0) dirs.push_back(it->path());
        }
        std::sort(dirs.begin(), dirs.end(), [](const auto& a, const auto& b) {
            return a.filename().string() > b.filename().string();
        });
        for (const auto& d : dirs) on_ver(d);
    };
    scan_versioned(pf / "NVIDIA GPU Computing Toolkit" / "CUDA", "v12.", [&](const auto& d) {
        add_dir(d / "bin");
    });
    scan_versioned(pf / "NVIDIA" / "CUDNN", "v9.", [&](const auto& d) {
        std::error_code ec;
        const auto bin = d / "bin";
        if (std::filesystem::is_directory(bin, ec)) {
            std::vector<std::filesystem::path> cu12_bins;
            for (auto it = std::filesystem::directory_iterator(bin, ec);
                 !ec && it != std::filesystem::directory_iterator(); ++it) {
                if (!it->is_directory(ec)) continue;
                const std::string nm = it->path().filename().string();
                if (nm.rfind("12.", 0) == 0) cu12_bins.push_back(it->path());
            }
            std::sort(cu12_bins.begin(), cu12_bins.end(), [](const auto& a, const auto& b) {
                return a.filename().string() > b.filename().string();
            });
            for (const auto& sub : cu12_bins) {
                add_dir(sub / "x64");
                add_dir(sub);
            }
            add_dir(bin / "x64");
            add_dir(bin);
        }
    });
    if (const char* la = std::getenv("LOCALAPPDATA")) {
        if (*la) add_dir(std::filesystem::path(la) / "Capablanca" / "CapablancaGUI" / "cuda" / "lib");
    }
#else
    auto scan_linux_cuda = [&](const std::filesystem::path& root, const std::string& prefix) {
        std::error_code ec;
        std::vector<std::filesystem::path> dirs;
        for (auto it = std::filesystem::directory_iterator(root, ec);
             !ec && it != std::filesystem::directory_iterator(); ++it) {
            if (!it->is_directory(ec)) continue;
            const std::string name = it->path().filename().string();
            if (name.rfind(prefix, 0) == 0) dirs.push_back(it->path());
        }
        std::sort(dirs.begin(), dirs.end(), [](const auto& a, const auto& b) {
            return a.filename().string() > b.filename().string();
        });
        for (const auto& d : dirs) {
            add_dir(d / "lib64");
            add_dir(d / "targets" / "x86_64-linux" / "lib");
            add_dir(d / "lib");
        }
    };
    scan_linux_cuda("/usr/local", "cuda-12");
    scan_linux_cuda("/opt", "cuda-12");
    add_dir("/usr/local/cuda/lib64");
    add_dir("/usr/local/cuda/targets/x86_64-linux/lib");
    add_dir("/opt/cuda/lib64");
    add_dir("/opt/cuda/targets/x86_64-linux/lib");
    add_dir("/usr/local/lib/ollama/cuda_v12");
    add_dir("/usr/lib");
    add_dir("/usr/lib64");
    add_dir("/usr/lib/x86_64-linux-gnu");
    add_dir("/usr/local/lib");
    if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && *xdg) {
        add_dir(std::filesystem::path(xdg) / "Capablanca" / "CapablancaGUI" / "cuda" / "lib");
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        add_dir(std::filesystem::path(home) / ".local" / "share" / "Capablanca" /
                "CapablancaGUI" / "cuda" / "lib");
    }
#endif

    return out;
}

std::filesystem::path find_lib_in_dirs(const std::vector<std::filesystem::path>& dirs,
                                       const std::string& filename) {
    std::error_code ec;
    for (const auto& d : dirs) {
        const auto p = d / filename;
        if (std::filesystem::is_regular_file(p, ec)) return p;
    }
    return {};
}

#if !defined(_WIN32)
void probe_linux_proc_nvidia(CudaDiagnostics& diag) {
    std::error_code ec;
    const std::filesystem::path gpus_dir("/proc/driver/nvidia/gpus");
    if (std::filesystem::is_directory(gpus_dir, ec)) {
        for (auto it = std::filesystem::directory_iterator(gpus_dir, ec);
             !ec && it != std::filesystem::directory_iterator(); ++it) {
            std::ifstream f(it->path() / "information");
            std::string line;
            while (std::getline(f, line)) {
                if (line.rfind("Model:", 0) == 0) {
                    diag.gpu_name = trim_copy(line.substr(6));
                    diag.has_nvidia_gpu = true;
                    break;
                }
            }
            if (!diag.gpu_name.empty()) break;
        }
    }
    std::ifstream vf("/proc/driver/nvidia/version");
    std::string vline;
    if (std::getline(vf, vline)) {
        // Format: "NVRM version: NVIDIA UNIX x86_64 Kernel Module  560.35.03  ..."
        const size_t pos = vline.find("Kernel Module");
        if (pos != std::string::npos) {
            std::string rest = trim_copy(vline.substr(pos + 13));
            const size_t sp = rest.find_first_of(" \t");
            if (sp != std::string::npos) rest.resize(sp);
            if (!rest.empty() && std::isdigit(static_cast<unsigned char>(rest[0]))) {
                diag.driver_version = rest;
                diag.has_nvidia_gpu = true;
            }
        }
    }
}
#endif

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

void Net::set_cuda_search_dirs(const std::vector<std::string>& dirs) {
    std::lock_guard<std::mutex> lk(g_cuda_dirs_mu);
    g_cuda_search_dirs = dirs;
}

std::vector<std::string> Net::cuda_search_dirs() {
    std::lock_guard<std::mutex> lk(g_cuda_dirs_mu);
    return g_cuda_search_dirs;
}

std::string Net::ort_library_dir() {
    return detect_ort_dir().string();
}

CudaDiagnostics Net::probe_cuda(const std::vector<std::string>& extra_dirs, bool force_refresh) {
    if (force_refresh) clear_lib_probe_cache();

    CudaDiagnostics diag;
    const auto dirs = collect_cuda_search_dirs(extra_dirs);
    diag.searched_dirs.reserve(dirs.size());
    for (const auto& d : dirs) diag.searched_dirs.push_back(d.string());

#if defined(_WIN32)
    diag.has_nvidia_driver = shared_lib_loadable("nvcuda.dll", force_refresh);
    diag.has_nvidia_gpu = diag.has_nvidia_driver;
    const std::vector<std::string> req_cuda12 = {
        "cudart64_12.dll",
        "cublasLt64_12.dll",
        "cublas64_12.dll",
        "cufft64_11.dll",
        "curand64_10.dll",
    };
    const std::string cudart13_name = "cudart64_13.dll";
    const std::string cudnn9_name = "cudnn64_9.dll";
    const std::vector<std::string> cudnn9_companions = {
        "cudnn_ops64_9.dll",
        "cudnn_graph64_9.dll",
        "cudnn_cnn64_9.dll",
        "cudnn_adv64_9.dll",
        "cudnn_heuristic64_9.dll",
        "cudnn_engines_precompiled64_9.dll",
        "cudnn_engines_runtime_compiled64_9.dll",
    };
    const std::string ort_cuda_name = "onnxruntime_providers_cuda.dll";
    const std::string ort_shared_name = "onnxruntime_providers_shared.dll";
#else
    probe_linux_proc_nvidia(diag);
    diag.has_nvidia_driver = shared_lib_loadable("libcuda.so.1", force_refresh);
    if (diag.has_nvidia_driver) diag.has_nvidia_gpu = true;
    const std::vector<std::string> req_cuda12 = {
        "libcudart.so.12",
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libcufft.so.11",
        "libcurand.so.10",
    };
    const std::string cudart13_name = "libcudart.so.13";
    const std::string cudnn9_name = "libcudnn.so.9";
    const std::vector<std::string> cudnn9_companions = {
        "libcudnn_ops.so.9",
        "libcudnn_graph.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn_adv.so.9",
        "libcudnn_heuristic.so.9",
        "libcudnn_engines_precompiled.so.9",
        "libcudnn_engines_runtime_compiled.so.9",
        "libcudnn_ext.so.9",
    };
    const std::string ort_cuda_name = "libonnxruntime_providers_cuda.so";
    const std::string ort_shared_name = "libonnxruntime_providers_shared.so";
#endif

    // Check every required CUDA 12 library.
    for (const auto& lib : req_cuda12) {
        auto found = find_lib_in_dirs(dirs, lib);
        if (!found.empty()) {
            diag.cuda12_lib_paths.push_back(found.string());
            if (diag.cuda12_dir.empty()) diag.cuda12_dir = found.parent_path().string();
        } else if (shared_lib_loadable(lib.c_str(), force_refresh)) {
            diag.cuda12_lib_paths.push_back(lib);
        } else {
            diag.missing_cuda12_libs.push_back(lib);
        }
    }
    diag.has_cuda12_runtime = diag.missing_cuda12_libs.empty();
    if (!diag.has_cuda12_runtime) {
        diag.has_cuda13_only = !find_lib_in_dirs(dirs, cudart13_name).empty() ||
                               shared_lib_loadable(cudart13_name.c_str(), force_refresh);
    }

    // Check cuDNN 9.
    auto cudnn_found = find_lib_in_dirs(dirs, cudnn9_name);
    if (!cudnn_found.empty()) {
        diag.has_cudnn9 = true;
        diag.cudnn9_path = cudnn_found.string();
        const auto cdir = cudnn_found.parent_path();
        std::error_code ec;
        for (const auto& comp : cudnn9_companions) {
            const auto cp = cdir / comp;
            if (std::filesystem::is_regular_file(cp, ec)) {
                diag.cudnn9_companion_paths.push_back(cp.string());
            }
        }
    } else if (shared_lib_loadable(cudnn9_name.c_str(), force_refresh)) {
        diag.has_cudnn9 = true;
        diag.cudnn9_path = cudnn9_name;
    }

    // Check ONNX Runtime CUDA provider library.
    auto ort_cuda = find_lib_in_dirs(dirs, ort_cuda_name);
    if (!ort_cuda.empty()) {
        diag.has_ort_cuda_provider = true;
        diag.ort_cuda_path = ort_cuda.string();
    } else if (shared_lib_loadable(ort_cuda_name.c_str(), force_refresh)) {
        diag.has_ort_cuda_provider = true;
        diag.ort_cuda_path = ort_cuda_name;
    }
    auto ort_shared = find_lib_in_dirs(dirs, ort_shared_name);
    if (!ort_shared.empty()) {
        diag.ort_shared_path = ort_shared.string();
    }

    return diag;
}

bool Net::prepare_cuda_runtime(const CudaDiagnostics& diag, std::string* error) {
    if (!diag.ready()) {
        if (error) {
            std::string msg = "CUDA недоступна:";
            if (!diag.has_nvidia_driver) msg += " не найден драйвер NVIDIA;";
            if (!diag.has_cuda12_runtime) {
                msg += diag.has_cuda13_only
                           ? " установлена только CUDA 13, а ONNX Runtime требует CUDA 12.x;"
                           : " не найдены библиотеки CUDA 12.x;";
            }
            if (!diag.has_cudnn9) msg += " не найдена cuDNN 9.x;";
            if (!diag.has_ort_cuda_provider) msg += " не найден ORT CUDA-провайдер;";
            *error = msg;
        }
        return false;
    }

#if defined(_WIN32)
    static bool dll_dirs_initialized = false;
    if (!dll_dirs_initialized) {
        SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
        dll_dirs_initialized = true;
    }
    std::unordered_set<std::wstring> added_dirs;
    auto register_parent = [&](const std::string& path_str) {
        std::filesystem::path p(path_str);
        if (p.has_parent_path()) {
            const std::wstring dir_w = p.parent_path().wstring();
            if (!dir_w.empty() && added_dirs.insert(dir_w).second) {
                AddDllDirectory(dir_w.c_str());
            }
        }
    };
    for (const auto& p : diag.cuda12_lib_paths) register_parent(p);
    register_parent(diag.cudnn9_path);
    register_parent(diag.ort_shared_path);
    register_parent(diag.ort_cuda_path);

    DWORD old_mode = 0;
    SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &old_mode);
    auto preload_dll = [](const std::string& p) {
        if (p.empty()) return true;
        std::filesystem::path fp(p);
        HMODULE h = LoadLibraryExW(
            fp.c_str(), nullptr,
            fp.is_absolute() ? LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS |
                                   LOAD_LIBRARY_SEARCH_USER_DIRS
                             : LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
        return h != nullptr;
    };
    for (const auto& p : diag.cuda12_lib_paths) preload_dll(p);
    preload_dll(diag.cudnn9_path);
    for (const auto& p : diag.cudnn9_companion_paths) preload_dll(p);
    if (!diag.ort_shared_path.empty()) preload_dll(diag.ort_shared_path);
    const bool prov_ok = preload_dll(diag.ort_cuda_path);
    SetThreadErrorMode(old_mode, nullptr);
    if (!prov_ok) {
        if (error) *error = "Не удалось загрузить onnxruntime_providers_cuda.dll (проверьте CUDA 12 и cuDNN 9)";
        return false;
    }
    return true;
#else
    auto preload_so = [](const std::string& path, std::string* dl_err = nullptr) -> bool {
        if (path.empty()) return true;
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (!h && dl_err) {
            const char* e = dlerror();
            *dl_err = e ? e : "dlopen failed";
        }
        return h != nullptr;
    };

    // Preload CUDA 12 + cuDNN 9 libraries globally so ORT's provider dlopen finds
    // their SONAMEs even when they live outside the default ld.so search path.
    for (const auto& p : diag.cuda12_lib_paths) {
        std::string dl_err;
        if (!preload_so(p, &dl_err)) {
            if (error) *error = "Не удалось загрузить " + p + ": " + dl_err;
            return false;
        }
    }
    {
        std::string dl_err;
        if (!preload_so(diag.cudnn9_path, &dl_err)) {
            if (error) *error = "Не удалось загрузить " + diag.cudnn9_path + ": " + dl_err;
            return false;
        }
    }
    for (const auto& p : diag.cudnn9_companion_paths) {
        preload_so(p);
    }
    if (!diag.ort_shared_path.empty()) {
        preload_so(diag.ort_shared_path);
    }

    // Verify provider itself loads cleanly.
    std::string prov_err;
    if (!preload_so(diag.ort_cuda_path, &prov_err)) {
        if (error) *error = "Не удалось загрузить ORT CUDA-провайдер: " + prov_err;
        return false;
    }

    // ORT loads libonnxruntime_providers_cuda.so relative to libonnxruntime.so ($ORIGIN).
    // If we found the provider in another location (e.g. app data cache or Python venv),
    // symlink it next to libonnxruntime.so when writable so AppendExecutionProvider_CUDA succeeds.
    const auto ort_dir = detect_ort_dir();
    if (!ort_dir.empty() && !diag.ort_cuda_path.empty()) {
        std::error_code ec;
        const std::filesystem::path src(diag.ort_cuda_path);
        const std::filesystem::path dst = ort_dir / "libonnxruntime_providers_cuda.so";
        if (src.is_absolute()) {
            const bool exists = std::filesystem::exists(dst, ec);
            if (!exists) {
                if (std::filesystem::is_symlink(dst, ec)) {
                    std::filesystem::remove(dst, ec);
                }
                std::filesystem::create_symlink(src, dst, ec);
            }
        }
    }
    return true;
#endif
}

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
                    const CudaDiagnostics diag = probe_cuda({}, false);
                    std::string prep_err;
                    if (!prepare_cuda_runtime(diag, &prep_err)) {
                        if (err_out) {
                            *err_out = prep_err.empty()
                                           ? "CUDA-провайдер не загрузился (нужны драйвер NVIDIA, CUDA 12.x и cuDNN 9.x)"
                                           : prep_err;
                        }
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
