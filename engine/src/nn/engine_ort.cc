// ONNX Runtime inference backend.
//
// A drop-in replacement for the TensorRT backend in engine.cc that runs the
// same exported graph on any ONNX Runtime execution provider. It exists so the
// engine can be built and shipped without CUDA: TensorRT plus its per-SM
// builder resources is ~2 GB and NVIDIA-only, while ORT's CPU build is ~28 MB
// and runs everywhere.
//
// `enqueue`/`synchronize` overlap is preserved with a worker thread per
//     search thread, which is what keeps batch N's inference running while the
//     search walks the tree for batch N+1.
//
// On macOS the network runs on the Neural Engine through ORT's Core ML
// provider when the runtime has it; HIVEMIND_COREML selects the compute units
// (ane, gpu, all) or turns it off. Networks should first go through
// engine/scripts/convert_onnx_coreml.py, or Core ML runs them in pieces.
//
// On Linux and Windows the network runs on an Intel GPU when the OpenVINO
// provider plugin (tools/fetch_openvino.py) is installed; HIVEMIND_OPENVINO
// selects the device (gpu, npu, cpu) or turns it off.

#include "nn/engine.h"

#include <onnxruntime_cxx_api.h>

#if defined(_WIN32)
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "environment/constants.h"
#include "nn/embedded_files.h"
#include "search/search_params.h"

namespace {

Ort::Env& ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "hivemind");
    return env;
}

std::string lowered(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return name;
}

// Core ML compute units for MLComputeUnits; `units` is null when Core ML is
// unavailable or disabled, which leaves the CPU provider.
struct CoreMLUnits {
    const char* units = nullptr;
    const char* label = "";
};

// Intel Macs have no Neural Engine, so Core ML runs the units that name it on
// the rest of the machine; the labels say what is really there.
#if defined(__x86_64__)
constexpr const char* ANE_LABEL = "CPU";
constexpr const char* ALL_LABEL = "GPU and CPU";
#else
constexpr const char* ANE_LABEL = "Neural Engine";
constexpr const char* ALL_LABEL = "GPU and Neural Engine";
#endif

CoreMLUnits coreml_units() {
    const auto providers = Ort::GetAvailableProviders();
    if (std::find(providers.begin(), providers.end(),
                  "CoreMLExecutionProvider") == providers.end()) {
        return {};
    }
    const char* env = std::getenv("HIVEMIND_COREML");
    // The Neural Engine runs these networks well ahead of the GPU at the
    // search's batch size: 37k nps against 23k on an M5 at batch 8.
    const std::string choice = lowered(env && *env ? env : "ane");
    if (choice == "off" || choice == "cpu" || choice == "0") return {};
    if (choice == "all") return {"ALL", ALL_LABEL};
    if (choice == "gpu") return {"CPUAndGPU", "GPU"};
    if (choice != "ane") {
        std::cout << "info string warning unknown HIVEMIND_COREML value '"
                  << choice << "'; using ane" << std::endl;
    }
    return {"CPUAndNeuralEngine", ANE_LABEL};
}

/// A session on the model file, or on the network compiled into the
/// executable when the path is embedded::MODEL_NAME.
std::unique_ptr<Ort::Session> make_session(const std::filesystem::path& model,
                                           const Ort::SessionOptions& options) {
    if (embedded::is_model(model.string())) {
        const auto bytes = embedded::model();
        return std::make_unique<Ort::Session>(ort_env(), bytes.data(), bytes.size(), options);
    }
    return std::make_unique<Ort::Session>(ort_env(), model.c_str(), options);
}

// Core ML compiles for fixed shapes, and the graph derives reshape targets
// from the batch dimension. Pinning that dimension lets ORT fold the shape
// arithmetic away so the whole network stays in one Core ML partition.
std::string batch_dimension_name(const std::filesystem::path& model) {
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    const std::unique_ptr<Ort::Session> probe = make_session(model, options);
    // The shape info is a view into the type info, which must outlive it.
    const Ort::TypeInfo type = probe->GetInputTypeInfo(0);
    const auto info = type.GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    const auto symbols = info.GetSymbolicDimensions();
    if (shape.empty() || shape[0] >= 0 || symbols.empty() || !symbols[0]) {
        return {};
    }
    return symbols[0];
}

/// Session options for a provider that runs the network off the CPU, at the
/// one batch size the search uses.
Ort::SessionOptions accelerator_options(const Ort::SessionOptions& cpuOptions,
                                        const std::filesystem::path& model,
                                        int batchSize) {
    Ort::SessionOptions options = cpuOptions.Clone();
    // The CPU only casts the input and outputs here. A one-thread pool keeps
    // idle spinning workers from taking thermal headroom from the GPU and
    // the search threads, which matters on fanless laptops.
    options.SetIntraOpNumThreads(1);
    const std::string batchName = batch_dimension_name(model);
    if (!batchName.empty()) {
        Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(
            options, batchName.c_str(), batchSize));
    }
    return options;
}

/// One session per search worker. ORT serialises predictions on one
/// accelerator session, so with their own the workers' batches overlap on the
/// device the way TensorRT's per-worker execution contexts do.
std::vector<std::unique_ptr<Ort::Session>> worker_sessions(
    const Ort::SessionOptions& options, const std::filesystem::path& model,
    int count) {
    std::vector<std::future<std::unique_ptr<Ort::Session>>> pending;
    for (int i = 0; i < count; ++i) {
        pending.push_back(std::async(std::launch::async, [&options, &model] {
            return make_session(model, options);
        }));
    }
    std::vector<std::unique_ptr<Ort::Session>> sessions;
    for (auto& session : pending) sessions.push_back(session.get());
    return sessions;
}

std::vector<std::unique_ptr<Ort::Session>> coreml_sessions(
    const Ort::SessionOptions& cpuOptions, const std::filesystem::path& model,
    const CoreMLUnits& coreml, int batchSize, int count) {
    Ort::SessionOptions options = accelerator_options(cpuOptions, model, batchSize);
    options.AppendExecutionProvider("CoreML", {
        {"ModelFormat", "MLProgram"},
        {"MLComputeUnits", coreml.units},
        {"RequireStaticInputShapes", "1"},
        {"SpecializationStrategy", "FastPrediction"},
    });
    return worker_sessions(options, model, count);
}

std::filesystem::path executable_directory() {
#if defined(_WIN32)
    std::array<wchar_t, 32768> path{};
    const DWORD length = GetModuleFileNameW(
        nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (length == 0 || length == path.size()) return {};
    return std::filesystem::path(path.data()).parent_path();
#elif defined(__linux__)
    std::error_code error;
    return std::filesystem::read_symlink("/proc/self/exe", error).parent_path();
#else
    return {};
#endif
}

/// The OpenVINO provider plugin: HIVEMIND_OPENVINO_LIBRARY, or the library in
/// an `openvino` folder beside the executable, or the one
/// tools/fetch_openvino.py put in this checkout. Empty when there is none.
/// Always absolute: ORT looks for a relative path beside its own library.
std::filesystem::path openvino_library() {
    std::error_code error;
    if (const char* env = std::getenv("HIVEMIND_OPENVINO_LIBRARY"); env && *env) {
        return std::filesystem::absolute(env, error);
    }
#if defined(_WIN32)
    const char* name = "onnxruntime_providers_openvino_plugin.dll";
#else
    const char* name = "libonnxruntime_providers_openvino_plugin.so";
#endif
    const std::filesystem::path directory = executable_directory();
    if (directory.empty()) return {};
    // A checkout builds in engine/build-*, and Visual Studio one level below.
    for (const char* folder : {"openvino", "../../third_party/openvino",
                               "../../../third_party/openvino"}) {
        const auto library = (directory / folder / name).lexically_normal();
        if (std::filesystem::exists(library, error)) return library;
    }
    return {};
}

std::string metadata_value(const Ort::ConstEpDevice& device, const char* key) {
    const char* value = device.EpMetadata().GetValue(key);
    return value ? value : "";
}

/// The device HIVEMIND_OPENVINO asks for: `gpu`, `npu` or `cpu`. OpenVINO
/// numbers them when there are several (`gpu.1`), and plain `gpu` then prefers
/// a discrete GPU to the one in the processor. `names` lists what it found.
Ort::ConstEpDevice openvino_device(const std::string& choice, std::string& names) {
    static constexpr const char* PROVIDER = "OpenVINOExecutionProvider";
    Ort::ConstEpDevice found{nullptr};
    for (const Ort::ConstEpDevice& device : ort_env().GetEpDevices()) {
        // The plugin also lists each device again under its AUTO scheduler.
        if (std::strcmp(device.EpName(), PROVIDER) != 0) continue;
        const std::string name = lowered(metadata_value(device, "ov_device"));
        names += (names.empty() ? "" : ", ") + name;
        if (name == choice) return device;
        if (!name.starts_with(choice + ".")) continue;
        if (!found || (metadata_value(device, "DEVICE_TYPE") == "discrete"
                       && metadata_value(found, "DEVICE_TYPE") != "discrete")) {
            found = device;
        }
    }
    return found;
}

/// Sessions on an OpenVINO device, with its name in `label`; none when the
/// plugin is not installed, is turned off, or finds no such device.
std::vector<std::unique_ptr<Ort::Session>> openvino_sessions(
    const Ort::SessionOptions& cpuOptions, const std::filesystem::path& model,
    int batchSize, int count, std::string& label) {
    const char* env = std::getenv("HIVEMIND_OPENVINO");
    const std::string choice = lowered(env && *env ? env : "gpu");
    if (choice == "off" || choice == "0") return {};
    const std::filesystem::path library = openvino_library();
    if (library.empty()) {
        if (env && *env) {
            std::cout << "info string warning the OpenVINO plugin is not "
                         "installed (tools/fetch_openvino.py); using the CPU"
                      << std::endl;
        }
        return {};
    }
    // Registered once per process; every engine shares the environment.
    static const bool registered = [&library] {
        ort_env().RegisterExecutionProviderLibrary("openvino", library.native());
        return true;
    }();
    (void)registered;

    std::string names;
    const Ort::ConstEpDevice device = openvino_device(choice, names);
    if (!device) {
        std::cout << "info string warning OpenVINO found no device '" << choice
                  << "' (found: " << names << "); using the CPU. Intel GPUs "
                     "need Intel's OpenCL driver" << std::endl;
        return {};
    }
    Ort::SessionOptions options = accelerator_options(cpuOptions, model, batchSize);
    options.AppendExecutionProvider_V2(
        ort_env(), {device}, std::unordered_map<std::string, std::string>{});
    label = metadata_value(device, "FULL_DEVICE_NAME");
    return worker_sessions(options, model, count);
}

// The exported graph names its heads differently across training runs
// (`pi_a` / `policy_a`, `wdl_out` / `wdl`, ...), so match on a normalized
// substring rather than an exact string.
bool matches(const std::string& normalized,
             std::initializer_list<const char*> needles) {
    for (const char* needle : needles) {
        if (normalized.find(needle) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

struct Engine::OrtState {
    // One in-flight request per search thread.
    struct Worker {
        std::vector<__half> inputHalf;
        std::vector<float> inputFloat;
        // A legacy network's planes, the clock planes dropped.
        std::vector<__half> legacyInputHalf;
        // Two sets of outputs: synchronizeInferenceHalf() hands out the set
        // the finished request filled and the next request fills the other,
        // so a caller may enqueue again before it is done reading.
        std::array<std::vector<Ort::Value>, 2> outputSets;
        std::array<std::vector<std::vector<__half>>, 2> convertedSets;
        size_t outputSet = 0;
        std::future<bool> pending;
        bool hasPending = false;
        Ort::Session* session = nullptr;
    };

    Ort::SessionOptions options;
    // One shared session on the CPU, one per worker on Core ML and OpenVINO.
    std::vector<std::unique_ptr<Ort::Session>> sessions;
    std::string provider = "CPU";
    Ort::MemoryInfo memoryInfo =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // Where every batch goes once an accelerator has failed: a GPU reset
    // loses its sessions for good, and a search that cannot evaluate forfeits.
    std::filesystem::path modelPath;
    std::unique_ptr<Ort::Session> fallback;
    std::atomic<Ort::Session*> fallbackReady{nullptr};
    std::mutex fallbackMutex;

    /// The CPU session that takes over from a failed accelerator, made on the
    /// first failure; null when the network was on the CPU already.
    Ort::Session* fall_back(const char* error) {
        if (provider == "CPU") return nullptr;
        const std::lock_guard lock(fallbackMutex);
        if (!fallback) {
            std::cout << "info string warning " << provider
                      << " failed, using the CPU from here on: " << error
                      << std::endl;
            fallback = make_session(modelPath, options);
            fallbackReady.store(fallback.get(), std::memory_order_release);
        }
        return fallback.get();
    }

    std::vector<Worker> workers;

    // Names owned here; the C API wants stable `const char*`.
    std::vector<std::string> outputNameStorage;
    std::vector<const char*> outputNames;
    std::array<const char*, 1> inputNames{nullptr};
    bool usesFp16 = true;
    std::vector<ONNXTensorElementDataType> outputTypes;

    // Index into `outputs` for each head, or -1 when the graph omits it.
    int valueIdx = -1;
    int policyAIdx = -1;
    int policyBIdx = -1;
    int wdlIdx = -1;
    int movesLeftIdx = -1;
    int jointFactorsAIdx = -1;
    int jointFactorsBIdx = -1;
};

const char* Engine::backendName() { return "ONNX Runtime"; }

Engine::Engine(int deviceId, int batchSize)
    : m_deviceId(deviceId),
      m_batchSize(batchSize > 0 ? batchSize : SearchParams::BATCH_SIZE),
      m_ort(std::make_unique<OrtState>()) {}

Engine::~Engine() {
    if (!m_ort) return;
    // Drain anything still running so worker threads never outlive the session.
    for (auto& worker : m_ort->workers) {
        if (worker.hasPending && worker.pending.valid()) {
            try {
                worker.pending.wait();
            } catch (...) {
            }
            worker.hasPending = false;
        }
    }
}

bool Engine::loadNetwork(const std::string& onnxFile,
                         const std::string& /*engineFile*/) {
    try {
        auto& state = *m_ort;

        state.options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        // Concurrent Run calls share this session's intra-op pool. Let ORT
        // choose its topology-aware default instead of dividing the one shared
        // pool by the number of search workers and leaving cores idle.
        const int intraOp = 0;
        state.options.SetIntraOpNumThreads(intraOp);
        state.options.SetInterOpNumThreads(1);
        state.options.SetExecutionMode(ORT_SEQUENTIAL);

        const std::filesystem::path modelPath(onnxFile);
        state.modelPath = modelPath;
        const int workerCount = std::max(1, SearchParams::NUM_SEARCH_THREADS);
        const CoreMLUnits coreml = coreml_units();
        if (coreml.units) {
            try {
                state.sessions = coreml_sessions(state.options, modelPath, coreml,
                                                 m_batchSize, workerCount);
                state.provider = std::string("Core ML ") + coreml.label;
            } catch (const Ort::Exception& e) {
                std::cout << "info string warning Core ML failed to load the "
                             "network, using the CPU: "
                          << e.what() << std::endl;
                state.sessions.clear();
            }
        }
        const bool onCoreML = !state.sessions.empty();
        if (!onCoreML) {
            try {
                std::string device;
                state.sessions = openvino_sessions(state.options, modelPath,
                                                   m_batchSize, workerCount, device);
                state.provider = "OpenVINO " + device;
            } catch (const Ort::Exception& e) {
                std::cout << "info string warning OpenVINO failed to load the "
                             "network, using the CPU: "
                          << e.what() << std::endl;
                state.sessions.clear();
            }
        }
        const bool onCPU = state.sessions.empty();
        if (onCPU) {
            state.sessions.push_back(make_session(modelPath, state.options));
            state.provider = "CPU";
        }
        const Ort::Session& session = *state.sessions.front();

        Ort::AllocatorWithDefaultOptions allocator;

        if (session.GetInputCount() != 1) {
            std::cerr << "Expected exactly one network input, found "
                      << session.GetInputCount() << std::endl;
            return false;
        }

        auto inputName = session.GetInputNameAllocated(0, allocator);
        m_inputName = inputName.get();

        if (onCoreML &&
            !session.GetModelMetadata().LookupCustomMetadataMapAllocated(
                "hivemind_coreml", allocator)) {
            std::cout << "info string warning this network has not been "
                         "prepared for Core ML and will bounce between the "
                         "GPU and CPU; convert it with "
                         "engine/scripts/convert_onnx_coreml.py"
                      << std::endl;
        }

        const auto inputType = session.GetInputTypeInfo(0)
                                   .GetTensorTypeAndShapeInfo()
                                   .GetElementType();
        if (inputType != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
            inputType != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            std::cerr << "Unsupported network input type: " << inputType << std::endl;
            return false;
        }
#if !defined(HIVEMIND_ORT_FP16)
        if (inputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            std::cerr << "This is an FP16 network. Rebuild with "
                         "-DHIVEMIND_ORT_FP16=ON to use it directly."
                      << std::endl;
            return false;
        }
#endif
        state.usesFp16 = inputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        const auto inputShape = session.GetInputTypeInfo(0)
                                    .GetTensorTypeAndShapeInfo()
                                    .GetShape();
        m_inputChannels = inputShape.size() == 4 && inputShape[1] > 0
            ? static_cast<int>(inputShape[1]) : NB_INPUT_CHANNELS;
        if (m_inputChannels != NB_INPUT_CHANNELS
            && m_inputChannels != NB_LEGACY_INPUT_CHANNELS) {
            std::cerr << "Network takes " << m_inputChannels
                      << " input planes; expected " << NB_INPUT_CHANNELS
                      << " (or " << NB_LEGACY_INPUT_CHANNELS
                      << " for a network from before the clock planes)" << std::endl;
            return false;
        }
        if (state.usesFp16 && onCPU) {
            std::cout
                << "info string warning FP16 inference is usually slow on CPU; "
                   "convert the model with engine/scripts/convert_onnx_fp32.py"
                << std::endl;
        }

        const size_t outputCount = session.GetOutputCount();
        state.outputNameStorage.reserve(outputCount);
        for (size_t i = 0; i < outputCount; ++i) {
            auto name = session.GetOutputNameAllocated(i, allocator);
            state.outputNameStorage.emplace_back(name.get());
            const auto type = session.GetOutputTypeInfo(i)
                                  .GetTensorTypeAndShapeInfo()
                                  .GetElementType();
            if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
                type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                std::cerr << "Unsupported network output type for " << name.get()
                          << ": " << type << std::endl;
                return false;
            }
            state.outputTypes.push_back(type);
        }
        for (const auto& name : state.outputNameStorage) {
            state.outputNames.push_back(name.c_str());
        }
        state.inputNames[0] = m_inputName.c_str();

        for (size_t i = 0; i < state.outputNameStorage.size(); ++i) {
            const std::string norm = lowered(state.outputNameStorage[i]);
            const int idx = static_cast<int>(i);
            // Order matters: "jointfactors_a" also contains "_a".
            if (matches(norm, {"jointfactor", "joint_factor"})) {
                if (matches(norm, {"_a", "a_"}) || norm.back() == 'a') {
                    state.jointFactorsAIdx = idx;
                    m_jointFactorsAName = state.outputNameStorage[i];
                } else {
                    state.jointFactorsBIdx = idx;
                    m_jointFactorsBName = state.outputNameStorage[i];
                }
            } else if (matches(norm, {"wdl"})) {
                state.wdlIdx = idx;
                m_wdlName = state.outputNameStorage[i];
            } else if (matches(norm, {"moves_left", "movesleft"})) {
                state.movesLeftIdx = idx;
                m_movesLeftName = state.outputNameStorage[i];
            } else if (matches(norm, {"pi_a", "policy_a", "policya"})) {
                state.policyAIdx = idx;
                m_policyAName = state.outputNameStorage[i];
            } else if (matches(norm, {"pi_b", "policy_b", "policyb"})) {
                state.policyBIdx = idx;
                m_policyBName = state.outputNameStorage[i];
            } else if (matches(norm, {"value"})) {
                state.valueIdx = idx;
                m_valueName = state.outputNameStorage[i];
            }
        }

        if (state.valueIdx < 0 || state.policyAIdx < 0 || state.policyBIdx < 0) {
            std::cerr << "Network is missing a required head (value/pi_a/pi_b)."
                      << std::endl;
            return false;
        }

        // Joint-factor rank comes from the head's own shape when present.
        m_jointFactorRank = 0;
        if (state.jointFactorsAIdx >= 0) {
            const auto shape =
                session.GetOutputTypeInfo(state.jointFactorsAIdx)
                    .GetTensorTypeAndShapeInfo()
                    .GetShape();
            // [batch, rank, vocabulary]
            if (shape.size() == 3 && shape[1] > 0) {
                m_jointFactorRank = static_cast<size_t>(shape[1]);
            }
        }

        state.workers.resize(workerCount);
        for (size_t i = 0; i < state.workers.size(); ++i) {
            auto& worker = state.workers[i];
            const size_t inputElements = static_cast<size_t>(m_batchSize)
                * m_inputChannels * BOARD_HEIGHT * BOARD_WIDTH;
            if (state.usesFp16) {
                worker.inputHalf.resize(inputElements);
            } else {
                worker.inputFloat.resize(inputElements);
            }
            if (m_inputChannels != NB_INPUT_CHANNELS) {
                worker.legacyInputHalf.resize(inputElements);
            }
            for (auto& converted : worker.convertedSets) {
                converted.resize(outputCount);
            }
            worker.session = state.sessions[i % state.sessions.size()].get();
        }

        std::cout << "info string backend " << backendName() << " ("
                  << state.provider << ") model " << onnxFile << " batch "
                  << m_batchSize << " workers " << workerCount << " sessions "
                  << state.sessions.size() << " precision "
                  << (state.usesFp16 ? "fp16" : "fp32")
                  << " intra-op threads "
                  << (!onCPU ? std::string("1")
                      : intraOp == 0 ? std::string("auto")
                                     : std::to_string(intraOp))
                  << std::endl;
        return true;
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime failed to load the network: " << e.what()
                  << std::endl;
        return false;
    } catch (const std::exception& e) {
        std::cerr << "Failed to load the network: " << e.what() << std::endl;
        return false;
    }
}

bool Engine::enqueueInferenceHalf(const __half* obs, size_t workerIndex) {
    if (!obs || !m_ort || m_ort->sessions.empty() ||
        workerIndex >= m_ort->workers.size()) {
        return false;
    }
    auto& worker = m_ort->workers[workerIndex];
    if (worker.hasPending) {
        // One request in flight per worker, per the header contract.
        return false;
    }

    // Copy rather than alias the caller's buffer: the search reuses its
    // double-buffered observation slabs as soon as it has enqueued. A legacy
    // network gets the planes without the clock planes.
    if (m_inputChannels != NB_INPUT_CHANNELS) {
        drop_clock_planes(obs, worker.legacyInputHalf.data(),
                          static_cast<size_t>(m_batchSize));
        obs = worker.legacyInputHalf.data();
    }
    if (m_ort->usesFp16) {
        std::memcpy(worker.inputHalf.data(), obs,
                    worker.inputHalf.size() * sizeof(__half));
    } else {
        std::transform(obs, obs + worker.inputFloat.size(),
                       worker.inputFloat.begin(), __half2float);
    }

    auto& state = *m_ort;
    const int64_t batch = m_batchSize;
    const int64_t channels = m_inputChannels;
    std::vector<Ort::Value>& outputs = worker.outputSets[worker.outputSet];
    worker.pending = std::async(std::launch::async, [&state, &worker, &outputs, batch, channels]() {
        try {
            const std::array<int64_t, 4> shape{
                batch, channels, BOARD_HEIGHT, BOARD_WIDTH};
            Ort::Value input{nullptr};
            if (state.usesFp16) {
                input = Ort::Value::CreateTensor(
                    state.memoryInfo, worker.inputHalf.data(),
                    worker.inputHalf.size() * sizeof(__half),
                    shape.data(), shape.size(),
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
            } else {
                input = Ort::Value::CreateTensor<float>(
                    state.memoryInfo, worker.inputFloat.data(),
                    worker.inputFloat.size(), shape.data(), shape.size());
            }

            const auto run = [&](Ort::Session& session) {
                outputs = session.Run(
                    Ort::RunOptions{nullptr}, state.inputNames.data(), &input, 1,
                    state.outputNames.data(), state.outputNames.size());
            };
            if (auto* fallback = state.fallbackReady.load(std::memory_order_acquire)) {
                run(*fallback);
                return true;
            }
            try {
                run(*worker.session);
            } catch (const Ort::Exception& e) {
                Ort::Session* fallback = state.fall_back(e.what());
                if (!fallback) throw;
                run(*fallback);
            }
            return true;
        } catch (const Ort::Exception& e) {
            std::cerr << "ONNX Runtime inference failed: " << e.what()
                      << std::endl;
            return false;
        }
    });
    worker.hasPending = true;
    return true;
}

bool Engine::synchronizeInferenceHalf(HalfInferenceOutputs& outputs,
                                      size_t workerIndex) {
    if (!m_ort || workerIndex >= m_ort->workers.size()) return false;
    auto& worker = m_ort->workers[workerIndex];
    if (!worker.hasPending) return false;

    worker.hasPending = false;
    bool ok = false;
    try {
        ok = worker.pending.get();
    } catch (const std::exception& e) {
        std::cerr << "Inference worker threw: " << e.what() << std::endl;
        return false;
    }
    if (!ok) return false;

    auto& state = *m_ort;
    const std::vector<Ort::Value>& results = worker.outputSets[worker.outputSet];
    std::vector<std::vector<__half>>& convertedResults = worker.convertedSets[worker.outputSet];
    // The caller reads this set until its next synchronize; the next request
    // fills the other.
    worker.outputSet ^= 1;
    auto at = [&](int idx) -> const __half* {
        if (idx < 0 || static_cast<size_t>(idx) >= results.size()) {
            return nullptr;
        }
        const size_t outputIndex = static_cast<size_t>(idx);
        if (state.outputTypes[outputIndex] ==
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            return static_cast<const __half*>(
                results[outputIndex].GetTensorRawData());
        }
        const auto* values = results[outputIndex].GetTensorData<float>();
        auto& converted = convertedResults[outputIndex];
        const size_t count = results[outputIndex]
                                 .GetTensorTypeAndShapeInfo()
                                 .GetElementCount();
        converted.resize(count);
        std::transform(values, values + count, converted.begin(), __float2half_rn);
        return converted.data();
    };

    outputs.value = at(state.valueIdx);
    outputs.policyA = at(state.policyAIdx);
    outputs.policyB = at(state.policyBIdx);
    outputs.wdl = at(state.wdlIdx);
    outputs.movesLeft = at(state.movesLeftIdx);
    outputs.jointFactorsA = at(state.jointFactorsAIdx);
    outputs.jointFactorsB = at(state.jointFactorsBIdx);
    outputs.jointFactorRank = outputs.jointFactorsA ? m_jointFactorRank : 0;
    return outputs.value && outputs.policyA && outputs.policyB;
}

bool Engine::runInferenceHalf(const __half* obs, HalfInferenceOutputs& outputs,
                              size_t workerIndex) {
    if (!enqueueInferenceHalf(obs, workerIndex)) return false;
    return synchronizeInferenceHalf(outputs, workerIndex);
}

bool Engine::runInference(float* obs, float* value, float* piA, float* piB,
                          float* wdl, float* movesLeft, size_t workerIndex) {
    const size_t inputElements =
        static_cast<size_t>(m_batchSize) * NB_INPUT_VALUES();
    std::vector<__half> halfInput(inputElements);
    std::transform(obs, obs + inputElements, halfInput.begin(), __float2half_rn);

    HalfInferenceOutputs outputs;
    if (!runInferenceHalf(halfInput.data(), outputs, workerIndex)) return false;

    const size_t batch = static_cast<size_t>(m_batchSize);
    auto copy = [](const __half* src, float* dst, size_t count) {
        if (src && dst) {
            std::transform(src, src + count, dst, __half2float);
        }
    };
    copy(outputs.value, value, batch);
    copy(outputs.policyA, piA, batch * NB_POLICY_VALUES());
    copy(outputs.policyB, piB, batch * NB_POLICY_VALUES());
    copy(outputs.wdl, wdl, batch * 3);
    copy(outputs.movesLeft, movesLeft, batch);
    return true;
}
