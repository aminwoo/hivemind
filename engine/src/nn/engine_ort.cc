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
// On Linux and Windows HIVEMIND_OPENVINO=gpu runs it on an Intel GPU through
// OpenVINO's provider plugin (see nn/openvino.h). That GPU's driver can fail
// or stop answering in the middle of a search; the CPU then takes over.

#include "nn/engine.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <optional>
#include <stdexcept>
#include <unordered_map>

#include "environment/constants.h"
#include "nn/embedded_files.h"
#include "nn/failover.h"
#include "nn/openvino.h"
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

using Sessions = std::vector<std::unique_ptr<Ort::Session>>;

/// OpenVINO's name for the device to run the network on; empty to leave
/// OpenVINO out, which is the default.
std::string openvino_choice() {
    const char* env = std::getenv("HIVEMIND_OPENVINO");
    const std::string choice = lowered(env ? env : "");
    return choice == "off" || choice == "0" ? std::string() : choice;
}

/// How long OpenVINO's device may take over a batch before it counts as hung.
/// With four workers on an integrated Arc GPU and three times more busy threads
/// than cores, the slowest of 1,000 batches of 8 or 32 took 0.2 s, and batches
/// of 1,024 took 0.7 s.
std::chrono::milliseconds openvino_time_limit(int batchSize) {
    return std::chrono::milliseconds(2000 + 5 * batchSize);
}

// The same for loading the network, which compiles it: 3 to 10 s there.
constexpr std::chrono::seconds OPENVINO_LOAD_TIME_LIMIT{60};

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

// Accelerators compile for fixed shapes, and the graph derives reshape targets
// from the batch dimension. Pinning that dimension lets ORT fold the shape
// arithmetic away so the whole network stays in one partition on the device.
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
Sessions worker_sessions(const Ort::SessionOptions& options,
                         const std::filesystem::path& model, int count) {
    std::vector<std::future<std::unique_ptr<Ort::Session>>> pending;
    for (int i = 0; i < count; ++i) {
        pending.push_back(std::async(std::launch::async, [&options, &model] {
            return make_session(model, options);
        }));
    }
    Sessions sessions;
    for (auto& session : pending) sessions.push_back(session.get());
    return sessions;
}

Sessions coreml_sessions(const Ort::SessionOptions& cpuOptions,
                         const std::filesystem::path& model,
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

Sessions openvino_sessions(const Ort::SessionOptions& cpuOptions,
                           const std::filesystem::path& model,
                           const openvino::Device& device, int batchSize, int count) {
    auto options = std::make_shared<Ort::SessionOptions>(
        accelerator_options(cpuOptions, model, batchSize));
    options->AppendExecutionProvider_V2(
        ort_env(), {device.handle}, std::unordered_map<std::string, std::string>{});
    return hm::call_within(OPENVINO_LOAD_TIME_LIMIT, [options, model, count] {
        return worker_sessions(*options, model, count);
    });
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
    /// What a Run call needs to know about the network.
    struct Graph {
        std::string inputName;
        std::array<int64_t, 4> inputShape{};
        bool usesFp16 = true;
        std::vector<std::string> outputNames;
        std::vector<ONNXTensorElementDataType> outputTypes;
    };

    /// One batch of input planes, in the network's own precision.
    struct Planes {
        std::vector<__half> half;
        std::vector<float> full;
    };

    using Runner = hm::FailoverRunner<Planes, std::vector<Ort::Value>>;

    struct Worker {
        // A legacy network's planes, the clock planes dropped.
        std::vector<__half> legacyInputHalf;
        // Two sets of outputs: synchronizeInferenceHalf() hands out the set
        // the finished request filled and the next request fills the other,
        // so a caller may enqueue again before it is done reading.
        std::array<std::vector<Ort::Value>, 2> outputSets;
        std::array<std::vector<std::vector<__half>>, 2> convertedSets;
        size_t outputSet = 0;
    };

    /// Runs the graph on the calling worker's session. It shares ownership of
    /// both: a call that hangs outlives the engine.
    static Runner::Run run_on(std::shared_ptr<const Graph> graph,
                              std::shared_ptr<Sessions> sessions);

    Ort::SessionOptions options;
    std::shared_ptr<Graph> graph = std::make_shared<Graph>();
    std::vector<Worker> workers;
    // Runs the workers' requests; null until a network is loaded.
    std::unique_ptr<Runner> runner;

    // Index into the outputs for each head, or -1 when the graph omits it.
    int valueIdx = -1;
    int policyAIdx = -1;
    int policyBIdx = -1;
    int wdlIdx = -1;
    int movesLeftIdx = -1;
    int jointFactorsAIdx = -1;
    int jointFactorsBIdx = -1;
};

Engine::OrtState::Runner::Run Engine::OrtState::run_on(
    std::shared_ptr<const Graph> graph, std::shared_ptr<Sessions> sessions) {
    return [graph = std::move(graph), sessions = std::move(sessions)](
               const Planes& planes, size_t worker) {
        static const Ort::MemoryInfo memory =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const auto& shape = graph->inputShape;
        // ORT takes a mutable pointer but does not write to an input.
        const Ort::Value input = graph->usesFp16
            ? Ort::Value::CreateTensor(
                  memory, const_cast<__half*>(planes.half.data()),
                  planes.half.size() * sizeof(__half), shape.data(), shape.size(),
                  ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
            : Ort::Value::CreateTensor<float>(
                  memory, const_cast<float*>(planes.full.data()),
                  planes.full.size(), shape.data(), shape.size());

        const char* inputName = graph->inputName.c_str();
        std::vector<const char*> outputNames;
        for (const std::string& name : graph->outputNames) {
            outputNames.push_back(name.c_str());
        }
        return (*sessions)[worker % sessions->size()]->Run(
            Ort::RunOptions{nullptr}, &inputName, &input, 1,
            outputNames.data(), outputNames.size());
    };
}

const char* Engine::backendName() { return "ONNX Runtime"; }

Engine::Engine(int deviceId, int batchSize)
    : m_deviceId(deviceId),
      m_batchSize(batchSize > 0 ? batchSize : SearchParams::BATCH_SIZE),
      m_ort(std::make_unique<OrtState>()) {}

Engine::~Engine() = default;

bool Engine::loadNetwork(const std::string& onnxFile,
                         const std::string& /*engineFile*/) {
    try {
        auto& state = *m_ort;

        state.options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        // Concurrent Run calls share this session's intra-op pool. By default
        // let ORT choose its topology-aware size instead of dividing the one
        // shared pool by the number of search workers and leaving cores idle.
        const int intraOp = g_intraOpThreads;
        state.options.SetIntraOpNumThreads(intraOp);
        state.options.SetInterOpNumThreads(1);
        state.options.SetExecutionMode(ORT_SEQUENTIAL);

        const std::filesystem::path modelPath(onnxFile);
        const int workerCount = std::max(1, SearchParams::NUM_SEARCH_THREADS);
        auto sessions = std::make_shared<Sessions>();
        // The CPU's session when OpenVINO has the network: it takes over if
        // the device fails.
        std::shared_ptr<Sessions> standby;
        std::string provider = "CPU";
        const CoreMLUnits coreml = coreml_units();
        if (coreml.units) {
            try {
                *sessions = coreml_sessions(state.options, modelPath, coreml,
                                            m_batchSize, workerCount);
                provider = std::string("Core ML ") + coreml.label;
            } catch (const Ort::Exception& e) {
                std::cout << "info string warning Core ML failed to load the "
                             "network, using the CPU: "
                          << e.what() << std::endl;
            }
        }
        const bool onCoreML = !sessions->empty();
        if (const std::string choice = openvino_choice(); !choice.empty() && !onCoreML) {
            try {
                if (hm::FailedDevices::any()) {
                    throw std::runtime_error("its device failed earlier; "
                                             "restart the engine to try it again");
                }
                const openvino::Device device = openvino::find_device(ort_env(), choice);
                *sessions = openvino_sessions(state.options, modelPath, device,
                                              m_batchSize, workerCount);
                provider = "OpenVINO " + device.name;
                standby = std::make_shared<Sessions>();
                standby->push_back(make_session(modelPath, state.options));
            } catch (const std::exception& e) {
                std::cout << "info string warning OpenVINO is not available, "
                             "using the CPU: "
                          << e.what() << std::endl;
                sessions->clear();
                standby.reset();
                provider = "CPU";
            }
        }
        const bool onCPU = sessions->empty();
        if (onCPU) sessions->push_back(make_session(modelPath, state.options));
        const Ort::Session& session = *sessions->front();
        OrtState::Graph& graph = *state.graph;

        Ort::AllocatorWithDefaultOptions allocator;

        if (session.GetInputCount() != 1) {
            std::cerr << "Expected exactly one network input, found "
                      << session.GetInputCount() << std::endl;
            return false;
        }

        auto inputName = session.GetInputNameAllocated(0, allocator);
        m_inputName = graph.inputName = inputName.get();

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
        graph.usesFp16 = inputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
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
        if (graph.usesFp16 && onCPU) {
            std::cout
                << "info string warning FP16 inference is usually slow on CPU; "
                   "convert the model with engine/scripts/convert_onnx_fp32.py"
                << std::endl;
        }

        const size_t outputCount = session.GetOutputCount();
        graph.outputNames.reserve(outputCount);
        for (size_t i = 0; i < outputCount; ++i) {
            auto name = session.GetOutputNameAllocated(i, allocator);
            graph.outputNames.emplace_back(name.get());
            const auto type = session.GetOutputTypeInfo(i)
                                  .GetTensorTypeAndShapeInfo()
                                  .GetElementType();
            if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
                type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                std::cerr << "Unsupported network output type for " << name.get()
                          << ": " << type << std::endl;
                return false;
            }
            graph.outputTypes.push_back(type);
        }
        graph.inputShape = {m_batchSize, m_inputChannels, BOARD_HEIGHT, BOARD_WIDTH};

        for (size_t i = 0; i < graph.outputNames.size(); ++i) {
            const std::string norm = lowered(graph.outputNames[i]);
            const int idx = static_cast<int>(i);
            // Order matters: "jointfactors_a" also contains "_a".
            if (matches(norm, {"jointfactor", "joint_factor"})) {
                if (matches(norm, {"_a", "a_"}) || norm.back() == 'a') {
                    state.jointFactorsAIdx = idx;
                    m_jointFactorsAName = graph.outputNames[i];
                } else {
                    state.jointFactorsBIdx = idx;
                    m_jointFactorsBName = graph.outputNames[i];
                }
            } else if (matches(norm, {"wdl"})) {
                state.wdlIdx = idx;
                m_wdlName = graph.outputNames[i];
            } else if (matches(norm, {"moves_left", "movesleft"})) {
                state.movesLeftIdx = idx;
                m_movesLeftName = graph.outputNames[i];
            } else if (matches(norm, {"pi_a", "policy_a", "policya"})) {
                state.policyAIdx = idx;
                m_policyAName = graph.outputNames[i];
            } else if (matches(norm, {"pi_b", "policy_b", "policyb"})) {
                state.policyBIdx = idx;
                m_policyBName = graph.outputNames[i];
            } else if (matches(norm, {"value"})) {
                state.valueIdx = idx;
                m_valueName = graph.outputNames[i];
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

        const size_t inputElements = static_cast<size_t>(m_batchSize)
            * m_inputChannels * BOARD_HEIGHT * BOARD_WIDTH;
        state.workers.resize(workerCount);
        for (auto& worker : state.workers) {
            if (m_inputChannels != NB_INPUT_CHANNELS) {
                worker.legacyInputHalf.resize(inputElements);
            }
            for (auto& converted : worker.convertedSets) {
                converted.resize(outputCount);
            }
        }
        std::vector<OrtState::Planes> inputs(workerCount);
        for (auto& planes : inputs) {
            if (graph.usesFp16) {
                planes.half.resize(inputElements);
            } else {
                planes.full.resize(inputElements);
            }
        }

        const size_t sessionCount = sessions->size();
        std::optional<OrtState::Runner::Fallback> fallback;
        if (standby) {
            fallback = {OrtState::run_on(state.graph, std::move(standby)),
                        openvino_time_limit(m_batchSize),
                        [provider](const std::string& reason) {
                            std::cout << "info string warning " << provider
                                      << " failed, using the CPU from here on: "
                                      << reason << std::endl;
                        }};
        }
        state.runner = std::make_unique<OrtState::Runner>(
            std::move(inputs), OrtState::run_on(state.graph, std::move(sessions)),
            std::move(fallback));
        if (!onCPU && !onCoreML) {
            // One batch per worker, so that a device that does not work is
            // found here and not on the first move.
            for (int i = 0; i < workerCount; ++i) state.runner->start(i);
            for (int i = 0; i < workerCount; ++i) state.runner->finish(i);
            if (state.runner->failed()) provider = "CPU";
        }

        std::cout << "info string backend " << backendName() << " ("
                  << provider << ") model " << onnxFile << " batch "
                  << m_batchSize << " workers " << workerCount << " sessions "
                  << sessionCount << " precision "
                  << (graph.usesFp16 ? "fp16" : "fp32")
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
    if (!obs || !m_ort || !m_ort->runner || workerIndex >= m_ort->workers.size()) {
        return false;
    }
    auto& state = *m_ort;
    // One request in flight per worker, per the header contract.
    if (state.runner->busy(workerIndex)) return false;

    // Copy rather than alias the caller's buffer: the search reuses its
    // double-buffered observation slabs as soon as it has enqueued. A legacy
    // network gets the planes without the clock planes.
    if (m_inputChannels != NB_INPUT_CHANNELS) {
        auto& planes = state.workers[workerIndex].legacyInputHalf;
        drop_clock_planes(obs, planes.data(), static_cast<size_t>(m_batchSize));
        obs = planes.data();
    }
    OrtState::Planes& input = state.runner->input(workerIndex);
    if (state.graph->usesFp16) {
        std::memcpy(input.half.data(), obs, input.half.size() * sizeof(__half));
    } else {
        std::transform(obs, obs + input.full.size(), input.full.begin(),
                       __half2float);
    }
    state.runner->start(workerIndex);
    return true;
}

bool Engine::synchronizeInferenceHalf(HalfInferenceOutputs& outputs,
                                      size_t workerIndex) {
    if (!m_ort || !m_ort->runner || workerIndex >= m_ort->workers.size()) {
        return false;
    }
    auto& state = *m_ort;
    auto& worker = state.workers[workerIndex];
    if (!state.runner->busy(workerIndex)) return false;

    try {
        worker.outputSets[worker.outputSet] = state.runner->finish(workerIndex);
    } catch (const std::exception& e) {
        std::cerr << "ONNX Runtime inference failed: " << e.what() << std::endl;
        return false;
    }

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
        if (state.graph->outputTypes[outputIndex] ==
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
