#include "nn/openvino.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace openvino {

namespace {

std::filesystem::path plugin_library() {
    const char* configured = std::getenv("HIVEMIND_OPENVINO_LIBRARY");
    const std::filesystem::path library =
        configured && *configured ? configured : HIVEMIND_OPENVINO_PLUGIN;
    // ONNX Runtime looks for a relative path beside its own library.
    return std::filesystem::absolute(library);
}

/// Loads the plugin, once per process.
void register_plugin(Ort::Env& env) {
    static const bool registered = [&env] {
        const std::filesystem::path library = plugin_library();
        if (!std::filesystem::is_regular_file(library)) {
            throw std::runtime_error("no plugin at " + library.string()
                                     + "; run tools/fetch_openvino.py");
        }
        env.RegisterExecutionProviderLibrary("openvino", library.native());
        return true;
    }();
    (void)registered;
}

std::string device_metadata(const Ort::ConstEpDevice& device, const char* key) {
    const char* value = device.EpMetadata().GetValue(key);
    return value ? value : "";
}

}  // namespace

std::optional<size_t> match_device(const std::vector<std::string>& names,
                                   const std::string& choice) {
    for (const std::string& wanted : {choice, choice + ".0"}) {
        const auto found = std::find(names.begin(), names.end(), wanted);
        if (found != names.end()) {
            return static_cast<size_t>(found - names.begin());
        }
    }
    return std::nullopt;
}

Device find_device(Ort::Env& env, const std::string& choice) {
    register_plugin(env);

    std::vector<Ort::ConstEpDevice> devices;
    std::vector<std::string> names;
    std::string listed;
    for (const Ort::ConstEpDevice& device : env.GetEpDevices()) {
        // The plugin lists every device again under its AUTO scheduler.
        if (std::strcmp(device.EpName(), "OpenVINOExecutionProvider") != 0) continue;
        std::string name = device_metadata(device, "ov_device");
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        listed += (listed.empty() ? "" : ", ") + name;
        devices.push_back(device);
        names.push_back(std::move(name));
    }

    const auto index = match_device(names, choice);
    if (!index) {
        throw std::runtime_error("no device '" + choice + "' (found: " + listed
                                 + "); a GPU needs Intel's OpenCL driver");
    }
    return {devices[*index], device_metadata(devices[*index], "FULL_DEVICE_NAME")};
}

}  // namespace openvino
