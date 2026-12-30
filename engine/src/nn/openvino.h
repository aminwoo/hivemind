#pragma once

#include <onnxruntime_cxx_api.h>

#include <optional>
#include <string>
#include <vector>

/// Finds the devices of OpenVINO's provider plugin for ONNX Runtime, a library
/// loaded at run time (tools/fetch_openvino.py installs it).
namespace openvino {

struct Device {
    Ort::ConstEpDevice handle;
    std::string name;  // as sold, e.g. "Intel(R) Arc(TM) Graphics (iGPU)"
};

/// Position in `names` of the device `choice` means: the one of that name, or
/// number 0 of that kind when OpenVINO numbered several ("gpu" is "gpu.0").
std::optional<size_t> match_device(const std::vector<std::string>& names,
                                   const std::string& choice);

/// The device with OpenVINO's name `choice`, in lower case. Throws an exception
/// that says what is missing when the plugin or the device is not there.
Device find_device(Ort::Env& env, const std::string& choice);

}  // namespace openvino
