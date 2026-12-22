#include <gtest/gtest.h>

// Picking an OpenVINO device, without the plugin or an Intel GPU.
#if defined(HIVEMIND_BACKEND_ONNXRUNTIME)
#include <optional>
#include <string>
#include <vector>

#include "nn/openvino.h"

namespace {

using Names = std::vector<std::string>;

TEST(OpenVinoTest, MatchesADeviceByName) {
    EXPECT_EQ(openvino::match_device(Names{"cpu", "gpu", "npu"}, "gpu"), 1u);
    EXPECT_EQ(openvino::match_device(Names{"cpu", "gpu.0", "gpu.1"}, "gpu.1"), 2u);
}

TEST(OpenVinoTest, PlainNameIsTheFirstOfSeveral) {
    EXPECT_EQ(openvino::match_device(Names{"cpu", "gpu.1", "gpu.0"}, "gpu"), 2u);
}

TEST(OpenVinoTest, UnknownDeviceHasNoMatch) {
    EXPECT_EQ(openvino::match_device(Names{"cpu"}, "gpu"), std::nullopt);
    EXPECT_EQ(openvino::match_device(Names{"cpu", "gpu"}, "gpu.1"), std::nullopt);
    EXPECT_EQ(openvino::match_device(Names{}, "gpu"), std::nullopt);
}

}  // namespace
#endif
