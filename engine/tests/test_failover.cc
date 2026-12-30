#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "nn/failover.h"

// The runner that moves inference from a failed device to the CPU, with
// functions in place of both: they return the input times 1 (the device) or
// times 10 (the fallback).
namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Runner = hm::FailoverRunner<int, int>;

constexpr auto LONG = 60s;    // a limit no test should reach
constexpr auto SHORT = 50ms;  // a limit a hung device runs into

/// A device call that hangs until the test ends.
class Hang {
public:
    ~Hang() { release(); }
    void wait() const { m_released.wait(); }
    void release() {
        if (!m_done) m_release.set_value();
        m_done = true;
    }

private:
    std::promise<void> m_release;
    std::shared_future<void> m_released{m_release.get_future()};
    bool m_done = false;
};

class FailoverTest : public ::testing::Test {
protected:
    Runner::Fallback fallback(std::chrono::milliseconds limit) {
        return {[this](const int& input, size_t) {
                    ++fallbackCalls;
                    return input * 10;
                },
                limit,
                [this](const std::string& reason) { reasons.push_back(reason); }};
    }

    static int ask(Runner& runner, int input, size_t worker = 0) {
        runner.input(worker) = input;
        runner.start(worker);
        return runner.finish(worker);
    }

    std::atomic<int> fallbackCalls{0};
    std::vector<std::string> reasons;
};

TEST_F(FailoverTest, WorkingDeviceAnswersEveryWorker) {
    Runner runner({0, 0, 0}, [](const int& input, size_t worker) {
        return input + static_cast<int>(worker) * 100;
    }, fallback(LONG));
    for (size_t worker = 0; worker < 3; ++worker) {
        runner.input(worker) = 7;
        EXPECT_FALSE(runner.busy(worker));
        runner.start(worker);
        EXPECT_TRUE(runner.busy(worker));
    }
    EXPECT_EQ(runner.finish(2), 207);
    EXPECT_EQ(runner.finish(0), 7);
    EXPECT_EQ(runner.finish(1), 107);
    EXPECT_FALSE(runner.busy(0));
    EXPECT_FALSE(runner.failed());
    EXPECT_EQ(fallbackCalls, 0);
}

TEST_F(FailoverTest, ErrorRepeatsTheRequestAndStaysOnTheFallback) {
    std::atomic<int> deviceCalls{0};
    Runner runner({0}, [&](const int& input, size_t) {
        if (++deviceCalls == 2) throw std::runtime_error("device lost");
        return input;
    }, fallback(LONG));
    EXPECT_EQ(ask(runner, 1), 1);
    EXPECT_EQ(ask(runner, 2), 20);
    EXPECT_TRUE(runner.failed());
    EXPECT_EQ(ask(runner, 3), 30);
    EXPECT_EQ(deviceCalls, 2);
    EXPECT_EQ(reasons, std::vector<std::string>{"device lost"});
    EXPECT_TRUE(hm::FailedDevices::any());
}

TEST_F(FailoverTest, HungDeviceIsLeftBehindAtTheTimeLimit) {
    auto hang = std::make_shared<Hang>();
    auto seen = std::make_shared<std::promise<int>>();
    auto late = seen->get_future();
    {
        Runner runner({0}, [hang, seen](const int& input, size_t) {
            hang->wait();
            seen->set_value(input);
            return input;
        }, fallback(SHORT));
        const auto start = Clock::now();
        EXPECT_EQ(ask(runner, 4), 40);
        EXPECT_GE(Clock::now() - start, SHORT);
        ASSERT_EQ(reasons.size(), 1u);
        EXPECT_EQ(reasons[0], "no answer in 50 ms");
        EXPECT_EQ(ask(runner, 5), 50);
    }
    // The call comes back after the runner is gone and later requests were
    // made: it must still find its own input, not theirs.
    hang->release();
    ASSERT_EQ(late.wait_for(10s), std::future_status::ready);
    EXPECT_EQ(late.get(), 4);
}

TEST_F(FailoverTest, WorkersThatFailTogetherReportOnce) {
    constexpr size_t WORKERS = 8;
    auto hang = std::make_shared<Hang>();
    // Half the workers get an error, half no answer.
    Runner runner(std::vector<int>(WORKERS), [hang](const int& input, size_t worker) {
        if (worker % 2 == 0) throw std::runtime_error("device lost");
        hang->wait();
        return input;
    }, fallback(SHORT));
    std::vector<std::future<int>> answers;
    for (size_t worker = 0; worker < WORKERS; ++worker) {
        runner.input(worker) = static_cast<int>(worker);
        runner.start(worker);
    }
    for (size_t worker = 0; worker < WORKERS; ++worker) {
        answers.push_back(std::async(std::launch::async, [&runner, worker] {
            return runner.finish(worker);
        }));
    }
    for (size_t worker = 0; worker < WORKERS; ++worker) {
        EXPECT_EQ(answers[worker].get(), static_cast<int>(worker) * 10);
    }
    EXPECT_EQ(reasons.size(), 1u);
    EXPECT_EQ(fallbackCalls, static_cast<int>(WORKERS));
}

TEST_F(FailoverTest, DestructionDoesNotWaitForAHungDevice) {
    auto hang = std::make_shared<Hang>();
    const auto start = Clock::now();
    {
        Runner runner({1}, [hang](const int& input, size_t) {
            hang->wait();
            return input;
        }, fallback(SHORT));
        runner.start(0);
    }
    EXPECT_LT(Clock::now() - start, 10s);
    EXPECT_TRUE(hm::FailedDevices::any());
    EXPECT_EQ(fallbackCalls, 0);
}

TEST(CallWithinTest, PassesOnResultsAndErrors) {
    EXPECT_EQ(hm::call_within(LONG, [] { return 3; }), 3);
    EXPECT_THROW(hm::call_within(LONG, []() -> int {
        throw std::invalid_argument("no device");
    }), std::invalid_argument);
}

TEST(CallWithinTest, LeavesAHungCallBehind) {
    auto hang = std::make_shared<Hang>();
    try {
        hm::call_within(SHORT, [hang] { hang->wait(); return 1; });
        FAIL() << "returned from a hung call";
    } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "no answer in 50 ms");
    }
    EXPECT_TRUE(hm::FailedDevices::any());
}

TEST_F(FailoverTest, WithoutAFallbackErrorsReachTheCallerAndNothingTimesOut) {
    Runner runner({0}, [](const int& input, size_t) {
        if (input < 0) throw std::runtime_error("bad input");
        std::this_thread::sleep_for(2 * SHORT);
        return input;
    });
    EXPECT_EQ(ask(runner, 3), 3);
    EXPECT_THROW(ask(runner, -1), std::runtime_error);
    EXPECT_FALSE(runner.busy(0));
    EXPECT_FALSE(runner.failed());
    EXPECT_EQ(ask(runner, 5), 5);
}

}  // namespace
