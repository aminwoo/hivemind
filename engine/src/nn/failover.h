#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace hm {

/**
 * @brief What is left of a device that failed: kept for the life of the
 * process, never destroyed.
 *
 * A driver that has lost its device can block or abort when its objects are
 * torn down, and a call that never returned still uses them. For the same
 * reason a process with anything in here must end without running static
 * destructors, which would unload that driver (see main.cc).
 */
class FailedDevices {
public:
    static void keep(std::shared_ptr<void> object) {
        auto& [mutex, objects] = storage();
        const std::lock_guard lock(mutex);
        objects.push_back(std::move(object));
    }

    static bool any() {
        auto& [mutex, objects] = storage();
        const std::lock_guard lock(mutex);
        return !objects.empty();
    }

private:
    using Storage = std::pair<std::mutex, std::vector<std::shared_ptr<void>>>;
    static Storage& storage() {
        static Storage* const kept = new Storage;
        return *kept;
    }
};

inline std::string no_answer_in(std::chrono::milliseconds limit) {
    return "no answer in " + std::to_string(limit.count()) + " ms";
}

/**
 * @brief The result of `call`, or an exception if it takes longer than `limit`.
 *
 * A call that does not return is left behind, so it must own all it touches.
 */
template <typename Call>
std::invoke_result_t<Call&> call_within(std::chrono::milliseconds limit, Call call) {
    using Result = std::invoke_result_t<Call&>;
    std::future<Result> result = std::async(std::launch::async, std::move(call));
    if (result.wait_for(limit) != std::future_status::ready) {
        // Its destructor would wait for the call.
        FailedDevices::keep(std::make_shared<std::future<Result>>(std::move(result)));
        throw std::runtime_error(no_answer_in(limit));
    }
    return result.get();
}

/**
 * @brief Runs one request per worker in the background on a primary device,
 * and on a fallback for good once the primary has failed.
 *
 * The primary fails by throwing or by not answering within the time limit. The
 * worker that notices repeats its request on the fallback, so a caller sees a
 * slow answer instead of an error. Without a fallback there is no time limit
 * and the primary's exceptions reach the caller.
 *
 * Different workers may call in from different threads; each worker's own
 * calls must not overlap.
 */
template <typename Input, typename Output>
class FailoverRunner {
public:
    /// Called from several threads at once, one per worker.
    using Run = std::function<Output(const Input&, size_t worker)>;

    struct Fallback {
        Run run;
        std::chrono::milliseconds timeLimit;
        /// Called once, by the first worker to notice, with the reason.
        std::function<void(const std::string&)> onFailure;
    };

    FailoverRunner(std::vector<Input> inputs, Run primary,
                   std::optional<Fallback> fallback = std::nullopt)
        : m_primary(std::make_shared<const Run>(std::move(primary))),
          m_fallback(std::move(fallback)), m_workers(inputs.size()) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            m_workers[i].input = std::make_shared<Input>(std::move(inputs[i]));
        }
    }

    /// Waits for requests still running, up to the time limit if there is one.
    ~FailoverRunner() {
        for (Worker& worker : m_workers) {
            if (worker.result.valid() && !answered(worker)) abandon(worker);
        }
    }

    FailoverRunner(const FailoverRunner&) = delete;
    FailoverRunner& operator=(const FailoverRunner&) = delete;

    size_t workers() const { return m_workers.size(); }
    bool busy(size_t worker) const { return m_workers[worker].result.valid(); }
    bool failed() const { return m_failed.load(std::memory_order_acquire); }

    /// The worker's request, to fill in while it is not busy.
    Input& input(size_t worker) { return *m_workers[worker].input; }

    /// Starts the worker's request and returns at once.
    void start(size_t index) {
        Worker& worker = m_workers[index];
        worker.onPrimary = !failed();
        worker.started = Clock::now();
        if (worker.onPrimary) {
            // The call owns all it touches: it may outlive this object.
            worker.result = std::async(std::launch::async,
                [run = m_primary, input = worker.input, index] {
                    return (*run)(*input, index);
                });
        } else {
            worker.result = std::async(std::launch::async,
                [this, &worker, index] {
                    return m_fallback->run(*worker.input, index);
                });
        }
    }

    /// Waits for the request start() began and returns its answer.
    Output finish(size_t index) {
        Worker& worker = m_workers[index];
        if (!m_fallback || !worker.onPrimary) return worker.result.get();

        std::string reason;
        if (answered(worker)) {
            try {
                return worker.result.get();
            } catch (const std::exception& e) {
                reason = e.what();
            }
        } else {
            abandon(worker);
            reason = no_answer_in(m_fallback->timeLimit);
        }
        if (!m_failed.exchange(true, std::memory_order_acq_rel)) {
            FailedDevices::keep(std::const_pointer_cast<Run>(m_primary));
            m_fallback->onFailure(reason);
        }
        return m_fallback->run(*worker.input, index);
    }

private:
    using Clock = std::chrono::steady_clock;

    struct Worker {
        std::shared_ptr<Input> input;
        std::future<Output> result;
        Clock::time_point started;
        bool onPrimary = true;
    };

    bool answered(Worker& worker) const {
        if (!m_fallback || !worker.onPrimary) {
            worker.result.wait();
            return true;
        }
        return worker.result.wait_until(worker.started + m_fallback->timeLimit)
            == std::future_status::ready;
    }

    /// Leaves a call that has not returned behind. Destroying its future would
    /// wait for it, and it may yet read its input, so the worker goes on with
    /// a copy.
    static void abandon(Worker& worker) {
        FailedDevices::keep(
            std::make_shared<std::future<Output>>(std::move(worker.result)));
        worker.input = std::make_shared<Input>(*worker.input);
    }

    std::shared_ptr<const Run> m_primary;
    std::optional<Fallback> m_fallback;
    std::atomic<bool> m_failed{false};
    std::vector<Worker> m_workers;
};

}  // namespace hm
