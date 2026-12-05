#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>

namespace landing::adapter {

using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;

struct Velocity {
    double north_mps{};
    double east_mps{};
    double down_mps{};
    bool operator==(const Velocity&) const = default;
};

struct ControlStatus {
    bool offboard{};
    bool armed{};
    bool link_valid{};
};

struct VelocityIntent {
    Velocity velocity;
    TimePoint decided_at;
    std::optional<TimePoint> observation_deadline;
};

class LeaseGuard {
public:
    explicit LeaseGuard(Clock::duration decision_lease);

    // Acquisition starts the decision lease, even before the first publication.
    bool rearm(TimePoint now, ControlStatus control);
    bool publish(TimePoint now, ControlStatus control, VelocityIntent intent);
    std::optional<Velocity> select(TimePoint now, ControlStatus control);

private:
    Clock::duration decision_lease_;
    std::optional<TimePoint> armed_at_;
    std::optional<VelocityIntent> latest_;
    bool decision_expired_{};
};

class PeriodicWatchdog {
public:
    // Callbacks must be bounded, non-throwing, and must not call the watchdog.
    // Update control from telemetry independently of decision publication,
    // including transitions to invalid when telemetry becomes stale.
    // Period determines how often command expiry is checked by the worker.
    PeriodicWatchdog(Clock::duration decision_lease, Clock::duration period,
                     std::function<TimePoint()> now, std::function<void(Velocity)> send);

    void update_control(ControlStatus control);
    bool rearm();
    bool publish(VelocityIntent intent);

private:
    void run(std::stop_token stop);

    std::mutex mutex_;
    std::condition_variable_any tick_;
    ControlStatus control_;
    LeaseGuard guard_;
    Clock::duration period_;
    std::function<TimePoint()> now_;
    std::function<void(Velocity)> send_;
    std::jthread worker_;
};

}  // namespace landing::adapter
