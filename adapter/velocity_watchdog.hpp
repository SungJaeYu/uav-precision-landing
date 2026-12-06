#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>

namespace landing::adapter
{

using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;

struct Velocity
{
    double north_mps{};
    double east_mps{};
    double down_mps{};
    bool operator==(const Velocity&) const = default;
};

struct ControlStatus
{
    bool offboard{};
    bool armed{};
    bool link_valid{};
};

struct VelocityIntent
{
    Velocity velocity;
    TimePoint decided_at;
    std::optional<TimePoint> observation_deadline;
};

class LeaseGuard
{
public:
    explicit LeaseGuard(const Clock::duration decisionLease);

    // Acquisition starts the decision lease, even before the first publication.
    bool rearm(const TimePoint now, const ControlStatus control);
    bool publish(const TimePoint now, const ControlStatus control, const VelocityIntent intent);
    std::optional<Velocity> select(const TimePoint now, const ControlStatus control);

private:
    Clock::duration mDecisionLease;
    std::optional<TimePoint> mArmedAt;
    std::optional<VelocityIntent> mLatestIntent;
    bool mbDecisionExpired{};
};

class PeriodicWatchdog
{
public:
    // Callbacks must be bounded, non-throwing, and must not call the watchdog.
    // Update control from telemetry independently of decision publication,
    // including transitions to invalid when telemetry becomes stale.
    // Period determines how often command expiry is checked by the worker.
    PeriodicWatchdog(const Clock::duration decisionLease, const Clock::duration period,
                     std::function<TimePoint()> now, std::function<void(Velocity)> send);

    void update_control(const ControlStatus control);
    bool rearm();
    bool publish(const VelocityIntent intent);

private:
    void run(const std::stop_token stop);

    std::mutex mMutex;
    std::condition_variable_any mTick;
    ControlStatus mControl;
    LeaseGuard mGuard;
    Clock::duration mPeriod;
    std::function<TimePoint()> mNow;
    std::function<void(Velocity)> mSend;
    std::jthread mWorker;
};

} // namespace landing::adapter
