#include <cmath>
#include <stdexcept>
#include <utility>

#include "velocity_watchdog.hpp"

namespace landing::adapter
{
namespace
{

bool hasControl(const ControlStatus status)
{
    return status.offboard && status.armed && status.link_valid;
}

Clock::duration requirePositiveDuration(const Clock::duration duration)
{
    if (duration <= Clock::duration::zero())
    {
        throw std::invalid_argument("watchdog durations must be positive");
    }
    return duration;
}

} // namespace

LeaseGuard::LeaseGuard(const Clock::duration decisionLease)
    : mDecisionLease(requirePositiveDuration(decisionLease))
{
}

bool LeaseGuard::rearm(const TimePoint now, const ControlStatus control)
{
    mArmedAt.reset();
    mLatestIntent.reset();
    mbDecisionExpired = false;
    if (!hasControl(control))
    {
        return false;
    }
    mArmedAt = now;
    return true;
}

bool LeaseGuard::publish(const TimePoint now, const ControlStatus control,
                         const VelocityIntent intent)
{
    if (!select(now, control) || mbDecisionExpired || intent.decided_at < *mArmedAt ||
        intent.decided_at > now || now - intent.decided_at >= mDecisionLease ||
        (mLatestIntent && intent.decided_at <= mLatestIntent->decided_at))
    {
        return false;
    }
    const Velocity velocity = intent.velocity;
    if (!std::isfinite(velocity.north_mps) || !std::isfinite(velocity.east_mps) ||
        !std::isfinite(velocity.down_mps))
    {
        return false;
    }
    if (velocity != Velocity{} &&
        (!intent.observation_deadline || *intent.observation_deadline <= now))
    {
        return false;
    }
    mLatestIntent = intent;
    return true;
}

std::optional<Velocity> LeaseGuard::select(const TimePoint now, const ControlStatus control)
{
    if (!hasControl(control))
    {
        mArmedAt.reset();
        mLatestIntent.reset();
    }
    if (!mArmedAt)
    {
        return std::nullopt;
    }
    const TimePoint lastDecision = mLatestIntent ? mLatestIntent->decided_at : *mArmedAt;
    if (now - lastDecision >= mDecisionLease)
    {
        mbDecisionExpired = true;
    }
    if (mbDecisionExpired || !mLatestIntent || !mLatestIntent->observation_deadline ||
        now >= *mLatestIntent->observation_deadline)
    {
        return Velocity{};
    }
    return mLatestIntent->velocity;
}

PeriodicWatchdog::PeriodicWatchdog(const Clock::duration decisionLease,
                                   const Clock::duration period, std::function<TimePoint()> now,
                                   std::function<void(Velocity)> send)
    : mGuard(decisionLease)
    , mPeriod(requirePositiveDuration(period))
    , mNow(std::move(now))
    , mSend(std::move(send))
    , mWorker(
          [this](const std::stop_token stop)
          {
              run(stop);
          })
{
}

void PeriodicWatchdog::update_control(const ControlStatus control)
{
    const std::lock_guard<std::mutex> lock{mMutex};
    mControl = control;
    mGuard.select(mNow(), mControl);
}

bool PeriodicWatchdog::rearm()
{
    const std::lock_guard<std::mutex> lock{mMutex};
    return mGuard.rearm(mNow(), mControl);
}

bool PeriodicWatchdog::publish(const VelocityIntent intent)
{
    const std::lock_guard<std::mutex> lock{mMutex};
    return mGuard.publish(mNow(), mControl, intent);
}

void PeriodicWatchdog::run(const std::stop_token stop)
{
    std::unique_lock<std::mutex> lock{mMutex};
    while (!stop.stop_requested())
    {
        if (const std::optional<Velocity> command = mGuard.select(mNow(), mControl))
        {
            mSend(*command);
        }
        mTick.wait_for(lock, stop, mPeriod,
                       []
                       {
                           return false;
                       });
    }
}

} // namespace landing::adapter
