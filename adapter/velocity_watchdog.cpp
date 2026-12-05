#include "velocity_watchdog.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace landing::adapter {
namespace {

bool has_control(ControlStatus status) {
    return status.offboard && status.armed && status.link_valid;
}

Clock::duration positive_duration(Clock::duration duration) {
    if (duration <= Clock::duration::zero()) {
        throw std::invalid_argument("watchdog durations must be positive");
    }
    return duration;
}

}  // namespace

LeaseGuard::LeaseGuard(Clock::duration decision_lease)
    : decision_lease_(positive_duration(decision_lease)) {}

bool LeaseGuard::rearm(TimePoint now, ControlStatus control) {
    armed_at_.reset();
    latest_.reset();
    decision_expired_ = false;
    if (!has_control(control)) {
        return false;
    }
    armed_at_ = now;
    return true;
}

bool LeaseGuard::publish(TimePoint now, ControlStatus control, VelocityIntent intent) {
    if (!select(now, control) || decision_expired_ || intent.decided_at < *armed_at_ ||
        intent.decided_at > now || now - intent.decided_at >= decision_lease_ ||
        (latest_ && intent.decided_at <= latest_->decided_at)) {
        return false;
    }
    const auto velocity = intent.velocity;
    if (!std::isfinite(velocity.north_mps) || !std::isfinite(velocity.east_mps) ||
        !std::isfinite(velocity.down_mps)) {
        return false;
    }
    if (velocity != Velocity{} &&
        (!intent.observation_deadline || *intent.observation_deadline <= now)) {
        return false;
    }
    latest_ = intent;
    return true;
}

std::optional<Velocity> LeaseGuard::select(TimePoint now, ControlStatus control) {
    if (!has_control(control)) {
        armed_at_.reset();
        latest_.reset();
    }
    if (!armed_at_) {
        return std::nullopt;
    }
    const auto last_decision = latest_ ? latest_->decided_at : *armed_at_;
    if (now - last_decision >= decision_lease_) {
        decision_expired_ = true;
    }
    if (decision_expired_ || !latest_ || !latest_->observation_deadline ||
        now >= *latest_->observation_deadline) {
        return Velocity{};
    }
    return latest_->velocity;
}

PeriodicWatchdog::PeriodicWatchdog(Clock::duration decision_lease, Clock::duration period,
                                   std::function<TimePoint()> now,
                                   std::function<void(Velocity)> send)
    : guard_(decision_lease),
      period_(positive_duration(period)),
      now_(std::move(now)),
      send_(std::move(send)),
      worker_([this](std::stop_token stop) { run(stop); }) {}

void PeriodicWatchdog::update_control(ControlStatus control) {
    std::lock_guard lock{mutex_};
    control_ = control;
    guard_.select(now_(), control_);
}

bool PeriodicWatchdog::rearm() {
    std::lock_guard lock{mutex_};
    return guard_.rearm(now_(), control_);
}

bool PeriodicWatchdog::publish(VelocityIntent intent) {
    std::lock_guard lock{mutex_};
    return guard_.publish(now_(), control_, intent);
}

void PeriodicWatchdog::run(std::stop_token stop) {
    std::unique_lock lock{mutex_};
    while (!stop.stop_requested()) {
        if (const auto command = guard_.select(now_(), control_)) {
            send_(*command);
        }
        tick_.wait_for(lock, stop, period_, [] { return false; });
    }
}

}  // namespace landing::adapter
