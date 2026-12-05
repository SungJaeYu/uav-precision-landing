#include "velocity_watchdog.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <vector>

using namespace landing::adapter;
using namespace std::chrono_literals;

namespace {

const ControlStatus ready{true, true, true};
const Velocity down{0, 0, 0.3};

TimePoint at(std::chrono::milliseconds offset) {
    return TimePoint{} + offset;
}

void require(bool condition, const char* description) {
    if (!condition) {
        throw std::runtime_error(description);
    }
}

void deterministic_selection() {
    LeaseGuard guard{200ms};
    require(!guard.select(at(0ms), ready), "requires explicit rearm");
    require(!guard.rearm(at(0ms), {false, true, true}), "requires offboard");
    require(guard.rearm(at(0ms), ready), "can acquire control");
    require(guard.select(at(0ms), ready) == Velocity{}, "starts neutral");
    require(guard.publish(at(0ms), ready, {down, at(0ms), at(50ms)}), "takes fresh intent");
    require(guard.select(at(49ms), ready) == down, "applies live correction");
    require(guard.select(at(50ms), ready) == Velocity{}, "neutral at observation deadline");
    require(!guard.publish(at(51ms), ready, {down, at(51ms), at(50ms)}),
            "rejects expired observation");
    require(guard.publish(at(60ms), ready, {down, at(60ms), at(300ms)}),
            "can take a fresh observation while decision lease is live");
    require(guard.select(at(259ms), ready) == down, "fresh observation restores control");
    require(!guard.publish(at(260ms), ready, {down, at(260ms), at(400ms)}),
            "late publisher cannot race expiry check");
    require(guard.select(at(260ms), ready) == Velocity{}, "neutral at decision deadline");
    require(!guard.publish(at(261ms), ready, {down, at(261ms), at(400ms)}),
            "decision expiry remains latched");
    require(guard.rearm(at(262ms), ready), "explicit rearm clears decision expiry");
    require(!guard.publish(at(263ms), ready, {down, at(261ms), at(400ms)}),
            "intent from before rearm is rejected");
    require(!guard.publish(at(263ms), ready, {down, at(264ms), at(400ms)}),
            "future intent is rejected");
    require(guard.publish(at(264ms), ready, {down, at(264ms), at(400ms)}), "new intent accepted");
    require(!guard.publish(at(265ms), ready, {down, at(264ms), at(500ms)}),
            "replay does not extend a lease");

    for (const auto fault : {ControlStatus{false, true, true}, ControlStatus{true, false, true},
                             ControlStatus{true, true, false}}) {
        require(!guard.select(at(265ms), fault), "loss of control suppresses sends");
        require(!guard.select(at(266ms), ready), "restored status cannot revive previous authority");
        require(guard.rearm(at(267ms), ready), "explicit rearm after loss");
    }
    require(guard.rearm(at(270ms), ready), "explicit rearm can reset an active session");
    require(guard.publish(at(270ms), ready, {Velocity{}, at(270ms), std::nullopt}),
            "neutral intent requires no observation");

    require(guard.rearm(at(500ms), ready), "rearms for an initial publisher timeout");
    require(!guard.publish(at(700ms), ready, {down, at(700ms), at(800ms)}),
            "first publication cannot recover an expired lease");
}

void independent_periodic_send() {
    std::atomic<std::chrono::milliseconds> clock{0ms};
    std::mutex mutex;
    std::condition_variable received;
    std::vector<Velocity> sends;
    unsigned clock_reads{};
    PeriodicWatchdog watchdog{200ms, 1ms, [&] {
            std::lock_guard lock{mutex};
            ++clock_reads;
            received.notify_all();
            return at(clock.load());
        },
        [&](Velocity command) {
            std::lock_guard lock{mutex};
            sends.push_back(command);
            received.notify_all();
        }};
    watchdog.update_control(ready);
    require(watchdog.rearm(), "periodic watchdog rearms");
    require(watchdog.publish({down, at(0ms), at(300ms)}), "periodic watchdog accepts intent");

    auto await_command = [&](Velocity command, bool after_descent) {
        std::unique_lock lock{mutex};
        return received.wait_for(lock, 1s, [&] {
            bool descended = !after_descent;
            for (const auto value : sends) {
                if (descended && value == command) {
                    return true;
                }
                descended |= value == down;
            }
            return false;
        });
    };

    require(await_command(down, false), "thread sends the valid intent");
    clock.store(200ms);
    require(await_command(Velocity{}, true), "thread sends neutral while producer is stopped");

    clock.store(201ms);
    require(watchdog.rearm(), "rearm after worker expiry");
    require(watchdog.publish({down, at(201ms), at(400ms)}), "publishes after rearm");
    {
        std::unique_lock lock{mutex};
        const auto sent_before = sends.size();
        require(received.wait_for(lock, 1s, [&] {
            return sends.size() > sent_before && sends.back() == down;
        }), "descent restored before mode loss");
    }
    watchdog.update_control({false, true, true});
    watchdog.update_control(ready);
    clock.store(202ms);
    require(!watchdog.publish({down, at(202ms), at(400ms)}), "thread cannot regain control");
    std::unique_lock lock{mutex};
    const auto sent_after_loss = sends.size();
    const auto polls_after_loss = clock_reads;
    require(received.wait_for(lock, 1s, [&] { return clock_reads >= polls_after_loss + 3; }),
            "thread continues polling after loss");
    require(sends.size() == sent_after_loss, "thread suppresses sends after mode loss");
}

}  // namespace

int main() {
    try {
        deterministic_selection();
        independent_periodic_send();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
