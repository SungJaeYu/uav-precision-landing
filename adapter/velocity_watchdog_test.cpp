#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "velocity_watchdog.hpp"

using namespace landing::adapter;
using namespace std::chrono_literals;

namespace
{

constexpr ControlStatus READY{true, true, true};
constexpr Velocity DOWN{0, 0, 0.3};

TimePoint getTimeAt(const std::chrono::milliseconds offset)
{
    return TimePoint{} + offset;
}

void require(const bool bCondition, const char* const description)
{
    if (!bCondition)
    {
        throw std::runtime_error(description);
    }
}

void testDeterministicSelection()
{
    LeaseGuard guard{200ms};
    require(!guard.select(getTimeAt(0ms), READY), "requires explicit rearm");
    require(!guard.rearm(getTimeAt(0ms), {false, true, true}), "requires offboard");
    require(guard.rearm(getTimeAt(0ms), READY), "can acquire control");
    require(guard.select(getTimeAt(0ms), READY) == Velocity{}, "starts neutral");
    require(guard.publish(getTimeAt(0ms), READY, {DOWN, getTimeAt(0ms), getTimeAt(50ms)}),
            "takes fresh intent");
    require(guard.select(getTimeAt(49ms), READY) == DOWN, "applies live correction");
    require(guard.select(getTimeAt(50ms), READY) == Velocity{}, "neutral at observation deadline");
    require(!guard.publish(getTimeAt(51ms), READY, {DOWN, getTimeAt(51ms), getTimeAt(50ms)}),
            "rejects expired observation");
    require(guard.publish(getTimeAt(60ms), READY, {DOWN, getTimeAt(60ms), getTimeAt(300ms)}),
            "can take a fresh observation while decision lease is live");
    require(guard.select(getTimeAt(259ms), READY) == DOWN, "fresh observation restores control");
    require(!guard.publish(getTimeAt(260ms), READY, {DOWN, getTimeAt(260ms), getTimeAt(400ms)}),
            "late publisher cannot race expiry check");
    require(guard.select(getTimeAt(260ms), READY) == Velocity{}, "neutral at decision deadline");
    require(!guard.publish(getTimeAt(261ms), READY, {DOWN, getTimeAt(261ms), getTimeAt(400ms)}),
            "decision expiry remains latched");
    require(guard.rearm(getTimeAt(262ms), READY), "explicit rearm clears decision expiry");
    require(!guard.publish(getTimeAt(263ms), READY, {DOWN, getTimeAt(261ms), getTimeAt(400ms)}),
            "intent from before rearm is rejected");
    require(!guard.publish(getTimeAt(263ms), READY, {DOWN, getTimeAt(264ms), getTimeAt(400ms)}),
            "future intent is rejected");
    require(guard.publish(getTimeAt(264ms), READY, {DOWN, getTimeAt(264ms), getTimeAt(400ms)}),
            "new intent accepted");
    require(!guard.publish(getTimeAt(265ms), READY, {DOWN, getTimeAt(264ms), getTimeAt(500ms)}),
            "replay does not extend a lease");

    for (const ControlStatus fault :
         {ControlStatus{false, true, true}, ControlStatus{true, false, true},
          ControlStatus{true, true, false}})
    {
        require(!guard.select(getTimeAt(265ms), fault), "loss of control suppresses sends");
        require(!guard.select(getTimeAt(266ms), READY),
                "restored status cannot revive previous authority");
        require(guard.rearm(getTimeAt(267ms), READY), "explicit rearm after loss");
    }
    require(guard.rearm(getTimeAt(270ms), READY), "explicit rearm can reset an active session");
    require(guard.publish(getTimeAt(270ms), READY, {Velocity{}, getTimeAt(270ms), std::nullopt}),
            "neutral intent requires no observation");

    require(guard.rearm(getTimeAt(500ms), READY), "rearms for an initial publisher timeout");
    require(!guard.publish(getTimeAt(700ms), READY, {DOWN, getTimeAt(700ms), getTimeAt(800ms)}),
            "first publication cannot recover an expired lease");
}

void testIndependentPeriodicSend()
{
    std::atomic<std::chrono::milliseconds> clock{0ms};
    std::mutex mutex;
    std::condition_variable received;
    std::vector<Velocity> sends;
    unsigned clockReads{};
    PeriodicWatchdog watchdog{200ms, 1ms,
                              [&]
                              {
                                  const std::lock_guard<std::mutex> lock{mutex};
                                  ++clockReads;
                                  received.notify_all();
                                  return getTimeAt(clock.load());
                              },
                              [&](const Velocity command)
                              {
                                  const std::lock_guard<std::mutex> lock{mutex};
                                  sends.push_back(command);
                                  received.notify_all();
                              }};
    watchdog.update_control(READY);
    require(watchdog.rearm(), "periodic watchdog rearms");
    require(watchdog.publish({DOWN, getTimeAt(0ms), getTimeAt(300ms)}),
            "periodic watchdog accepts intent");

    const auto awaitCommand = [&](const Velocity command, const bool bAfterDescent)
    {
        std::unique_lock<std::mutex> lock{mutex};
        return received.wait_for(lock, 1s,
                                 [&]
                                 {
                                     bool bDescended = !bAfterDescent;
                                     for (const Velocity value : sends)
                                     {
                                         if (bDescended && value == command)
                                         {
                                             return true;
                                         }
                                         bDescended |= value == DOWN;
                                     }
                                     return false;
                                 });
    };

    require(awaitCommand(DOWN, false), "thread sends the valid intent");
    clock.store(200ms);
    require(awaitCommand(Velocity{}, true), "thread sends neutral while producer is stopped");

    clock.store(201ms);
    require(watchdog.rearm(), "rearm after worker expiry");
    require(watchdog.publish({DOWN, getTimeAt(201ms), getTimeAt(400ms)}), "publishes after rearm");
    {
        std::unique_lock<std::mutex> lock{mutex};
        const std::size_t sentBefore = sends.size();
        require(received.wait_for(lock, 1s,
                                  [&]
                                  {
                                      return sends.size() > sentBefore && sends.back() == DOWN;
                                  }),
                "descent restored before mode loss");
    }
    watchdog.update_control({false, true, true});
    watchdog.update_control(READY);
    clock.store(202ms);
    require(!watchdog.publish({DOWN, getTimeAt(202ms), getTimeAt(400ms)}),
            "thread cannot regain control");
    std::unique_lock<std::mutex> lock{mutex};
    const std::size_t sentAfterLoss = sends.size();
    const unsigned pollsAfterLoss = clockReads;
    require(received.wait_for(lock, 1s,
                              [&]
                              {
                                  return clockReads >= pollsAfterLoss + 3;
                              }),
            "thread continues polling after loss");
    require(sends.size() == sentAfterLoss, "thread suppresses sends after mode loss");
}

} // namespace

int main()
{
    try
    {
        testDeterministicSelection();
        testIndependentPeriodicSend();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
