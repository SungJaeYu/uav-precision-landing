#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <string_view>

#include "landing/landing.hpp"

namespace
{

using enum LandingState;

bool expectDecision(const std::string_view name, const LandingState state,
                    const std::optional<PadObservation> observation, const std::int64_t nowMs,
                    const LandingState nextState, const bool bDescentAllowed,
                    const std::string_view reason)
{
    try
    {
        const LandingDecision result = update_landing(state, observation, nowMs);
        if (result.next_state == nextState && result.descent_allowed == bDescentAllowed &&
            result.reason == reason)
        {
            return true;
        }
        std::cerr << name << ": expected " << reason << ", got " << result.reason << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << name << ": " << error.what() << '\n';
    }
    return false;
}

} // namespace

int main()
{
    constexpr PadObservation OBSERVATION{0.10, 1000};
    constexpr std::int64_t MIN_TIME = std::numeric_limits<std::int64_t>::min();
    constexpr std::int64_t MAX_TIME = std::numeric_limits<std::int64_t>::max();
    constexpr double INFINITE_DISTANCE = std::numeric_limits<double>::infinity();
    constexpr double NAN_DISTANCE = std::numeric_limits<double>::quiet_NaN();

    // Evaluate each case so one failure cannot hide the remaining cases.
    const bool bResults[] = {
        expectDecision("aligned at the boundary", Align, OBSERVATION, 1000, Descend, true,
                       "aligned"),
        expectDecision("age 200 ms", Descend, OBSERVATION, 1200, Descend, true, "aligned"),
        expectDecision("age 201 ms", Descend, OBSERVATION, 1201, Hold, false,
                       "expired_observation"),
        expectDecision("no observation", Descend, std::nullopt, 1201, Hold, false,
                       "missing_observation"),
        expectDecision("continued hold", Hold, std::nullopt, 1202, Hold, false,
                       "missing_observation"),
        expectDecision("future observation", Align, OBSERVATION, 999, Hold, false,
                       "future_observation"),
        expectDecision("hold recovery", Hold, PadObservation{0.01, 1202}, 1202, Align, false,
                       "observation_recovered"),
        expectDecision("rechecked after recovery", Align, PadObservation{0.01, 1202}, 1203, Descend,
                       true, "aligned"),
        expectDecision("hold recovery while misaligned", Hold, PadObservation{0.2, 1202}, 1202,
                       Align, false, "observation_recovered"),
        expectDecision("alignment lost", Descend, PadObservation{0.11, 1000}, 1000, Align, false,
                       "misaligned"),
        expectDecision("still misaligned", Align, PadObservation{0.11, 1000}, 1000, Align, false,
                       "misaligned"),
        expectDecision("negative distance", Descend, PadObservation{-0.01, 1000}, 1000, Hold, false,
                       "invalid_center_error"),
        expectDecision("infinite distance", Descend, PadObservation{INFINITE_DISTANCE, 1000}, 1000,
                       Hold, false, "invalid_center_error"),
        expectDecision("NaN distance", Descend, PadObservation{NAN_DISTANCE, 1000}, 1000, Hold,
                       false, "invalid_center_error"),
        expectDecision("age exceeds signed range", Align, PadObservation{0.0, MIN_TIME}, MAX_TIME,
                       Hold, false, "expired_observation"),
        expectDecision("future difference exceeds signed range", Align,
                       PadObservation{0.0, MAX_TIME}, MIN_TIME, Hold, false, "future_observation"),
        expectDecision("age crosses zero", Align, PadObservation{0.0, -100}, 100, Descend, true,
                       "aligned"),
        expectDecision("latest representable timestamp", Align, PadObservation{0.0, MAX_TIME},
                       MAX_TIME, Descend, true, "aligned"),
    };
    for (const bool bResult : bResults)
    {
        if (!bResult)
        {
            return 1;
        }
    }
    return 0;
}
