#include "landing/landing.hpp"

#include <exception>
#include <iostream>
#include <limits>

namespace {

using enum LandingState;

bool expect(std::string_view name, LandingState state,
            std::optional<PadObservation> observation, std::int64_t now_ms,
            LandingState next_state, bool descent_allowed, std::string_view reason) {
    try {
        const auto result = update_landing(state, observation, now_ms);
        if (result.next_state == next_state && result.descent_allowed == descent_allowed &&
            result.reason == reason) {
            return true;
        }
        std::cerr << name << ": expected " << reason << ", got " << result.reason << '\n';
    } catch (const std::exception& error) {
        std::cerr << name << ": " << error.what() << '\n';
    }
    return false;
}

}  // namespace

int main() {
    constexpr PadObservation observation{0.10, 1000};
    constexpr auto min_time = std::numeric_limits<std::int64_t>::min();
    constexpr auto max_time = std::numeric_limits<std::int64_t>::max();
    constexpr auto infinity = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();

    // Evaluate each case so one failure cannot hide the remaining cases.
    const bool results[] = {
        expect("aligned at the boundary", Align, observation, 1000, Descend, true, "aligned"),
        expect("age 200 ms", Descend, observation, 1200, Descend, true, "aligned"),
        expect("age 201 ms", Descend, observation, 1201, Hold, false, "expired_observation"),
        expect("no observation", Descend, std::nullopt, 1201, Hold, false, "missing_observation"),
        expect("continued hold", Hold, std::nullopt, 1202, Hold, false, "missing_observation"),
        expect("future observation", Align, observation, 999, Hold, false, "future_observation"),
        expect("hold recovery", Hold, PadObservation{0.01, 1202}, 1202, Align, false, "observation_recovered"),
        expect("rechecked after recovery", Align, PadObservation{0.01, 1202}, 1203, Descend, true, "aligned"),
        expect("hold recovery while misaligned", Hold, PadObservation{0.2, 1202}, 1202, Align, false, "observation_recovered"),
        expect("alignment lost", Descend, PadObservation{0.11, 1000}, 1000, Align, false, "misaligned"),
        expect("still misaligned", Align, PadObservation{0.11, 1000}, 1000, Align, false, "misaligned"),
        expect("negative distance", Descend, PadObservation{-0.01, 1000}, 1000, Hold, false, "invalid_center_error"),
        expect("infinite distance", Descend, PadObservation{infinity, 1000}, 1000, Hold, false, "invalid_center_error"),
        expect("NaN distance", Descend, PadObservation{nan, 1000}, 1000, Hold, false, "invalid_center_error"),
        expect("age exceeds signed range", Align, PadObservation{0.0, min_time}, max_time, Hold, false, "expired_observation"),
        expect("future difference exceeds signed range", Align, PadObservation{0.0, max_time}, min_time, Hold, false, "future_observation"),
        expect("age crosses zero", Align, PadObservation{0.0, -100}, 100, Descend, true, "aligned"),
        expect("latest representable timestamp", Align, PadObservation{0.0, max_time}, max_time, Descend, true, "aligned"),
    };
    for (bool result : results) {
        if (!result) {
            return 1;
        }
    }
    return 0;
}
