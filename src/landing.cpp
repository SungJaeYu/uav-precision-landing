#include "landing/landing.hpp"

#include <cmath>

namespace {

constexpr std::uint64_t max_observation_age_ms = 200;
constexpr double max_center_error_m = 0.10;

}  // namespace

LandingDecision update_landing(LandingState current_state,
                               std::optional<PadObservation> observation,
                               std::int64_t now_ms) {
    if (!observation) {
        return {LandingState::Hold, false, "missing_observation"};
    }

    const auto captured_at_ms = observation->captured_at_ms;
    if (captured_at_ms > now_ms) {
        return {LandingState::Hold, false, "future_observation"};
    }

    // After the ordering check, the elapsed time fits in an unsigned 64-bit value.
    const auto age_ms = static_cast<std::uint64_t>(now_ms) -
                        static_cast<std::uint64_t>(captured_at_ms);
    if (age_ms > max_observation_age_ms) {
        return {LandingState::Hold, false, "expired_observation"};
    }

    const auto error_m = observation->center_error_m;
    if (!std::isfinite(error_m) || error_m < 0.0) {
        return {LandingState::Hold, false, "invalid_center_error"};
    }
    if (current_state == LandingState::Hold) {
        return {LandingState::Align, false, "observation_recovered"};
    }
    if (error_m > max_center_error_m) {
        return {LandingState::Align, false, "misaligned"};
    }
    return {LandingState::Descend, true, "aligned"};
}
