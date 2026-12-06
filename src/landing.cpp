#include <cmath>

#include "landing/landing.hpp"

namespace
{

constexpr std::uint64_t MAX_OBSERVATION_AGE_MS = 200;
constexpr double MAX_CENTER_ERROR_M = 0.10;

} // namespace

LandingDecision update_landing(const LandingState currentState,
                               const std::optional<PadObservation> observation,
                               const std::int64_t nowMs)
{
    if (!observation)
    {
        return {LandingState::Hold, false, "missing_observation"};
    }

    const std::int64_t capturedAtMs = observation->captured_at_ms;
    if (capturedAtMs > nowMs)
    {
        return {LandingState::Hold, false, "future_observation"};
    }

    // After the ordering check, the elapsed time fits in an unsigned 64-bit value.
    const std::uint64_t ageMs =
        static_cast<std::uint64_t>(nowMs) - static_cast<std::uint64_t>(capturedAtMs);
    if (ageMs > MAX_OBSERVATION_AGE_MS)
    {
        return {LandingState::Hold, false, "expired_observation"};
    }

    const double errorM = observation->center_error_m;
    if (!std::isfinite(errorM) || errorM < 0.0)
    {
        return {LandingState::Hold, false, "invalid_center_error"};
    }
    if (currentState == LandingState::Hold)
    {
        return {LandingState::Align, false, "observation_recovered"};
    }
    if (errorM > MAX_CENTER_ERROR_M)
    {
        return {LandingState::Align, false, "misaligned"};
    }
    return {LandingState::Descend, true, "aligned"};
}
