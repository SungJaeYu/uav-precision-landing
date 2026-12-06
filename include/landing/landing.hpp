#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

enum class LandingState
{
    Align,
    Descend,
    Hold,
};

struct PadObservation
{
    double center_error_m;
    std::int64_t captured_at_ms;
};

struct LandingDecision
{
    LandingState next_state;
    bool descent_allowed;
    std::string_view reason;
};

LandingDecision update_landing(const LandingState currentState,
                               const std::optional<PadObservation> observation,
                               const std::int64_t nowMs);
