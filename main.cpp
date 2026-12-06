#include <cstdint>
#include <iostream>
#include <string_view>

#include "landing/landing.hpp"

namespace
{

std::string_view getStateName(const LandingState state)
{
    switch (state)
    {
    case LandingState::Align:
        return "Align";
    case LandingState::Descend:
        return "Descend";
    case LandingState::Hold:
        return "Hold";
    default:
        return "Unknown";
    }
}

struct Step
{
    std::int64_t NowMs;
    PadObservation Observation;
};

} // namespace

int main()
{
    constexpr PadObservation FIRST_OBSERVATION{0.10, 0};
    constexpr PadObservation RECOVERED_OBSERVATION{0.10, 202};
    constexpr Step STEPS[] = {
        {200, FIRST_OBSERVATION},
        {201, FIRST_OBSERVATION},
        {202, RECOVERED_OBSERVATION},
        {203, RECOVERED_OBSERVATION},
    };

    LandingState state = LandingState::Align;
    for (const Step& step : STEPS)
    {
        const LandingDecision decision = update_landing(state, step.Observation, step.NowMs);
        state = decision.next_state;
        std::cout << step.NowMs << " ms: " << getStateName(state) << " (descent=" << std::boolalpha
                  << decision.descent_allowed << ", " << decision.reason << ")\n";
    }
}
