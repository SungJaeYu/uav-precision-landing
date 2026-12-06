#include <cstdint>
#include <iostream>
#include <optional>

#include "landing/landing.hpp"

int main()
{
    LandingState state = LandingState::Align;
    std::int64_t nowMs;
    std::int64_t capturedMs;
    double centerErrorM;
    while (std::cin >> nowMs >> capturedMs >> centerErrorM)
    {
        std::optional<PadObservation> observation;
        if (capturedMs >= 0)
        {
            observation = PadObservation{centerErrorM, capturedMs};
        }
        const LandingDecision decision = update_landing(state, observation, nowMs);
        state = decision.next_state;
        const char* name = "Hold";
        switch (state)
        {
        case LandingState::Align:
            name = "Align";
            break;
        case LandingState::Descend:
            name = "Descend";
            break;
        case LandingState::Hold:
        default:
            break;
        }
        std::cout << name << ' ' << decision.descent_allowed << ' ' << decision.reason << std::endl;
    }
    return std::cin.eof() ? 0 : 1;
}
