#include "landing/landing.hpp"

#include <iostream>

namespace {

std::string_view state_name(LandingState state) {
    switch (state) {
        case LandingState::Align:
            return "Align";
        case LandingState::Descend:
            return "Descend";
        case LandingState::Hold:
            return "Hold";
    }
    return "Unknown";
}

struct Step {
    std::int64_t now_ms;
    PadObservation observation;
};

}  // namespace

int main() {
    constexpr PadObservation first_observation{0.10, 0};
    constexpr PadObservation recovered_observation{0.10, 202};
    constexpr Step steps[] = {
        {200, first_observation},
        {201, first_observation},
        {202, recovered_observation},
        {203, recovered_observation},
    };

    auto state = LandingState::Align;
    for (const auto& step : steps) {
        const auto decision = update_landing(state, step.observation, step.now_ms);
        state = decision.next_state;
        std::cout << step.now_ms << " ms: " << state_name(state)
                  << " (descent=" << std::boolalpha << decision.descent_allowed
                  << ", " << decision.reason << ")\n";
    }
}
