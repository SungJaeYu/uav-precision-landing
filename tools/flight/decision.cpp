#include "landing/landing.hpp"

#include <iostream>
#include <optional>

int main() {
    auto state = LandingState::Align;
    std::int64_t now_ms;
    std::int64_t captured_ms;
    double center_error_m;
    while (std::cin >> now_ms >> captured_ms >> center_error_m) {
        std::optional<PadObservation> observation;
        if (captured_ms >= 0) {
            observation = PadObservation{center_error_m, captured_ms};
        }
        const auto decision = update_landing(state, observation, now_ms);
        state = decision.next_state;
        const char* name = "Hold";
        switch (state) {
            case LandingState::Align: name = "Align"; break;
            case LandingState::Descend: name = "Descend"; break;
            case LandingState::Hold: break;
        }
        std::cout << name << ' ' << decision.descent_allowed << ' '
                  << decision.reason << std::endl;
    }
    return std::cin.eof() ? 0 : 1;
}
