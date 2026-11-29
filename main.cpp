#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>

enum class LandingState {
    Align,
    Descend,
    Hold,
};

struct PadObservation {
    double center_error_m;
    std::int64_t captured_at_ms;
};

struct LandingDecision {
    LandingState next_state;
    bool descent_allowed;
    std::string_view reason;
};

LandingDecision update_landing(LandingState current_state,
                               std::optional<PadObservation> observation,
                               std::int64_t now_ms);

LandingDecision update_landing([[maybe_unused]] LandingState current_state,
                               [[maybe_unused]] std::optional<PadObservation> observation,
                               [[maybe_unused]] std::int64_t now_ms) {
    // TODO: Decide the next state and whether descent is allowed.
    throw std::logic_error("update_landing is not implemented");
}

int main() {}
