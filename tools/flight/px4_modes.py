"""Decode the PX4 custom mode pairs needed by the landing workflow."""


def decode_px4_mode(custom_mode, fallback):
    main_mode = (custom_mode >> 16) & 0xFF
    sub_mode = (custom_mode >> 24) & 0xFF
    if main_mode == 6:
        return "OFFBOARD"
    if (main_mode, sub_mode) == (4, 6):
        return "LAND"
    return fallback
