"""One acceptance contract for both pools and the native parity cohort."""


def rejection(row):
    if row["truncated"] or not row["abc_valid"]:
        return "truncated" if row["truncated"] else "invalid"
    if row["silence"]:
        return "silence"
    if row["both_rest"] > .08:
        return "both_rest"
    if not row["seen_outro"] and not (30 <= row["T_abc"] < 60):
        return "no_outro"
    if row["terminal_empty_bars"] > 4:
        return "terminal_empty_bars"
    if row["meter_switches"] != 0:
        return "meter_switches"
    if row["pool"] == 2 and abs(row["T_abc"] - row["requested_s"]) > 12:
        return "duration"
    return None
