"""Chi-square SRM probe and Welford variance pressure drift watchdog."""

from .contracts import (
    ArmTrafficCount,
    PressureDriftReport,
    SrmCheckResult,
    WatchdogInputError,
    WelfordAccumulatorState,
)
from .service import (
    CrackpSrmWatchdogService,
    chi_square_upper_tail_p,
    merge_welford_states,
    welford_standardize,
)

__all__ = [
    "ArmTrafficCount",
    "PressureDriftReport",
    "SrmCheckResult",
    "WatchdogInputError",
    "WelfordAccumulatorState",
    "CrackpSrmWatchdogService",
    "chi_square_upper_tail_p",
    "merge_welford_states",
    "welford_standardize",
]
