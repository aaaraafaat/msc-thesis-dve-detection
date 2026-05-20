"""
Ordinal severity binning.

Maps a continuous DCP severity score to one of four ordinal levels:
    0 = clear, 1 = light, 2 = moderate, 3 = heavy

Boundaries are parameterized — they are calibrated against data
(Week 4 bin calibration) and may be re-tuned after detector-mAP
correlation analysis.
"""

from __future__ import annotations


# Provisional boundaries from Week 4 calibration.
# These split adjacent severity distributions near their crossover points.
#DEFAULT_BOUNDARIES = (0.20, 0.34, 0.43)
# Updated after Week 4 calibration — clear/light overlap discovered.
# Boundaries widened so Bin 0 reflects the actual clear-image distribution.
DEFAULT_BOUNDARIES = (0.25, 0.34, 0.43)



def label_severity(score: float, boundaries: tuple = DEFAULT_BOUNDARIES) -> int:
    """
    Map a continuous DCP severity score to an ordinal bin.

    Args:
        score: DCP severity in [0, 1] (1 - mean transmission).
        boundaries: three cut points (b1, b2, b3). Bin 0 is score < b1,
            bin 1 is [b1, b2), bin 2 is [b2, b3), bin 3 is score >= b3.

    Returns:
        Integer bin label 0-3.
    """
    b1, b2, b3 = boundaries
    if score < b1:
        return 0
    elif score < b2:
        return 1
    elif score < b3:
        return 2
    else:
        return 3


BIN_NAMES = {0: "clear", 1: "light", 2: "moderate", 3: "heavy"}


if __name__ == "__main__":
    # Smoke test
    test_scores = [0.05, 0.15, 0.25, 0.38, 0.50]
    print("Binning smoke test:")
    for s in test_scores:
        b = label_severity(s)
        print(f"  severity {s:.2f} -> bin {b} ({BIN_NAMES[b]})")