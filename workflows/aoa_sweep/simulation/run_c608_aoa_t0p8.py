#!/usr/bin/env python3
"""Run missing C608 geometric-pitch cases to the legacy 0.8 s endpoint.

The module name retains ``aoa`` for compatibility with the established
workflow; its target values represent absolute geometric pitch.
"""

from __future__ import annotations

import run_c608_aoa as controller


# Apply the shorter endpoint before the controller constructs its configuration
# fingerprint or stages any case.
controller.END_TIME_S = 0.8
controller.DIAGNOSTIC_TIMES_S = (0.60, 0.65, 0.70, 0.75, 0.80)


if __name__ == "__main__":
    controller.main()
