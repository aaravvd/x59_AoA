#!/usr/bin/env python3
"""Parse the latest fieldMinMax block and enforce physical startup bounds."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path


log_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
text = log_path.read_text(errors="replace")
blocks = text.split("fieldMinMax fieldExtrema write:")
if len(blocks) < 2:
    raise SystemExit("No fieldExtrema output found")
block = blocks[-1].split("\n\n", 1)[0]
pattern = re.compile(r"\s+(min|max)\(([^)]+)\) = ([^ ]+) in cell ([0-9]+) at location \(([^)]+)\) on processor ([0-9]+)")
values = {}
for bound, field, value, cell, location, processor in pattern.findall(block):
    values.setdefault(field, {})[bound] = {
        "value": float(value),
        "cell": int(cell),
        "location_m": [float(item) for item in location.split()],
        "processor": int(processor),
    }

required = ("p", "T", "rho", "Ma", "nuTilda", "nut")
missing = [field for field in required if field not in values]
reasons = []
if missing:
    reasons.append("missing extrema: " + ", ".join(missing))
for field, bounds in values.items():
    for bound, item in bounds.items():
        if not math.isfinite(item["value"]):
            reasons.append(f"non-finite {bound}({field})")
if values.get("p", {}).get("min", {}).get("value", -1) <= 0:
    reasons.append("non-positive pressure")
if values.get("T", {}).get("min", {}).get("value", -1) <= 100:
    reasons.append("temperature <= 100 K")
if values.get("rho", {}).get("min", {}).get("value", -1) <= 0:
    reasons.append("non-positive density")
if values.get("Ma", {}).get("max", {}).get("value", 99) >= 5:
    reasons.append("Mach >= 5")
if values.get("nuTilda", {}).get("min", {}).get("value", -1) < -1e-12:
    reasons.append("negative nuTilda")
if values.get("nut", {}).get("min", {}).get("value", -1) < -1e-12:
    reasons.append("negative nut")

result = {"status": "pass" if not reasons else "fail", "reasons": reasons, "extrema": values, "source_log": str(log_path)}
output_path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
raise SystemExit(0 if not reasons else 2)
