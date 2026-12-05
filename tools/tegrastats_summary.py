"""Summarize a tegrastats log (Jetson telemetry) as a Markdown table for the HIL report.

python tools/tegrastats_summary.py reports/hil/tegrastats.log >> reports/hil/summary.md
"""

import re
import sys
from statistics import mean

PATTERNS = {
    "GPU load (%)": re.compile(r"GR3D_FREQ (\d+)%"),
    "Board power VDD_IN (W)": re.compile(r"VDD_IN (\d+)mW"),
    "CPU+GPU+CV power (W)": re.compile(r"VDD_CPU_GPU_CV (\d+)mW"),
    "GPU temperature (°C)": re.compile(r"gpu@([\d.]+)C"),
    "RAM used (MB)": re.compile(r"RAM (\d+)/\d+MB"),
}
SCALE = {"Board power VDD_IN (W)": 1e-3, "CPU+GPU+CV power (W)": 1e-3}


def main(path: str) -> int:
    lines = open(path, errors="replace").read().splitlines()
    rows = []
    for name, pattern in PATTERNS.items():
        values = [float(m.group(1)) * SCALE.get(name, 1) for line in lines if (m := pattern.search(line))]
        if values:
            rows.append(f"| {name} | {mean(values):.1f} | {max(values):.1f} |")
    if not rows:
        return 0
    print(f"### Jetson telemetry ({len(lines)} samples, 500 ms)\n")
    print("| Metric | Mean | Max |\n|---|---|---|")
    print("\n".join(rows) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
