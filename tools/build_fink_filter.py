"""Regenerate fink_filter/filter_odd_sso/utils.py from the oddrocks source.

Run from the repo root after changing photometry/orbits/cutouts/activity:
    python tools/build_fink_filter.py
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = '''# Copyright 2026 AstroLab Software
# Author: Taj Sarin (Tempus Innovation Corp.)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Helpers for filter_odd_sso: orbit oddity rules, activity tests, PSF-subtracted cutout analysis.

Generated from the oddrocks package (photometry.py, orbits.py, cutouts.py, activity.py)
so that the filter is self-contained inside fink-filters.
"""

import io
import re

import numpy as np
import pandas as pd
'''

parts = []
for name in ["photometry", "orbits", "cutouts", "activity"]:
    src = (ROOT / "oddrocks" / f"{name}.py").read_text()
    if src.startswith('"""'):
        src = src.split('"""', 2)[2]
    src = re.sub(r"^(import|from) [^\n]+\n", "", src, flags=re.M)
    parts.append(f"\n# ---- from oddrocks/{name}.py ----\n{src.strip()}\n")

out = ROOT / "fink_filter" / "filter_odd_sso" / "utils.py"
out.write_text(HEADER + "\n".join(parts))
print(f"wrote {out}")
