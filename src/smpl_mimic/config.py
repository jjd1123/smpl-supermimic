"""Central repository paths and environment overrides for SMPL-SuperMimic."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"
SMPL_MJCF_PATH = ASSETS_DIR / "mjcf" / "smpl_humanoid.xml"

ROOT = Path(os.environ.get("SMPL_MIMIC_ROOT", PACKAGE_DIR.parents[1]))
DATA_DIR = Path(os.environ.get("SMPL_MIMIC_DATA", ROOT / "data"))
AMASS_SMPL_DIR = DATA_DIR / "amass_smpl"
RESULTS_DIR = Path(os.environ.get("SMPL_MIMIC_RESULTS", ROOT / "results"))
THIRD_PARTY_DIR = ROOT / "third_party"

THIRD_PARTY_SUPERMIMIC = THIRD_PARTY_DIR / "supermimic"
THIRD_PARTY_MJLAB = THIRD_PARTY_DIR / "mjlab_research"
