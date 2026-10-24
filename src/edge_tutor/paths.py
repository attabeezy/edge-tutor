"""Repository paths shared by EdgeTutor Python modules."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
TEACHER_DATA_DIR = DATA_DIR / "teacher"
PROMPTS_DIR = DATA_DIR / "prompts"
ANDROID_DIR = REPO_ROOT / "android"
LOCAL_DIR = REPO_ROOT / "local"
