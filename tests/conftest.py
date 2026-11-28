"""The author's personal hand recording (tests/data/user_recording.jsonl) is not part of the
public repository; tests that replay it are skipped when it is absent."""
from pathlib import Path

import pytest

REC = Path(__file__).parent / "data" / "user_recording.jsonl"
collect_ignore = [] if REC.exists() else ["test_recording.py"]


def pytest_collection_modifyitems(items):
    if REC.exists():
        return
    skip = pytest.mark.skip(reason="personal recording not included in the repository")
    for it in items:
        if it.name in ("test_users_own_recording_after_training",
                       "test_users_real_swipes_and_flicks_survive_the_personal_model"):
            it.add_marker(skip)
