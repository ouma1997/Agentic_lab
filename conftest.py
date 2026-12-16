"""
Pytest configuration: put src/ on sys.path, and keep test data out of the repo.

The app puts src/ on the path itself, so modules import each other flat:
"from molagent import ...", not "from src.molagent import ...". Tests need the
same view of the tree.

The app writes output/, protocols/, saved_chats/ and src/memory/databases/ under
utils.session_artifacts.data_root(). Some of those paths are module constants
computed at import, so AGENTIC_LAB_DATA_ROOT is set here, before any src module
is imported, to a temporary directory removed when the session ends.
"""

import os
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_TEST_DATA = tempfile.TemporaryDirectory(prefix="agentic_lab_test_data_")
os.environ["AGENTIC_LAB_DATA_ROOT"] = _TEST_DATA.name


def pytest_sessionfinish(session, exitstatus):
    _TEST_DATA.cleanup()
