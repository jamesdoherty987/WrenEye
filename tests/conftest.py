import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_sessionfinish():
    """Pages asked for in tests start the app's own session. Left running, it can crash Python as it exits."""
    if api := sys.modules.get("scorejury.web_api"):
        api.SESSION.shutdown()
