"""Run the website API locally WITHOUT PyTorch (cached claims only), for testing the website's live mode on a machine where
torch cannot load:  python tests/serve_torchfree.py  -> http://127.0.0.1:8010"""
import sys
from pathlib import Path
APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "tests"))
import torchfree      # noqa: E402
torchfree.install()
import uvicorn        # noqa: E402
from api.server import app   # noqa: E402
uvicorn.run(app, host="127.0.0.1", port=8010, log_level="warning")
