"""Smoke test: train, register and predict in a temporary folder."""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def test_train_then_predict(tmp_path):
    for name in ("train.py", "predict.py"):
        shutil.copy(HERE / name, tmp_path / name)
        subprocess.run([sys.executable, name], cwd=tmp_path, check=True)
