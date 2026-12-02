"""Run `python <args>` with the project venv, whether or not it is activated.

Standard library only, so any Python 3 can start it. Used by the local
pre-commit hooks (see .pre-commit-config.yaml).
"""

import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
candidates = [
    root / ".venv" / "Scripts" / "python.exe",
    root / ".venv" / "bin" / "python",
]
venv_python = next((p for p in candidates if p.exists()), None)

if venv_python is None:
    sys.exit("Project venv not found. Run 'make install' or '.\\make.ps1 install'.")

sys.exit(subprocess.call([str(venv_python), *sys.argv[1:]]))
