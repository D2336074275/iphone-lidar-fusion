#!/usr/bin/env python
"""Entry wrapper: python tools/lifusion_cli.py <command> ...

Lets the tools run straight from a checkout without installing the package.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lifusion.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
