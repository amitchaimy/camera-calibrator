#!/usr/bin/env python3
"""GUI entry point."""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import yaml
from src.app import run_app

if __name__ == "__main__":
    with open("config.yaml", "r") as fh:
        config = yaml.safe_load(fh)
    run_app(config)
