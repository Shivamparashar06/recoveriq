"""Make the repo root importable so `from src import ...` works under pytest
regardless of the invocation directory."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
