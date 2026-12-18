import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:  # lets the tests run from a checkout without installing the package
    sys.path.insert(0, SRC)
