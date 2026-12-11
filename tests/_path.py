import os
import sys

ENGINE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "engine"))
if ENGINE not in sys.path:
    sys.path.insert(0, ENGINE)
