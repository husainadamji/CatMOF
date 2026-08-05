"""Pytest configuration (test-only; does not affect production imports).

Some pipeline modules use legacy bare imports that assume the ``catmof``
directory itself is on sys.path (e.g. sbu_analysis's ``import cluster_extraction``
and ``from data.atomic_data import ...``). Adding that directory here lets those
modules be imported for testing without modifying any source file.
"""

import os
import sys

_CATMOF_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CATMOF_DIR not in sys.path:
    sys.path.insert(0, _CATMOF_DIR)
