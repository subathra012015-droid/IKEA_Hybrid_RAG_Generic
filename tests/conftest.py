from __future__ import annotations

"""
Pytest configuration for the project.

Purpose
-------
The application imports modules using project-root absolute imports:

    from backend.a07_change_detection... import ...

When Pytest starts, the project root is not always guaranteed to be
present in Python's module-search path.

This file ensures that:

    IKEA_Hybrid_RAG_Generic\
        backend\
        config\
        tests\
        main.py

is treated as the project root during testing.

Why conftest.py?
----------------
Pytest automatically discovers and loads files named:

    conftest.py

We therefore configure the Python import path once here instead of
adding path manipulation separately inside every test file.

Important
---------
This is test-environment configuration only.

It does NOT:
    - change production application code
    - hard-code the user's Windows directory
    - modify PYTHONPATH permanently
"""

import sys
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================
#
# This file lives here:
#
#   project_root\
#       tests\
#           conftest.py
#
# Therefore:
#
#   Path(__file__).resolve()
#
# gives:
#
#   ...\tests\conftest.py
#
# .parent gives:
#
#   ...\tests
#
# .parent.parent gives:
#
#   ...\IKEA_Hybrid_RAG_Generic
#
# This remains dynamic and works even if the project folder is moved.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# ADD PROJECT ROOT TO PYTHON IMPORT PATH
# ============================================================
#
# sys.path contains the directories where Python looks for modules.
#
# By adding PROJECT_ROOT, Python can resolve:
#
#   import backend
#
# and:
#
#   from backend.a07_change_detection... import ...
#
# insert(0, ...) puts the local project first in the search order.
# ============================================================

project_root_string = str(PROJECT_ROOT)

if project_root_string not in sys.path:
    sys.path.insert(
        0,
        project_root_string,
    )
