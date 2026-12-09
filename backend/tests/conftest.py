import os
import sys

# Make `import posture_engine` / `import main` work when pytest runs from the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
