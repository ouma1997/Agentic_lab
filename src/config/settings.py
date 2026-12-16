"""Environment settings. Loads src/utils/.env (untracked; holds API keys) once, on import.

The agent's models are chosen in models.yaml at the repository root (runtime/providers.py).
See .env.example at the repository root for every variable.
"""

import os

from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "utils", ".env"))

DEFAULT_TITLE = os.getenv("DEFAULT_TITLE", "MolAgent")
DEFAULT_DESCRIPTION = os.getenv("DEFAULT_DESCRIPTION", "Agentic Lab's agent for cell and organoid experiments.")
