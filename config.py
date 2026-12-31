import os
from dotenv import load_dotenv

load_dotenv()

# Model routing: fast/cheap for extraction & drafting, reasoning for verification & entailment
FAST_MODEL = os.getenv("FAST_MODEL", "gemini-3.5-flash-lite")
REASONING_MODEL = os.getenv("REASONING_MODEL", "gemini-4-hydrogen")

# Bounded loop guardrails
MAX_ITERATIONS = 3
MAX_GROUNDING_RETRIES = 2