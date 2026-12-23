"""Settings, each overridable by an environment variable of the same name with a MINISERVE_ prefix."""
import os

MODEL = os.environ.get("MINISERVE_MODEL", "Qwen/Qwen3-0.6B")
SLOTS = int(os.environ.get("MINISERVE_SLOTS", 16))
MAX_LEN = int(os.environ.get("MINISERVE_MAX_LEN", 1024))
PREFILL_CHUNK = int(os.environ.get("MINISERVE_PREFILL_CHUNK", 256))
QUEUE_LIMIT = int(os.environ.get("MINISERVE_QUEUE_LIMIT", 64))
DTYPE = os.environ.get("MINISERVE_DTYPE", "bfloat16")
PREFIX_CACHE = {"on": True, "off": False}[os.environ.get("MINISERVE_PREFIX_CACHE", "on")]
