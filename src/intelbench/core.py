"""Portable protocol definitions and run artifacts."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

GSM8K = "gsm8k-cot"
GPQA = "gpqa-diamond"
AIRLINE = "tau3-airline"
COUNTS = {GSM8K: 1319, GPQA: 198, AIRLINE: 50}
DEFAULTS = {
    GSM8K: dict(temperature=0.0, top_p=1.0, reasoning_effort="max", seed=42, max_tokens=16384, concurrency=4),
    GPQA: dict(temperature=1.0, top_p=0.95, reasoning_effort="max", seed=42, max_tokens=65536, concurrency=3),
    AIRLINE: dict(
        temperature=0.0, top_p=1.0, reasoning_effort="max", max_tokens=8192, concurrency=1,
        simulator_temperature=0.0, simulator_top_p=1.0, simulator_reasoning_effort="low",
        simulator_max_tokens=2048, seed=300, max_steps=200,
    ),
}


def resolve(suites, overrides):
    settings = {suite: DEFAULTS[suite].copy() for suite in suites}
    for override in overrides:
        qualified, separator, value = override.partition("=")
        suite, dot, key = qualified.partition(".")
        if not (separator and dot and suite in settings and key in settings[suite]):
            raise ValueError(f"Unknown setting {qualified!r} for the selected suites")
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            if "reasoning_effort" not in key:
                raise ValueError(f"Expected a JSON value for {qualified}") from None
        if "reasoning_effort" in key:
            valid = value is None or (isinstance(value, str) and bool(value.strip()))
        elif key.endswith("temperature"):
            valid = type(value) in (int, float) and 0 <= value <= 2
        elif key.endswith("top_p"):
            valid = type(value) in (int, float) and 0 < value <= 1
        elif key == "seed":
            valid = type(value) is int and 0 <= value < 2**32
        else:
            valid = type(value) is int and value > 0
        if not valid:
            raise ValueError(f"Invalid value for {qualified}: {value!r}")
        if key.endswith(("temperature", "top_p")):
            value = float(value)
        settings[suite][key] = value
    return settings


def api_base(value):
    url = urlsplit(value)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None or url.fragment or url.query:
        raise ValueError("Use an http(s) API URL without credentials, a query, or a fragment")
    _ = url.port  # Check malformed ports before starting a run.
    return value.rstrip("/")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_fingerprint():
    return fingerprint({path.name: digest(path) for path in Path(__file__).parent.glob("*.py")})


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


@contextmanager
def lock(path):
    with path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another process holds {path}") from None
        yield
