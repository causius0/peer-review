#!/usr/bin/env python3
"""Launch openrouter_review.py with key <KEY_NAME> from .env swapped in as
OPENROUTER_API_KEY. Keeps secrets out of process args and shell history.

Usage: run_model.py OPENROUTER_API_KEY_3 --model ... (rest passes through)

FREE-MODELS-ONLY GUARD
----------------------
This account holds real credit, and free-model requests cost nothing while the
identical request without the `:free` suffix is billed. So this launcher refuses
any model id that does not end in `:free`, before any network call is made.
It is intentionally fail-closed: an unrecognised argv shape exits non-zero
rather than falling through to a possibly billable run.

Do not add a bypass flag. The point is that no lane can spend by accident.
"""
import os
import sys

from dotenv import load_dotenv


def requested_model(argv):
    """Return the value of --model / --model=... from argv, or None if absent."""
    for i, arg in enumerate(argv):
        if arg == "--model":
            return argv[i + 1] if i + 1 < len(argv) else None
        if arg.startswith("--model="):
            return arg.split("=", 1)[1]
    return None


def main():
    if len(sys.argv) < 3:
        sys.stderr.write("refusing: expected <KEY_NAME> --model <id> [args...]\n")
        return 2

    key_name = sys.argv[1]
    rest = sys.argv[2:]

    model = requested_model(rest)
    if not model:
        sys.stderr.write("refusing: no --model given; cannot verify the model is free\n")
        return 2
    if not model.endswith(":free"):
        sys.stderr.write(
            f"refusing to launch non-free model {model!r}: this benchmark must not spend "
            f"credit. Only `:free` model ids are permitted (e.g. {model}:free).\n"
        )
        return 3

    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    if key_name not in os.environ:
        sys.stderr.write(f"refusing: {key_name} is not set in .env\n")
        return 4
    os.environ["OPENROUTER_API_KEY"] = os.environ[key_name]

    os.execv(
        sys.executable,
        [sys.executable, "openrouter_review.py"] + rest,
    )


if __name__ == "__main__":
    sys.exit(main())
