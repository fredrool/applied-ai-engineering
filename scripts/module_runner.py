"""Run development commands against a module selected by a file or directory."""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Sequence
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {
    "test": ("python", "-B", "-m", "pytest", "-p", "no:cacheprovider", "-v"),
    "lint": ("ruff", "check", "--no-fix", "--no-cache", "."),
    "format": ("ruff", "format", "."),
    "format-check": ("ruff", "format", "--check", "--no-cache", "."),
    "typecheck": ("pyright",),
}
VALIDATION_ACTIONS = ("test", "lint", "format-check", "typecheck")


def resolve_module(path: Path, repository_root: Path = REPOSITORY_ROOT) -> Path:
    """Find the nearest project enclosing an existing path inside this repository."""
    directory = repository_root.resolve() / "modules"
    resolved_path = path.resolve(strict=True)
    if resolved_path == directory or not resolved_path.is_relative_to(directory):
        raise ValueError(f"Path must be inside a module under {directory}: {resolved_path}")

    candidate = resolved_path if resolved_path.is_dir() else resolved_path.parent
    while candidate != directory:
        project = candidate / "pyproject.toml"
        if project.exists() or project.is_symlink():
            for marker in (project, candidate / "uv.lock"):
                if not marker.is_file() or not marker.resolve().is_relative_to(candidate):
                    raise ValueError(f"Expected a {marker.name} file inside project {candidate}")
            return candidate
        candidate = candidate.parent

    raise ValueError(f"No module project with pyproject.toml and uv.lock found for {resolved_path}")


def run_action(action: str, module_root: Path) -> int:
    """Run an action, stopping validation at the first nonzero exit code."""
    actions = VALIDATION_ACTIONS if action == "validate" else (action,)
    print(f"Module: {module_root}", flush=True)
    for item in actions:
        command = ["uv", "run", "--locked", *COMMANDS[item]]
        print(f"Command: {' '.join(command)}", flush=True)
        result = subprocess.run(command, cwd=module_root, shell=False, check=False)
        if result.returncode:
            return result.returncode
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(*COMMANDS, "validate"),
        help="validate runs test, lint, format-check, and typecheck in order",
    )
    parser.add_argument("path", help="existing file or directory inside a module")
    args = parser.parse_args(argv)
    if not args.path.strip():
        parser.error("supply a file or directory inside a module")

    try:
        module_root = resolve_module(Path(args.path))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    try:
        return run_action(args.action, module_root)
    except OSError as error:
        parser.exit(1, f"{parser.prog}: could not run uv in {module_root}: {error}\n")


if __name__ == "__main__":
    exit_code = main()
    # On POSIX, subprocess uses negative return codes for signal termination.
    raise SystemExit(128 - exit_code if exit_code < 0 else exit_code)
