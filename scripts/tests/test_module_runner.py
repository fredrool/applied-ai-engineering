import io
import subprocess
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, patch

from scripts import module_runner


class ModuleResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repository = Path(temporary.name).resolve()
        self.module = self.repository / "modules" / "sample module"
        self.module.mkdir(parents=True)
        (self.module / "pyproject.toml").touch()
        (self.module / "uv.lock").touch()

    def test_resolves_file_and_directory_paths(self) -> None:
        source = self.module / "src" / "package"
        source.mkdir(parents=True)
        file = source / "example.py"
        file.touch()
        with chdir(self.repository):
            for path in (self.module, source, file, file.relative_to(self.repository)):
                with self.subTest(path=path):
                    self.assertEqual(
                        module_runner.resolve_module(path, self.repository), self.module
                    )

    def test_rejects_project_outside_modules_and_modules_directory_itself(self) -> None:
        (self.repository / "pyproject.toml").touch()
        (self.repository / "uv.lock").touch()
        for path in (self.repository, self.module.parent):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "inside a module"):
                    module_runner.resolve_module(path, self.repository)

    def test_requires_both_project_files(self) -> None:
        for filename in ("pyproject.toml", "uv.lock"):
            with self.subTest(filename=filename):
                marker = self.module / filename
                marker.unlink()
                with self.assertRaisesRegex(ValueError, filename.replace(".", r"\.")):
                    module_runner.resolve_module(self.module, self.repository)
                marker.touch()

    def test_nested_project_does_not_fall_back_to_parent(self) -> None:
        nested = self.module / "nested"
        nested.mkdir()
        (nested / "pyproject.toml").touch()
        with self.assertRaisesRegex(ValueError, r"uv\.lock"):
            module_runner.resolve_module(nested, self.repository)
        (nested / "uv.lock").touch()
        self.assertEqual(module_runner.resolve_module(nested, self.repository), nested)

    def test_missing_path_fails_even_inside_a_valid_module(self) -> None:
        with self.assertRaises(FileNotFoundError):
            module_runner.resolve_module(self.module / "missing.py", self.repository)

    def test_symlink_to_project_outside_modules_is_rejected(self) -> None:
        outside = self.repository / "outside"
        outside.mkdir()
        (outside / "pyproject.toml").touch()
        (outside / "uv.lock").touch()
        link = self.module.parent / "linked module"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"cannot create directory symlink: {error}")
        with self.assertRaisesRegex(ValueError, "inside a module"):
            module_runner.resolve_module(link, self.repository)


class ActionDispatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = Path("sample module").resolve()
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.run_process = Mock(return_value=subprocess.CompletedProcess([], 0))
        self.enterContext(patch.object(module_runner.subprocess, "run", self.run_process))

    def test_single_actions_pass_explicit_arguments_and_report_command(self) -> None:
        commands = {
            "test": ["python", "-B", "-m", "pytest", "-p", "no:cacheprovider", "-v"],
            "lint": ["ruff", "check", "--no-fix", "--no-cache", "."],
            "format": ["ruff", "format", "."],
            "format-check": ["ruff", "format", "--check", "--no-cache", "."],
            "typecheck": ["pyright"],
        }
        for action, arguments in commands.items():
            with self.subTest(action=action):
                self.run_process.reset_mock()
                command = ["uv", "run", "--locked", *arguments]
                self.assertEqual(module_runner.run_action(action, self.module), 0)
                self.run_process.assert_called_once_with(
                    command, cwd=self.module, shell=False, check=False
                )
                self.assertIn(f"Module: {self.module}", self.output.getvalue())
                self.assertIn(f"Command: {' '.join(command)}", self.output.getvalue())

    def test_validate_runs_only_checks_in_order(self) -> None:
        self.assertEqual(module_runner.run_action("validate", self.module), 0)
        self.assertEqual(
            [invocation.args[0][3:5] for invocation in self.run_process.call_args_list],
            [["python", "-B"], ["ruff", "check"], ["ruff", "format"], ["pyright"]],
        )
        self.assertIn("--check", self.run_process.call_args_list[2].args[0])

    def test_validate_stops_on_first_failure_and_preserves_status(self) -> None:
        self.run_process.side_effect = (
            subprocess.CompletedProcess([], 0),
            subprocess.CompletedProcess([], 7),
        )
        self.assertEqual(module_runner.run_action("validate", self.module), 7)
        self.assertEqual(self.run_process.call_count, 2)

    def test_main_returns_status_from_selected_module(self) -> None:
        self.run_process.return_value = subprocess.CompletedProcess([], 5)
        with patch.object(module_runner, "resolve_module", return_value=self.module) as resolve:
            self.assertEqual(module_runner.main(["typecheck", "relative/path"]), 5)
        resolve.assert_called_once_with(Path("relative/path"))
        self.assertEqual(
            self.run_process.call_args,
            call(["uv", "run", "--locked", "pyright"], cwd=self.module, shell=False, check=False),
        )

    def test_main_rejects_empty_path_without_running_uv(self) -> None:
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as raised:
            module_runner.main(["test", ""])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("supply a file or directory inside a module", error.getvalue())
        self.run_process.assert_not_called()
