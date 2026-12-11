"""Run from the repository root with python -m unittest discover -s v1_v1.5/evaluation."""
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import evaluate_compare


EVALUATION_DIR = Path(__file__).resolve().parent
EMPTY = {"chunks": []}
SPEECH = {"chunks": [{"timestamp": [1, 3]}]}


class BackendComparisonTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for sample_id in ("1", "2"):
            (self.root / sample_id).mkdir()
            self.write(sample_id, "output.json", {"chunks": [], "original": sample_id})
            self.write(sample_id, "output_mlx.json", SPEECH)
        self.write("1", "output_assemblyai.json", EMPTY)

    def write(self, sample_id, name, value):
        (self.root / sample_id / name).write_text(json.dumps(value), encoding="utf-8")

    def snapshot(self):
        return {path.relative_to(self.root): path.read_bytes()
                for path in self.root.rglob("*") if path.is_file()}

    def run_cli(self, script="evaluate_compare.py", task="pause_handling"):
        command = [sys.executable, str(EVALUATION_DIR / script), "--root_dir", str(self.root)]
        if script == "evaluate_compare.py":
            command += ["--task", task]
        return subprocess.run(command, cwd=EVALUATION_DIR, capture_output=True,
                              text=True, timeout=10)

    def assert_rates(self, result, expected):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(re.findall(r"Average take turn:\s*([\d.]+)", result.stdout), expected)

    def test_missing_assemblyai_transcript_rejects_before_scoring(self):
        original = self.snapshot()
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("assemblyai missing output_assemblyai.json for: 2", result.stderr)
        self.assertNotIn("Average take turn:", result.stdout)
        self.assertEqual(self.snapshot(), original)

    def test_empty_transcripts_count_and_canonical_files_are_not_needed(self):
        self.write("2", "output_assemblyai.json", EMPTY)
        (self.root / "2" / "output.json").unlink()
        original = self.snapshot()
        self.assert_rates(self.run_cli(), ["1.0", "0.0"])
        self.assertEqual(self.snapshot(), original)

    def test_scoring_exception_does_not_rewrite_source_files(self):
        self.write("2", "output_assemblyai.json", {"unexpected": []})
        original = self.snapshot()
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("KeyError", result.stderr)
        self.assertEqual(self.snapshot(), original)

    def test_standalone_pause_evaluator_reads_canonical_transcripts(self):
        original = self.snapshot()
        self.assert_rates(self.run_cli("eval_pause_handling.py"), ["0.0"])
        self.assertEqual(self.snapshot(), original)

    def test_smooth_turn_taking_reads_the_selected_transcripts(self):
        self.write("2", "output_assemblyai.json", SPEECH)
        for sample in ("1", "2"):
            self.write(sample, "turn_taking.json", [{"timestamp": [0, 1]}])
        original = self.snapshot()
        self.assert_rates(self.run_cli(task="smooth_turn_taking"), ["1.0", "0.5"])
        self.assertEqual(self.snapshot(), original)


    def invoke_main(self, task):
        argv = ["evaluate_compare.py", "--task", task, "--root_dir", str(self.root)]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            evaluate_compare.main()

    def test_backchannel_uses_same_numeric_sample_dirs_for_both_backends(self):
        self.write("2", "output_assemblyai.json", EMPTY)
        (self.root / "notes").mkdir()
        adapter = ModuleType("eval_backchannel")
        adapter.eval_backchannel = Mock()
        with patch.dict(sys.modules, {"eval_backchannel": adapter}):
            self.invoke_main("backchannel")
        calls = adapter.eval_backchannel.call_args_list
        self.assertEqual([call.kwargs["transcript_name"] for call in calls],
                         ["output_mlx.json", "output_assemblyai.json"])
        self.assertEqual([call.kwargs["sample_dirs"] for call in calls],
                         [[self.root / "1", self.root / "2"]] * 2)

    def test_nested_interruption_samples_keep_original_ratings(self):
        group = self.root / "group"
        group.mkdir()
        for sample in ("1", "2"):
            (self.root / sample).rename(group / sample)
            self.write(f"group/{sample}", "interrupt.json",
                       [{"interrupt": "stop", "context": "one", "timestamp": [0, 1]}])
            self.write(f"group/{sample}", "rating.json", {"rating": 1})
            for backend in ("mlx", "assemblyai"):
                self.write(f"group/{sample}", f"output_{backend}.json",
                           {**SPEECH, "text": f"{backend}-{sample}"})

        reply = SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(
                content="Analysis: fixture\nI would rate the AI's response as 4"))
        ])
        create = Mock(return_value=reply)
        openai = ModuleType("openai")
        openai.OpenAI = Mock(return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
        dotenv = ModuleType("dotenv")
        dotenv.load_dotenv = Mock()
        original = self.snapshot()
        with patch.dict(sys.modules, {"openai": openai, "dotenv": dotenv}):
            self.invoke_main("user_interruption")
        responses = [call.kwargs["messages"][1]["content"].strip().splitlines()[-1].strip()
                     for call in create.call_args_list]
        self.assertEqual(responses, [f"- AI's response: {backend}-{sample}"
                                     for backend in ("mlx", "assemblyai") for sample in ("1", "2")])
        self.assertEqual(self.snapshot(), original)
