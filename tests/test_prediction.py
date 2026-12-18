import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from web_gui import run_prediction


class RunPredictionTests(unittest.TestCase):
    def test_runs_classifier_and_returns_prediction(self):
        completed = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="Prediction: Python\n\nPython 90%\n", stderr=""
        )
        with patch("web_gui.subprocess.run", return_value=completed) as run:
            result = run_prediction(Path("classifier"), Path("model.txt"), "question")

        self.assertEqual(result, "Prediction: Python\n\nPython 90%")
        self.assertEqual(
            run.call_args.args[0],
            ["classifier", "predict", "model.txt", "question"],
        )

    def test_reports_classifier_errors(self):
        completed = subprocess.CompletedProcess(
            args=[], returncode=1, stdout="", stderr="Error: model not found\n"
        )
        with patch("web_gui.subprocess.run", return_value=completed):
            with self.assertRaisesRegex(RuntimeError, "Error: model not found"):
                run_prediction(Path("classifier"), Path("model.txt"), "question")

    def test_rejects_empty_question(self):
        with patch("web_gui.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "Enter a question"):
                run_prediction(Path("classifier"), Path("model.txt"), "  \n")
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
