"""Training CLI and single-image selection checks without SDXL weights."""

import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

from train import parse_args, single_reference


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root / "reference.png"
        self.image.touch()
        self.argv = ["--instance_data_dir", str(self.root), "--output_dir", str(self.root / "out")]

    def test_training_defaults(self):
        for role, prompt in (
            ("content", "A <v>"),
            ("style", "An image in the style of <s>"),
        ):
            with self.subTest(role=role):
                args = parse_args(role, self.argv)
                self.assertEqual(args.objective_role, role)
                self.assertEqual(args.instance_prompt, prompt)
                self.assertEqual(args.rank, 64)
                self.assertEqual(args.max_train_steps, 1000)
                self.assertEqual(args.learning_rate, 5e-5)
                if role == "content":
                    self.assertEqual(args.content_gamma, 0.2)
                else:
                    self.assertEqual(args.kde_bins, 400)
                    self.assertEqual(args.kde_sharpness, 20)
                    self.assertEqual(args.kde_eta, 1.0)
                    self.assertEqual(args.lambda_kde, 0.0004)
                    self.assertEqual(args.lambda_reconstruction, 0.0015)

    def test_requires_input_and_output(self):
        for argv in (self.argv[:2], self.argv[2:]):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args("content", argv)

    def test_selects_one_visible_reference(self):
        (self.root / ".preview.jpg").touch()
        (self.root / "notes.txt").touch()
        self.assertEqual(single_reference(self.image).resolve(), self.image.resolve())
        self.assertEqual(single_reference(self.root).resolve(), self.image.resolve())

    def test_rejects_empty_and_multi_image_folders(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError):
            single_reference(empty)
        (self.root / "second.jpg").touch()
        with self.assertRaises(ValueError):
            single_reference(self.root)


if __name__ == "__main__":
    unittest.main()
