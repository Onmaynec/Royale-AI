import json
import tempfile
import unittest
from pathlib import Path

from royale_ai.training.load_probe import run_probe, _version


class LoadProbeTests(unittest.TestCase):
    def test_missing_model_exits_and_keeps_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'reports' / 'model_load_diagnostic.json'
            report = run_probe(root / 'missing', root / 'factory.json',
                               seconds=10, stack_after=5, output=output)
            self.assertEqual(report['status'], 'error')
            self.assertFalse(report['timed_out'])
            self.assertEqual(json.loads(output.read_text(encoding='utf-8'))['status'], 'error')
            self.assertIn('Policy folder does not exist',
                          (root / 'reports' / 'model_load_console.txt').read_text(encoding='utf-8'))
            self.assertIn('Traceback',
                          (root / 'reports' / 'model_load_stack.txt').read_text(encoding='utf-8'))

    def test_missing_optional_package_version(self):
        self.assertEqual(_version('nonexistent_royale_ai_package_test_176'), 'not installed')


if __name__ == '__main__':
    unittest.main()
