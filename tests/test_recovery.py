"""Safe, offline tests: no RoyaleGym/PyTorch dependency needed."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from royale_ai.training.config import TrainingConfig
from royale_ai.training.diagnostics import analyse, latest_checkpoint, validate_checkpoint, write_report, RunError, REQUIRED_CHECKPOINT_FILES
from royale_ai.training.recovery import preflight

ROOT = Path(__file__).resolve().parents[1]


def mock_run(root: Path) -> Path:
    run = root / 'runs' / 'universal_v020'
    cp = run / 'checkpoints' / '000000002000'
    cp.mkdir(parents=True)
    (run / 'checkpoints' / 'index.json').write_text(json.dumps({'entries': [
        {'name': '000000002000', 'iteration': 1, 'cumulative_env_steps': 2000}
    ]}))
    (cp / 'model.bin').write_bytes(b'fake non-executable weights for hash test')
    from hashlib import sha256
    manifest = {'format_version': 1, 'iteration': 1, 'cumulative_env_steps': 2000,
                'cumulative_timesteps': 3000, 'state_digest': '12345',
                'files': {'model.bin': sha256((cp / 'model.bin').read_bytes()).hexdigest()}}
    for name in REQUIRED_CHECKPOINT_FILES:
        file = cp / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b'fixture')
        manifest['files'][name] = sha256(file.read_bytes()).hexdigest()
    (cp / 'manifest.json').write_text(json.dumps(manifest))
    original = TrainingConfig(save_dir=str(run), curated_decks=str(ROOT / 'configs/decks.json'))
    (run / 'experiment.json').write_text(json.dumps({'configuration': vars(original)}))
    (run / 'metrics.jsonl').write_text(json.dumps({
        'run/iteration': 1, 'run/state_digest': '12345', 'run/cumulative_timesteps': 3000,
        'run/cumulative_env_steps': 2000, 'ppo/kl': 0.00000001,
        'policy/forced_noop_frac': 0.91, 'ppo/explained_variance': 0.1}) + '\n')
    (run / 'episodes.jsonl').write_text(json.dumps({'policy_id':'learner',
        'opponent_id':'scripted:noop', 'outcome': 1})+'\n')
    return run


class RecoveryTest(unittest.TestCase):
    def test_new_run_and_explicit_resume(self):
        with tempfile.TemporaryDirectory() as d:
            new_cfg = TrainingConfig(save_dir=str(Path(d) / 'new'))
            self.assertEqual(preflight(new_cfg, resume=False)['mode'], 'new')
            with self.assertRaisesRegex(RunError, 'No full checkpoint'):
                preflight(new_cfg, resume=True)
            run = mock_run(Path(d))
            cfg = replace(new_cfg, save_dir=str(run), timestep_limit=100000)
            with self.assertRaisesRegex(RunError, 'already contains data'):
                preflight(cfg, resume=False)
            info = preflight(cfg, resume=True)
            self.assertEqual(info['previous_timesteps'], 3000)
            self.assertTrue(info['hashes_verified'])
            with self.assertRaisesRegex(RunError, 'CUMULATIVE'):
                preflight(replace(cfg,timestep_limit=2500), resume=True)
            with self.assertRaisesRegex(RunError, 'settings changed'):
                preflight(replace(cfg,n_envs=8), resume=True)
            cp, _ = latest_checkpoint(run)
            (cp/'model.bin').write_bytes(b'corrupt')
            with self.assertRaisesRegex(RunError, 'integrity failed'):
                preflight(cfg,resume=True)

    def test_resume_passes_explicit_flag_to_learner(self):
        import sys
        import types
        from unittest.mock import patch
        from royale_ai.training.run import train
        with tempfile.TemporaryDirectory() as d:
            run = mock_run(Path(d))
            cfg = TrainingConfig(save_dir=str(run), curated_decks=str(ROOT / 'configs/decks.json'), timestep_limit=100000)
            calls = []
            fake = types.ModuleType('royalelearn')
            class FakeLearner:
                def __init__(self, env, **kw):
                    calls.append(('init', kw['resume'], kw['timestep_limit']))
                def learn(self): calls.append(('learn',))
                def save(self, where): calls.append(('save', where))
            fake.Learner = FakeLearner
            fake_torch = types.ModuleType('torch')
            fake_torch.manual_seed = lambda *_: None
            fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
            with patch.dict(sys.modules, {'royalelearn': fake, 'torch': fake_torch}):
                train(cfg, resume=True)
            self.assertEqual(calls[0], ('init', True, 100000))
            self.assertEqual(calls[1], ('learn',))
            self.assertTrue(calls[2][1].endswith('final_model'))

    def test_reports(self):
        with tempfile.TemporaryDirectory() as d:
            run = mock_run(Path(d))
            report = analyse(run, verify_hashes=True)
            self.assertEqual(report['iterations'], 1)
            self.assertEqual(report['episode_outcomes'][0]['win_rate'], 1.0)
            self.assertEqual(report['checkpoint']['cumulative_timesteps'], 3000)
            self.assertTrue(report['checkpoint']['hashes_verified'])
            self.assertTrue(any('PPO KL' in x for x in report['warnings']))
            path = Path(d) / 'report.html'
            write_report(report, path)
            self.assertIn('Training Diagnostics', path.read_text())
            write_report(report, Path(d) / 'report.json')

if __name__ == '__main__':
    unittest.main()
