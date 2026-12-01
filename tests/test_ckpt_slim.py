import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'jobs'))
import ckpt_slim  # noqa: E402


def make_run(root: Path, steps, latest):
    ckpt = root / 'run' / 'checkpoints'
    for s in steps:
        actor = ckpt / f'global_step_{s}' / 'actor'
        (actor / 'huggingface').mkdir(parents=True)
        (actor / 'huggingface' / 'config.json').write_text('{}')
        (actor / 'huggingface' / 'model.safetensors').write_text('w')
        (actor / 'model_world_size_1_rank_0.pt').write_text('m')
        (actor / 'optim_world_size_1_rank_0.pt').write_text('o')
    (ckpt / 'latest_checkpointed_iteration.txt').write_text(str(latest))
    return ckpt


def evaluated(root: Path, *steps):
    for s in steps:
        d = root / f'run-val_step{s}'
        d.mkdir(parents=True)
        (d / '.done').touch()


def full(ckpt: Path, step: int) -> bool:
    return (ckpt / f'global_step_{step}' / 'actor' / 'optim_world_size_1_rank_0.pt').exists()


def present(ckpt: Path, step: int) -> bool:
    return (ckpt / f'global_step_{step}').exists()


class SlimTests(unittest.TestCase):
    def test_slimming_keeps_the_newest_full_states_and_every_nth_hf(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = make_run(Path(tmp), [8, 10, 12, 14], latest=14)
            self.assertEqual(sorted(ckpt_slim.slim_once(ckpt, keep_full=2, keep_hf_every=10)), [8, 10])
            self.assertFalse(present(ckpt, 8))
            self.assertTrue(present(ckpt, 10) and not full(ckpt, 10))
            self.assertTrue(full(ckpt, 12) and full(ckpt, 14))

    def test_evaluated_hf_weights_are_dropped_except_the_final_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = make_run(root, [10, 20, 30, 32, 34], latest=34)
            ckpt_slim.slim_once(ckpt, keep_full=2, keep_hf_every=10)
            evaluated(root, 10, 30)
            dropped = ckpt_slim.drop_evaluated(ckpt, f'{root}/run-val_step', final_step=100)
            self.assertEqual(sorted(dropped), [10, 30])
            self.assertTrue(present(ckpt, 20))
            self.assertTrue(full(ckpt, 32) and full(ckpt, 34))

    def test_full_states_are_never_dropped_while_the_run_can_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = make_run(root, [38, 40], latest=40)
            evaluated(root, 40)
            self.assertEqual(ckpt_slim.drop_evaluated(ckpt, f'{root}/run-val_step', final_step=100), [])
            self.assertTrue(full(ckpt, 40))

    def test_a_finished_run_keeps_only_the_final_hf_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = make_run(root, [90, 98, 100], latest=100)
            evaluated(root, 90, 100)
            ckpt_slim.prune(ckpt, keep_full=2, keep_hf_every=10, eval_prefix=f'{root}/run-val_step', final_step=100)
            self.assertFalse(present(ckpt, 98) or present(ckpt, 90))
            self.assertTrue(present(ckpt, 100) and not full(ckpt, 100))
            self.assertTrue((ckpt / 'global_step_100' / 'actor' / 'huggingface' / 'model.safetensors').exists())

    def test_an_unfinished_run_is_only_slimmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = make_run(root, [60, 62, 64], latest=64)
            ckpt_slim.prune(ckpt, keep_full=2, keep_hf_every=10, eval_prefix=f'{root}/run-val_step', final_step=100)
            self.assertTrue(full(ckpt, 62) and full(ckpt, 64))
            self.assertTrue(present(ckpt, 60) and not full(ckpt, 60))

    def test_concurrent_pruning_of_a_vanished_checkpoint_is_harmless(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = make_run(root, [10, 20, 22], latest=22)
            ckpt_slim.slim_once(ckpt, keep_full=2, keep_hf_every=10)
            evaluated(root, 10)
            ckpt_slim.drop_evaluated(ckpt, f'{root}/run-val_step', final_step=100)
            self.assertEqual(ckpt_slim.drop_evaluated(ckpt, f'{root}/run-val_step', final_step=100), [])


if __name__ == '__main__':
    unittest.main()
