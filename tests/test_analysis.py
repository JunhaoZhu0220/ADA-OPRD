import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
import configs  # noqa: E402
import eval_scores  # noqa: E402
import layer_shares  # noqa: E402
import results_table  # noqa: E402
import run_logs  # noqa: E402
import static_weights  # noqa: E402


def write_eval(out_dir, name, correct):
    import pandas as pd

    path = Path(out_dir) / name / 'logs' / 'validation_log' / name / '0.jsonl'
    path.parent.mkdir(parents=True)
    rows = []
    for (bench, index), hits in correct.items():
        prompt = pd.read_parquet(ROOT / 'oprd/datasets/test_data' / bench / 'test.parquet')['prompt'][index]
        text = f"user\n{prompt[0]['content']}\nassistant\n"
        rows += [json.dumps({'input': text, 'acc': i < hits}) for i in range(16)]
    path.write_text('\n'.join(rows) + '\n')


def write_log(out_dir, run, steps):
    path = Path(out_dir) / run / 'logs' / 'terminal' / f'{run}.log'
    path.parent.mkdir(parents=True)
    path.write_text(''.join(f'2026-11-20 12:00:00 - Step {s}: {metrics}\n' for s, metrics in steps.items()))


class EvalScoreTests(unittest.TestCase):
    def test_every_test_problem_maps_to_its_own_benchmark(self):
        problems = eval_scores._problems()
        self.assertEqual(len(problems), 30 + 30 + 83 + 500)
        for text, bench in problems:
            self.assertEqual(eval_scores.benchmark_of(f'<User>{text}<Assistant>'), bench)
        with self.assertRaises(ValueError):
            eval_scores.benchmark_of('not a problem')

    def test_table_averages_runs_and_reports_the_gap_closed(self):
        benches = ('AIME24', 'AIME25', 'AIMO')
        with tempfile.TemporaryDirectory() as out:
            level = {'oprd-r1distill1.5b-vanilla-val_student': 4, 'oprd-r1distill1.5b-vanilla-val_teacher': 12,
                     'ada-r1distill1.5b-vanilla-uniform-s100-val_step100': 8,
                     'ada-r1distill1.5b-vanilla-eqshare-s100-val_step100': 9,
                     'ada-r1distill1.5b-vanilla-eqshare-s100-seed2-val_step100': 11}
            for name, hits in level.items():
                write_eval(out, name, {(b, i): hits for b in benches for i in range(3)})
            text = results_table.table(Path(out), 'deepseek', 100)
        self.assertIn('| OPRD (uniform) | 50.0 | 50.0 | 50.0 | 50.0 |  | 50% |', text)
        self.assertIn('| Equal shares: static (mean of 2 runs) | 62.5 | 62.5 | 62.5 | 62.5 | +12.5 [+12.5, +12.5] | 75% |', text)
        self.assertNotIn('GradNorm', text)

    def test_bootstrap_rejects_different_problems(self):
        with self.assertRaises(ValueError):
            eval_scores.paired_bootstrap({('AIME24', 'a'): 1.0}, {('AIME24', 'b'): 1.0}, ('AIME24',))

    def test_incomplete_evaluations_are_rejected(self):
        with tempfile.TemporaryDirectory() as out:
            write_eval(out, 'run', {('AIME24', 0): 3})
            path = Path(out) / 'run/logs/validation_log/run/0.jsonl'
            path.write_text('\n'.join(path.read_text().splitlines()[:-1]) + '\n')
            with self.assertRaises(ValueError):
                eval_scores.read_scores(path)

    def test_signed_zero(self):
        self.assertEqual([results_table.signed(x) for x in (-0.04, 0.04, 1.26, -1.26)], ['0.0', '0.0', '+1.3', '-1.3'])

    def test_run_names(self):
        pair = configs.PAIRS['deepseek']
        self.assertEqual(configs.run_name(pair, 'equal'), 'ada-r1distill1.5b-vanilla-equal-s100')
        self.assertEqual(configs.run_name(pair, 'eqshare@2'), 'ada-r1distill1.5b-vanilla-eqshare-s100-seed2')


class RunLogTests(unittest.TestCase):
    def test_metrics_of_every_number_format(self):
        with tempfile.TemporaryDirectory() as out:
            write_log(out, 'run', {1: "{'a/b': 1.5e-05, 'c': np.float64(2.0), 'd': tensor(3)}", 2: "{'c': -1}"})
            self.assertEqual(run_logs.step_metrics(Path(out), 'run'), {1: {'a/b': 1.5e-05, 'c': 2.0, 'd': 3.0}, 2: {'c': -1.0}})

    def test_static_weights_equalize_the_shares(self):
        d = [1.0, 3.0, 8.0]
        step = str({f'rep_layer/d/{i + 1:02d}': x for i, x in enumerate(d)})
        with tempfile.TemporaryDirectory() as out:
            write_log(out, 'run', {s: step for s in range(1, 5)})
            equal = static_weights.static_weights(Path(out), 'run', 4, 'all', 1.0)
            focus = static_weights.static_weights(Path(out), 'run', 4, '2-3', 0.6)
            with self.assertRaises(SystemExit):
                static_weights.static_weights(Path(out), 'run', 5, 'all', 1.0)
        for w, x, share in zip(equal, d, (1 / 3,) * 3):
            self.assertAlmostEqual(w * x, share * 4.0)
        for w, x, share in zip(focus, d, (0.4, 0.3, 0.3)):
            self.assertAlmostEqual(w * x, share * 4.0)

    def test_layer_shares(self):
        step = {'rep_layer/d/01': 1.0, 'rep_layer/d/02': 3.0, 'rep_layer/w/01': 0.5, 'rep_layer/w/02': 0.5}
        self.assertEqual(layer_shares.shares({1: step}, [1]).tolist(), [25.0, 75.0])


if __name__ == '__main__':
    unittest.main()
