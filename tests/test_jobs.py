import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / 'jobs'
PAIRS = {'deepseek': 28, 'llama3b': 28, 'qwen3_4b': 36}
LAYER_KEYS = ('OPRD_METHOD', 'REP_LAYER_WEIGHTING', 'REP_LAYER_RANGE', 'REP_LAYER_RANGE_SHARE', 'REP_LAYER_WEIGHTS',
              'REP_DISTILLATION_LAYERS', 'REP_GAP_CLIP', 'REP_GAP_CAP', 'REP_CURRICULUM_END_TILT')


def clean_env(**extra):
    keep = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'USER', 'TMPDIR', 'LANG')}
    return {**keep, 'ADA_ENV_LOCAL_FILE': '/dev/null', 'HF_HOME': '/hf', **extra}


def resolve(pair, method, **extra):
    script = ('source ./env.sh; source "pairs/$1.sh"; source ./methods.sh; set_method "$2"; '
              'env -0')
    run = subprocess.run(['bash', '-euc', script, 'resolve', pair, method], cwd=JOBS, env=clean_env(**extra),
                         capture_output=True, check=True)
    return dict(item.split('=', 1) for item in run.stdout.decode().split('\0') if item)


def weights_of(env):
    return [float(x) for x in env['REP_LAYER_WEIGHTS'].strip('[]').split(',')]


def patched_source(directory):
    jobs = Path(directory) / 'jobs with spaces'
    jobs.mkdir()
    shutil.copyfile(JOBS / 'prepare_oprd_src.sh', jobs / 'prepare_oprd_src.sh')
    (jobs / 'private_ray.sh').write_text('private_ray_start() { :; }\n')
    src = Path(directory) / 'oprd_src'
    script = 'python() { "$PYTHON" "$@"; }; source "$1"; prepare_oprd_src "$2"'
    run = subprocess.run(['bash', '-euo', 'pipefail', '-c', script, 'prepare', str(jobs / 'prepare_oprd_src.sh'), str(src)],
                         env=clean_env(ADA_ROOT=str(ROOT), UPSTREAM=str(ROOT / 'oprd'), OPRD_COMMIT='a63236c',
                                       PYTHON=sys.executable), text=True, capture_output=True)
    return src, jobs, run


class MethodTests(unittest.TestCase):
    def test_every_method_resolves_for_the_deepseek_pair(self):
        methods = subprocess.run(['bash', '-c', 'source ./methods.sh; echo $METHODS'], cwd=JOBS, text=True,
                                 capture_output=True, check=True).stdout.split()
        self.assertEqual(len(methods), 22)
        for method in methods:
            env = resolve('deepseek', method)
            self.assertEqual(env['TOTAL_TRAINING_STEPS'], '10' if method.startswith('timing_') else '100', method)

    def test_dynamic_rules(self):
        self.assertEqual(resolve('deepseek', 'equal')['REP_LAYER_WEIGHTING'], 'equal')
        gap = resolve('deepseek', 'gap_robust')
        self.assertEqual((gap['REP_LAYER_WEIGHTING'], gap['REP_GAP_CLIP'], gap['REP_GAP_CAP']), ('gap', '3.0', '1.5'))
        self.assertEqual(resolve('deepseek', 'curriculum')['REP_CURRICULUM_END_TILT'], '2.0')
        self.assertEqual(resolve('deepseek', 'curriculum_rev')['REP_CURRICULUM_END_TILT'], '-2.0')
        for method in ('uncertainty', 'dwa', 'gradnorm', 'outcome'):
            self.assertEqual(resolve('deepseek', method)['REP_LAYER_WEIGHTING'], method)

    def test_self_distillation_uses_the_student_as_teacher_with_the_answer(self):
        env = resolve('deepseek', 'opsd')
        self.assertEqual((env['OPRD_METHOD'], env['SELF_DISTILL'], env['ADA_TEACHER_HINT']), ('opd', '1', 'answer'))
        for method in ('opd', 'uniform', 'equal'):
            other = resolve('deepseek', method, SELF_DISTILL='1', ADA_TEACHER_HINT='answer')
            self.assertNotIn('SELF_DISTILL', other)
            self.assertNotIn('ADA_TEACHER_HINT', other)

    def test_layer_subsets(self):
        for method, layers in (('last28', '28-28'), ('deep20_28', '20-28'), ('mid11_19', '11-19'), ('shallow1_10', '1-10')):
            env = resolve('deepseek', method)
            self.assertEqual((env['REP_LAYER_RANGE'], env['REP_LAYER_WEIGHTING']), (layers, 'uniform'))
        weights = weights_of(resolve('deepseek', 'every4'))
        self.assertEqual([i + 1 for i, w in enumerate(weights) if w], [4, 8, 12, 16, 20, 24, 28])
        self.assertAlmostEqual(sum(weights), 1.0)

    def test_static_focus_weights_move_the_equal_shares_to_60_percent(self):
        equal = weights_of(resolve('deepseek', 'eqshare'))
        self.assertEqual(len(equal), 28)
        for lo, hi in ((1, 10), (11, 19), (20, 28)):
            focus, inside = weights_of(resolve('deepseek', f'focus{lo}_{hi}')), hi - lo + 1
            for layer, (f, e) in enumerate(zip(focus, equal), start=1):
                share = 0.6 / inside if lo <= layer <= hi else 0.4 / (28 - inside)
                self.assertLess(abs(f / e / (28 * share) - 1), 2e-3)

    def test_methods_reset_stray_layer_options(self):
        stray = dict(REP_LAYER_WEIGHTS='[1]', REP_LAYER_RANGE='1-2', REP_GAP_CAP='9', REP_DISTILLATION_LAYERS='1-2')
        clean, reset = resolve('deepseek', 'uniform'), resolve('deepseek', 'uniform', **stray)
        self.assertEqual({k: clean.get(k) for k in LAYER_KEYS}, {k: reset.get(k) for k in LAYER_KEYS})

    def test_28_layer_methods_are_rejected_for_36_layers(self):
        for method in ('last28', 'every4', 'eqshare', 'timing_deep20_28'):
            with self.assertRaises(subprocess.CalledProcessError):
                resolve('qwen3_4b', method)


class PairTests(unittest.TestCase):
    def test_recipes(self):
        deepseek, llama, qwen = (resolve(pair, 'uniform') for pair in PAIRS)
        self.assertEqual((deepseek['MINI_BATCH_SIZE'], deepseek.get('DATA_SEED')), ('8', None))
        for env in (llama, qwen):
            self.assertEqual((env['MINI_BATCH_SIZE'], env['DATA_SEED'], env['ROLLOUT_SEED']), ('32', '42', '42'))
            self.assertEqual((env['REP_TEACHER_STASH'], env['ACTOR_DYNAMIC_BSZ']), ('1', 'False'))
        for env in (deepseek, llama, qwen):
            self.assertEqual((env['TRAIN_SET'], env['TEST_FREQ'], env['EVAL_CKPT_EVERY']), ('dapo_no_test', '-1', '10'))
        self.assertIn('MATH-500', llama['TEST_FILE'])
        self.assertNotIn('MATH-500', qwen['TEST_FILE'])

    def test_exported_values_win(self):
        env = resolve('llama3b', 'uniform', MINI_BATCH_SIZE='4', TOTAL_TRAINING_STEPS='3', LLAMA_STUDENT_MODEL_PATH='/m/s')
        self.assertEqual((env['MINI_BATCH_SIZE'], env['TOTAL_TRAINING_STEPS'], env['STUDENT_MODEL_PATH']), ('4', '3', '/m/s'))

    def test_vllm_share_is_not_reduced_in_a_deepseek_evaluation(self):
        self.assertEqual(resolve('deepseek', 'uniform')['ROLLOUT_GPU_MEM'], '0.5')
        self.assertNotIn('ROLLOUT_GPU_MEM', resolve('deepseek', 'uniform', EVAL_CKPT_STEP='10'))


class SubmitTests(unittest.TestCase):
    def submit(self, *args, **env):
        return subprocess.run(['bash', str(JOBS / 'submit.sh'), *args], text=True, capture_output=True,
                              env=clean_env(DRY_RUN='1', **env))

    def test_run_names(self):
        out = self.submit('deepseek', 'baselines', 'equal', 'timing_uniform', '--', '--mem=300G').stdout.splitlines()
        self.assertEqual(len(out), 3)
        self.assertIn('BASELINES_ONLY=1 sbatch --export=ALL --job-name=oprd-r1distill1.5b-vanilla --mem=300G', out[0])
        self.assertIn('METHOD=equal sbatch --export=ALL --job-name=ada-r1distill1.5b-vanilla-equal-s100 ', out[1])
        self.assertIn('--job-name=ada-r1distill1.5b-vanilla-timing_uniform ', out[2])
        self.assertIn('eqshare-s100-seed2', self.submit('deepseek', 'eqshare', DATA_SEED='2').stdout)
        self.assertIn('--job-name=ada-qwen3-4b-equal-s100', self.submit('qwen3_4b', 'equal').stdout)

    def test_bad_arguments_submit_nothing(self):
        for args in (('deepseek', 'nope'), ('mistral', 'equal'), ('qwen3_4b', 'eqshare'), ('large_pair', 'equal'), ()):
            run = self.submit(*args)
            self.assertEqual((run.returncode, 'sbatch --export' in run.stdout), (2, False), args)

    def test_a_finished_run_stops_at_once(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'runA').mkdir()
            (Path(directory) / 'runA' / '.training_finished').touch()
            run = subprocess.run(['bash', str(JOBS / 'train.slurm')], text=True, capture_output=True,
                                 env=clean_env(OUT_DIR=directory, SLURM_JOB_NAME='runA', SLURM_JOB_ID='1',
                                               SLURM_SUBMIT_DIR=str(JOBS)))
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn('finished training already', run.stdout)


class PatchedSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='oprd source ')
        cls.src, cls.jobs, cls.prepared = patched_source(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def launcher_args(self, pair, method, *overrides):
        launcher = Path(self.tmp.name) / 'capture.sh'
        launcher.write_text((self.src / 'on_policy_distillation.sh').read_text()
                            .replace('exec python3 -m verl.trainer.main_ppo', 'python3 -m verl.trainer.main_ppo'))
        script = ('python3() { printf "%s\\n" "$@"; }; sleep() { :; }; export -f python3 sleep; bash "$@"')
        env = {**resolve(pair, method), 'ACTOR_MODEL_PATH': '/m/student', 'REWARD_MODEL_PATH': '/m/teacher',
               'PROJECT_PATH': '/out', 'CKPT_PATH': '/out/ckpt', 'EXPERIMENT_NAME': 'run', 'IS_PLOT': 'False',
               'SLURM_JOB_ID': '1', 'N_GPUS_PER_NODE': '1', 'USE_REP_DISTILLATION': 'True',
               'REP_DISTILLATION_ONLY': 'True', 'LOG_PROB_TOP_K': '0', 'REP_DISTILLATION_POSITIONS': 'last_k',
               'REP_DISTILLATION_LAST_K': '2000'}
        run = subprocess.run(['bash', '-euc', script, 'launch', str(launcher), *overrides], env=env, text=True,
                             capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        return run.stdout.splitlines()

    def test_preparation_succeeds_and_uses_the_private_ray_cluster(self):
        self.assertEqual(self.prepared.returncode, 0, (self.prepared.stdout + self.prepared.stderr)[-3000:])
        self.assertIn('MANIFEST.sha256 verified', self.prepared.stdout)
        launcher = (self.src / 'on_policy_distillation.sh').read_text()
        self.assertIn(f'source "{self.jobs.resolve()}/private_ray.sh"', launcher)
        self.assertNotIn('\nray start', launcher)
        self.assertNotIn('\nray stop', launcher)

    def test_recipe_reaches_the_trainer(self):
        args = self.launcher_args('llama3b', 'equal', 'data.seed=42')
        for wanted in ('trainer.n_gpus_per_node=1', 'trainer.total_training_steps=100', 'trainer.test_freq=-1',
                       'trainer.save_freq=10', 'data.train_batch_size=32', 'data.seed=42',
                       'actor_rollout_ref.rollout.n=2', '+actor_rollout_ref.rollout.seed=42',
                       'actor_rollout_ref.actor.optim.lr=1e-5', 'actor_rollout_ref.rollout.val_kwargs.n=16',
                       'actor_rollout_ref.actor.ppo_max_token_len_per_gpu=18432',
                       'reward_model.forward_max_token_len_per_gpu=18432',
                       '+actor_rollout_ref.actor.rep_layer_weighting=equal',
                       '+actor_rollout_ref.actor.rep_distillation_last_k=2000'):
            self.assertIn(wanted, args)

    def test_method_options_reach_the_actor(self):
        prefix = '+actor_rollout_ref.actor.'
        for method, wanted in (('gap_robust', ('rep_gap_clip=3.0', 'rep_gap_cap=1.5')),
                               ('curriculum_rev', ('rep_curriculum_end_tilt=-2.0',)),
                               ('deep20_28', ('rep_layer_range=20-28', 'rep_layer_weighting=uniform')),
                               ('timing_deep20_28', ('rep_distillation_layers=20-28',))):
            args = self.launcher_args('deepseek', method)
            for option in wanted:
                self.assertIn(prefix + option, args, method)
        weights = resolve('deepseek', 'eqshare')['REP_LAYER_WEIGHTS']
        self.assertIn(f'{prefix}rep_layer_weights={weights}', self.launcher_args('deepseek', 'eqshare'))

    def test_a_modified_upstream_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            upstream = Path(directory) / 'oprd'
            shutil.copytree(ROOT / 'oprd', upstream, ignore=shutil.ignore_patterns('__pycache__'))
            with (upstream / 'rep_distillation.sh').open('a') as f:
                f.write('# changed\n')
            script = 'source "$1"; check_upstream'
            run = subprocess.run(['bash', '-c', script, 'check', str(JOBS / 'prepare_oprd_src.sh')], text=True,
                                 capture_output=True, env=clean_env(UPSTREAM=str(upstream), OPRD_COMMIT='a63236c'))
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('differs from its MANIFEST', run.stderr)


if __name__ == '__main__':
    unittest.main()
