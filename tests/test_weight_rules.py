import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

PATCHES = Path(__file__).resolve().parents[1] / 'layer_weighting'
if 'verl' not in sys.modules:
    _verl = types.ModuleType('verl')
    _verl.__path__ = []
    _utils = types.ModuleType('verl.utils')
    _utils.__path__ = [str(PATCHES)]
    _verl.utils = _utils
    sys.modules['verl'], sys.modules['verl.utils'] = _verl, _utils

from verl.utils import ada_dynamic_weights as adw  # noqa: E402
from verl.utils import ada_weight_rules as rules  # noqa: E402


def close(a, b, tol=1e-12):
    return len(a) == len(b) and all(abs(x - y) <= tol * max(1.0, abs(y)) for x, y in zip(a, b))


class SharesTests(unittest.TestCase):
    def test_section_shares_match_the_layer_range_rule(self):
        self.assertTrue(close(rules.section_shares('all', 1.0, 4), [0.25] * 4))
        self.assertTrue(close(rules.section_shares('2-3', 1.0, 4), [0.0, 0.5, 0.5, 0.0]))
        self.assertTrue(close(rules.section_shares('2-3', 0.6, 4), [0.2, 0.3, 0.3, 0.2]))
        for bad in (('all', 0.5, 4), ('0-2', 1.0, 4), ('3-5', 1.0, 4), ('x', 1.0, 4), ('1-4', 0.6, 4)):
            with self.assertRaises(ValueError):
                rules.section_shares(*bad)

    def test_equal_weights_give_each_layer_its_share_of_the_uniform_total(self):
        dbar = [2.0, 2.0, 4.0]
        w = rules.equal_weights([1 / 3] * 3, dbar)
        self.assertTrue(close(w, [4 / 9, 4 / 9, 2 / 9]))
        w = rules.equal_weights([0.5, 0.3, 0.2], dbar)
        terms = [a * d for a, d in zip(w, dbar)]
        self.assertTrue(close(terms, [0.5 * 8 / 3, 0.3 * 8 / 3, 0.2 * 8 / 3]))

    def test_rescale_keeps_relative_weights_and_the_uniform_total(self):
        dbar = [1.0, 3.0, 8.0]
        w = rules.rescale_to_uniform_total([2.0, 1.0, 1.0], dbar)
        self.assertAlmostEqual(w[0] / w[1], 2.0)
        self.assertAlmostEqual(sum(a * d for a, d in zip(w, dbar)), sum(dbar) / 3)

    def test_softmax_is_stable_and_normalized(self):
        p = rules.softmax([1000.0, 1000.0, 999.0])
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertAlmostEqual(p[0], p[1])
        self.assertGreater(p[0], p[2])


class LayerSpecTests(unittest.TestCase):
    def test_ranges_lists_and_single_layers(self):
        self.assertEqual(rules.parse_layer_spec('20-28'), list(range(20, 29)))
        self.assertEqual(rules.parse_layer_spec('4+8+12+16+20+24+28'), [4, 8, 12, 16, 20, 24, 28])
        self.assertEqual(rules.parse_layer_spec('28-28'), [28])
        self.assertEqual(rules.parse_layer_spec(28), [28])
        for bad in ('0-3', '5-2', '4,8', '8+4', '4+4', 'all', '', '1-x'):
            with self.assertRaises(ValueError, msg=bad):
                rules.parse_layer_spec(bad)


class GapTests(unittest.TestCase):
    def test_gap_weights_without_cap_are_the_old_rule(self):
        g = [0.75, 1.0, 0.75]
        e = [math.exp(x / 0.25) for x in g]
        want = [0.25 / 3 + 0.75 * x / sum(e) for x in e]
        self.assertTrue(close(rules.gap_weights(g, tau=0.25, floor=0.25), want))

    def test_cap_limits_a_runaway_gap(self):
        free = rules.gap_weights([0.5, 0.5, 20.0], tau=0.25, floor=0.25)
        capped = rules.gap_weights([0.5, 0.5, 20.0], tau=0.25, floor=0.25, cap=1.5)
        self.assertGreater(free[2], 0.99 * (0.25 / 3 + 0.75))
        self.assertLess(capped[2], free[2])
        self.assertTrue(close(capped, rules.gap_weights([0.5, 0.5, 1.5], tau=0.25, floor=0.25)))

    def test_clip_bounds_a_spike_relative_to_the_ema(self):
        self.assertEqual(rules.clip_step([1.0, 500.0, 2.0], [1.0, 2.0, 4.0], clip=3.0), [1.0, 6.0, 2.0])
        self.assertEqual(rules.clip_step([1.0, 500.0], [1.0, 2.0], clip=0.0), [1.0, 500.0])


class DwaCurriculumOutcomeTests(unittest.TestCase):
    def test_dwa_favours_layers_whose_distance_stopped_falling(self):
        p = rules.dwa_shares([1.0, 0.5], [1.0, 1.0], temperature=2.0)
        self.assertTrue(close(p, rules.softmax([0.5, 0.25])))
        self.assertGreater(p[0], p[1])
        self.assertTrue(close(rules.dwa_shares([1.0, 0.5], None, temperature=2.0), [0.5, 0.5]))

    def test_curriculum_tilts_from_shallow_to_deep(self):
        first = rules.curriculum_shares(5, step=1, total_steps=101, end_tilt=2.0)
        mid = rules.curriculum_shares(5, step=51, total_steps=101, end_tilt=2.0)
        last = rules.curriculum_shares(5, step=101, total_steps=101, end_tilt=2.0)
        self.assertTrue(close(mid, [0.2] * 5))
        self.assertGreater(first[0], first[-1])
        self.assertGreater(last[-1], last[0])
        self.assertAlmostEqual(last[-1] / last[0], math.exp(4.0))
        rev = rules.curriculum_shares(5, step=1, total_steps=101, end_tilt=-2.0)
        self.assertTrue(close(rev, last))

    def test_correlation_and_outcome_shares(self):
        self.assertIsNone(rules.pearson([1.0, 2.0], [1.0, 1.0]))
        self.assertAlmostEqual(rules.pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), 1.0)
        sample_d = [[0.1, 1.0], [0.2, 2.0], [0.9, 1.0], [1.0, 2.0]]
        rho = rules.layer_outcome_correlations(sample_d, [True, True, False, False])
        self.assertGreater(rho[0], 0.9)
        self.assertAlmostEqual(rho[1], 0.0)
        self.assertIsNone(rules.layer_outcome_correlations(sample_d, [True] * 4))
        p = rules.outcome_shares(rho, tau=0.05, floor=0.25)
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertGreater(p[0], p[1])
        self.assertGreaterEqual(min(p), 0.25 / 2 - 1e-12)
        self.assertIsNone(rules.outcome_shares(None, tau=0.05, floor=0.25))


class KendallGradNormTests(unittest.TestCase):
    def test_kendall_gradient_moves_s_toward_log_d(self):
        s, m, v = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
        for t in range(1, 400):
            s, m, v = rules.kendall_adam_step(s, m, v, t, [math.e ** 2, math.e ** -1], lr=0.05)
        self.assertAlmostEqual(s[0], 2.0, delta=0.05)
        self.assertAlmostEqual(s[1], -1.0, delta=0.05)

    def test_kendall_weights_are_rescaled_exp_minus_s(self):
        dbar = [1.0, 4.0]
        w = rules.kendall_weights([0.0, math.log(4.0)], dbar)
        self.assertAlmostEqual(w[0], w[1] * 4.0)
        self.assertAlmostEqual(sum(a * d for a, d in zip(w, dbar)), 2.5)

    def test_gradnorm_equalizes_weighted_gradient_norms(self):
        gbar, dbar = [2.0, 0.5, 1.0], [1.0, 2.0, 3.0]
        w = rules.gradnorm_weights(gbar, dbar)
        weighted = [a * g for a, g in zip(w, gbar)]
        self.assertTrue(close(weighted, [weighted[0]] * 3))
        self.assertAlmostEqual(sum(a * d for a, d in zip(w, dbar)), 2.0)


def trainer_with(step=1, total=100, **actor_cfg):
    cfg = SimpleNamespace(actor_rollout_ref=SimpleNamespace(actor=actor_cfg))
    return SimpleNamespace(config=cfg, global_steps=step, total_training_steps=total)


class DynamicWeightsTests(unittest.TestCase):
    def test_equal_and_gap_settings_are_unchanged_so_old_checkpoints_resume(self):
        self.assertEqual(adw.DynamicWeights('equal', ema=0.9, ref_steps=4).settings(),
                         {'mode': 'equal', 'ema': 0.9, 'ref_steps': 4, 'layer_range': 'all', 'range_share': 1.0})
        self.assertEqual(adw.DynamicWeights('gap', ema=0.9, ref_steps=4).settings(),
                         {'mode': 'gap', 'ema': 0.9, 'ref_steps': 4, 'tau': 0.25, 'floor': 0.25})
        old = {'settings': {'mode': 'equal', 'ema': 0.9, 'ref_steps': 4, 'layer_range': 'all', 'range_share': 1.0},
               'ref_sum': [4.0, 8.0], 'ref_count': 4, 'dbar': [1.0, 2.0]}
        dyn = adw.DynamicWeights('equal', ema=0.9, ref_steps=4)
        dyn.load_state_dict(old)
        self.assertTrue(close(dyn.weights(), [0.75, 0.375]))

    def test_static_weights_until_the_reference_is_complete(self):
        for mode in adw.DYNAMIC_MODES:
            dyn = adw.DynamicWeights(mode, ema=0.5, ref_steps=2)
            dyn.update([1.0, 2.0])
            self.assertIsNone(dyn.weights(step=2, total_steps=10), mode)

    def test_equal_matches_the_previous_implementation(self):
        ew = adw.DynamicWeights('equal', ema=0.5, ref_steps=2)
        ew.update([1.0, 2.0, 4.0])
        ew.update([3.0, 2.0, 4.0])
        self.assertTrue(close(ew.weights(), [4 / 9, 4 / 9, 2 / 9]))
        ew.update([1.0, 2.0, 2.0])
        self.assertTrue(close([w * d for w, d in zip(ew.weights(), ew.dbar)], [13 / 18] * 3))

    def test_robust_gap_clips_spikes_before_the_ema(self):
        dyn = adw.DynamicWeights('gap', ema=0.5, ref_steps=1, clip=3.0, cap=1.5)
        dyn.update([1.0, 1.0])
        dyn.update([1.0, 100.0])
        self.assertTrue(close(dyn.dbar, [1.0, 2.0]))
        self.assertEqual(dyn.settings()['clip'], 3.0)
        self.assertTrue(close(dyn.weights(), rules.gap_weights([1.0, 1.5], tau=0.25, floor=0.25)))

    def test_dwa_uses_the_last_two_averages(self):
        dyn = adw.DynamicWeights('dwa', ema=0.5, ref_steps=1, dwa_temperature=2.0)
        dyn.update([1.0, 1.0])
        self.assertTrue(close(dyn.weights(), [0.5, 0.5]))
        dyn.update([1.0, 0.0])
        shares = rules.dwa_shares([1.0, 0.5], [1.0, 1.0], 2.0)
        self.assertTrue(close(dyn.weights(), rules.equal_weights(shares, [1.0, 0.5])))

    def test_curriculum_follows_the_training_step(self):
        dyn = adw.DynamicWeights('curriculum', ema=0.5, ref_steps=1, curriculum_end_tilt=2.0)
        dyn.update([1.0, 1.0, 1.0])
        early, late = dyn.weights(step=2, total_steps=101), dyn.weights(step=101, total_steps=101)
        self.assertGreater(early[0], early[2])
        self.assertGreater(late[2], late[0])

    def test_uncertainty_learns_s_from_every_step(self):
        dyn = adw.DynamicWeights('uncertainty', ema=0.5, ref_steps=1, unc_lr=0.1)
        self.assertIsNone(dyn.s)
        dyn.update([1.0, 1e-4])
        self.assertTrue(close(dyn.s, [math.log(2) - 0.1] * 2, tol=1e-6))
        w = dyn.weights()
        self.assertAlmostEqual(sum(a * d for a, d in zip(w, dyn.dbar)), sum(dyn.dbar) / 2)

    def test_gradnorm_waits_for_a_probe_and_probes_on_schedule(self):
        dyn = adw.DynamicWeights('gradnorm', ema=0.5, ref_steps=1, gradnorm_every=5, gradnorm_ema=0.5)
        self.assertEqual([s for s in range(1, 13) if dyn.probe_due(s)], [1, 6, 11])
        dyn.update([1.0, 1.0])
        self.assertIsNone(dyn.weights())
        dyn.observe_grad_norms([2.0, 1.0])
        dyn.observe_grad_norms([4.0, 1.0])
        self.assertTrue(close(dyn.gbar, [3.0, 1.0]))
        self.assertTrue(close(dyn.weights(), rules.gradnorm_weights([3.0, 1.0], dyn.dbar)))

    def test_gradnorm_ignores_a_non_finite_or_zero_probe(self):
        dyn = adw.DynamicWeights('gradnorm', ema=0.5, ref_steps=1)
        self.assertTrue(dyn.observe_grad_norms([2.0, 1.0]))
        for bad in ([float('inf'), 1.0], [float('nan'), 1.0], [0.0, 1.0]):
            self.assertFalse(dyn.observe_grad_norms(bad))
        self.assertEqual(dyn.gbar, [2.0, 1.0])
        self.assertEqual(json.loads(json.dumps(dyn.state_dict()))['gbar'], [2.0, 1.0])

    def test_outcome_needs_correlations_then_tilts_shares(self):
        dyn = adw.DynamicWeights('outcome', ema=0.5, ref_steps=1, outcome_tau=0.05, outcome_floor=0.25,
                                 outcome_ema=0.5)
        dyn.update([1.0, 1.0])
        self.assertTrue(close(dyn.weights(), [0.5, 0.5]))
        dyn.observe_outcomes([[0.1, 1.0], [0.2, 2.0], [0.9, 1.0], [1.0, 2.0]], [True, True, False, False])
        w = dyn.weights()
        self.assertGreater(w[0], w[1])
        dyn.observe_outcomes([[0.1, 1.0]] * 4, [True] * 4)
        self.assertTrue(close(dyn.weights(), w))

    def test_state_round_trips_for_every_mode(self):
        for mode in adw.DYNAMIC_MODES:
            dyn = adw.DynamicWeights(mode, ema=0.5, ref_steps=1)
            dyn.update([1.0, 2.0])
            dyn.update([2.0, 1.0])
            if mode == 'gradnorm':
                dyn.observe_grad_norms([1.0, 2.0])
            if mode == 'outcome':
                dyn.observe_outcomes([[0.1, 1.0], [0.9, 1.0]], [True, False])
            copy = adw.DynamicWeights(mode, ema=0.5, ref_steps=1)
            copy.load_state_dict(json.loads(json.dumps(dyn.state_dict())))
            self.assertEqual(copy.weights(step=5, total_steps=10), dyn.weights(step=5, total_steps=10), mode)
            other = adw.DynamicWeights(mode, ema=0.9, ref_steps=1)
            with self.assertRaises(ValueError):
                other.load_state_dict(dyn.state_dict())

    def test_bad_settings_are_rejected(self):
        for kwargs in ({'mode': 'gaps'}, {'mode': 'equal', 'ref_steps': 0}, {'mode': 'dwa', 'layer_range': '1-2'},
                       {'mode': 'gap', 'clip': -1.0}, {'mode': 'uncertainty', 'unc_lr': 0.0},
                       {'mode': 'gradnorm', 'gradnorm_every': 0}):
            mode = kwargs.pop('mode')
            with self.assertRaises(ValueError, msg=str(kwargs)):
                adw.DynamicWeights(mode, ema=0.9, ref_steps=kwargs.pop('ref_steps', 4), **kwargs)


class TrainerGlueTests(unittest.TestCase):
    def test_uniform_needs_no_state(self):
        self.assertIsNone(adw.dynamic_weights(trainer_with()))

    def test_config_keys_reach_the_state(self):
        t = trainer_with(rep_layer_weighting='gap', rep_weight_ema=0.5, rep_weight_ref_steps=2, rep_gap_clip=3.0,
                         rep_gap_cap=1.5)
        dyn = adw.dynamic_weights(t)
        self.assertEqual((dyn.mode, dyn.clip, dyn.cap), ('gap', 3.0, 1.5))

    def test_before_and_after_update_for_gradnorm(self):
        t = trainer_with(step=1, rep_layer_weighting='gradnorm', rep_weight_ema=0.5, rep_weight_ref_steps=1)
        batch = SimpleNamespace(meta_info={}, non_tensor_batch={})
        adw.before_update(t, batch)
        self.assertIsNone(batch.meta_info[adw.META_KEY])
        self.assertTrue(batch.meta_info[adw.PROBE_KEY])
        out = adw.after_update(t, {'rep_layer/step_d/01': 1.0, 'rep_layer/step_d/02': 2.0,
                                   'rep_layer/step_g/01': 2.0, 'rep_layer/step_g/02': 1.0}, {})
        self.assertEqual(out['rep_layer/weight_ref_count'], 1.0)
        t.global_steps = 2
        adw.before_update(t, batch)
        self.assertFalse(batch.meta_info[adw.PROBE_KEY])
        self.assertTrue(close(batch.meta_info[adw.META_KEY], rules.gradnorm_weights([2.0, 1.0], [1.0, 2.0])))

    def test_outcome_grades_before_and_pairs_samples_after(self):
        t = trainer_with(step=1, rep_layer_weighting='outcome', rep_weight_ema=0.5, rep_weight_ref_steps=1)
        batch = SimpleNamespace(meta_info={}, non_tensor_batch={})
        graded = [True, True, False, False]
        adw.before_update(t, batch, grader=lambda trainer, b: graded)
        self.assertEqual(list(batch.non_tensor_batch[adw.SAMPLE_KEY]), [0, 1, 2, 3])
        raw = {'samples': {'idx': [3, 2, 1, 0], 'd': [[1.0, 2.0], [0.9, 1.0], [0.2, 2.0], [0.1, 1.0]]}}
        adw.after_update(t, {'rep_layer/step_d/01': 1.0, 'rep_layer/step_d/02': 1.0}, raw)
        dyn = adw.dynamic_weights(t)
        self.assertGreater(dyn.rho[0], 0.9)

    def test_outcome_rows_reported_twice_count_once(self):
        t = trainer_with(step=1, rep_layer_weighting='outcome', rep_weight_ema=0.5, rep_weight_ref_steps=1)
        batch = SimpleNamespace(meta_info={}, non_tensor_batch={})
        adw.before_update(t, batch, grader=lambda trainer, b: [True, False])
        rows = {'idx': [0, 1, 0, 1], 'd': [[0.1, 1.0], [0.9, 1.0], [0.1, 1.0], [0.9, 1.0]]}
        adw.after_update(t, {'rep_layer/step_d/01': 1.0, 'rep_layer/step_d/02': 1.0}, {'samples': rows})
        self.assertGreater(adw.dynamic_weights(t).rho[0], 0.9)
        t.global_steps = 2
        adw.before_update(t, batch, grader=lambda trainer, b: [True, False])
        with self.assertRaises(RuntimeError):
            adw.after_update(t, {'rep_layer/step_d/01': 1.0, 'rep_layer/step_d/02': 1.0},
                             {'samples': {'idx': [0], 'd': [[0.1, 1.0]]}})

    def test_split_raw_separates_payloads_before_reduction(self):
        metrics = {'actor/loss': [1.0, 2.0], 'ada_raw/samples': [json.dumps({'idx': [0], 'd': [[1.0]]})]}
        raw, rest = adw.split_raw(metrics)
        self.assertEqual(rest, {'actor/loss': [1.0, 2.0]})
        self.assertEqual(raw, {'samples': {'idx': [0], 'd': [[1.0]]}})
        self.assertIn('ada_raw/samples', metrics)
        nested = {'ada_raw/samples': [[json.dumps({'idx': [1], 'd': [[2.0]]})]]}
        self.assertEqual(adw.split_raw(nested)[0], {'samples': {'idx': [1], 'd': [[2.0]]}})

    def test_save_and_load(self):
        t = trainer_with(rep_layer_weighting='dwa', rep_weight_ema=0.5, rep_weight_ref_steps=1)
        adw.dynamic_weights(t).update([1.0, 2.0])
        with tempfile.TemporaryDirectory() as tmp:
            adw.save(t, tmp)
            t2 = trainer_with(rep_layer_weighting='dwa', rep_weight_ema=0.5, rep_weight_ref_steps=1)
            adw.load(t2, tmp)
            self.assertEqual(adw.dynamic_weights(t2).dbar, [1.0, 2.0])


if __name__ == '__main__':
    unittest.main()
