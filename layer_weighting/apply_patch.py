"""Apply ADA-OPRD's edits to a copy of OPRD (the modules in this directory go to verl/utils).

    python layer_weighting/apply_patch.py <oprd_src dir> <jobs/private_ray.sh>

Every anchor must occur exactly once, so an edit that no longer applies stops the job.
"""

from __future__ import annotations

import py_compile
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from patch_launcher import patch_launcher  # noqa: E402

MODULES = ("ada_layer_loss", "ada_weight_rules", "ada_dynamic_weights", "ada_teacher_stash", "ada_rollout_log",
           "ada_privileged_teacher")


def replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"apply_patch: anchor found {text.count(old)} times in {path}, need 1: {old[:70]!r}")
    path.write_text(text.replace(old, new))


def patch_plain_mse(repdist: Path, workers: Path) -> None:
    text = repdist.read_text()
    start, end = (text.index(f"def {name}(") for name in ("normalized_mse_loss", "normalized_cosine_similarity"))
    body = text[start:end]
    for var, normalized, plain in (
            ("student_norm", "F.normalize(student_repr, p=2, dim=-1)", "student_repr"),
            ("teacher_norm", "F.normalize(teacher_repr.detach(), p=2, dim=-1)", "teacher_repr.detach()")):
        for old, new in ((f"    {var} = {normalized}\n", f"    # {var} = {normalized}\n"),
                         (f"    # {var} = {plain}\n", f"    {var} = {plain}\n")):
            if body.count(old) != 1:
                raise SystemExit(f"apply_patch: anchor found {body.count(old)} times in normalized_mse_loss: {old!r}")
            body = body.replace(old, new)
    repdist.write_text(text[:start] + body + text[end:])
    replace(workers, "if len(set(repr_shapes)) > 1:", "if len({s[1:] for s in repr_shapes}) > 1:")


def patch_layer_loss(actor: Path, actor_config: Path) -> None:
    call_args = (
        "                                student_repr,\n"
        "                                teacher_repr,\n"
        "                                position_mask=position_mask,\n"
        "                                loss_agg_mode=loss_agg_mode,\n"
        "                                num_layers=num_rep_layers,\n"
    )
    replace(actor,
            "                            rep_loss = multi_layer_normalized_mse_loss(\n" + call_args
            + "                            )\n",
            "                            from verl.utils.ada_layer_loss import ada_rep_loss\n"
            "                            rep_loss = ada_rep_loss(\n                                self,\n" + call_args
            + "                                metrics=micro_batch_metrics,\n                            )\n")
    replace(actor, "        self.actor_optimizer.zero_grad()\n        return metrics\n",
            "        from verl.utils.ada_layer_loss import ada_end_step\n"
            "        append_to_dict(metrics, ada_end_step(self))\n"
            "        self.actor_optimizer.zero_grad()\n        return metrics\n")
    replace(actor_config,
            "    rep_head_init_checkpoint: Optional[str] = None\n",
            "    rep_head_init_checkpoint: Optional[str] = None\n"
            "    rep_l2_normalize: bool = False\n"
            "    rep_layer_range: str = \"all\"\n"
            "    rep_layer_range_share: float = 1.0\n"
            "    rep_layer_weights: Optional[list] = None\n"
            "    rep_layer_weighting: str = \"uniform\"\n"
            "    rep_weight_ema: float = 0.9\n"
            "    rep_weight_ref_steps: int = 4\n"
            "    rep_gap_tau: float = 0.25\n"
            "    rep_gap_floor: float = 0.25\n"
            "    rep_gap_clip: float = 0.0\n"
            "    rep_gap_cap: float = 0.0\n"
            "    rep_unc_lr: float = 0.3\n"
            "    rep_dwa_temp: float = 0.05\n"
            "    rep_gradnorm_every: int = 5\n"
            "    rep_gradnorm_ema: float = 0.5\n"
            "    rep_curriculum_end_tilt: float = 2.0\n"
            "    rep_outcome_tau: float = 0.05\n"
            "    rep_outcome_floor: float = 0.25\n"
            "    rep_outcome_ema: float = 0.9\n")


def patch_dynamic_weights(trainer: Path, actor: Path) -> None:
    replace(actor,
            "    def update_policy(self, data: DataProto):\n"
            "        # make sure we are in training mode\n"
            "        self.actor_module.train()\n",
            "    def update_policy(self, data: DataProto):\n"
            "        # make sure we are in training mode\n"
            "        self.actor_module.train()\n"
            "        from verl.utils.ada_layer_loss import ada_begin_step\n"
            "        ada_begin_step(self, data.meta_info)\n")
    replace(trainer,
            "                            actor_output = self.actor_rollout_wg.update_actor(batch)\n"
            "                        actor_output_metrics = reduce_metrics(actor_output.meta_info[\"metrics\"])\n"
            "                        metrics.update(actor_output_metrics)\n",
            "                            from verl.utils import ada_dynamic_weights\n"
            "                            ada_dynamic_weights.before_update(self, batch)\n"
            "                            actor_output = self.actor_rollout_wg.update_actor(batch)\n"
            "                        ada_raw, ada_actor_metrics = ada_dynamic_weights.split_raw(actor_output.meta_info[\"metrics\"])\n"
            "                        actor_output_metrics = reduce_metrics(ada_actor_metrics)\n"
            "                        metrics.update(actor_output_metrics)\n"
            "                        metrics.update(ada_dynamic_weights.after_update(self, actor_output_metrics, ada_raw))\n")
    replace(trainer,
            "        torch.save(dataloader_state_dict, dataloader_local_path)\n",
            "        torch.save(dataloader_state_dict, dataloader_local_path)\n"
            "        from verl.utils import ada_dynamic_weights\n"
            "        ada_dynamic_weights.save(self, local_global_step_folder)\n")
    replace(trainer,
            "            print(f\"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch\")\n",
            "            print(f\"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch\")\n"
            "        from verl.utils import ada_dynamic_weights\n"
            "        ada_dynamic_weights.load(self, global_step_folder)\n")


def patch_actor_inputs(actor: Path, repdist: Path) -> None:
    replace(actor,
            "        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)\n\n"
            "        # Split to make minibatch iterator for updating the actor\n",
            "        if \"ada_idx\" in data.non_tensor_batch.keys():\n"
            "            non_tensor_select_keys = non_tensor_select_keys + [\"ada_idx\"]\n"
            "        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)\n\n"
            "        # Split to make minibatch iterator for updating the actor\n")
    replace(actor,
            "                            teacher_repr = model_inputs[\"teacher_last_hidden_repr\"]\n",
            "                            teacher_repr = model_inputs[\"teacher_last_hidden_repr\"]\n"
            "                            self._ada_micro_idx = model_inputs.get(\"ada_idx\")\n")
    replace(actor,
            "                self.actor_optimizer.zero_grad()\n\n                for micro_batch in micro_batches:\n",
            "                self.actor_optimizer.zero_grad()\n"
            "                if getattr(self, \"_ada_grad_probe\", False):\n"
            "                    from verl.utils.ada_layer_loss import ada_grad_probe\n\n"
            "                    ada_grad_probe(self, micro_batches[0])\n\n"
            "                for micro_batch in micro_batches:\n")
    replace(repdist,
            "def validate_rep_distillation_layers(layers: str) -> str:\n"
            "    if layers not in VALID_REP_DISTILLATION_LAYERS:\n",
            "def validate_rep_distillation_layers(layers: str) -> str:\n"
            "    if layers not in VALID_REP_DISTILLATION_LAYERS:\n"
            "        from verl.utils.ada_weight_rules import parse_layer_spec\n\n"
            "        parse_layer_spec(layers)\n"
            "        return str(layers)\n"
            "    if layers not in VALID_REP_DISTILLATION_LAYERS:\n")
    for indent in ("        ", "    "):
        replace(repdist,
                f"{indent}    use_cache=False,\n{indent}    output_hidden_states=True,\n{indent}    **multi_modal_inputs,\n"
                f"{indent})\n{indent}if layers != \"last\":\n{indent}    return output.hidden_states\n",
                f"{indent}    use_cache=False,\n{indent}    output_hidden_states=True,\n"
                f"{indent}    logits_to_keep=1,\n"
                f"{indent}    **multi_modal_inputs,\n{indent})\n{indent}if layers != \"last\":\n{indent}    return output.hidden_states\n")
    replace(repdist,
            "        layer_reprs.append(\n"
            "            _extract_single_layer_response_repr(layer_hidden.float(), response_mask, positions)\n"
            "        )\n"
            "    repr = stack_layer_response_reprs(layer_reprs)\n"
            "    if compact and positions in (\"first_k\", \"last_k\"):\n"
            "        repr, _ = compact_response_repr_by_positions(repr, response_mask, positions, last_k, first_k)\n"
            "    return repr\n",
            "        layer_repr = _extract_single_layer_response_repr(layer_hidden.float(), response_mask, positions)\n"
            "        if compact and positions in (\"first_k\", \"last_k\"):\n"
            "            layer_repr, _ = compact_response_repr_by_positions(layer_repr, response_mask, positions, last_k,\n"
            "                                                                first_k)\n"
            "        layer_reprs.append(layer_repr)\n"
            "    if layers != \"last\" and len(layer_reprs) == 1:\n"
            "        return torch.stack(layer_reprs, dim=1)\n"
            "    return stack_layer_response_reprs(layer_reprs)\n")
    replace(repdist,
            "    validate_rep_distillation_layers(layers)\n"
            "    if num_hidden_states < 2:\n",
            "    layers = validate_rep_distillation_layers(layers)\n"
            "    if num_hidden_states < 2:\n")
    replace(repdist,
            "    if layers == \"last\":\n        return [num_hidden_states - 1]\n",
            "    if layers not in VALID_REP_DISTILLATION_LAYERS:\n"
            "        from verl.utils.ada_weight_rules import parse_layer_spec\n\n"
            "        blocks = parse_layer_spec(layers)\n"
            "        if blocks[-1] > num_hidden_states - 1:\n"
            "            raise ValueError(f\"rep_distillation_layers {layers!r}: the model has {num_hidden_states - 1} blocks\")\n"
            "        return blocks\n"
            "    if layers == \"last\":\n        return [num_hidden_states - 1]\n")


def patch_teacher_stash(workers: Path, trainer: Path, metrics: Path) -> None:
    replace(trainer,
            "                                teacher_data = self.rm_wg.compute_rm_score(batch)\n",
            "                                from verl.utils.ada_teacher_stash import tag_rows\n\n"
            "                                tag_rows(batch)\n"
            "                                teacher_data = self.rm_wg.compute_rm_score(batch)\n")
    replace(workers,
            "                tensors[\"teacher_last_hidden_repr\"] = teacher_last_hidden_repr\n",
            "                from verl.utils.ada_teacher_stash import stash_teacher_repr\n\n"
            "                tensors[\"teacher_last_hidden_repr\"] = stash_teacher_repr(data, teacher_last_hidden_repr)\n")
    replace(metrics,
            "    teacher_repr = batch.batch[\"teacher_last_hidden_repr\"]\n",
            "    teacher_repr = batch.batch[\"teacher_last_hidden_repr\"]\n"
            "    from verl.utils.ada_teacher_stash import is_placeholder\n\n"
            "    if is_placeholder(teacher_repr):\n"
            "        return {}\n")
    replace(workers,
            "    def update_actor(self, data: DataProto):\n        assert self._is_actor\n",
            "    def update_actor(self, data: DataProto):\n        assert self._is_actor\n"
            "        from verl.utils.ada_teacher_stash import restore_teacher_repr\n\n"
            "        restore_teacher_repr(data)\n")


def patch_privileged_teacher(workers: Path) -> None:
    replace(workers,
            "        if self._do_switch_chat_template:\n"
            "            if self.rank == 0:\n"
            "                print(f\"Chat template switching is ENABLED (token-level aligned, left-padded).\")\n"
            "            rm_data = self._switch_chat_template_token_level(data)\n",
            "        from verl.utils.ada_privileged_teacher import privileged_inputs\n\n"
            "        rm_data = privileged_inputs(self, data)\n"
            "        if rm_data is not None:\n"
            "            pass\n"
            "        elif self._do_switch_chat_template:\n"
            "            if self.rank == 0:\n"
            "                print(f\"Chat template switching is ENABLED (token-level aligned, left-padded).\")\n"
            "            rm_data = self._switch_chat_template_token_level(data)\n")


def patch_rollout_seed(rollout_config: Path) -> None:
    replace(rollout_config, "    skip_tokenizer_init: bool = True\n",
            "    skip_tokenizer_init: bool = True\n    seed: int = 0\n")


def patch_logging(trainer: Path) -> None:
    replace(trainer, "        sample_uids = []\n", "        sample_uids = []\n        sample_response_tokens = []\n")
    replace(trainer, "            sample_outputs.extend(output_texts)\n",
            "            sample_outputs.extend(output_texts)\n"
            "            response_mask = test_output_gen_batch.batch[\"attention_mask\"][:, -output_ids.shape[-1]:]\n"
            "            sample_response_tokens.extend(response_mask.sum(-1).cpu().tolist())\n")
    replace(trainer, "        if val_data_dir:\n            self._dump_generations(\n",
            "        if val_data_dir:\n"
            "            import hashlib\n"
            "            val_dump_infos = dict(reward_extra_infos_dict)\n"
            "            val_sources = np.concatenate(data_source_lst).tolist()\n"
            "            val_dump_infos[\"data_source\"] = val_sources\n"
            "            val_dump_infos[\"problem_id\"] = [\n"
            "                hashlib.sha256((str(src) + \"\\0\" + text).encode()).hexdigest()\n"
            "                for src, text in zip(val_sources, sample_inputs)\n"
            "            ]\n"
            "            val_dump_infos[\"response_tokens\"] = sample_response_tokens\n"
            "            cap = self.config.actor_rollout_ref.rollout.val_kwargs.get(\"max_tokens\",\n"
            "                self.config.data.max_response_length)\n"
            "            val_dump_infos[\"hit_length_cap\"] = [n >= cap for n in sample_response_tokens]\n"
            "            self._dump_generations(\n")
    replace(trainer, "                reward_extra_infos_dict=reward_extra_infos_dict,\n                dump_path=val_data_dir,\n",
            "                reward_extra_infos_dict=val_dump_infos,\n                dump_path=val_data_dir,\n")
    replace(trainer, "            lines.append(json.dumps(entry, ensure_ascii=False))\n",
            "            lines.append(json.dumps(entry, ensure_ascii=False,\n"
            "                                    default=lambda o: o.tolist() if hasattr(o, \"tolist\") else str(o)))\n")
    line = "                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)\n"
    replace(trainer, line, line
            + "                        from verl.utils.ada_rollout_log import ada_rollout_log\n"
              "                        metrics.update(ada_rollout_log(self.tokenizer, batch, self.global_steps))\n")


def main(src: Path, private_ray: Path) -> None:
    verl = src / "verl" / "verl"
    repdist = verl / "utils" / "rep_distillation.py"
    workers = verl / "workers" / "fsdp_workers.py"
    actor = verl / "workers" / "actor" / "dp_actor.py"
    actor_config = verl / "workers" / "config" / "actor.py"
    rollout_config = verl / "workers" / "config" / "rollout.py"
    trainer = verl / "trainer" / "ppo" / "ray_trainer.py"
    metrics = verl / "trainer" / "ppo" / "metric_utils.py"
    for module in MODULES:
        shutil.copyfile(HERE / f"{module}.py", verl / "utils" / f"{module}.py")
    patch_plain_mse(repdist, workers)
    patch_layer_loss(actor, actor_config)
    patch_dynamic_weights(trainer, actor)
    patch_actor_inputs(actor, repdist)
    patch_teacher_stash(workers, trainer, metrics)
    patch_privileged_teacher(workers)
    patch_rollout_seed(rollout_config)
    patch_logging(trainer)
    patch_launcher(src / "on_policy_distillation.sh", private_ray)
    edited = (repdist, workers, actor, actor_config, rollout_config, trainer, metrics,
              *(verl / "utils" / f"{module}.py" for module in MODULES))
    for path in edited:
        py_compile.compile(str(path), doraise=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]).resolve())
