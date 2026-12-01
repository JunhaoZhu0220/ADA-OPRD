from __future__ import annotations

from pathlib import Path

LAYER_OPTIONS = {
    "rep_l2_normalize": "False",
    "rep_layer_range": "all",
    "rep_layer_range_share": "1.0",
    "rep_layer_weights": "null",
    "rep_layer_weighting": "uniform",
    "rep_weight_ema": "0.9",
    "rep_weight_ref_steps": "4",
    "rep_gap_tau": "0.25",
    "rep_gap_floor": "0.25",
    "rep_gap_clip": "0.0",
    "rep_gap_cap": "0.0",
    "rep_unc_lr": "0.3",
    "rep_dwa_temp": "0.05",
    "rep_gradnorm_every": "5",
    "rep_gradnorm_ema": "0.5",
    "rep_curriculum_end_tilt": "2.0",
    "rep_outcome_tau": "0.05",
    "rep_outcome_floor": "0.25",
    "rep_outcome_ema": "0.9",
}
KEEP_EXPORTED = (
    "ACTOR_UPDATE_MEM_PROFILE=0",
    "ACTOR_MODEL_PATH=${MODEL_DIR}/Qwen3-1.7B-Base",
    "REWARD_MODEL_PATH=${MODEL_DIR}/Qwen3-4B",
    "MAX_PROMPT_LENGTH=2048",
    "TRAIN_DATASET=../datasets/dapo-math-17k.parquet",
)
KEEP_EXPORTED_PREFIX = ("CKPT_PATH=${PROJECT_PATH}", "EXPERIMENT_NAME=${ADV_ESTIMATOR}")
COMMENTED = {
    "export PROJECT_NAME='OnPolicyDistillation' # TODO": ("PROJECT_NAME", "OnPolicyDistillation"),
    "export MAX_RESP_LENGTH=16384  # TODO: 31744 /15360 / 7168 / 3072 / 5120": ("MAX_RESP_LENGTH", "16384"),
    "export MAX_VAL_RESP_LENGTH=15360 # TODO: 15360 / 7168 / 3072": ("MAX_VAL_RESP_LENGTH", "15360"),
}
TOKEN_BUDGET = "$(( ((1024 + MAX_RESP_LENGTH) > 32768) ? (1024 + MAX_RESP_LENGTH) : 32768))"
ROLLOUT = "    actor_rollout_ref.rollout."
TEACHER = "    reward_model."
ARGUMENTS = {
    "    trainer.n_gpus_per_node=8": "    trainer.n_gpus_per_node=${N_GPUS_PER_NODE:-4}",
    ROLLOUT + "gpu_memory_utilization=0.8": ROLLOUT + "gpu_memory_utilization=${ROLLOUT_GPU_MEM:-0.8}",
    ROLLOUT + "max_num_batched_tokens=$PPO_MAX_TOKEN_LEN_PER_GPU":
        ROLLOUT + "max_num_batched_tokens=${ROLLOUT_MAX_BATCHED_TOKENS:-$PPO_MAX_TOKEN_LEN_PER_GPU} \\\n"
        + ROLLOUT + "max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:-1024} \\\n"
        + ROLLOUT + "enforce_eager=${ROLLOUT_ENFORCE_EAGER:-False} \\\n"
        "    +actor_rollout_ref.rollout.seed=${ROLLOUT_SEED:-0}",
    ROLLOUT + "log_prob_use_dynamic_bsz=True":
        ROLLOUT + "log_prob_use_dynamic_bsz=True \\\n"
        + ROLLOUT + "log_prob_micro_batch_size_per_gpu=${ROLLOUT_LOGPROB_MICRO_BSZ:-1}",
    "    actor_rollout_ref.actor.use_dynamic_bsz=True":
        "    actor_rollout_ref.actor.use_dynamic_bsz=${ACTOR_DYNAMIC_BSZ:-True}",
    "    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False":
        "    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ACTOR_OPTIMIZER_OFFLOAD:-False}",
    TEACHER + "model.fsdp_config.param_offload=False":
        TEACHER + "model.fsdp_config.param_offload=${TEACHER_PARAM_OFFLOAD:-False}",
    TEACHER + "micro_batch_size_per_gpu=24":
        TEACHER + "micro_batch_size_per_gpu=${TEACHER_MICRO_BSZ:-24} \\\n"
        + TEACHER + "use_dynamic_bsz=${TEACHER_DYNAMIC_BSZ:-False} \\\n"
        + TEACHER + "forward_max_token_len_per_gpu=${TEACHER_MAX_TOKEN_LEN:-32768}",
    "    trainer.save_freq=200":
        "    trainer.save_freq=${SAVE_FREQ:-50} trainer.max_actor_ckpt_to_keep=${MAX_CKPT_KEEP:-2} "
        "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]",
    "    trainer.test_freq=2": "    trainer.test_freq=${TEST_FREQ:-20}",
    "    trainer.total_epochs=1":
        "    trainer.total_epochs=1 trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-500}",
    "    trainer.logger=['console']": "    trainer.logger=['console','wandb']",
}


def patch_launcher(path: Path, private_ray: Path) -> None:
    text = path.read_text()

    def replace_line(old: str, new: str) -> None:
        nonlocal text
        lines = text.split("\n")
        if lines.count(old) != 1:
            raise SystemExit(f"patch_launcher: {lines.count(old)} lines {old!r} in {path}, need 1")
        text = "\n".join(new if line == old else line for line in lines)

    for setting in KEEP_EXPORTED:
        name, value = setting.split("=", 1)
        replace_line(f"export {setting}", f"export {name}=${{{name}:-{value}}}")
    for start in KEEP_EXPORTED_PREFIX:
        lines = [line for line in text.split("\n") if line.startswith(f"export {start}")]
        if len(lines) != 1:
            raise SystemExit(f"patch_launcher: {len(lines)} lines 'export {start}...' in {path}, need 1")
        name, value = lines[0].removeprefix("export ").split("=", 1)
        replace_line(lines[0], f"export {name}=${{{name}:-{value}}}")
    for line, (name, value) in COMMENTED.items():
        replace_line(line, f"export {name}=${{{name}:-{value}}}")
    replace_line(f"PPO_MAX_TOKEN_LEN_PER_GPU={TOKEN_BUDGET}",
                 f"PPO_MAX_TOKEN_LEN_PER_GPU=${{ACTOR_MAX_TOKEN_LEN:-{TOKEN_BUDGET}}}")
    for old, new in ARGUMENTS.items():
        replace_line(f"{old} \\", f"{new} \\")
    anchor = "    +actor_rollout_ref.actor.rep_low_rank=${REP_LOW_RANK:-256} \\"
    options = " ".join(f"+actor_rollout_ref.actor.{key}=${{{key.upper()}:-{default}}}"
                       for key, default in LAYER_OPTIONS.items())
    replace_line(anchor, f"{anchor}\n    {options} \\")
    replace_line("    trainer.is_plot=$IS_PLOT \\", '    trainer.is_plot=$IS_PLOT "$@"')
    replace_line("python3 -m verl.trainer.main_ppo \\", "exec python3 -m verl.trainer.main_ppo \\")
    replace_line("ray stop --force", f'source "{private_ray}"')
    replace_line("ray start --head", "private_ray_start")
    path.write_text(text)
