_ada_jobs_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
_ada_local_env=${ADA_ENV_LOCAL_FILE:-$_ada_jobs_dir/env.local.sh}
if [ -f "$_ada_local_env" ]; then

  source "$_ada_local_env"
fi

export ADA_ROOT=${ADA_ROOT:-$(dirname "$_ada_jobs_dir")}
export OUT_DIR=${OUT_DIR:-$ADA_ROOT/outputs}
export ADA_ENV=${ADA_ENV:-ada-oprd}

export UPSTREAM=${UPSTREAM:-$ADA_ROOT/oprd}
export OPRD_COMMIT=${OPRD_COMMIT:-a63236c}

export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

export WANDB_PROJECT=${WANDB_PROJECT:-ADA-OPRD}
export PYTHONUNBUFFERED=1

activate_env() {

  source "${CONDA_BASE:-$(conda info --base)}/bin/activate" "$ADA_ENV"
}
