# Source this file from ~/.bash_profile. Each function prints an sbatch command.
# make_kpmoseq_pca        [--train-seconds N] [--stride N] FILE [FILE ...]
# make_kpmoseq_kappa_scan [--train-seconds N] [--stride N] FILE [FILE ...] LATENT_DIM
# make_kpmoseq_train      [--train-seconds N] [--stride N] FILE [FILE ...] LATENT_DIM KAPPA

make_kpmoseq_pca()        { _kpms_slurm_job pca "$@"; }
make_kpmoseq_kappa_scan() { _kpms_slurm_job kappa_scan "$@"; }
make_kpmoseq_train()      { _kpms_slurm_job train "$@"; }

_kpms_slurm_job() {
    local task=$1
    shift
    local stride=1 train_seconds='' flag value cmd
    local env_name=depth-keys-blackwell
    local gpu_constraint='H200|H100|A100-80GB|gpu-rtxpro-blackwell'
    local -a positional=() model slurm

    while (( $# )); do
        case "$1" in
            --train-seconds|--stride)
                flag=$1
                value=${2-}
                if [[ -z $value || $value == --* ]]; then
                    echo "$flag requires a value" >&2
                    return 2
                fi
                shift 2 ;;
            --train-seconds=|--stride=)
                echo "${1%%=*} requires a value" >&2; return 2 ;;
            --train-seconds=*|--stride=*)
                flag=${1%%=*}
                value=${1#*=}
                shift ;;
            --) shift; positional+=("$@"); break ;;
            -*) echo "Unknown option: $1" >&2; return 2 ;;
            *) positional+=("$1"); shift; continue ;;
        esac
        if [[ $flag == --stride ]]; then
            stride=$value
        else
            train_seconds=$value
        fi
    done
    set -- "${positional[@]}"

    case "$task" in
        pca)
            (( $# >= 1 )) || { echo 'Expected FILE [FILE ...]' >&2; return 2; }
            env_name=depth-keys
            slurm=(--ncpus 8 --wall-time 1:00:00 --memory 80GB)
            model=(markolab-segment-pca --single-precision)
            train_seconds=${train_seconds:-0} ;;
        kappa_scan)
            (( $# >= 2 )) || { echo 'Expected FILE [FILE ...] LATENT_DIM' >&2; return 2; }
            slurm=(--constraint "$gpu_constraint" --ngpus 1 --wall-time 5:00:00 --memory 45GB)
            model=(exec env -u LD_LIBRARY_PATH JAX_PLATFORMS=cuda markolab-segment-kappa-scan
                   --serial --latent-dim="${@: -1}")
            set -- "${@:1:$(($# - 1))}"
            train_seconds=${train_seconds:-15} ;;
        train)
            (( $# >= 3 )) || { echo 'Expected FILE [FILE ...] LATENT_DIM KAPPA' >&2; return 2; }
            slurm=(--constraint "$gpu_constraint" --ngpus 1 --ncpus 4 --wall-time 3:00:00 --memory 45GB)
            model=(markolab-segment-train-kpms --syllable-movies --syllable-movie-grid 4 4
                   --serial --apply-parallel --apply-batch-size 8 --latent-dim="${@: -2:1}" --kappa "${@: -1}")
            set -- "${@:1:$(($# - 2))}"
            train_seconds=${train_seconds:-180} ;;
    esac

    model+=(--skip-start-seconds=1 --interpolate-gap-frames=5
            --train-seconds="$train_seconds" --stride="$stride" -- "$@")
    # Quote each job argument, then escape it for create-slurm's double-quoted --wrap.
    cmd=$(python3 -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' "${model[@]}") || return
    cmd=$(printf '%s' "$cmd" | sed 's/[\\$"`]/\\&/g') || return
    markolab-cli create-slurm --prefix "module load anaconda3/2023.03; conda activate $env_name" \
        "${slurm[@]}" "$cmd"
}
