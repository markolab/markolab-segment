# Source this file from ~/.bash_profile. Each function prints an sbatch command.
# make_kpmoseq_pca        [--train-seconds N] [--stride N] FILE [FILE ...]
# make_kpmoseq_kappa_scan [--train-seconds N] [--stride N] FILE [FILE ...] LATENT_DIM
# make_kpmoseq_train      [OPTIONS] FILE [FILE ...] LATENT_DIM KAPPA
# Defaults are stride 2, double precision and added noise 0.001. Override with
# --stride N, --single-precision or --double-precision, --added-noise-level N or --coordinate-scale N.
# Kappa scans and training accept --double-precision-ar for float64 AR then float32 SLDS,
# and --large-gpu to request only GPUs with at least 80 GB.
# Training also accepts --error-slope, --error-intercept, --runs-dir, --num-models,
# --fit-iters, --apply-batch-size N (default 16 segments) and --no-posterior-average.

make_kpmoseq_pca()        { _kpms_slurm_job pca "$@"; }
make_kpmoseq_kappa_scan() { _kpms_slurm_job kappa_scan "$@"; }
make_kpmoseq_train()      { _kpms_slurm_job train "$@"; }

_kpms_slurm_job() {
    local task=$1
    shift
    local stride=2 train_seconds=0 apply_batch_size=16 flag value cmd
    local precision=--double-precision
    local large_gpus='H200|H100|A100-80GB'
    # Exclude V100-32GB because CUDA 13 dropped support for Volta.
    local gpu_constraint="$large_gpus|A100-40GB|L40S"
    local -a positional=() model slurm fit_options=()

    while (( $# )); do
        flag=${1%%=*}
        case "$flag" in
            --large-gpu)
                [[ $task != pca && $1 == "$flag" ]] || { echo "Invalid option: $1" >&2; return 2; }
                gpu_constraint=$large_gpus; shift; continue ;;
            --train-seconds|--stride|--coordinate-scale|--added-noise-level) ;;
            --single-precision|--double-precision|--double-precision-ar)
                [[ $task != pca || $flag != --double-precision-ar ]] || { echo "Invalid option: $1" >&2; return 2; }
                [[ $1 == "$flag" ]] || { echo "Invalid option: $1" >&2; return 2; }
                precision=
                fit_options+=("$flag"); shift; continue ;;
            --error-slope|--error-intercept|--runs-dir|--num-models|--fit-iters|--apply-batch-size)
                [[ $task == train ]] || { echo "$flag requires the train wrapper" >&2; return 2; } ;;
            --no-posterior-average)
                [[ $task == train && $1 == "$flag" ]] || { echo "Invalid option: $1" >&2; return 2; }
                fit_options+=("$flag"); shift; continue ;;
            --) shift; positional+=("$@"); break ;;
            -*) echo "Unknown option: $1" >&2; return 2 ;;
            *) positional+=("$1"); shift; continue ;;
        esac
        if [[ $1 == *=* ]]; then
            value=${1#*=}
        else
            shift
            value=${1-}
        fi
        [[ -n $value && $value != --* ]] || { echo "$flag requires a value" >&2; return 2; }
        shift
        case "$flag" in
            --stride) stride=$value ;;
            --apply-batch-size)
                [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "$flag requires a positive integer" >&2; return 2; }
                apply_batch_size=$value ;;
            --train-seconds) train_seconds=$value ;;
            *) fit_options+=("$flag=$value") ;;
        esac
    done
    set -- "${positional[@]}"

    case "$task" in
        pca)
            (( $# >= 1 )) || { echo 'Expected FILE [FILE ...]' >&2; return 2; }
            slurm=(--ncpus 8 --wall-time 1:00:00 --memory 80GB)
            model=(markolab-segment-pca) ;;
        kappa_scan)
            (( $# >= 2 )) || { echo 'Expected FILE [FILE ...] LATENT_DIM' >&2; return 2; }
            slurm=(--constraint "$gpu_constraint" --ngpus 1 --ncpus 4 --wall-time 5:00:00 --memory 45GB)
            model=(exec env -u LD_LIBRARY_PATH JAX_PLATFORMS=cuda markolab-segment-kappa-scan
                   --latent-dim="${@: -1}")
            set -- "${@:1:$(($# - 1))}" ;;
        train)
            (( $# >= 3 )) || { echo 'Expected FILE [FILE ...] LATENT_DIM KAPPA' >&2; return 2; }
            slurm=(--constraint "$gpu_constraint" --ngpus 1 --ncpus 4 --wall-time 36:00:00 --memory 45GB)
            model=(markolab-segment-train-kpms --syllable-movies --syllable-movie-grid 4 4
                   --apply-parallel --apply-batch-size "$apply_batch_size" --latent-dim="${@: -2:1}" --kappa "${@: -1}")
            set -- "${@:1:$(($# - 2))}" ;;
    esac

    [[ -z $precision ]] || fit_options+=("$precision")
    model+=(--skip-start-seconds=1 --interpolate-gap-frames=5
            --train-seconds="$train_seconds" --stride="$stride" "${fit_options[@]}" -- "$@")
    # Quote each job argument, then escape it for create-slurm's double-quoted --wrap.
    cmd=$(python3 -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' "${model[@]}") || return
    cmd=$(printf '%s' "$cmd" | sed 's/[\\$"`]/\\&/g') || return
    markolab-cli create-slurm --prefix "module load anaconda3/2023.03; conda activate depth-keys" \
        "${slurm[@]}" "$cmd"
}
