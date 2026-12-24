# Source this Bash file. Each function prints one sbatch command for all input files together.
# make_kpmoseq_pca        [OPTIONS] FILE [FILE ...]
# make_kpmoseq_kappa_scan --latent-dim N [OPTIONS] FILE [FILE ...]
# make_kpmoseq_train      --latent-dim N [OPTIONS] FILE [FILE ...]
# Choose N from pca_scree.pdf. Legacy trailing LATENT_DIM (scan) or LATENT_DIM KAPPA (train) also work.
# Scans use --kappa-min 1e3 --kappa-max 1e6 --num-kappas 10 (log-spaced), or repeat --kappa for a custom list.
# Use -- before the inputs to force all remaining tokens to be file names.
# All three commands accept --min-segment-frames, --interpolate-gap-frames and --gap-factor.
# Default GPU jobs use stride 1, float32, and uniform half-widths 0.001/0.10/0.001
# for PCA/AR initialization/SLDS. --added-noise-level N overrides all three.
# Use --ar-noise-level N for initialization alone, or --double-precision-ar for mixed precision.
# All jobs use four CPUs. Standalone PCA runs on CPU. Scans and training request
# one GPU with at least 32 GB. Use --large-gpu for 80 GB or more.

make_kpmoseq_pca()        { _kpms_slurm_job pca "$@"; }
make_kpmoseq_kappa_scan() { _kpms_slurm_job kappa_scan "$@"; }
make_kpmoseq_train()      { _kpms_slurm_job train "$@"; }

_kpms_slurm_job() {
    local task=$1
    shift
    local flag value cmd stride=1 train_seconds=0 precision=--single-precision
    local apply_batch_size=16 apply_mode=--apply-parallel movies=1 legacy=1 latent= kappa=
    local large_gpus='H200|H100|A100-80GB'
    # depth-keys uses CUDA 12. Remove V100-32GB if upgrading to CUDA 13.
    local gpu_constraint="$large_gpus|A100-40GB|L40S|V100-32GB"
    local -a positional=() model slurm fit_options=()

    while (( $# )); do
        flag=${1%%=*}
        case "$flag" in
            --large-gpu|--single-precision|--double-precision|--double-precision-ar|--ar-only|--serial|\
            --continue-on-nan|--posterior-average|--no-posterior-average|--no-syllable-movies|--no-consensus-movies)
                [[ $1 == "$flag" ]] || { echo "Invalid option: $1" >&2; return 2; }
                case "$task:$flag" in
                    kappa_scan:--large-gpu|train:--large-gpu) gpu_constraint=$large_gpus ;;
                    *:--single-precision|*:--double-precision) precision=$flag ;;
                    train:--no-syllable-movies) movies=0 ;;
                    train:--serial) apply_mode=--apply-serial; fit_options+=("$flag") ;;
                    train:--posterior-average|train:--no-posterior-average|train:--no-consensus-movies|\
                    kappa_scan:--continue-on-nan|train:--double-precision-ar|kappa_scan:--double-precision-ar|\
                    train:--ar-only|kappa_scan:--ar-only|kappa_scan:--serial)
                        fit_options+=("$flag") ;;
                    *) echo "Invalid option for $task: $1" >&2; return 2 ;;
                esac
                shift; continue ;;
            --train-seconds|--stride|--fps|--coordinate-scale|--added-noise-level|--pca-noise-level|\
            --confidence-threshold|--error-slope|--error-intercept|--runs-dir|--latent-dim|\
            --min-segment-frames|--interpolate-gap-frames|--gap-factor) ;;
            --ar-noise-level|--slds-noise-level|--seed|--ar-iters|--fit-iters|--kappa|--ar-kappa-factor)
                [[ $task != pca ]] || { echo "Invalid option for PCA: $flag" >&2; return 2; } ;;
            --target-duration|--max-frames|--kappa-min|--kappa-max|--num-kappas)
                [[ $task == kappa_scan ]] || { echo "$flag requires the scan wrapper" >&2; return 2; } ;;
            --num-models|--save-every|--apply-iters|--apply-batch-size|--posterior-burn-in|\
            --posterior-samples|--posterior-steps-per-sample)
                [[ $task == train ]] || { echo "$flag requires the train wrapper" >&2; return 2; } ;;
            --) shift; positional+=("$@"); legacy=0; break ;;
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
            --latent-dim) latent=$value ;;
            --kappa)
                if [[ $task == train ]]; then kappa=$value; else fit_options+=("$flag=$value"); fi ;;
            *) fit_options+=("$flag=$value") ;;
        esac
    done
    set -- "${positional[@]}"

    # Preserve FILE ... LATENT_DIM [KAPPA] and allow FILE ... with no numeric arguments.
    if (( legacy && $# >= 2 )) && [[ $task == kappa_scan && ${!#} =~ ^[0-9]+$ ]]; then
        [[ -z $latent ]] || { echo "Specify latent dimension once" >&2; return 2; }
        latent=${!#}
        set -- "${@:1:$#-1}"
    elif (( legacy && $# >= 3 )) && [[ $task == train && ${@: -2:1} =~ ^[0-9]+$ ]]; then
        [[ -z $latent && -z $kappa ]] || { echo "Specify latent dimension and kappa once" >&2; return 2; }
        latent=${@: -2:1}
        kappa=${!#}
        set -- "${@:1:$#-2}"
    fi
    (( $# >= 1 )) || { echo 'Expected FILE [FILE ...]' >&2; return 2; }
    if [[ $task != pca && ! $latent =~ ^[1-9][0-9]*$ ]]; then
        echo 'Supply --latent-dim N after inspecting pca_scree.pdf' >&2
        return 2
    fi
    [[ -z $latent ]] || fit_options+=("--latent-dim=$latent")
    [[ -z $kappa ]] || fit_options+=("--kappa=$kappa")

    slurm=(--ncpus 4)
    model=(exec env -u LD_LIBRARY_PATH)
    if [[ $task == pca ]]; then
        slurm+=(--ngpus 0)
        model+=(JAX_PLATFORMS=cpu)
    else
        slurm+=(--constraint "$gpu_constraint" --ngpus 1)
        model+=(JAX_PLATFORMS=cuda)
    fi
    case "$task" in
        pca)
            slurm+=(--wall-time 1:00:00 --memory 80GB)
            model+=(markolab-segment-pca) ;;
        kappa_scan)
            slurm+=(--wall-time 5:00:00 --memory 45GB)
            model+=(markolab-segment-kappa-scan) ;;
        train)
            slurm+=(--wall-time 36:00:00 --memory 45GB)
            model+=(markolab-segment-train-kpms "$apply_mode" --apply-batch-size "$apply_batch_size")
            if (( movies )); then model+=(--syllable-movies --syllable-movie-grid 4 4); fi ;;
    esac

    fit_options+=(--train-seconds="$train_seconds" --stride="$stride")
    model+=(--skip-start-seconds=1 "$precision" "${fit_options[@]}" -- "$@")
    # Quote each job argument, then escape it for create-slurm's double-quoted --wrap.
    cmd=$(python3 -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' "${model[@]}") || return
    cmd=$(printf '%s' "$cmd" | sed 's/[\\$"`]/\\&/g') || return
    markolab-cli create-slurm --prefix "module load anaconda3/2023.03; conda activate depth-keys" \
        "${slurm[@]}" "$cmd"
}
