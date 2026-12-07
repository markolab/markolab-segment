#!/usr/bin/env bash
# Print sbatch commands for a matched 2 x 2 cable-noise comparison.
# Usage: bash kpms-cable-noise-grid.sh FILE [FILE ...] [--stride N] LATENT_DIM KAPPA
set -e

if (( $# < 3 )); then
    echo "Usage: bash $0 FILE [FILE ...] [--stride N] LATENT_DIM KAPPA" >&2
    exit 2
fi
source "$(dirname "${BASH_SOURCE[0]}")/kpms-slurm.sh"
root="$(dirname "$1")/cable_noise_grid"

printf '#!/usr/bin/env bash\nset -e\n'
for slope in -0.5 -1.25; do
    for intercept in 0.25 0.50; do
        make_kpmoseq_train --error-slope "$slope" --error-intercept "$intercept" \
            --runs-dir "$root/slope_${slope}_intercept_${intercept}" \
            --num-models 1 --no-posterior-average --fit-iters 150 --train-seconds 60 "$@"
    done
done
