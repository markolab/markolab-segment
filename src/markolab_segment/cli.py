"""Command-line interface for fitting Keypoint-MoSeq."""

from contextlib import redirect_stdout
import logging
import os
from pathlib import Path
import sys
from time import monotonic

import click
import numpy as np

from .kpmoseq import (
    ADDED_NOISE_LEVEL,
    ANTERIOR,
    APPLY_BATCH_SIZE,
    AR_KAPPA_FACTOR,
    AR_NOISE_LEVEL,
    BODY_PARTS,
    CONFIDENCE_TEMPLATE,
    CONFIDENCE_THRESHOLD,
    COORDINATE_TEMPLATE,
    DEFAULT_INTERPOLATE_GAP_FRAMES,
    DEFAULT_KAPPA,
    DEFAULT_NUM_MODELS,
    DEFAULT_SKIP_START_SECONDS,
    DEFAULT_STRIDE,
    ERROR_INTERCEPT,
    ERROR_SLOPE,
    GAP_FACTOR,
    MIN_SEGMENT_FRAMES,
    NAN_WARNING_THRESHOLD,
    POSTERIOR,
    RECONSTRUCTION_CONFIDENCE_FACTOR,
    SCAN_AR_ITERS,
    SCAN_FIT_ITERS,
    SCAN_KAPPAS,
    SCAN_TRAIN_SECONDS,
    SESSION_KEY,
    START_TIME_KEY,
    SUBJECT_KEY,
    SYLLABLE_KEY,
    SYLLABLE_MOVIE_GRID,
    TARGET_DURATION,
    TIMESTAMP_KEY,
    TREATMENT_KEY,
    VEHICLE_LABEL,
    calibrate_noise,
    check_pca,
    estimate_fit_size,
    fit_syllables,
    jax_precision,
    scan_kappa,
)

logger = logging.getLogger(__package__)


@click.command()
@click.argument("sources", nargs=-1, type=click.Path(exists=True, path_type=Path))
@click.option("--trajectory", type=click.Choice(["original", "conservative"]), default="original", show_default=True,
              help="Read merged_keypoints_smooth or the paired merged_keypoints_conservative. "
                   "Selection runs before any optional denoising. Missing conservative data is an error.")
@click.option("--denoise", is_flag=True,
              help="Fit heading-aligned PCA to measured landmarks (camera score >= 0.5), including the tail. "
                   "Linearly fill gaps of up to five frames between trusted points on the same clock segment. "
                   "Requires left and right shoulders and hips.")
@click.option("--cable-repair", is_flag=True,
              help="Use the 99th-percentile detector for XY and local motion at the 95th percentile for Z. "
                   "Uses both ears to check the snout when available. Enables denoising with 10 PCs by default.")
@click.option("--denoise-pcs", type=click.IntRange(min=1),
              help="Maximum number of components. Defaults to 5 with --denoise and 10 with --cable-repair.")
@click.option("--detect-outliers/--no-detect-outliers", default=True, show_default=True,
              help="With --denoise, apply PCA only to brief body-landmark excursions above the cable-free "
                   "99th-percentile cutoffs. Disable to apply PCA to all supported observations.")
@click.option("--reconstruction-confidence-factor", type=click.FloatRange(0, 1),
              default=RECONSTRUCTION_CONFIDENCE_FACTOR, show_default=True,
              help="Multiply each reconstructed landmark's camera score by this factor for kinematics and fitting. "
                   "1 keeps the camera score. With --no-detect-outliers this applies to every reconstructed pose.")
@click.option("--kinematics", is_flag=True,
              help="Include confidence-masked posture, centroid speeds, body and path turning, and turning coverage.")
@click.option("--kinematics-confidence-threshold", type=click.FloatRange(min=0), default=CONFIDENCE_THRESHOLD,
              show_default=True, help="Minimum output confidence for each landmark contributing to a measure.")
@click.option("-o", "--output", default="_kpms/kinematics_dataframe.parquet", show_default=True,
              type=click.Path(dir_okay=False, path_type=Path),
              help="Frame-level Parquet file for markolab-segment-train-kpms, relative to the working directory.")
@click.option("--overwrite", is_flag=True,
              help="Replace the selected .parquet or .pq file atomically after a successful merge. "
                   "By default an existing file is left intact and the command fails.")
@click.option("--verbose/--no-verbose", default=True, help="Include debug details alongside merge progress.")
def merge_cli(sources, verbose, **options):
    """Merge 3D keypoint HDF5 files into one Parquet file.

    With no SOURCES, recursively search the current directory for merged_keypoints.h5.
    Supply files or directories to limit the search. Versioned keypoint directories
    other than v1 are skipped. Progress and diagnostics go to stderr.

    frame_id is the reference camera trigger, with gaps preserved. Older files
    without reference triggers have null IDs. For time_shift_camera, positive
    time_shift_rows and nominal time_shift_ms select later source rows.
    observation_shift_ms is the signed median movement onto the output clock
    (negative means earlier). median_skew_before_ms and median_skew_after_ms
    are camera minus reference. shifted_camera_frame_id is the source trigger
    when available. Use frame_id for verified trigger joins. No extra shift is made.
    Use separate output files for the original and conservative trajectories.

    host_clock_affected marks individual reference rows near a non-advancing
    camera host clock. host_clock_status and host_clock_event_count describe
    the recording. Filter on host_clock_affected for either trajectory.
    host_clock_camera, host_clock_source_row and host_clock_step_ms identify
    the event on affected rows. Older unchecked flags are null.

    frame_id_qc_mode records strict or relaxed trigger checks. If
    frame_id_qc_status is unreliable or missing, use session_uuid and
    reference_row within the recording. frame_id keeps the recorded trigger
    when available. frame_id_affected marks problematic labels. Do not use
    them to align other instruments.

    repeated_frame_detected and repeated_frame_cameras describe copies in
    the original videos. repeated_frame_affected also covers delayed images
    realigned after a copy. Inspect reassigned_cameras, excluded_cameras,
    aligned_camera_count, reference_source_row and reference_source_frame_id
    for the actual observations. Counts describe synchronized images before
    per-landmark checks. no_aligned_views marks null pose and kinematics.

    Both trajectories retain registration_status and registration_transform_source
    from the merged TOML. For a session_fit, registration_refit_attempted is true
    when depth-keys rejected a supplied transform. registration_supplied_file is
    the basename and registration_supplied_issues lists the rejection reasons.
    Missing fields in older recordings remain null.

    Each recording needs its matching TOML and reference-camera TIFF. The TIFF
    can sit beside the HDF5 or in the session's _bground directory. Recordings
    must share landmark names. Z is height above the floor in mm. Each landmark
    uses its highest available camera score. Denoised tables also record the
    original score and reconstruction flag for each landmark. Cable repair also
    records <part>_cable_z_repaired and, when present, snout_rejected. A rejected
    snout has missing XYZ and zero effective confidence.
    """
    from .merge import merge_keypoints

    _run(merge_keypoints, sources or (Path.cwd(),), verbose, options)


def _run(command, source, verbose, options, single_precision=None):
    os.environ.setdefault("MPLBACKEND", "Agg")
    stderr = sys.stderr
    handler = logging.StreamHandler(stderr)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    ))
    previous_level, previous_propagate = logger.level, logger.propagate
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    start = monotonic()
    try:
        logger.info("%s started for %s", command.__name__, source)
        logger.debug("Options: %s", options)
        # Keypoint-MoSeq prints some diagnostics to stdout.
        with redirect_stdout(stderr), jax_precision(single_precision):
            output = command(source, **options)
        logger.info("Finished in %.1f seconds", monotonic() - start)
    except (OSError, ValueError) as exc:
        logger.debug("Run failed after %.1f seconds", monotonic() - start, exc_info=True)
        raise click.ClickException(str(exc)) from exc
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
    click.echo(output)


_source_fps = click.option("--fps", type=click.FloatRange(min=0, min_open=True), default=100.0,
                           help="Source sampling rate in Hz.")
_inferred_fps = click.option("--fps", type=click.FloatRange(min=0, min_open=True),
                             help="Source sampling rate in Hz. Defaults to the rate inferred from Parquet timestamps.")


def _data_options(command):
    """Add recording selection and coordinate options shared by all commands."""
    options = (
        click.option("--session-key", default=SESSION_KEY, help="Column identifying each recording."),
        click.option("--timestamp-key", default=TIMESTAMP_KEY, help="Frame time column in seconds."),
        click.option("--start-time-key", default=START_TIME_KEY, help="Date column used by --since."),
        click.option("--since", type=click.DateTime(formats=["%Y-%m-%d"]),
                     help="Earliest recording date, inclusive."),
        click.option("--bodypart", "bodyparts", multiple=True, default=BODY_PARTS,
                     help="Landmark to fit. Repeat to supply a replacement list."),
        click.option("--coordinate-template", default=COORDINATE_TEMPLATE,
                     help="3D column template with {part} and {axis} fields."),
        click.option("--coordinate-scale", type=click.FloatRange(min=0, min_open=True), default=1.0,
                     help="Multiply XYZ after size normalization and before adding noise. "
                          "Use 1000 to convert mm to micrometers. Checkpoints reuse the saved scale."),
        click.option("--confidence-template", default=CONFIDENCE_TEMPLATE,
                     help="Merged confidence column template with a {part} field."),
        click.option("--confidence-threshold", type=click.FloatRange(min=0, max=1),
                     default=CONFIDENCE_THRESHOLD,
                     help="Set XYZ to NaN below this confidence, before normalization and modeling."),
        click.option("--size-normalize", is_flag=True,
                     help="Scale each mouse to the cohort median using its VEH shoulder and hip widths."),
        click.option("--subject-key", default=SUBJECT_KEY,
                     help="Mouse identity column for size normalization."),
        click.option("--treatment-key", default=TREATMENT_KEY,
                     help="Treatment column for size normalization."),
        click.option("--vehicle-label", default=VEHICLE_LABEL,
                     help="Vehicle treatment value for size normalization (case-insensitive)."),
        click.option("--exclude-subject", "exclude_subjects", multiple=True,
                     help="Leave this mouse out of a size-normalized fit and unlabeled. Repeat as needed."),
        click.option("--skip-start-seconds", type=click.FloatRange(min=0), default=DEFAULT_SKIP_START_SECONDS,
                     help="Skip this many seconds at the start of each recording before gap handling. "
                          "Use 0 to keep the start. Checkpoint labeling reuses the saved setting."),
        click.option("--include-tail", is_flag=True, help="Include the three tail landmarks."),
        click.option("--verbose/--no-verbose", default=True,
                     help="Include CLI debug messages in addition to run progress."),
    )
    for option in reversed(options):
        command = option(command)
    return command


def _sampling_options(command):
    """Parquet inputs and preprocessing shared by estimation and fitting."""
    options = (
        click.argument("sources", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path)),
        click.option("--gap-factor", type=click.FloatRange(min=1), default=GAP_FACTOR,
                     help="When --interpolate-gap-frames is 0, split gaps longer than this many source frame intervals."),
        click.option("--interpolate-gap-frames", type=click.IntRange(min=0),
                     default=DEFAULT_INTERPOLATE_GAP_FRAMES,
                     help="Bridge up to this many missing source frames and split longer gaps. "
                          "Use 0 to apply --gap-factor. Checkpoint labeling reuses the saved setting."),
        click.option("--min-segment-frames", type=click.IntRange(min=5), default=MIN_SEGMENT_FRAMES,
                     help="Minimum sampled frames per segment or training clip."),
    )
    for option in reversed(options):
        command = option(command)
    return _data_options(command)


def _recording_options(command):
    """Add model options alongside the shared recording options."""
    options = (
        click.option("--stride", type=click.IntRange(min=1), default=DEFAULT_STRIDE,
                     help="Use every Nth frame for the model."),
        click.option("--runs-dir", type=click.Path(file_okay=False, path_type=Path),
                     help="Parent folder for timestamped runs. Defaults to the directory containing the first input Parquet."),
        click.option("--anterior", "--anterior-keypoint", multiple=True, default=ANTERIOR,
                     help="Front heading landmark. Repeat for multiple landmarks."),
        click.option("--posterior", "--posterior-keypoint", multiple=True, default=POSTERIOR,
                     help="Rear heading landmark. Repeat for multiple landmarks."),
        click.option("--skeleton-edge", "skeleton_edges", type=(str, str), multiple=True,
                     help="Landmark pair to draw. Repeat to replace the default skeleton."),
        click.option("--error-slope", type=float, default=ERROR_SLOPE,
                     help="Slope of the log10 confidence-to-error regression (SLDS noise prior)."),
        click.option("--error-intercept", type=float, default=ERROR_INTERCEPT,
                     help="Intercept of the log10 confidence-to-error regression (SLDS noise prior)."),
        click.option("--added-noise-level", type=click.FloatRange(min=0),
                     help="Set all uniform noise half-widths in scaled coordinate units. "
                          "Stage-specific flags take precedence. Use 0 to disable all noise."),
        click.option("--pca-noise-level", type=click.FloatRange(min=0),
                     help=f"Noise for PCA and centroid estimation (default {ADDED_NOISE_LEVEL:g})."),
        click.option("--nan-warning-threshold", type=click.FloatRange(min=0, max=1),
                     default=NAN_WARNING_THRESHOLD,
                     help="Warn when a landmark is missing in more than this fraction of a training clip."),
        click.option("--single-precision/--double-precision", default=True,
                     help="Use JAX float32 or float64 for modeling and labeling."),
    )
    for option in reversed(options):
        command = option(command)
    return _sampling_options(command)


@click.command(context_settings={"show_default": True})
@_sampling_options
@_inferred_fps
@click.option("--stride", type=click.IntRange(min=1), multiple=True, default=tuple(range(1, 6)),
              help="Stride to estimate. Repeat to select several.")
@click.option("--latent-dim", type=click.IntRange(min=1), multiple=True, default=tuple(range(4, 11)),
              help="Latent dimension to estimate. Repeat to select several.")
@click.option("--reference-latent-dim", type=click.IntRange(min=1), default=6,
              help="Latent dimension used for the supplied GPU peak measurements.")
@click.option("--train-seconds", type=click.FloatRange(min=0),
              help="Estimate one clip length per recording half. By default, compare 25%, 50%, 75%, "
                   "and 100% of pooled recording time after warm-up. Use 0 for all usable frames.")
@click.option("--reference-peak", type=(click.IntRange(min=1), click.FloatRange(min=0, min_open=True)),
              metavar="FRAMES GIB", help="Use the training frames and peak GPU GiB of a comparable fit.")
@click.option("--apply-batch-size", type=click.IntRange(min=1), default=APPLY_BATCH_SIZE,
              help="Number of segments labeled together. The default matches the Slurm training wrapper.")
@click.option("--reference-apply-peak", type=(click.IntRange(min=1), click.FloatRange(min=0, min_open=True)),
              metavar="BATCH_FRAMES GIB", help="Largest unpadded batch and peak GPU GiB from a comparable "
              "hard-label inference run in a fresh process.")
@click.option("--exact", is_flag=True,
              help="Load keypoints and run full CPU preprocessing for an exact frame count. Uses more RAM.")
def estimate_cli(sources, verbose, **options):
    """Estimate SLDS training and hard-label inference workloads from Parquet metadata on a login node."""
    _run(estimate_fit_size, sources, verbose, options)


@click.command(context_settings={"show_default": True})
@_sampling_options
@_inferred_fps
@click.option("--stride", type=click.IntRange(min=1), default=DEFAULT_STRIDE)
@click.option("--latent-dim", type=click.IntRange(min=1), default=6)
@click.option("--anterior", multiple=True, default=ANTERIOR, help="Front heading landmark. Repeat for several.")
@click.option("--posterior", multiple=True, default=POSTERIOR, help="Rear heading landmark. Repeat for several.")
@click.option("--max-loss-fraction", type=click.FloatRange(min=0, max=1, max_open=True), default=.01,
              help="Maximum fractional loss of observed rows and estimated AR windows in suggested settings.")
@click.option("--checkpoint", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Optional checkpoint.h5 for per-state AR condition numbers.")
@click.option("--iteration", type=click.IntRange(min=0), help="Checkpoint snapshot. Defaults to the latest.")
@click.option("--runs-dir", type=click.Path(file_okay=False, path_type=Path),
              help="Parent directory for a new stability report.")
def diagnostics_cli(sources, verbose, **options):
    """Check full recordings for instability on CPU and suggest settings without fitting."""
    from .diagnostics import diagnose_stability

    _run(diagnose_stability, sources, verbose, options)


@click.command()
@click.argument("run", type=click.Path(exists=True, path_type=Path))
@click.option("--model-fps", type=click.FloatRange(min=0, min_open=True),
              help="Sampled rate after stride. Defaults to the rate saved in the run.")
@click.option("--ar-iters", type=click.IntRange(min=0),
              help="Last AR iteration when unavailable in fit_metrics.json.")
@click.option("--runs-dir", type=click.Path(file_okay=False, path_type=Path),
              help="Parent for a new report. Defaults to the directory containing the run.")
@click.option("--verbose", is_flag=True)
def diversity_cli(run, verbose, **options):
    """Track syllable diversity across all snapshots in a fit, kappa scan or checkpoint.h5 on CPU."""
    from .diversity import diagnose_diversity

    _run(diagnose_diversity, run, verbose, options)


def _sampler_options(command):
    command = click.option("--ar-noise-level", type=click.FloatRange(min=0),
                           help=f"Noise for AR initialization alone (default {AR_NOISE_LEVEL:g}).")(command)
    command = click.option("--slds-noise-level", type=click.FloatRange(min=0),
                           help=f"Injected coordinate noise for SLDS and labeling (default {ADDED_NOISE_LEVEL:g}). "
                                "Checkpoint labeling reuses the saved value.")(command)
    command = click.option("--seed", type=click.IntRange(min=0, max=2**32 - 1), default=0,
                           help="Initial model seed; multiple fits use consecutive seeds.")(command)
    command = click.option("--ar-only", is_flag=True,
                           help="Use the AR-HMM for fitting and labeling.")(command)
    command = click.option("--double-precision-ar", is_flag=True,
                           help="Use float64 for initialization and AR fitting, then float32 for full fitting "
                                "and labeling unless --double-precision is explicit.")(command)
    command = click.option("--serial", is_flag=True,
                           help="Use less GPU memory by disabling parallel message passing.")(command)
    return click.option("--ar-kappa-factor", type=click.FloatRange(min=0, min_open=True),
                        default=AR_KAPPA_FACTOR,
                        help="Multiply SLDS kappa by this for AR initialization.")(command)


@click.command(context_settings={"show_default": True})
@_recording_options
@_inferred_fps
@_sampler_options
@click.option("--latent-dim", type=click.IntRange(min=1),
              help="Number of pose PCs to use. Required for new fits. Checkpoints reuse their saved dimension.")
@click.option("--train-seconds", type=click.FloatRange(min=0), default=0,
              help="Training clip length in seconds per recording half. Use 0 for all usable frames.")
@click.option("--num-models", type=click.IntRange(min=1), default=DEFAULT_NUM_MODELS,
              help="For new runs, fit independent seeds and select one model by EML. Use 1 for a single fit.")
@click.option("--save-every", type=click.IntRange(min=0), default=50,
              help="Save training checkpoints every N iterations for convergence plots. "
                   "Use 0 to keep only each stage's final checkpoint.")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path),
              help="Output Parquet path. Defaults to syllables.parquet in the model run directory.")
@click.option("--syllable-key", default=SYLLABLE_KEY, help="Syllable column name in the output.")
@click.option("--kappa", type=click.FloatRange(min=0, min_open=True), default=DEFAULT_KAPPA,
              help="Final stickiness for ~2.4M frames at 100 Hz. Rescan for a different dataset.")
@click.option("--ar-iters", type=click.IntRange(min=1), default=50,
              help="AR fitting iterations.")
@click.option("--fit-iters", type=click.IntRange(min=1), default=500,
              help="Additional full-model iterations.")
@click.option("--apply-iters", type=click.IntRange(min=1), default=100,
              help="Inference iterations per segment for the full SLDS. AR-only uses one iteration.")
@click.option("--apply-batch-size", type=click.IntRange(min=1), default=APPLY_BATCH_SIZE,
              help="Number of segments to label together. Lower this if GPU memory is limited.")
@click.option("--apply-serial/--apply-parallel", default=None,
              help="Set message passing for labeling only. By default, follows --serial.")
@click.option("--apply-checkpoint", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Label the original Parquet files in their original order using a completed fit.")
@click.option("--posterior-average/--no-posterior-average", default=True,
              help="Average posterior samples from the selected model, add consensus_syllable to the label "
                   "Parquet and save framewise probabilities.")
@click.option("--posterior-only", is_flag=True,
              help="With --apply-checkpoint, save probabilities, consensus calls and consensus movies "
                   "for a completed fit. Existing hard labels and movies are preserved.")
@click.option("--posterior-output", type=click.Path(dir_okay=False, path_type=Path),
              help="Parquet path for probabilities and consensus_syllable. "
                   "Defaults to <label stem>_probabilities.parquet in the run.")
@click.option("--resume-posterior-from", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="With --apply-checkpoint, recover completed batches from this run's "
                   ".kpms-posterior-*/probabilities.dat. Use the original source, batch size and sampler settings.")
@click.option("--posterior-burn-in", type=click.IntRange(min=0), default=200,
              help="SLDS inference iterations before collecting posterior samples.")
@click.option("--posterior-samples", type=click.IntRange(min=1), default=100,
              help="Number of SLDS posterior samples to average. AR-only uses exact HMM marginals.")
@click.option("--posterior-steps-per-sample", type=click.IntRange(min=1), default=10,
              help="SLDS inference iterations between posterior samples.")
@click.option("--syllable-movies", is_flag=True,
              help="Save top-down and side-view grid movies for every observed syllable.")
@click.option("--consensus-movies/--no-consensus-movies", default=None,
              help="Render top and side views of posterior consensus bouts. Enabled by default with "
                   "--posterior-average or --posterior-only. Using --consensus-movies alone enables "
                   "posterior averaging. With --posterior-only, cached probabilities can be reused. "
                   "Older files yield consensus.parquet in the movie directory.")
@click.option("--consensus-movie-dir", type=click.Path(file_okay=False, path_type=Path),
              help="Consensus movie directory. Defaults to the current movie directory plus _consensus.")
@click.option("--movie-include-tail", is_flag=True,
              help="Show tail landmarks in syllable movies without adding them to the model. "
                   "Also works with --apply-checkpoint.")
@click.option("--syllable-movie-grid", type=(click.IntRange(min=1), click.IntRange(min=1)),
              default=SYLLABLE_MOVIE_GRID, metavar="ROWS COLS",
              help="Grid dimensions for --syllable-movies. Each tile is one example bout.")
def cli(sources, verbose, single_precision, **options):
    """Fit a shared Keypoint-MoSeq model across the input Parquet files and write frame-level syllables."""
    if options["apply_checkpoint"]:
        context = click.get_current_context()
        for option in ("stride", "interpolate_gap_frames", "skip_start_seconds", "min_segment_frames", "num_models"):
            if context.get_parameter_source(option) == click.core.ParameterSource.DEFAULT:
                options.pop(option)  # Reuse the checkpoint's preprocessing and selected model.
    elif options["latent_dim"] is None:
        raise click.UsageError("New fits require --latent-dim. Choose it after inspecting pca_scree.pdf.")
    _run(fit_syllables, sources, verbose, options, single_precision)


@click.command(context_settings={"show_default": True})
@_recording_options
@_inferred_fps
@_sampler_options
@click.option("--latent-dim", type=click.IntRange(min=1), required=True,
              help="Number of pose PCs to use, chosen after inspecting pca_scree.pdf.")
@click.option("--train-seconds", type=click.FloatRange(min=0), default=SCAN_TRAIN_SECONDS,
              help="Training clip length per recording half. Use 0 for all usable frames.")
@click.option("--max-frames", type=click.IntRange(min=0), default=0,
              help="Read the first N matching rows across all files before trimming and stride. "
                   "Also cap model frames after filling gaps. Use 0 for all rows.")
@click.option("--output", type=click.Path(file_okay=False, path_type=Path),
              help="Alias for --runs-dir.")
@click.option("--kappa-min", type=click.FloatRange(min=0, min_open=True), default=SCAN_KAPPAS[0],
              help="Smallest final-model kappa to scan.")
@click.option("--kappa-max", type=click.FloatRange(min=0, min_open=True), default=SCAN_KAPPAS[-1],
              help="Largest final-model kappa to scan.")
@click.option("--num-kappas", type=click.IntRange(min=2), default=len(SCAN_KAPPAS),
              help="Number of log-spaced candidates, including both endpoints.")
@click.option("--kappa", "kappas", multiple=True, type=click.FloatRange(min=0, min_open=True),
              help="Repeat to specify individual candidates instead of a range.")
@click.option("--continue-on-nan", is_flag=True,
              help="Log each candidate in fit_status.csv and continue after sampler NaNs. "
                   "Only completed fits contribute to the duration plot and summary.")
@click.option("--target-duration", type=click.FloatRange(min=0, min_open=True),
              default=TARGET_DURATION, help="Target median syllable duration in seconds.")
@click.option("--ar-iters", type=click.IntRange(min=1), default=SCAN_AR_ITERS,
              help="AR fitting iterations per candidate.")
@click.option("--fit-iters", type=click.IntRange(min=1), default=SCAN_FIT_ITERS,
              help="Additional full-model iterations per candidate.")
def scan_cli(sources, verbose, single_precision, kappas, kappa_min, kappa_max, num_kappas, **options):
    """Compare median duration (seconds) and syllable diversity across kappas.

    syllable_counts.csv records each completed AR and SLDS stage. summary.csv
    ranks completed candidates by duration and includes AR and final counts.
    Common syllables cover at least 0.5% of frames each. A warning flags
    top-five coverage of 90% or more.
    """
    if kappas:
        context = click.get_current_context()
        for name in ("kappa_min", "kappa_max", "num_kappas"):
            if context.get_parameter_source(name) != click.core.ParameterSource.DEFAULT:
                raise click.UsageError("--kappa cannot be combined with --kappa-min, --kappa-max or --num-kappas.")
    else:
        if not kappa_min < kappa_max < np.inf:
            raise click.UsageError("Provide finite endpoints with --kappa-min less than --kappa-max.")
        kappas = tuple(np.geomspace(kappa_min, kappa_max, num_kappas))
    options["kappas"] = kappas
    _run(scan_kappa, sources, verbose, options, single_precision)


@click.command(context_settings={"show_default": True})
@_recording_options
@_inferred_fps
@click.option("--latent-dim", type=click.IntRange(min=1),
              help="Optionally plot more than the first 10 pose PCs.")
@click.option("--train-seconds", type=click.FloatRange(min=0), default=0,
              help="Clip length per recording half for PCA. The default of 0 uses all usable frames at the chosen stride.")
def pca_cli(sources, verbose, single_precision, **options):
    """Inspect shared pose PCA and cumulative variance across the input Parquet files."""
    _run(check_pca, sources, verbose, options, single_precision)


@click.command(context_settings={"show_default": True})
@_data_options
@_source_fps
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--runs-dir", type=click.Path(file_okay=False, path_type=Path),
              help="Parent folder for timestamped calibration runs. Defaults to _kpms beside the input Parquet.")
@click.option("--confidence-bin-width", type=click.FloatRange(min=0, min_open=True), default=0.05,
              help="Confidence bin width; all three frames must fall in the same bin.")
@click.option("--min-bin-samples", type=click.IntRange(min=3), default=200,
              help="Minimum original-rate triplets per landmark/confidence bin.")
@click.option("--max-bin-samples", type=click.IntRange(min=3), default=20_000,
              help="Maximum retained triplets per bin for the jitter estimate.")
@click.option("--timing-tolerance", type=click.FloatRange(min=0, max=1, min_open=True, max_open=True),
              default=0.1, help="Allowed frame interval deviation as a fraction of 1/fps.")
@click.option("--seed", type=click.IntRange(min=0), default=0, help="Seed for sampling triplets.")
def calibration_cli(source, verbose, **options):
    """Estimate error slope/intercept from original-rate VEH jitter; save diagnostics without fitting."""
    _run(calibrate_noise, source, verbose, options)


if __name__ == "__main__":
    cli()
