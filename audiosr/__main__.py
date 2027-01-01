#!/usr/bin/env python3
import argparse
import logging
import math
import os
import sys
import unicodedata

from audiosr.naming import output_stem
from audiosr.sampling import (
    DEFAULT_DISCRETIZATION,
    DEFAULT_SAMPLER,
    SUPPORTED_DISCRETIZATIONS,
    SUPPORTED_SAMPLERS,
)


def _ddim_eta(value):
    try:
        eta = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("DDIM eta must be a number") from exc
    if not eta == eta or eta in (float("inf"), float("-inf")):
        raise argparse.ArgumentTypeError("DDIM eta must be finite")
    if eta < 0:
        raise argparse.ArgumentTypeError("DDIM eta must not be negative")
    return eta


def _ddim_steps(value):
    try:
        steps = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("DDIM steps must be an integer") from exc
    if not 1 <= steps <= 1000:
        raise argparse.ArgumentTypeError("DDIM steps must be between 1 and 1000")
    return steps


def _guidance_scale(value):
    try:
        scale = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("guidance scale must be a number") from exc
    if not math.isfinite(scale):
        raise argparse.ArgumentTypeError("guidance scale must be finite")
    return scale


DEFAULT_SUFFIX = "_AudioSR_Processed_48K"


def rate_suffix(sample_rate):
    """Return the default suffix for a result written at ``sample_rate``."""
    return f"_AudioSR_Processed_{f'{sample_rate / 1000:g}'.replace('.', '_')}K"


def build_parser():
    """Build the command-line parser without importing the model stack."""
    parser = argparse.ArgumentParser(
        description="Run AudioSR super resolution on one or more audio files."
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "-i",
        "--input_audio_file",
        type=str,
        help="Input audio file for audio super resolution",
    )
    input_group.add_argument(
        "-il",
        "--input_file_list",
        type=str,
        help="A file that contains all audio files that need to perform audio super resolution",
    )

    parser.add_argument(
        "-s",
        "--save_path",
        type=str,
        help="The path to save model output",
        default="./output",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        help="The checkpoint you gonna use",
        default="basic",
        choices=["basic", "speech"],
    )
    parser.add_argument("--lora", type=str, default=None,
                        help="Codec-restoration LoRA .safetensors adapter for this base model.")
    parser.add_argument("--ckpt-path", type=str, default=None, help="Local base checkpoint.")
    parser.add_argument("--config", type=str, default=None, help="Model configuration YAML for the base checkpoint.")
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        help="The device for computation. If not specified, the script will automatically choose the device based on your environment.",
        default="auto",
    )
    parser.add_argument(
        "--ddim_steps",
        type=_ddim_steps,
        default=50,
        help="The sampling step for DDIM (1-1000)",
    )
    parser.add_argument(
        "--sampler",
        type=str,
        default=DEFAULT_SAMPLER,
        choices=list(SUPPORTED_SAMPLERS),
        help=(
            "Sampling algorithm. 'ddim' keeps the established schedule; "
            "'dpmpp2m' solves the probability-flow ODE and needs far fewer steps"
        ),
    )
    parser.add_argument(
        "--ddim_eta",
        type=_ddim_eta,
        default=1.0,
        help=(
            "How stochastic each DDIM update is: 0.0 is deterministic and 1.0 "
            "is fully ancestral. Only the ddim sampler uses it"
        ),
    )
    parser.add_argument(
        "--discretize",
        type=str,
        default=DEFAULT_DISCRETIZATION,
        choices=list(SUPPORTED_DISCRETIZATIONS),
        help=(
            "Timestep spacing. 'uniform' keeps the established schedule but "
            "stops short of the noisiest timestep when a step count above 1 "
            "divides 1000; 'trailing' always reaches it"
        ),
    )
    parser.add_argument(
        "-gs",
        "--guidance_scale",
        type=_guidance_scale,
        default=3.5,
        help="Strength of the low-pass audio conditioning (typically 2.5 to 5.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Change this value (any integer number) will lead to a different generation result.",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        help="Suffix for the output file",
        default=DEFAULT_SUFFIX,
    )
    parser.add_argument(
        "--chunking",
        action="store_true",
        help="Enable chunking for long audio files.",
    )
    parser.add_argument(
        "--chunk_duration",
        type=int,
        default=15,
        help="Chunk duration in seconds for long audio processing.",
    )
    parser.add_argument(
        "--overlap_duration",
        type=int,
        default=2,
        help="Overlap duration in seconds for long audio processing.",
    )
    parser.add_argument(
        "--calibration",
        type=str,
        default=None,
        help=(
            "Path to a learned output calibration (tools/train_calibration.py). "
            "Pulls the restored envelope toward what the source predicts; "
            "off by default."
        ),
    )
    parser.add_argument(
        "--preserve_input_rate",
        action="store_true",
        help=(
            "Write the result at the input's own sample rate instead of 48 kHz, "
            "keeping whatever the input carried above 24 kHz. The model works at "
            "48 kHz and generates nothing above 24 kHz either way."
        ),
    )

    return parser


def _validate_arguments(parser, args, files_todo):
    if not files_todo:
        parser.error("input file list does not contain any paths")
    missing = [path for path in files_todo if not os.path.isfile(path)]
    if missing:
        parser.error("input audio file not found: " + ", ".join(missing))
    for option, path in (
        ("--lora", args.lora),
        ("--ckpt-path", args.ckpt_path),
        ("--config", args.config),
        ("--calibration", args.calibration),
    ):
        if path is not None and not os.path.isfile(path):
            parser.error(f"{option} file not found: {path}")
    if args.chunking:
        if args.chunk_duration <= 0:
            parser.error("--chunk_duration must be positive")
        if not 0 <= args.overlap_duration < args.chunk_duration:
            parser.error(
                "--overlap_duration must be non-negative and less than --chunk_duration"
            )


def _create_run_directory(parent, timestamp):
    os.makedirs(parent or ".", exist_ok=True)
    attempt = 1
    while True:
        name = timestamp if attempt == 1 else f"{timestamp}_{attempt}"
        path = os.path.join(parent, name)
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            attempt += 1


def _name_key(name):
    return unicodedata.normalize("NFC", name).casefold()


def _unique_name(name, used_names):
    stem = output_stem(name)
    candidate, number = stem, 1
    while _name_key(candidate) in used_names:
        number += 1
        candidate = f"{stem}_{number}"
    used_names.add(_name_key(candidate))
    return candidate


def main(argv=None):
    """Run AudioSR and return a process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    import torch
    from audiosr import (
        build_model,
        get_time,
        calibrate_output,
        read_list,
        restore_high_rate,
        save_wave,
        super_resolution,
        super_resolution_long_audio,
    )

    matplotlib_logger = logging.getLogger("matplotlib")
    matplotlib_logger.setLevel(logging.WARNING)

    torch.set_float32_matmul_precision("high")
    random_seed = args.seed
    sample_rate = 48000
    latent_t_per_second = 12.8
    guidance_scale = args.guidance_scale

    if args.input_file_list is not None:
        print("Processing the audio files listed in %s" % args.input_file_list)
        files_todo = [path.strip() for path in read_list(args.input_file_list) if path.strip()]
    else:
        files_todo = [args.input_audio_file]

    _validate_arguments(parser, args, files_todo)
    save_path = _create_run_directory(args.save_path, get_time())

    model_options = {"lora_path": args.lora} if args.lora is not None else {}
    if args.ckpt_path is not None:
        model_options["ckpt_path"] = args.ckpt_path
    if args.config is not None:
        model_options["config"] = args.config
    audiosr = build_model(model_name=args.model_name, device=args.device, **model_options)

    used_names = set()
    for input_file in files_todo:
        if args.chunking:
            waveform = super_resolution_long_audio(
                audiosr,
                input_file,
                seed=random_seed,
                guidance_scale=guidance_scale,
                ddim_steps=args.ddim_steps,
                sampler=args.sampler,
                ddim_eta=args.ddim_eta,
                discretize=args.discretize,
                chunk_duration_s=args.chunk_duration,
                overlap_duration_s=args.overlap_duration,
            )
        else:
            waveform = super_resolution(
                audiosr,
                input_file,
                seed=random_seed,
                guidance_scale=guidance_scale,
                ddim_steps=args.ddim_steps,
                sampler=args.sampler,
                ddim_eta=args.ddim_eta,
                discretize=args.discretize,
                latent_t_per_second=latent_t_per_second,
            )
        if args.calibration is not None:
            waveform = calibrate_output(waveform, input_file, args.calibration)
        output_rate = sample_rate
        if args.preserve_input_rate:
            waveform, output_rate = restore_high_rate(waveform, input_file)

        suffix = args.suffix
        if suffix == DEFAULT_SUFFIX and output_rate != sample_rate:
            suffix = rate_suffix(output_rate)
        name = _unique_name(
            os.path.splitext(os.path.basename(input_file))[0] + suffix, used_names
        )

        save_wave(
            waveform,
            inputpath=input_file,
            savepath=save_path,
            name=name,
            samplerate=output_rate,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
