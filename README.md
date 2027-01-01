
# AudioSR: Versatile Audio Super-resolution at Scale

> [!IMPORTANT]
> **This is an independently maintained fork** of
> [haoheliu/versatile_audio_super_resolution](https://github.com/haoheliu/versatile_audio_super_resolution),
> not an official upstream distribution. Development, issues, and releases are
> managed in [this fork](https://github.com/1llum1n4t1s/KG.versatile_audio_super_resolution);
> upstream changes are not synced automatically.

[![Version](https://img.shields.io/badge/version-1.0.6-blue.svg?style=flat-square)](CHANGELOG.md)
[![PyPI](https://img.shields.io/pypi/v/kagayoi-audiosr?style=flat-square)](https://pypi.org/project/kagayoi-audiosr/)
[![Python](https://img.shields.io/badge/python-3.14-blue.svg?style=flat-square)](setup.py)

Current fork release: **1.0.6**. See the [changelog](CHANGELOG.md), the upstream [paper](https://arxiv.org/abs/2309.07314), and [audio samples](https://audioldm.github.io/audiosr).

AudioSR restores high-frequency detail from a low-pass audio condition and writes a 48 kHz result. It works with music, speech, environmental recordings, and other audio. Channel layouts are preserved.

![AudioSR visualization](visualization.png)

## What AudioSR can and cannot do

AudioSR is a generative model: it keeps the supplied low-frequency content and synthesizes plausible high-frequency detail. It cannot recover the exact information removed from the source.

The pipeline works at a fixed 48 kHz. Other input rates are resampled, which does not mean the original held recoverable information above its bandwidth. A source above 48 kHz therefore loses everything over 24 kHz unless you pass `--preserve_input_rate`, which writes at the input's own rate and puts the input's own content above 24 kHz back (a 96 kHz file is named `_AudioSR_Processed_96K`). The model generates nothing up there.

AudioSR is not a general restoration filter. It is not intended to repair time-domain losses, packet loss, or low-frequency noise. Unfamiliar cutoff patterns, such as some MP3 encodings, may produce weaker results; see [Important things to know to make AudioSR work](example/how_to_make_audiosr_work.md). Raising the sample rate does not recover information lost to low bit depth.

## Installation

AudioSR requires Python 3.14. Create and activate an isolated environment first:

```shell
uv venv --python 3.14 .venv
.venv\Scripts\Activate.ps1    # Windows PowerShell
source .venv/bin/activate     # macOS/Linux
```

Then install PyTorch, TorchVision, and TorchAudio with the command for your platform from the [official PyTorch selector](https://pytorch.org/get-started/locally/) (CPU, CUDA, macOS) or the [AMD ROCm installer](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html) (AMD GPUs and Ryzen APUs). Keep all three from the same command; their release numbers can differ. Examples, which may change as new wheels are published:

```shell
# RTX 50-series / CUDA 13.0
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

# Windows, gfx1103 (Radeon 760M/780M), ROCm 10.1
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1103]==2.13.0+rocm10.1.0" "torchvision[device-gfx1103]==0.28.0+rocm10.1.0" "torchaudio==2.11.0.2+rocm10.1.0"
```

Install this fork:

```shell
python -m pip install kagayoi-audiosr

# Or the latest source:
python -m pip install git+https://github.com/1llum1n4t1s/KG.versatile_audio_super_resolution.git
```

The PyPI distribution is `kagayoi-audiosr`; the Python import and command are `audiosr`. The separate `audiosr==0.0.7` distribution is the older upstream release.

### Model downloads and disk space

The first run downloads the selected checkpoint (approximately 6.18 GB each) from Hugging Face and then reuses the cache. The cache is below `~/.cache/huggingface/hub` by default; set `HF_HOME` to move it. Leave room for the model and temporary output.

## Command-line usage

Supply one file with `-i`, or a newline-separated list with `-il`. Results are written below `./output/<timestamp>` by default. Listed files that share a name get a numbered suffix (`_2`, `_3`, ...). `audiosr` and `python -m audiosr` are equivalent; `--help` lists every option.

```shell
audiosr -i path/to/input.wav
audiosr -il batch.lst --model_name speech -s ./output

# Long audio, overlap-and-add; chunk duration must exceed overlap duration
audiosr -i long_recording.wav --chunking --chunk_duration 15 --overlap_duration 2
```

| Option | Default | Description |
| --- | ---: | --- |
| `-i`, `--input_audio_file` | — | One input audio file. |
| `-il`, `--input_file_list` | — | Text file with one input path per line. |
| `-s`, `--save_path` | `./output` | Parent directory for timestamped output. |
| `--model_name` | `basic` | `basic` or `speech`. |
| `--ckpt-path` | automatic download | Local base checkpoint (`.safetensors` or PyTorch, loaded with `weights_only=True`). |
| `--config` | model default | Model configuration YAML for a local base. |
| `--lora` | off | Codec-restoration adapter; requires the exact training base and configuration. See [adapter usage](docs/lora_training.md#apply-an-adapter). |
| `-d`, `--device` | `auto` | `auto`, `cpu`, `cuda`, `cuda:N`, or `mps`. |
| `--ddim_steps` | `50` | Sampling steps, 1 to 1000. More steps usually take longer. |
| `--sampler` | `ddim` | `ddim`, `dpmpp2m`, or `ddpm`. `ddpm` always runs 1000 steps with `trailing` spacing, ignoring `--ddim_steps` and `--discretize`. |
| `--ddim_eta` | `1.0` | `ddim` only: `0.0` is deterministic, `1.0` is fully ancestral. |
| `--discretize` | `uniform` | Timestep spacing: `uniform`, `trailing`, or `quad`. |
| `--preserve_input_rate` | off | Write at the input's own rate instead of 48 kHz. |
| `--calibration` | off | Path to a learned output calibration. |
| `-gs`, `--guidance_scale` | `3.5` | Adherence to the low-pass audio condition; try 2.5–5.0 by ear. |
| `--seed` | `42` | Integer seed for reproducible sampling. |
| `--suffix` | `_AudioSR_Processed_48K` | Suffix appended to the output filename. |
| `--chunking` | off | Enable long-audio chunking. |
| `--chunk_duration`, `--overlap_duration` | `15`, `2` | Chunk length and cross-fade overlap in seconds. |

### Devices

`auto` selects the CUDA/HIP device when available, then Apple MPS, then CPU. ROCm is exposed through `torch.cuda`, so ROCm users select `cuda` or `cuda:N`. MPS support depends on the PyTorch build and hardware. DirectML is not supported.

### Samplers and step count

The default (`ddim`, `--ddim_eta 1.0`, 50 steps) keeps improving with more steps. `dpmpp2m` converges in far fewer:

```shell
audiosr -i path/to/input.wav --sampler dpmpp2m --ddim_steps 30
```

When lowering `--ddim_steps` to a divisor of 1000 (20, 25, 50, ...), use `--discretize trailing`; the default `uniform` spacing stops short of the noisiest timestep, which degrades low step counts badly:

```shell
audiosr -i path/to/input.wav --ddim_steps 20 --discretize trailing
```

At 50 steps, `trailing` measured better on piano and worse on speech, so compare on your own material.

### Output calibration

Calibration tempers the model's measured 10–28 dB overshoot in the generated band. The package ships one at `audiosr.bundled_calibration_path()`; train your own with `tools/train_calibration.py`. The bundled predictor was trained on piano, synthesizer, and orchestra excerpts plus speech from the [つくよみちゃんコーパス](https://tyc.rei-yumesaki.net/material/corpus/) (CV.夢前黎) and [VCTK](https://datashare.ed.ac.uk/handle/10283/3443) (CC BY 4.0); no corpus audio is redistributed.

## Gradio demo

From a source checkout:

```shell
python app.py
```

Open the printed local URL. The demo offers both checkpoints, guidance scale, DDIM steps, timestep spacing, seeds, and GPU chunk batching (default 1; larger batches use more memory). The active model is cached until you select another.

## Troubleshooting

- **Out of memory:** keep the Gradio batch size at 1, enable CLI chunking, or reduce the chunk duration.
- **MP3 or unusual cutoff patterns:** apply a clean low-pass filter first.

## Further reading

- [Preparing training pairs](docs/training_pairs.md): aligned MP3 64/96/128 kbps pairs from lossless recordings.
- [LoRA training](docs/lora_training.md): U-Net LoRA training and applying the adapter.
- [DESIGN.md](DESIGN.md): architecture, sampler design, quality metrics, and the benchmark harness.
- [AGENTS.md](AGENTS.md): development checks, including optional ROCm hardware tests.
- [LSD calculation pitfall](example/lsd_calculation_pitfall/README.md): why energy scaling matters for fair Log Spectral Distance evaluation.
- [Original AudioSR training code](https://drive.google.com/file/d/1BaZuHbk1AfURX7SvkaD5_ZWLwun-wdpW/view?usp=drive_link) (upstream, reference only).

## Citation

```bibtex
@inproceedings{liu2024audiosr,
  title={{AudioSR}: Versatile audio super-resolution at scale},
  author={Liu, Haohe and Chen, Ke and Tian, Qiao and Wang, Wenwu and Plumbley, Mark D},
  booktitle={IEEE International Conference on Acoustics, Speech and Signal Processing},
  pages={1076--1080},
  year={2024},
  organization={IEEE}
}
```
