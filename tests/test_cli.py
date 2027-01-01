import importlib.util
import runpy
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest
from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = ROOT / "audiosr" / "__main__.py"


@pytest.fixture(autouse=True)
def input_files(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in ("input.wav", "song.wav", "first.wav", "second.wav"):
        (tmp_path / name).touch()


def load_cli_module():
    """Load the CLI source without importing audiosr's model package."""
    spec = importlib.util.spec_from_file_location("audiosr_cli_test_module", CLI_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_parser_requires_one_input_and_rejects_both():
    parser = load_cli_module().build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args([])
    with pytest.raises(SystemExit):
        parser.parse_args(["-i", "input.wav", "-il", "inputs.txt"])

    args = parser.parse_args(
        [
            "--input_file_list",
            "inputs.txt",
            "--chunking",
            "--chunk_duration",
            "11",
            "--overlap_duration",
            "3",
        ]
    )
    assert args.input_file_list == "inputs.txt"
    assert args.input_audio_file is None
    assert args.chunking is True
    assert args.chunk_duration == 11
    assert args.overlap_duration == 3


@pytest.mark.parametrize("steps", ["0", "1001", "not-an-integer"])
def test_parser_rejects_ddim_steps_outside_sampler_range(steps):
    parser = load_cli_module().build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["-i", "input.wav", "--ddim_steps", steps])


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_parser_accepts_any_integer_seed(seed):
    args = load_cli_module().build_parser().parse_args(
        ["-i", "input.wav", "--seed", str(seed)]
    )

    assert args.seed == seed


def test_main_forwards_chunking_arguments_and_skips_blank_list_entries(
    monkeypatch, tmp_path
):
    cli = load_cli_module()
    read_list = Mock(return_value=["", "  ", "first.wav", "\t", "second.wav"])
    super_resolution_long_audio = Mock(return_value="waveform")
    save_wave = Mock()

    fake_audiosr = _fake_audiosr(Mock(), Mock(), save_wave)
    build_model = fake_audiosr.build_model
    fake_audiosr.read_list = read_list
    fake_audiosr.super_resolution_long_audio = super_resolution_long_audio
    fake_torch = SimpleNamespace(set_float32_matmul_precision=Mock())
    monkeypatch.setitem(sys.modules, "audiosr", fake_audiosr)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    status = cli.main(
        [
            "-il",
            "inputs.txt",
            "-s",
            str(tmp_path),
            "--model_name",
            "speech",
            "-d",
            "cpu",
            "--ddim_steps",
            "17",
            "--sampler",
            "dpmpp2m",
            "--ddim_eta",
            "0.0",
            "--discretize",
            "trailing",
            "-gs",
            "4.25",
            "--seed",
            "99",
            "--suffix",
            "_out",
            "--chunking",
            "--chunk_duration",
            "11",
            "--overlap_duration",
            "3",
        ]
    )

    assert status == 0
    build_model.assert_called_once_with(model_name="speech", device="cpu")
    super_resolution_long_audio.assert_has_calls(
        [
            call(
                "model",
                "first.wav",
                seed=99,
                guidance_scale=4.25,
                ddim_steps=17,
                sampler="dpmpp2m",
                ddim_eta=0.0,
                discretize="trailing",
                chunk_duration_s=11,
                overlap_duration_s=3,
            ),
            call(
                "model",
                "second.wav",
                seed=99,
                guidance_scale=4.25,
                ddim_steps=17,
                sampler="dpmpp2m",
                ddim_eta=0.0,
                discretize="trailing",
                chunk_duration_s=11,
                overlap_duration_s=3,
            ),
        ]
    )
    assert save_wave.call_count == 2
    assert all(call.kwargs["samplerate"] == 48000 for call in save_wave.call_args_list)


def test_main_forwards_standard_processing_arguments(monkeypatch, tmp_path):
    cli = load_cli_module()
    super_resolution = Mock(return_value="waveform")
    fake_audiosr = _fake_audiosr(super_resolution, Mock(), Mock())
    fake_torch = SimpleNamespace(set_float32_matmul_precision=Mock())
    monkeypatch.setitem(sys.modules, "audiosr", fake_audiosr)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert cli.main(["-i", "input.wav", "-s", str(tmp_path)]) == 0

    super_resolution.assert_called_once_with(
        "model",
        "input.wav",
        seed=42,
        guidance_scale=3.5,
        ddim_steps=50,
        sampler="ddim",
        ddim_eta=1.0,
        discretize="uniform",
        latent_t_per_second=12.8,
    )


def test_parser_rejects_unknown_sampler_and_negative_eta():
    cli = load_cli_module()
    parser = cli.build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["-i", "input.wav", "--sampler", "euler"])
    with pytest.raises(SystemExit):
        parser.parse_args(["-i", "input.wav", "--ddim_eta", "-0.5"])
    with pytest.raises(SystemExit):
        parser.parse_args(["-i", "input.wav", "--ddim_eta", "nan"])
    with pytest.raises(SystemExit):
        parser.parse_args(["-i", "input.wav", "--discretize", "leading"])


def test_setup_metadata_and_requirements_are_synchronized(monkeypatch):
    captured = {}

    def fake_setup(**kwargs):
        captured.update(kwargs)

    fake_setuptools = ModuleType("setuptools")
    fake_setuptools.setup = fake_setup
    fake_setuptools.find_packages = lambda: ["audiosr"]
    monkeypatch.setitem(sys.modules, "setuptools", fake_setuptools)
    namespace = runpy.run_path(str(ROOT / "setup.py"))

    requirements = {
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert set(namespace["REQUIRED"]) == requirements
    torch_requirements = {
        requirement.name: requirement
        for requirement in map(Requirement, namespace["REQUIRED"])
        if requirement.name in {"torch", "torchvision", "torchaudio"}
    }
    supported_versions = {
        "cpu": ("2.15.0", "0.29.2", "2.11.1"),
        "cuda": ("2.14.1", "0.29.1", "2.11.0"),
        "amd-current": (
            "2.14.0+rocm10.1.0",
            "0.29.0a0+rocm10.1.0",
            "2.11.0.3",
        ),
        "amd-gfx1103": (
            "2.12.0+rocm7.14.0",
            "0.27.0+rocm7.14.0",
            "2.11.0+rocm7.14.0",
        ),
    }
    for platform, versions in supported_versions.items():
        for name, version in zip(("torch", "torchvision", "torchaudio"), versions):
            assert torch_requirements[name].specifier.contains(
                version, prereleases=True
            ), (platform, name, version)
    assert captured["install_requires"] == namespace["REQUIRED"]
    assert captured["name"] == "kagayoi-audiosr"
    assert captured["python_requires"] == ">=3.14,<3.15"
    assert [
        classifier
        for classifier in captured["classifiers"]
        if classifier.startswith("Programming Language :: Python :: 3.")
    ] == ["Programming Language :: Python :: 3.14"]
    assert captured["version"] == "1.0.5"
    assert captured["url"] == "https://github.com/1llum1n4t1s/KG.versatile_audio_super_resolution"
    assert captured["author_email"] == ""
    assert captured["maintainer"] == "Kagayoi"
    assert captured["maintainer_email"] == "contact@kagayoi.com"
    assert captured["project_urls"] == {
        "Changelog": "https://github.com/1llum1n4t1s/KG.versatile_audio_super_resolution/blob/main/CHANGELOG.md",
        "Issues": "https://github.com/1llum1n4t1s/KG.versatile_audio_super_resolution/issues",
        "Source": "https://github.com/1llum1n4t1s/KG.versatile_audio_super_resolution",
    }
    assert captured["extras_require"]["test"] == ["pytest>=9.2.0,<10"]
    assert captured["entry_points"] == {
        "console_scripts": ["audiosr=audiosr.__main__:main"]
    }
    assert "scripts" not in captured
    assert "cmdclass" not in captured


def test_build_system_declares_modern_setuptools():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["build-system"]["requires"] == [
        "setuptools>=84.2.1",
        "wheel>=0.48",
    ]
    assert pyproject["build-system"]["build-backend"] == "setuptools.build_meta"


def test_module_help_does_not_import_model_pipeline():
    code = (
        "import runpy, sys; "
        "sys.argv = ['audiosr', '--help']; "
        "runpy.run_module('audiosr', run_name='__main__')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0
    assert "--input_audio_file" in completed.stdout
    assert "Loading AudioSR" not in completed.stdout + completed.stderr


def test_legacy_preprocessing_exports_remain_available():
    import audiosr

    for name in (
        "read_audio_file",
        "lowpass_filtering_prepare_inference",
        "wav_feature_extraction",
        "normalize_wav",
        "pad_wav",
    ):
        assert callable(getattr(audiosr, name))


def _fake_audiosr(super_resolution, restore_high_rate, save_wave):
    fake = ModuleType("audiosr")
    fake.build_model = Mock(return_value="model")
    fake.get_time = Mock(return_value="timestamp")
    fake.read_list = Mock()
    fake.restore_high_rate = restore_high_rate
    fake.calibrate_output = Mock()
    fake.save_wave = save_wave
    fake.super_resolution = super_resolution
    fake.super_resolution_long_audio = Mock()
    return fake


def test_the_output_rate_defaults_to_the_model_rate(monkeypatch, tmp_path):
    cli = load_cli_module()
    save_wave = Mock()
    restore_high_rate = Mock()
    monkeypatch.setitem(
        sys.modules,
        "audiosr",
        _fake_audiosr(Mock(return_value="waveform"), restore_high_rate, save_wave),
    )
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(set_float32_matmul_precision=Mock())
    )

    assert cli.main(["-i", "input.wav", "-s", str(tmp_path)]) == 0

    restore_high_rate.assert_not_called()
    assert save_wave.call_args.kwargs["samplerate"] == 48000
    assert save_wave.call_args.args[0] == "waveform"


def test_preserve_input_rate_writes_at_the_rate_the_passthrough_reports(
    monkeypatch, tmp_path
):
    """The input's own rate decides the output's, so the CLI must not assume."""
    cli = load_cli_module()
    save_wave = Mock()
    restore_high_rate = Mock(return_value=("lifted", 96000))
    monkeypatch.setitem(
        sys.modules,
        "audiosr",
        _fake_audiosr(Mock(return_value="waveform"), restore_high_rate, save_wave),
    )
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(set_float32_matmul_precision=Mock())
    )

    assert (
        cli.main(["-i", "input.wav", "-s", str(tmp_path), "--preserve_input_rate"]) == 0
    )

    restore_high_rate.assert_called_once_with("waveform", "input.wav")
    assert save_wave.call_args.args[0] == "lifted"
    assert save_wave.call_args.kwargs["samplerate"] == 96000


@pytest.mark.parametrize(
    "sample_rate,expected",
    [(48000, "_AudioSR_Processed_48K"), (96000, "_AudioSR_Processed_96K"),
     (44100, "_AudioSR_Processed_44_1K"), (192000, "_AudioSR_Processed_192K")],
)
def test_the_default_suffix_names_the_rate_it_was_written_at(sample_rate, expected):
    cli = load_cli_module()

    assert cli.rate_suffix(sample_rate) == expected


def test_the_default_suffix_follows_a_preserved_input_rate(monkeypatch, tmp_path):
    """A 96 kHz result must not be named 48K."""
    cli = load_cli_module()
    save_wave = Mock()
    monkeypatch.setitem(
        sys.modules,
        "audiosr",
        _fake_audiosr(
            Mock(return_value="waveform"), Mock(return_value=("lifted", 96000)), save_wave
        ),
    )
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(set_float32_matmul_precision=Mock())
    )

    assert (
        cli.main(["-i", "song.wav", "-s", str(tmp_path), "--preserve_input_rate"]) == 0
    )

    assert save_wave.call_args.kwargs["name"] == "song_AudioSR_Processed_96K"


def test_an_explicit_suffix_is_left_alone(monkeypatch, tmp_path):
    cli = load_cli_module()
    save_wave = Mock()
    monkeypatch.setitem(
        sys.modules,
        "audiosr",
        _fake_audiosr(
            Mock(return_value="waveform"), Mock(return_value=("lifted", 96000)), save_wave
        ),
    )
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(set_float32_matmul_precision=Mock())
    )

    assert (
        cli.main(
            ["-i", "song.wav", "-s", str(tmp_path), "--preserve_input_rate",
             "--suffix", "_mine"]
        )
        == 0
    )

    assert save_wave.call_args.kwargs["name"] == "song_mine"


def _install_fake_runtime(monkeypatch, fake_audiosr):
    monkeypatch.setitem(sys.modules, "audiosr", fake_audiosr)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(set_float32_matmul_precision=Mock())
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["-i", "missing.wav"],
        ["-i", "input.wav", "--calibration", "missing.pt"],
        ["-i", "input.wav", "--guidance_scale", "nan"],
        ["-i", "input.wav", "--chunking", "--chunk_duration", "0"],
        ["-i", "input.wav", "--chunking", "--overlap_duration", "-1"],
        ["-i", "input.wav", "--chunking", "--overlap_duration", "15"],
    ],
)
def test_main_rejects_unusable_arguments_before_building_a_model(
    monkeypatch, tmp_path, arguments
):
    fake_audiosr = _fake_audiosr(Mock(), Mock(), Mock())
    _install_fake_runtime(monkeypatch, fake_audiosr)
    output = tmp_path / "output"

    with pytest.raises(SystemExit) as error:
        load_cli_module().main([*arguments, "-s", str(output)])

    assert error.value.code == 2
    fake_audiosr.build_model.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize(
    "names,suffix,expected",
    [
        (("song.wav", "Song.flac"), "_x", ["song_x", "Song_x_2"]),
        (("song.wav", "song.wav.flac"), "", ["song", "song_2"]),
        (("one.wav", "two.wav"), "/r", ["r", "r_2"]),
        (("\u304c.wav", "\u304b\u3099.wav"), "", ["\u304c", "\u304b\u3099_2"]),
    ],
)
def test_main_keeps_results_with_the_same_file_name_apart(
    monkeypatch, tmp_path, names, suffix, expected
):
    paths = [tmp_path / folder / name for folder, name in zip("ab", names)]
    for path in paths:
        path.parent.mkdir()
        path.touch()
    save_wave = Mock()
    fake_audiosr = _fake_audiosr(Mock(return_value="waveform"), Mock(), save_wave)
    fake_audiosr.read_list = Mock(return_value=[str(path) for path in paths])
    _install_fake_runtime(monkeypatch, fake_audiosr)

    load_cli_module().main(["-il", "inputs.txt", "-s", str(tmp_path), "--suffix", suffix])

    assert [item.kwargs["name"] for item in save_wave.call_args_list] == expected


def test_main_does_not_reuse_a_directory_created_in_the_same_second(
    monkeypatch, tmp_path
):
    save_wave = Mock()
    _install_fake_runtime(
        monkeypatch, _fake_audiosr(Mock(return_value="waveform"), Mock(), save_wave)
    )
    cli = load_cli_module()

    for _ in range(2):
        cli.main(["-i", "input.wav", "-s", str(tmp_path)])

    assert [item.kwargs["savepath"] for item in save_wave.call_args_list] == [
        str(tmp_path / "timestamp"),
        str(tmp_path / "timestamp_2"),
    ]


def test_an_empty_save_path_means_the_current_directory(monkeypatch, tmp_path):
    source = tmp_path / "input.wav"
    source.touch()
    monkeypatch.chdir(tmp_path)
    save_wave = Mock()
    _install_fake_runtime(
        monkeypatch, _fake_audiosr(Mock(return_value="waveform"), Mock(), save_wave)
    )

    load_cli_module().main(["-i", str(source), "-s", ""])

    assert (tmp_path / "timestamp").is_dir()
