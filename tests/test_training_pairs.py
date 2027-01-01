import numpy as np
import pytest
import soundfile as sf

from tools import prepare_training_pairs


def test_prepare_never_touches_an_existing_output(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    sf.write(source / "a.wav", np.zeros(8, dtype=np.float32), 48000)
    output = tmp_path / "output"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    args = prepare_training_pairs.build_parser().parse_args(
        ["--input-dir", str(source), "--output-dir", str(output)]
    )

    with pytest.raises(ValueError, match="already exists"):
        prepare_training_pairs.prepare(args)

    assert [path.name for path in output.iterdir()] == ["keep.txt"]
