import types

import pytest
import torch

from audiosr.latent_diffusion.modules.attention import CrossAttention
from audiosr.lora import inject_lora, load_lora, save_lora


def _model(query_dim=8, checkpoint="a"):
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.diffusion_model = torch.nn.Sequential(
        CrossAttention(query_dim, heads=2, dim_head=4)
    )
    model._audiosr_base_metadata = {"checkpoint_sha256": checkpoint}
    return model


@pytest.fixture
def trained(tmp_path):
    model = _model()
    inject_lora(model, rank=2, alpha=4.0)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("lora_B"):
                parameter.normal_()
    path = tmp_path / "adapter.safetensors"
    save_lora(model, path, {"step": 3})
    return types.SimpleNamespace(model=model, path=path)


def test_saved_adapter_reproduces_the_trained_output(trained):
    restored = _model()
    metadata = load_lora(restored, trained.path)
    value = torch.randn(1, 3, 8)

    assert metadata["step"] == 3
    torch.testing.assert_close(
        restored.model.diffusion_model(value), trained.model.model.diffusion_model(value)
    )


@pytest.mark.parametrize("changes", [{"checkpoint": "b"}, {"query_dim": 16}])
def test_adapter_is_rejected_by_a_different_base(trained, changes):
    other = _model(**changes)

    with pytest.raises(ValueError, match="does not match the base model"):
        load_lora(other, trained.path)

    assert not any("lora_" in name for name, _ in other.named_parameters())


def test_save_rejects_nonfinite_weights_without_writing(trained, tmp_path):
    with torch.no_grad():
        trained.model.model.diffusion_model[0].to_q.lora_A[0, 0] = float("nan")
    path = tmp_path / "broken.safetensors"

    with pytest.raises(ValueError, match="Nonfinite"):
        save_lora(trained.model, path)

    assert not path.exists()
