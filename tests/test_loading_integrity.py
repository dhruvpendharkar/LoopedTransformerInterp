import pytest
import torch

from inkling_interp.model_wrapper import validate_loading_info


@pytest.mark.parametrize(
    "field", ["missing_keys", "mismatched_keys", "error_msgs", "conversion_errors"]
)
def test_incomplete_or_failed_conversion_cannot_reach_experiments(field):
    value = (
        {"model.layers.6.mlp.experts": "conversion failed"}
        if field == "conversion_errors"
        else ["bad weight"]
    )
    with pytest.raises(RuntimeError, match="integrity"):
        validate_loading_info({field: value})


def test_auxiliary_weights_are_recorded_without_masking_missing_weights():
    summary = validate_loading_info({"missing_keys": set(), "unexpected_keys": {"draft.weight"}})
    assert summary["unexpected_keys"] == ["draft.weight"]
    assert summary["missing_keys"] == []


def test_real_transformers_checkpoint_roundtrip_has_clean_loading_report(tmp_path, wrapper):
    wrapper.model.save_pretrained(tmp_path)
    loaded, info = type(wrapper.model).from_pretrained(
        tmp_path, output_loading_info=True, use_kernels=False, experts_implementation="eager"
    )
    summary = validate_loading_info(info)
    assert summary["unexpected_keys"] == []
    original = wrapper.model.state_dict()
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, original[name], atol=0, rtol=0)
