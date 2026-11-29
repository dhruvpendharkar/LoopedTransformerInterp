import pytest
import torch

from inkling_interp.coda_lens import run_coda
from inkling_interp.gate_logger import GateLogger
from inkling_interp.interventions import BankCapture, BankPatch, GateIntervention, Intervention
from inkling_interp.metrics import input_shares, token_metrics


def test_coda_native_parity_real_24_layer_model(wrapper, encoded):
    result = run_coda(
        wrapper,
        encoded,
        dict(passes=3, visits=[5, 11, 17, 23, 29, 35, 41, 47], parity_tolerance=1e-5),
    )
    boundaries = [r for r in result["readouts"] if "native_max_abs_error" in r]
    assert [r["pass_index"] for r in boundaries] == [1, 2, 3]
    assert all(r["native_max_abs_error"] < 1e-5 for r in boundaries)
    assert result["readouts"][-1]["final_max_abs_error"] < 1e-5
    assert wrapper.config.loop_num_passes == 3


def test_gate_readouts_preserve_logits_and_shares(wrapper, encoded):
    baseline = wrapper.forward(encoded, 3)
    with GateLogger(wrapper, save_vectors=True) as logger:
        logged = wrapper.forward(encoded, 3)
    torch.testing.assert_close(logged, baseline, atol=0, rtol=0)
    assert len(logger.records) == len(logger.routing) == 96
    assert len(logger.vectors) == 96
    assert {r["pass"] for r in logger.records} == {2, 3}
    assert {r["pass"] for r in logger.routing} == {2, 3}
    assert {r["layer"] for r in logger.records} == set(range(6, 18))
    for r in logger.records:
        assert abs(sum(r["shares"].values()) - 1) < 1e-4
        assert r["forget_l2"] > 0
    for r in logger.routing:
        assert abs(r["beta_2"] + r["beta_3"] - 1) < 1e-6


@pytest.mark.parametrize("positions", ["final", "all"])
def test_interventions_identity_and_effect(wrapper, encoded, positions):
    baseline = wrapper.forward(encoded, 3)
    spec = Intervention("identity", "scale_message", scale=1, positions=positions)
    with GateIntervention(wrapper, spec) as intervention:
        identity = wrapper.forward(encoded, 3)
    assert intervention.hits == 96
    torch.testing.assert_close(identity, baseline, atol=0, rtol=0)
    for spec in [
        Intervention("noerase", "no_erase", passes=(2,), channels=("q",), positions=positions),
        Intervention("ablate", "scale_message", scale=0, positions=positions),
    ]:
        with GateIntervention(wrapper, spec) as intervention:
            changed = wrapper.forward(encoded, 3)
        assert intervention.hits > 0
        assert not torch.equal(changed, baseline)
    # Hook removal must restore exact baseline behavior.
    torch.testing.assert_close(wrapper.forward(encoded, 3), baseline, atol=0, rtol=0)


def test_noerase_preserves_gain_and_other_positions(wrapper, encoded):
    gate = wrapper.llm.layers[6].q_message_gate
    baseline = []
    handle = gate.register_forward_hook(
        lambda m, a, o: baseline.append((a[0].clone(), a[1].clone(), o.clone()))
    )
    wrapper.forward(encoded, 2)
    handle.remove()
    changed = []
    with GateIntervention(
        wrapper, Intervention("noerase", "no_erase", passes=(2,), channels=("q",))
    ):
        handle = gate.register_forward_hook(lambda m, a, o: changed.append(o.clone()))
        wrapper.forward(encoded, 2)
        handle.remove()
    x, m, out = baseline[0]
    with torch.no_grad():
        projection = gate.down_proj(
            torch.cat([gate.norm(x.float()), gate.norm(m.float())], -1).to(
                gate.down_proj.weight.dtype
            )
        ).float()
        gain = gate.message_gate_proj(projection).tanh()
    torch.testing.assert_close(changed[0][:, -1], (x.float() + gain * m.float())[:, -1])
    torch.testing.assert_close(changed[0][:, :-1], out[:, :-1], atol=0, rtol=0)


def test_mean_message_is_mean_of_gated_write(wrapper, encoded):
    with GateLogger(wrapper, True) as logger:
        baseline = wrapper.forward(encoded, 3)
    # Per-prompt mean equal to its original gated writes must be a no-op.
    with GateIntervention(wrapper, Intervention("mean", "mean_message"), logger.vectors):
        patched = wrapper.forward(encoded, 3)
    torch.testing.assert_close(patched, baseline, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="final"):
        Intervention("badmean", "mean_message", positions="all")


@pytest.mark.parametrize("positions", ["final", "all"])
def test_bank_capture_patch_identity_and_pass_skipping(wrapper, encoded, positions):
    with BankCapture(wrapper) as capture:
        baseline = wrapper.forward(encoded, 3)
    assert set(capture.banks) == {2, 3}
    for target in (2, 3):
        with BankPatch(wrapper, capture.banks[target], target, positions) as patch:
            identity = wrapper.forward(encoded, 3)
        torch.testing.assert_close(identity, baseline, atol=0, rtol=0)
        assert patch.hits == 12
    native = wrapper.forward(encoded, 2)
    with BankPatch(wrapper, capture.banks[3], 2, positions):
        skipped = wrapper.forward(encoded, 2)
    assert not torch.equal(native, skipped)


def test_hook_cleanup_after_exception(wrapper, encoded):
    baseline = wrapper.forward(encoded, 3)
    with pytest.raises(RuntimeError, match="intentional"):
        with GateLogger(wrapper):
            raise RuntimeError("intentional")
    torch.testing.assert_close(wrapper.forward(encoded, 3), baseline, atol=0, rtol=0)


def test_metric_full_vocabulary_and_signed_share():
    row = token_metrics(torch.tensor([3.0, 2.0, 1.0, 0.0]), 1, {"bridge": 2})
    assert row["prediction"] == 0 and row["target_rank"] == 2
    assert row["margin"] == -1 and not row["correct"]
    assert row["tracked"]["bridge"]["rank"] == 3
    shares = input_shares(
        {"positive": torch.tensor([[2.0]]), "negative": torch.tensor([[-1.0]])},
        torch.tensor([[1.0]]),
    )
    assert shares == {"positive": 2.0, "negative": -1.0}


def test_accelerate_dispatch_hook_compatibility(wrapper, encoded):
    from accelerate import dispatch_model

    baseline = wrapper.forward(encoded, 3)
    dispatch_model(wrapper.model, device_map={"": "cpu"}, force_hooks=True)
    result = run_coda(
        wrapper, encoded, dict(passes=3, visits=[17, 29, 41, 47], parity_tolerance=1e-5)
    )
    with GateLogger(wrapper) as logger:
        actual = wrapper.forward(encoded, 3)
    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
    assert len(logger.records) == 96
    assert result["readouts"][0]["parity_ok"]


def test_special_token_is_valid_intervention_outcome(wrapper, encoded):
    wrapper.tokenizer.all_special_ids = list(range(40))
    with pytest.raises(RuntimeError, match="answer-boundary"):
        wrapper.forward(encoded, 3)
    assert wrapper.forward(encoded, 3, validate_answer_boundary=False).shape == (40,)


def test_multimodal_checkpoint_layout_text_forward(wrapper, encoded):
    from transformers import (
        Inkling2LoopConfig,
        Inkling2LoopForConditionalGeneration,
        Inkling2VisionConfig,
    )

    from inkling_interp.model_wrapper import ModelWrapper

    vision = Inkling2VisionConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        patch_size=2,
        posemb_grid_size=2,
        projection_hidden_dim=16,
        text_hidden_size=16,
    )
    config = Inkling2LoopConfig(text_config=wrapper.config, vision_config=vision, image_token_id=39)
    model = Inkling2LoopForConditionalGeneration(config)
    model.model.language_model.load_state_dict(wrapper.llm.state_dict())
    model.lm_head.load_state_dict(wrapper.model.lm_head.state_dict())
    multimodal = ModelWrapper(model, wrapper.tokenizer, {})
    baseline = wrapper.forward(encoded, 3)
    torch.testing.assert_close(multimodal.forward(encoded, 3), baseline, atol=0, rtol=0)
    result = run_coda(
        multimodal, encoded, dict(passes=3, visits=[17, 29, 41, 47], parity_tolerance=1e-5)
    )
    assert all(r.get("parity_ok", True) for r in result["readouts"])
