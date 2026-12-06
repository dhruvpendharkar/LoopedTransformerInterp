import json

import pytest


@pytest.fixture
def tiny_runtime():
    import torch
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    from inkling_eval.runtime import ModelWrapper

    torch.set_num_threads(1)
    torch.manual_seed(17)
    config = Inkling2LoopTextConfig(
        hidden_size=16,
        vocab_size=40,
        unpadded_vocab_size=40,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=8,
        n_routed_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=12,
        d_rel=4,
        rel_extent=8,
        loop_gate_rank=4,
        eos_token_id=0,
    )
    config._experts_implementation = "eager"
    model = Inkling2LoopForCausalLM(config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "message_gate" in name or name.endswith("query"):
                parameter.normal_(0, 0.12)

    class Tokenizer:
        all_special_ids = [0]

        def apply_chat_template(self, messages, **kwargs):
            return (
                "Thinking effort level: 0<|end_message|>" + json.dumps(messages) + "<|end_message|>"
            )

        def __call__(self, text, **kwargs):
            return dict(input_ids=torch.tensor([[1, 2, 3, 4, 5]]))

        def decode(self, ids, **kwargs):
            return "A" * len(ids)

    return ModelWrapper(model, Tokenizer(), {})


def test_actual_inkling_loop_capture_is_complete_and_does_not_change_logits(tiny_runtime):
    import torch

    from inkling_eval.policy import LoopCapture

    runtime = tiny_runtime
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.inference_mode(), runtime.passes(3):
        baseline = runtime.model(input_ids=ids, use_cache=False).logits
        with LoopCapture(runtime) as capture:
            actual = runtime.model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
    assert capture.pass_index == 3
    assert set(capture.features) == {
        "input_mean",
        "input_last",
        "final_norm",
        *[f"pass_{p}_{kind}" for p in (1, 2, 3) for kind in ("partial", "blocks")],
    }
    assert capture.features["pass_1_partial"].shape == (16,)
    assert capture.features["pass_1_blocks"].shape[-1] == 16
    assert not capture.handles
    assert not (capture.features["pass_1_partial"] == capture.features["pass_3_partial"]).all()


def test_agent_captures_only_available_prefix_before_action_generation(tiny_runtime):
    from inkling_eval.policy import InklingPolicy, render_messages

    messages = [dict(role="system", content="unique-ablation"), dict(role="user", content="task")]
    assert "unique-ablation" in render_messages(tiny_runtime.tokenizer, messages)
    before = tiny_runtime.config.loop_num_passes
    actor = InklingPolicy(
        tiny_runtime, dict(passes=3, temperature=0, max_context_tokens=64, max_new_tokens=2), 17
    )
    decision = actor.decide(messages)
    assert decision.metadata["prefix_token_ids"] == [1, 2, 3, 4, 5]
    assert decision.metadata["feature_position"] == "last_prefix_token_before_first_action_token"
    assert tiny_runtime.config.loop_num_passes == before
    assert all(not layer._forward_hooks for layer in tiny_runtime.llm.layers)


def test_context_overflow_is_rejected_without_truncation(tiny_runtime):
    from inkling_eval.policy import InklingPolicy

    actor = InklingPolicy(
        tiny_runtime, dict(passes=3, temperature=0, max_context_tokens=6, max_new_tokens=2), 17
    )
    with pytest.raises(ValueError, match="no truncation"):
        actor.decide([])
