import pytest
import torch
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

from inkling_interp.model_wrapper import Encoded, ModelWrapper


class TestTokenizer:
    all_special_ids = []

    def decode(self, ids):
        return "A"


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


@pytest.fixture
def wrapper():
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
    # HF initializes message/depth queries and final gate projections at zero.
    # Nonzero gates and queries make identity/ablation assertions consequential.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "message_gate" in name or name.endswith("query"):
                parameter.normal_(0, 0.12)
    return ModelWrapper(model, TestTokenizer(), {})


@pytest.fixture
def encoded():
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    return Encoded({"input_ids": ids, "attention_mask": torch.ones_like(ids)}, 6, 7, [6], 5, "test")
