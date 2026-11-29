"""Tokenization guardrails tested without a downloaded checkpoint/tokenizer."""

import pytest
import torch

from inkling_interp.datasets import Example
from inkling_interp.model_wrapper import InvalidExample


class CharacterTokenizer:
    all_special_ids = []

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def __call__(self, text, **kwargs):
        ids = torch.tensor([self.encode(text)])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class Template:
    def __init__(self, with_header=False, ignore_effort=False):
        self.with_header, self.ignore_effort = with_header, ignore_effort

    def apply_chat_template(self, messages, reasoning_effort, **kwargs):
        effort = "0" if reasoning_effort == "none" or self.ignore_effort else "0.9"
        out = f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        out += f"<|message_user|><|content_text|>{messages[0]['content'][0]['text']}<|end_message|>"
        return out + ("<|message_model|><|content_text|>" if self.with_header else "")


@pytest.mark.parametrize("with_header", [False, True])
def test_assistant_header_and_zero_effort(wrapper, with_header):
    wrapper.tokenizer = CharacterTokenizer()
    wrapper.processor = Template(with_header)
    wrapper.settings = dict(max_tokens=2048, require_single_token=True, assistant_prefill="auto")
    e = wrapper.encode(Example("a", "math", "Q?", "B", "C"))
    assert e.rendered.endswith("<|message_model|><|content_text|>")
    assert e.rendered.count("<|message_model|>") == 1
    assert e.target == ord("B") and e.bridge == ord("C")


def test_multitoken_and_ignored_effort_are_rejected(wrapper):
    wrapper.tokenizer = CharacterTokenizer()
    wrapper.processor = Template()
    wrapper.settings = dict(max_tokens=2048, require_single_token=True)
    with pytest.raises(InvalidExample, match="2 tokens"):
        wrapper.encode(Example("a", "math", "Q?", "12"))
    wrapper.processor = Template(ignore_effort=True)
    with pytest.raises(RuntimeError, match="ignores"):
        wrapper.encode(Example("a", "math", "Q?", "B"))
