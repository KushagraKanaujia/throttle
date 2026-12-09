import pytest

from throttle.own import stacks


def test_every_stack_has_info_and_targets_cover_all():
    assert set(stacks.STACK_INFO) == set(stacks.STACKS)
    assert stacks.TARGETS == stacks.PROVIDERS + stacks.STACKS
    assert set(stacks.STACKS) == {"vllm", "sglang", "ollama", "lmdeploy"}
    assert set(stacks.PROVIDERS) == {"openai", "anthropic"}


def test_stack_info_is_case_insensitive_and_rejects_unknown():
    assert stacks.stack_info(" vLLM ").display == "vLLM"
    with pytest.raises(KeyError):
        stacks.stack_info("tgi")


def test_is_target():
    assert stacks.is_target("ollama")
    assert stacks.is_target("anthropic")
    assert not stacks.is_target("tgi")
