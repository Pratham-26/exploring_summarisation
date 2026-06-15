import pytest
from serve_llamacpp import ServeConfig, build_argv


def _cfg(**kw):
    base = dict(
        bin_path="llama-server", repo_id="unsloth/gemma-4-E2B-it-qat-GGUF",
        quant="UD-Q4_K_XL", host="127.0.0.1", port=8080, ngl=999,
        flash_attn=True, ctx_total=32768, parallel=2, kv_type="q8_0",
        threads=4, jinja=True,
    )
    base.update(kw)
    return ServeConfig(**base)


def test_argv_baseline_has_no_mtp_flags():
    argv = build_argv("baseline", _cfg())
    assert "--spec-type" not in argv
    assert "--spec-draft-n-max" not in argv


def test_argv_hf_token_is_repo_colon_quant():
    argv = build_argv("baseline", _cfg())
    i = argv.index("-hf")
    assert argv[i + 1] == "unsloth/gemma-4-E2B-it-qat-GGUF:UD-Q4_K_XL"


def test_argv_mtp_adds_spec_flags():
    argv = build_argv("mtp", _cfg())
    i = argv.index("--spec-type")
    assert argv[i + 1] == "draft-mtp"
    j = argv.index("--spec-draft-n-max")
    assert argv[j + 1] == "4"


def test_argv_reflects_kv_and_parallel_overrides():
    argv = build_argv("baseline", _cfg(parallel=3, kv_type="q4_0"))
    assert argv[argv.index("--parallel") + 1] == "3"
    assert argv[argv.index("--cache-type-k") + 1] == "q4_0"
    assert argv[argv.index("--cache-type-v") + 1] == "q4_0"


def test_argv_jinja_off_omits_flag():
    argv = build_argv("baseline", _cfg(jinja=False))
    assert "--jinja" not in argv


def test_argv_rejects_unknown_phase():
    with pytest.raises(ValueError):
        build_argv("nope", _cfg())


def test_argv_reasoning_off_by_default():
    # thinking-OFF is the endpoint's hard contract; enforced at the server.
    argv = build_argv("baseline", _cfg())
    i = argv.index("--reasoning")
    assert argv[i + 1] == "off"


def test_argv_reasoning_can_be_overridden():
    argv = build_argv("baseline", _cfg(reasoning="on"))
    i = argv.index("--reasoning")
    assert argv[i + 1] == "on"
