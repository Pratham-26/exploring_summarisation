import pytest
from profile_endpoint import parse_nvidia_smi_mib


def test_parse_single_value():
    assert parse_nvidia_smi_mib("4521\n") == 4521


def test_parse_strips_whitespace_and_units_line():
    # noheader,nounits variant: just the number, possibly with spaces
    assert parse_nvidia_smi_mib("  4521  \n") == 4521


def test_parse_takes_first_gpu_line():
    assert parse_nvidia_smi_mib("1000\n2000\n") == 1000


def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        parse_nvidia_smi_mib("not-a-number\n")


from profile_endpoint import (
    build_canned_prompts,
    aggregate_results,
    render_markdown_report,
    RequestResult,
)


def test_canned_prompts_have_no_think_token():
    for messages in build_canned_prompts():
        blob = str(messages)
        assert "<|think|>" not in blob
        assert len(messages) >= 2  # system + user at least


def test_aggregate_computes_throughput_and_percentiles():
    rs = [
        RequestResult(prompt_index=0, latency_s=2.0, ttft_s=0.1, completion_tokens=100, error=None),
        RequestResult(prompt_index=1, latency_s=4.0, ttft_s=0.2, completion_tokens=200, error=None),
    ]
    agg = aggregate_results(rs, vram_peak_mib=4000, phase="baseline", concurrency=2)
    assert agg["n_ok"] == 2 and agg["n_failed"] == 0
    assert agg["vram_peak_mib"] == 4000
    # throughput = total tokens / max wall = 300 / 4.0
    assert agg["throughput_tok_s"] == pytest.approx(75.0)
    assert agg["latency_p50_s"] is not None
    assert agg["latency_p95_s"] is not None


def test_aggregate_handles_all_failures():
    rs = [RequestResult(prompt_index=0, latency_s=0.0, ttft_s=None, completion_tokens=0, error="500")]
    agg = aggregate_results(rs, vram_peak_mib=4000, phase="baseline", concurrency=2)
    assert agg["n_ok"] == 0 and agg["n_failed"] == 1
    assert agg["throughput_tok_s"] == 0.0


def test_render_report_contains_phase_and_metrics():
    rs = [RequestResult(prompt_index=0, latency_s=2.0, ttft_s=0.1, completion_tokens=100, error=None)]
    agg = aggregate_results(rs, vram_peak_mib=4000, phase="mtp", concurrency=1)
    md = render_markdown_report(agg)
    assert "## Profiling report" in md
    assert "phase: `mtp`" in md
    assert "vram_peak_mib" in md
