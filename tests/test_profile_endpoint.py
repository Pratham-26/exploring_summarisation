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
