import pytest
from pathlib import Path

from pinc.data.loaders import SUPPORTED_PPI_SOURCES, load_ppi_network


def test_supported_sources_are_ppi_only():
    keys = set(SUPPORTED_PPI_SOURCES)
    assert "ppi" in keys
    assert "string" in keys
    assert "cora" not in keys


def test_unknown_source_raises():
    with pytest.raises(ValueError, match="Unknown PPI source"):
        load_ppi_network("Cora", "data/real")
