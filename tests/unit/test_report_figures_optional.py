"""Report chart fragments degrade gracefully when plotly is absent.

The slim Docker image omits plotly (largest venv package); reports must
still render, just without overlay-histogram fragments.
"""

import sys
from typing import Any
from unittest.mock import MagicMock

from modeldriftwatch.app.services.reports.builder import _feature_figures


def test_feature_figures_empty_when_plotly_missing(monkeypatch: Any) -> None:
    monkeypatch.setitem(sys.modules, "plotly", None)
    monkeypatch.setitem(sys.modules, "plotly.graph_objects", None)
    result = _feature_figures(MagicMock(), MagicMock(), ["temperature"])
    assert result == {}
