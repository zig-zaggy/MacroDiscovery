"""Network analysis: structural position as a first-class variable."""

from .metrics import METRICS, build_graph, communities, compute_metrics
from .module import NetworkAnalysis, NetworkConfig, derived_indicators, indicator_id

__all__ = [
    "METRICS", "NetworkAnalysis", "NetworkConfig", "build_graph",
    "communities", "compute_metrics", "derived_indicators", "indicator_id",
]
