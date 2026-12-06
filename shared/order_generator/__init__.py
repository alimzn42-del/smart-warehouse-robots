"""Order generator package (A4). Public API: generate, validate."""
from .generator import generate, save_scenario, summary
from .validator import load_scenario, validate

__all__ = ["generate", "save_scenario", "summary", "load_scenario", "validate"]
