"""hmas: Holistic Model Assessment of AI weather forecasts.

The analysis of Garg, Gergel, Shao and Yacalis, "The training recipe matters more than the architecture in AI weather
prediction" (Communications Earth & Environment): spectral activity and information on the sphere, grid-point skill,
physical balance, energy and stability, extremes and tail calibration, ensembles, shared error, cyclone tracking and
genesis, the seven-component Holistic Model Assessment Score (HMAS), attribution of variance, and the paper's figures.

    import hmas
    cfg = hmas.load_config()          # packaged defaults + ./hmas.toml or $HMAS_CONFIG
    reg = hmas.PAPER                  # the paper's 14 forecasts, 30 start dates and cases

Command line: ``hmas --help``.
"""
from ._version import __version__
from .config import Config, load_config
from .registry import PAPER, Model, Registry, load_registry

__all__ = ["__version__", "Config", "load_config", "PAPER", "Model", "Registry", "load_registry"]
