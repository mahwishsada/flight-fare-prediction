"""Flight fare preprocessing and model evaluation."""

from .model import Evaluation, clean_flights, parse_duration, train_and_evaluate

__all__ = ["Evaluation", "clean_flights", "parse_duration", "train_and_evaluate"]
