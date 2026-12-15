"""PyTorch implementation of jBOT and EMD similarity pairing for LHC jet physics."""

from jbot.models.jbot import JBOTConfig, JBOTModel, build_jbot_s, build_jbot_b
from jbot.losses.jbot_loss import JBOTLoss
from jbot.eval.anomaly_detection import AnomalyDetector

__all__ = [
    "JBOTConfig",
    "JBOTModel",
    "build_jbot_s",
    "build_jbot_b",
    "JBOTLoss",
    "AnomalyDetector",
]
