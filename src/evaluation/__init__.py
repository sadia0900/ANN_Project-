"""Evaluation metrics, patient-level bootstrap CIs, and calibration analysis."""

from .calibration import TemperatureScaler, compute_ece, save_reliability_diagram
from .metrics import (
    compute_classification_metrics,
    patient_bootstrap_ci,
    save_confusion_matrix_plot,
)

__all__ = [
    "compute_classification_metrics",
    "patient_bootstrap_ci",
    "save_confusion_matrix_plot",
    "compute_ece",
    "TemperatureScaler",
    "save_reliability_diagram",
]
