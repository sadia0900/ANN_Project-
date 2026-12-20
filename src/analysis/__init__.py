"""E5 error and signal-quality analysis, plus the saliency checks against QRS complexes."""

from .error_analysis import (beat_mask, beat_sample_indices, confusion_table,
                             error_rate_by, load_beat_times)

__all__ = ["load_beat_times", "beat_sample_indices", "beat_mask", "confusion_table", "error_rate_by"]
