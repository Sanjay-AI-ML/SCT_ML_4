"""Hand gesture recognition on the LeapGestRecog dataset.

SkillCraft ML Internship -- Task 04.

Public API
----------
>>> from src import config, data_loader, preprocessing
>>> index = data_loader.build_index(config.CFG)
"""

__version__ = "1.0.0"
__all__ = [
    "config",
    "data_loader",
    "preprocessing",
    "features",
    "models",
    "evaluate",
    "train",
    "predict",
]
