"""Compatibility imports for the 1D CNN model and training helpers."""

from src.m02_cnn1d.model import CNNTrainer, PhysiologicalWindowDataset, Small1DCNN, set_seed

__all__ = ["CNNTrainer", "PhysiologicalWindowDataset", "Small1DCNN", "set_seed"]
