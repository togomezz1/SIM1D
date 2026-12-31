"""SIM1D: simulador 1D de celdas solares (Poisson y deriva-difusión)."""

from .model import Conditions, Contact, Defect, Device, Layer, load, load_example, save
from .simulation import Metrics, Result, run

__version__ = "0.1.0"
__all__ = ["Conditions", "Contact", "Defect", "Device", "Layer", "Metrics", "Result", "load", "load_example", "run", "save"]
