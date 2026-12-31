"""SIM1D: simulador 1D de celdas solares (Poisson y deriva-difusión)."""

from .model import (Conditions, Contact, Defect, Device, Grading, Grain, Interface, Lateral, Layer, Level, OpticalLayer, Span, Surface,
                    load, load_example, save)
from .simulation import Metrics, Result, run

__version__ = "0.2.0"
__all__ = ["Conditions", "Contact", "Defect", "Device", "Grading", "Grain", "Interface", "Lateral", "Layer", "Level", "Metrics",
           "OpticalLayer", "Result", "Span", "Surface", "load", "load_example", "run", "save"]
