"""vawt_dmst -- double-multiple streamtube performance model for H-rotor VAWTs.

Implements Paraschivoiu's double-multiple streamtube (DMST) method
(Paraschivoiu 1981, NASA CP-2185; Paraschivoiu 2002, *Wind Turbine Design: With
Emphasis on Darrieus Concept*) for straight-bladed rotors.

Quick start::

    from vawt_dmst import Rotor, Flow, sweep, peak
    rotor = Rotor(radius=0.5, height=1.0, blades=3, chord=0.075)
    best = peak(sweep(rotor, Flow(wind_speed=6.0), [2, 2.5, 3, 3.5, 4]))
    print(best.tsr, best.cp)
"""

from .airfoil import AirfoilPolar
from .dmst import Flow, HalfSolution, OperatingPoint, Rotor, SolverSettings, peak, solve, sweep

__version__ = "0.1.0"

__all__ = [
    "AirfoilPolar",
    "Flow",
    "HalfSolution",
    "OperatingPoint",
    "Rotor",
    "SolverSettings",
    "peak",
    "solve",
    "sweep",
    "__version__",
]
