"""TOML case files: one baseline rotor plus optional design variants.

Format (see ``examples/team421_rotor.toml``)::

    [flow]                       # required
    wind_speed = 6.0             # m/s
    density = 1.225              # kg/m^3      (optional)
    kinematic_viscosity = 1.5e-5 # m^2/s       (optional)

    [rotor]                      # required baseline
    radius = 0.5                 # m
    height = 1.0                 # m
    blades = 3
    chord = 0.075                # m  -- or give `solidity = N c / R` instead

    [airfoil]                    # optional, overrides AirfoilPolar defaults
    cl_max = 1.0

    [sweep]                      # optional
    tsr_min = 1.0
    tsr_max = 6.0
    tsr_step = 0.25

    [solver]                     # optional, overrides SolverSettings defaults
    n_tubes = 36

    [[variant]]                  # optional, any number; overrides [rotor] keys
    name = "2 blades"
    blades = 2

Unknown keys are rejected so a typo (``chrod = 0.1``) fails loudly instead of
silently running the baseline.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from .airfoil import AirfoilPolar
from .dmst import Flow, Rotor, SolverSettings


class ConfigError(ValueError):
    """Raised for malformed or physically invalid case files."""


@dataclass(frozen=True)
class Case:
    """A fully parsed case: flow, named rotors (baseline first), TSR grid, solver settings."""

    flow: Flow
    rotors: list[tuple[str, Rotor]]
    tsrs: np.ndarray
    settings: SolverSettings


_ROTOR_KEYS = {"radius", "height", "blades", "chord", "solidity"}
_SWEEP_KEYS = {"tsr_min", "tsr_max", "tsr_step"}
_DEFAULT_SWEEP = {"tsr_min": 1.0, "tsr_max": 6.0, "tsr_step": 0.25}


def _check_keys(section: str, table: dict[str, Any], allowed: set[str]) -> None:
    unknown = set(table) - allowed
    if unknown:
        raise ConfigError(f"[{section}]: unknown key(s) {sorted(unknown)}; allowed: {sorted(allowed)}")


def _dataclass_keys(cls: type) -> set[str]:
    return {f.name for f in fields(cls)}


def _build_rotor(section: str, table: dict[str, Any], airfoil: AirfoilPolar) -> Rotor:
    missing = {"radius", "height", "blades"} - set(table)
    if missing:
        raise ConfigError(f"[{section}]: missing required key(s) {sorted(missing)}")
    has_chord, has_sigma = "chord" in table, "solidity" in table
    if has_chord == has_sigma:
        raise ConfigError(f"[{section}]: give exactly one of 'chord' or 'solidity'")
    try:
        if has_sigma:
            return Rotor.from_solidity(table["radius"], table["height"], table["blades"], table["solidity"], airfoil)
        return Rotor(table["radius"], table["height"], table["blades"], table["chord"], airfoil)
    except ValueError as exc:
        raise ConfigError(f"[{section}]: {exc}") from exc


def parse_case(data: dict[str, Any]) -> Case:
    """Build a :class:`Case` from an already-loaded TOML mapping."""
    _check_keys("top level", data, {"flow", "rotor", "airfoil", "sweep", "solver", "variant"})
    for required in ("flow", "rotor"):
        if required not in data:
            raise ConfigError(f"missing required [{required}] table")

    try:
        flow_tbl = data["flow"]
        _check_keys("flow", flow_tbl, _dataclass_keys(Flow))
        flow = Flow(**flow_tbl)

        airfoil_tbl = data.get("airfoil", {})
        _check_keys("airfoil", airfoil_tbl, _dataclass_keys(AirfoilPolar))
        airfoil = AirfoilPolar(**airfoil_tbl)

        solver_tbl = data.get("solver", {})
        _check_keys("solver", solver_tbl, _dataclass_keys(SolverSettings))
        settings = SolverSettings(**solver_tbl)
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(str(exc)) from exc

    base = dict(data["rotor"])
    _check_keys("rotor", base, _ROTOR_KEYS | {"name"})
    base_name = base.pop("name", "baseline")
    rotors = [(base_name, _build_rotor("rotor", base, airfoil))]

    for i, variant in enumerate(data.get("variant", []), start=1):
        variant = dict(variant)
        _check_keys(f"variant #{i}", variant, _ROTOR_KEYS | {"name"})
        name = variant.pop("name", f"variant {i}")
        merged = dict(base)
        # A variant that sets chord replaces a baseline solidity and vice versa.
        if "chord" in variant or "solidity" in variant:
            merged.pop("chord", None)
            merged.pop("solidity", None)
        merged.update(variant)
        rotors.append((name, _build_rotor(f"variant '{name}'", merged, airfoil)))

    sweep_tbl = {**_DEFAULT_SWEEP, **data.get("sweep", {})}
    _check_keys("sweep", sweep_tbl, _SWEEP_KEYS)
    tsrs = tsr_grid(sweep_tbl["tsr_min"], sweep_tbl["tsr_max"], sweep_tbl["tsr_step"])
    return Case(flow=flow, rotors=rotors, tsrs=tsrs, settings=settings)


def tsr_grid(tsr_min: float, tsr_max: float, tsr_step: float) -> np.ndarray:
    """Inclusive, evenly spaced tip-speed-ratio grid."""
    if not (tsr_min > 0 and tsr_max >= tsr_min and tsr_step > 0):
        raise ConfigError(f"need 0 < tsr_min <= tsr_max and tsr_step > 0; got {tsr_min}, {tsr_max}, {tsr_step}")
    n = int(np.floor((tsr_max - tsr_min) / tsr_step + 1e-9)) + 1
    return tsr_min + tsr_step * np.arange(n)


def load_case(path: str | Path) -> Case:
    """Read and validate a TOML case file."""
    path = Path(path)
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: invalid TOML: {exc}") from exc
    return parse_case(data)
