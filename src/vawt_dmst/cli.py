"""Command-line interface: ``python -m vawt_dmst {run,sweep} ...``.

* ``run CASE.toml``   -- baseline + variants from a case file, Cp(TSR) tables and a
  side-by-side design summary (blade count, chord, solidity).
* ``sweep``           -- one rotor given entirely on the command line.
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from pathlib import Path
from typing import Sequence, TextIO

from . import __version__
from .config import Case, ConfigError, load_case, tsr_grid
from .dmst import Flow, OperatingPoint, Rotor, SolverSettings, peak, sweep


def _status(p: OperatingPoint) -> str:
    if not p.converged:
        return "FAIL"
    n_bis = int(p.upwind.bisected.sum() + p.downwind.bisected.sum())
    return f"ok ({n_bis} bisect)" if n_bis else "ok"


def format_table(name: str, rotor: Rotor, flow: Flow, points: list[OperatingPoint]) -> str:
    """Per-TSR performance table for one rotor."""
    head = (
        f"== {name}: N={rotor.blades}, c={rotor.chord * 1000:.1f} mm, R={rotor.radius:g} m, "
        f"H={rotor.height:g} m, sigma=Nc/R={rotor.solidity:.3f}, V={flow.wind_speed:g} m/s =="
    )
    cols = f"{'TSR':>5} {'Cp':>7} {'Cq':>7} {'CT':>6} {'P [W]':>8} {'rpm':>6} {'Re_c':>8}  status"
    rows = [
        f"{p.tsr:5.2f} {p.cp:7.4f} {p.cq:7.4f} {p.thrust_coefficient:6.3f} {p.power:8.2f} "
        f"{p.rpm:6.0f} {p.chord_reynolds:8.2e}  {_status(p)}"
        for p in points
    ]
    return "\n".join([head, cols, *rows])


def format_summary(results: list[tuple[str, Rotor, list[OperatingPoint]]]) -> str:
    """One line per design: peak Cp, optimum TSR and the power/speed there."""
    cols = (
        f"{'design':<24} {'N':>2} {'c [mm]':>7} {'sigma':>6} {'Cp_max':>7} {'TSR_opt':>7} "
        f"{'P_opt [W]':>9} {'rpm':>5} {'Re_c':>8}"
    )
    lines = ["== Design comparison (peak of each Cp-TSR curve) ==", cols]
    for name, rotor, points in results:
        best = peak(points)
        lines.append(
            f"{name[:24]:<24} {rotor.blades:>2} {rotor.chord * 1000:7.1f} {rotor.solidity:6.3f} "
            f"{best.cp:7.4f} {best.tsr:7.2f} {best.power:9.2f} {best.rpm:5.0f} {best.chord_reynolds:8.2e}"
        )
        if best is points[0] or best is points[-1]:
            lines.append(f"{'':<24}    ^ peak is at the edge of the TSR sweep; widen [sweep]")
    return "\n".join(lines)


def write_csv(path: Path, results: list[tuple[str, Rotor, list[OperatingPoint]]]) -> None:
    """Write every operating point of every design to a CSV file."""
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["design", "blades", "chord_m", "solidity", "tsr", "cp", "cq", "ct",
             "power_w", "torque_nm", "rpm", "chord_reynolds", "converged"]
        )
        for name, rotor, points in results:
            for p in points:
                w.writerow(
                    [name, rotor.blades, f"{rotor.chord:.6g}", f"{rotor.solidity:.6g}", f"{p.tsr:.6g}",
                     f"{p.cp:.6g}", f"{p.cq:.6g}", f"{p.thrust_coefficient:.6g}", f"{p.power:.6g}",
                     f"{p.torque:.6g}", f"{p.rpm:.6g}", f"{p.chord_reynolds:.6g}", p.converged]
                )


def run_case(case: Case, out: TextIO, brief: bool = False) -> list[tuple[str, Rotor, list[OperatingPoint]]]:
    """Solve every design in ``case`` and print tables + summary to ``out``."""
    results = []
    with warnings.catch_warnings():
        # Non-convergence is reported in the table's status column instead.
        warnings.simplefilter("ignore", RuntimeWarning)
        for name, rotor in case.rotors:
            points = sweep(rotor, case.flow, case.tsrs, case.settings)
            results.append((name, rotor, points))
            if not brief:
                print(format_table(name, rotor, case.flow, points), end="\n\n", file=out)
    print(format_summary(results), file=out)
    if any(not p.converged for _, _, pts in results for p in pts):
        print("\nWARNING: some operating points did not converge (status FAIL); do not use them.", file=out)
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vawt_dmst",
        description="Double-multiple streamtube (Paraschivoiu) Cp-TSR prediction for H-rotor VAWTs.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run a TOML case file (baseline + variants)")
    p_run.add_argument("case", type=Path, help="path to the .toml case file")

    p_sw = sub.add_parser("sweep", help="sweep one rotor given on the command line")
    p_sw.add_argument("--radius", type=float, required=True, help="rotor radius R [m]")
    p_sw.add_argument("--height", type=float, required=True, help="blade span H [m]")
    p_sw.add_argument("--blades", type=int, required=True, help="number of blades N")
    size = p_sw.add_mutually_exclusive_group(required=True)
    size.add_argument("--chord", type=float, help="blade chord c [m]")
    size.add_argument("--solidity", type=float, help="solidity N c / R (sets the chord)")
    p_sw.add_argument("--wind", type=float, required=True, help="free-stream wind speed [m/s]")
    p_sw.add_argument("--density", type=float, default=1.225, help="air density [kg/m^3] (default 1.225)")
    p_sw.add_argument("--tsr-min", type=float, default=1.0)
    p_sw.add_argument("--tsr-max", type=float, default=6.0)
    p_sw.add_argument("--tsr-step", type=float, default=0.25)
    p_sw.add_argument("--tubes", type=int, default=36, help="streamtubes per half-rotor (default 36)")

    for p in (p_run, p_sw):
        p.add_argument("--csv", type=Path, help="also write all operating points to this CSV file")
        p.add_argument("--brief", action="store_true", help="print only the design summary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "run":
            case = load_case(args.case)
        else:
            if args.chord is not None:
                rotor = Rotor(args.radius, args.height, args.blades, args.chord)
            else:
                rotor = Rotor.from_solidity(args.radius, args.height, args.blades, args.solidity)
            case = Case(
                flow=Flow(args.wind, args.density),
                rotors=[("rotor", rotor)],
                tsrs=tsr_grid(args.tsr_min, args.tsr_max, args.tsr_step),
                settings=SolverSettings(n_tubes=args.tubes),
            )
    except (ConfigError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    results = run_case(case, sys.stdout, brief=args.brief)
    if args.csv:
        write_csv(args.csv, results)
        print(f"\nwrote {args.csv}")
    return 0
