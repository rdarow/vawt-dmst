"""Case-file parsing and the command-line interface."""

import csv
import io
from pathlib import Path

import pytest

from vawt_dmst.cli import main, run_case
from vawt_dmst.config import ConfigError, load_case, parse_case

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "team421_rotor.toml"

MINIMAL = {
    "flow": {"wind_speed": 6.0},
    "rotor": {"radius": 0.5, "height": 1.0, "blades": 3, "chord": 0.075},
}


def test_example_case_parses():
    case = load_case(EXAMPLE)
    names = [n for n, _ in case.rotors]
    assert names[0] == "baseline 3-blade"
    assert len(case.rotors) == 5
    rotors = dict(case.rotors)
    assert rotors["2-blade, same chord"].blades == 2
    assert rotors["2-blade, same chord"].chord == pytest.approx(0.075)
    assert rotors["3-blade, sigma 0.25"].chord == pytest.approx(0.25 * 0.5 / 3)
    assert case.tsrs[0] == pytest.approx(1.0) and case.tsrs[-1] == pytest.approx(5.0)
    assert len(case.tsrs) == 17


def test_minimal_case_uses_defaults():
    case = parse_case(MINIMAL)
    assert case.flow.density == pytest.approx(1.225)
    assert case.settings.n_tubes == 36
    assert case.tsrs[0] == pytest.approx(1.0) and case.tsrs[-1] == pytest.approx(6.0)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda d: d["rotor"].update(chrod=0.1), "unknown key"),
        (lambda d: d["rotor"].update(solidity=0.3), "exactly one"),
        (lambda d: d["rotor"].pop("radius"), "missing required"),
        (lambda d: d.pop("flow"), r"\[flow\]"),
        (lambda d: d["flow"].update(wind_speed=-1.0), "wind_speed"),
        (lambda d: d.update(sweep={"tsr_min": 3.0, "tsr_max": 2.0}), "tsr_min"),
        (lambda d: d.update(variant=[{"name": "x", "blade": 2}]), "unknown key"),
    ],
)
def test_bad_cases_rejected(mutate, match):
    data = {k: dict(v) for k, v in MINIMAL.items()}
    mutate(data)
    with pytest.raises(ConfigError, match=match):
        parse_case(data)


def test_variant_solidity_replaces_baseline_chord():
    data = {**MINIMAL, "variant": [{"name": "s", "solidity": 0.6}]}
    rotor = dict(parse_case(data).rotors)["s"]
    assert rotor.solidity == pytest.approx(0.6)


def test_run_case_prints_tables_and_summary():
    out = io.StringIO()
    results = run_case(parse_case({**MINIMAL, "sweep": {"tsr_min": 2.0, "tsr_max": 4.0, "tsr_step": 0.5}}), out)
    text = out.getvalue()
    assert "Design comparison" in text and "baseline" in text
    assert "FAIL" not in text
    assert len(results[0][2]) == 5


def test_cli_run_with_csv(tmp_path, capsys):
    csv_path = tmp_path / "out.csv"
    assert main(["run", str(EXAMPLE), "--brief", "--csv", str(csv_path)]) == 0
    out = capsys.readouterr().out
    assert "baseline 3-blade" in out and "TSR_opt" in out
    rows = list(csv.DictReader(csv_path.open()))
    assert len(rows) == 5 * 17
    assert all(r["converged"] == "True" for r in rows)


def test_cli_sweep(capsys):
    code = main(["sweep", "--radius", "0.5", "--height", "1", "--blades", "3", "--solidity", "0.3",
                 "--wind", "6", "--tsr-min", "3", "--tsr-max", "4", "--tsr-step", "0.5"])
    assert code == 0
    assert "sigma=Nc/R=0.300" in capsys.readouterr().out


def test_cli_reports_bad_input(tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text("[flow]\nwind_speed = 6\n")
    assert main(["run", str(bad)]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["run", str(tmp_path / "missing.toml")]) == 2
