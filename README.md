# vawt-dmst — VAWT Streamtube Model

Predicts the **power coefficient vs tip-speed ratio** (Cp–λ) curve of a straight-bladed
(H-rotor) vertical-axis wind turbine using Paraschivoiu's **double-multiple streamtube
(DMST)** method. It was built for **ME 448 Senior Design, Team 421**, so the team can
compare blade count, chord and solidity on screen before cutting parts.

Inputs are rotor geometry, airfoil polar constants and wind speed. Outputs are Cp, torque
coefficient, rotor thrust coefficient, shaft power, rpm and chord Reynolds number at each
tip-speed ratio, plus a side-by-side summary of the design variants.

---

## The engineering

### Geometry and conventions

* Wind blows along +x at speed V∞. The rotor has radius R, blade span H, N blades and chord c.
* **Solidity** σ = N c / R (Paraschivoiu's convention; some texts use N c / 2R).
* **Tip-speed ratio** λ = ωR / V∞. **Swept area** A = 2RH.
* Blade azimuth θ = 0 is the most upwind point of the orbit. The upwind half is
  −π/2 < θ < π/2 and the downwind half is π/2 < θ < 3π/2.
* The rotor is split into `n_tubes` streamtubes per half. The tube through θ has
  width dy = R |cos θ| dθ. The upwind tube at θ pairs with the downwind tube at π − θ.

### Blade element (Paraschivoiu 2002, straight blade, δ = 0)

Let V be the local streamwise velocity at the actuator disc and X = ωR / V:

    W² = V² [ (X − sin θ)² + cos² θ ]                       (1)  relative velocity
    α  = atan2( cos θ , X − sin θ )                          (2)  angle of attack
    Cn = CL cos α + CD sin α                                 (3)  normal (toward axis)
    Ct = CL sin α − CD cos α                                 (4)  tangential (driving)

### Momentum balance per streamtube

Each of the N blades spends dθ / 2π of a revolution in a given tube. Setting its
time-averaged streamwise force equal to actuator-disc thrust on the tube frontal area dy
gives the blade-element thrust coefficient, based on the disc free stream V_ref:

    CT,blade = N c W² (Cn cos θ + Ct sin θ) / (2π R |cos θ| V_ref²)          (5)

    CT,momentum(a) = 4a(1 − a)                              a ≤ 0.4
                   = 8/9 + (4 − 40/9) a + (50/9 − 4) a²     a > 0.4   (Glauert/Buhl, F = 1)

Here V = (1 − a) V_ref. If the Glauert correction is dropped, (5) is exactly Paraschivoiu's
u = π / (f + π) with u = 1 − a. The test suite checks this.

* **Upwind half:** V_ref = V∞.
* **Downwind half:** V_ref = V_e = (1 − 2 a_up) V∞, the wake of the paired upwind tube.

### Solving: fixed-point iteration

In every tube (all tubes vectorised together):

    a_{k+1} = a_k + r · [ a*( CT,blade(a_k) ) − a_k ]       r = 0.3 (under-relaxation)

The loop stops when |a* − a| < 1e-7 in every tube. Fixed-point iteration only converges
where the map is contractive. Downwind tubes sitting behind a very heavily loaded upwind tube
(V_e → 0) are not contractive, and the iteration oscillates there even though a root exists.
Those tubes, and only those, are re-solved by bracketed bisection of the same equation. The
CLI reports how many tubes needed this (`ok (7 bisect)`). In practice it only happens past
the Cp peak.

### Rotor performance

    Q  = (N / 2π) Σ ½ ρ W² c H R Ct · Δθ        (both halves)
    P  = Q ω
    Cp = P / (½ ρ A V∞³)                                      (6)
    Cq = Q / (½ ρ A V∞² R) = Cp / λ

### Airfoil: thin-airfoil lift + stall cap + NACA 0018 drag polar

    |α| ≤ αs:        CL = 2π α                 CD = CD0 + k CL²        (αs = CLmax / 2π)
    αs < |α| < αd:   linear blend from (±CLmax, CD at αs) to the flat-plate values
    |α| ≥ αd:        CL = CD90 sin α cos α     CD = CD0 + CD90 sin² α  (also covers reversed flow)

Defaults are a coarse NACA 0018 fit: CLmax = 1.0, CD0 = 0.010, k = 0.020, CD90 = 1.8,
αd = 30°. Every value can be overridden in the case file.

### What the tests check against

| Check | Published answer | Test |
|---|---|---|
| Betz single actuator disc (Manwell, McGowan & Rogers, *Wind Energy Explained*, §3.2) | Cp,max = 16/27 at a = 1/3, CT = 8/9 | `test_betz_limit_textbook_example` |
| Tandem actuator discs, the DMST idealisation (Newman 1983, JWEIA 15:347) | Cp,max = 16/25 = 0.64 at a_up = 1/5, a_down = 1/3 | `test_newman_tandem_disc_limit_textbook_example` |
| Thin-airfoil theory (Anderson, *Fundamentals of Aerodynamics*) | c_l = 2πα = 0.548 at 5° | `test_thin_airfoil_lift_textbook_value` |
| Paraschivoiu DMST tube equation | u = π / (f + π) | `test_converged_state_satisfies_paraschivoiu_streamtube_equation` |
| Energy conservation, CD = 0 | shaft power = Σ T·V removed from the flow | `test_energy_conservation_without_drag` |
| Published trend (Paraschivoiu 2002; Templin 1974) | λ_opt falls as σ rises | `test_optimum_tsr_falls_as_solidity_rises` |

The tests also cover grid convergence, momentum/blade-thrust consistency in every tube,
power bookkeeping, the bisection fallback, input validation and the CLI. Flipping the sign of
a single term in Eq. (5) makes three of these tests fail.

---

## Install

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). The only runtime dependency is numpy.

```bash
uv sync                                   # creates .venv and installs the package
uv run --with pytest pytest -q            # run the test suite
```

## Usage

### Case file (recommended): compare designs

`examples/team421_rotor.toml` defines a baseline rotor plus variants, each changing one
parameter. A variant overrides any of `radius`, `height`, `blades`, `chord` or `solidity`
(give `chord` *or* `solidity`, not both). Unknown keys are rejected, so a typo fails loudly
instead of silently running the baseline.

```bash
uv run python -m vawt_dmst run examples/team421_rotor.toml            # full Cp-λ tables + summary
uv run python -m vawt_dmst run examples/team421_rotor.toml --brief    # summary only
uv run python -m vawt_dmst run examples/team421_rotor.toml --csv results.csv
```

### One rotor from the command line

```bash
uv run python -m vawt_dmst sweep --radius 0.5 --height 1.0 --blades 3 --chord 0.075 --wind 6 \
    --tsr-min 2 --tsr-max 4.5 --tsr-step 0.25
```

### From Python

```python
from vawt_dmst import Rotor, Flow, sweep, peak
import numpy as np

rotor = Rotor(radius=0.5, height=1.0, blades=3, chord=0.075)
points = sweep(rotor, Flow(wind_speed=6.0), np.arange(1.0, 5.01, 0.25))
best = peak(points)
print(best.tsr, best.cp, best.power)
# Per-azimuth detail for plots: best.upwind.theta, .alpha, .induction, .ct, ...
```

## Example run (real output)

Team 421 baseline: 3 × NACA 0018 blades, R = 0.5 m, H = 1.0 m (A = 1 m²), c = 75 mm, at the
6 m/s design wind speed.

```
$ uv run python -m vawt_dmst sweep --radius 0.5 --height 1.0 --blades 3 --chord 0.075 --wind 6 --tsr-min 2 --tsr-max 4.5 --tsr-step 0.25
== rotor: N=3, c=75.0 mm, R=0.5 m, H=1 m, sigma=Nc/R=0.450, V=6 m/s ==
  TSR      Cp      Cq     CT    P [W]    rpm     Re_c  status
 2.00  0.1989  0.0995  0.501    26.32    229 6.00e+04  ok
 2.25  0.2908  0.1293  0.616    38.48    258 6.75e+04  ok
 2.50  0.3750  0.1500  0.750    49.61    286 7.50e+04  ok
 2.75  0.4297  0.1563  0.881    56.85    315 8.25e+04  ok
 3.00  0.4423  0.1474  0.951    58.51    344 9.00e+04  ok
 3.25  0.4407  0.1356  0.980    58.31    372 9.75e+04  ok
 3.50  0.4272  0.1220  0.995    56.52    401 1.05e+05  ok
 3.75  0.3917  0.1044  0.992    51.82    430 1.12e+05  ok
 4.00  0.3598  0.0900  0.995    47.60    458 1.20e+05  ok (7 bisect)
 4.25  0.3250  0.0765  1.001    43.00    487 1.27e+05  ok (10 bisect)
 4.50  0.2869  0.0637  1.008    37.95    516 1.35e+05  ok (6 bisect)

== Design comparison (peak of each Cp-TSR curve) ==
design                    N  c [mm]  sigma  Cp_max TSR_opt P_opt [W]   rpm     Re_c
rotor                     3    75.0  0.450  0.4423    3.00     58.51   344 9.00e+04
```

Design comparison across the variants in the example case file:

```
$ uv run python -m vawt_dmst run examples/team421_rotor.toml --brief
== Design comparison (peak of each Cp-TSR curve) ==
design                    N  c [mm]  sigma  Cp_max TSR_opt P_opt [W]   rpm     Re_c
baseline 3-blade          3    75.0  0.450  0.4423    3.00     58.51   344 9.00e+04
2-blade, same chord       2    75.0  0.300  0.4518    3.50     59.77   401 1.05e+05
4-blade, same chord       4    75.0  0.600  0.4277    3.00     56.59   344 9.00e+04
3-blade, 100 mm chord     3   100.0  0.600  0.4277    3.00     56.59   344 1.20e+05
3-blade, sigma 0.25       3    41.7  0.250  0.4491    3.75     59.42   430 6.25e+04
```

**How to read it**

1. **In this model only solidity matters.** "4 blades × 75 mm" and "3 blades × 100 mm" have
   the same σ = 0.60 and give exactly the same Cp, because N and c enter Eqs. (5)–(6) only
   as the product Nc. Blade count still matters in the real machine, through things the
   model leaves out: Reynolds number (see the Re_c column), torque ripple, structural load
   per blade and flow curvature (c/R). So, for example, choose N on structural and
   self-starting grounds and choose σ from these curves.
2. **Low solidity peaks higher, later and more sharply.** σ = 0.25–0.30 reaches Cp ≈ 0.45
   at λ ≈ 3.5–3.75. σ = 0.60 peaks at λ ≈ 3 and drops off fast. The higher-solidity rotor
   delivers more torque at low λ (better for self-starting) and needs a lower rpm for the
   generator.
3. **The predicted peak power differences are small (56–60 W).** They are smaller than
   the model's uncertainty (next section). Treat these numbers as a ranking tool, not
   a power guarantee.

---

## Limitations

Read these before using the numbers in a design review.

* **DMST over-predicts Cp for small rotors.** Real H-rotors of this size usually measure
  Cp ≈ 0.2–0.35. This model gives about 0.44 because it leaves out strut and hub drag,
  blade-tip losses (finite aspect ratio H/c), dynamic stall, flow curvature and the
  blade-wake interaction across the rotor.
* **Reynolds number.** The Re_c column is computed from blade speed only, ωRc/ν, and comes
  out around 0.6–1.5 × 10⁵ here. NACA 0018 at Re ≲ 1.5 × 10⁵ has laminar separation
  bubbles, much higher drag and a lower, earlier stall than the default polar assumes.
  Expect lower Cp and a narrower Cp–λ curve. The analytic polar does not depend on Re.
* **The airfoil polar is analytic, not measured.** Thin-airfoil slope (2π), a stall cap and a
  flat-plate post-stall model is a reasonable shape, not wind-tunnel data.
* **Momentum theory breaks down at high loading.** For a > 0.4 the Glauert/Buhl empirical
  correction is used. When a_up ≥ 0.5 the downwind tube's free stream is floored at
  0.1 % of V∞. Points marked `ok (n bisect)` are mathematically converged, but they sit in
  this regime, where DMST is least trustworthy. They are all past the Cp peak.
* **Steady, 2-D, uniform inflow.** The model has no wind shear, turbulence or yaw, and no
  self-starting dynamics. Cp at λ < ~1.5 says nothing about whether the rotor will
  self-start.
* **Streamtubes do not expand.** Each tube keeps the same width from upwind to downwind, as
  in Paraschivoiu's formulation.

## References

* Paraschivoiu, I. (1981). *Double-multiple streamtube model for Darrieus wind turbines.*
  Second DOE/NASA Wind Turbine Dynamics Workshop, NASA CP-2185, pp. 19–25.
* Paraschivoiu, I. (2002). *Wind Turbine Design: With Emphasis on Darrieus Concept.*
  Polytechnic International Press.
* Newman, B. G. (1983). Actuator-disc theory for vertical-axis wind turbines.
  *J. Wind Eng. Ind. Aerodyn.* 15, 347–355.
* Buhl, M. L. (2005). *A new empirical relationship between thrust coefficient and induction
  factor for the turbulent windmill state.* NREL/TP-500-36834.
* Sheldahl, R. E. & Klimas, P. C. (1981). *Aerodynamic characteristics of seven symmetrical
  airfoil sections through 180-degree angle of attack.* SAND80-2114.
* Manwell, J. F., McGowan, J. G. & Rogers, A. L. *Wind Energy Explained*, Wiley.
* Anderson, J. D. *Fundamentals of Aerodynamics*, McGraw-Hill.

## Project layout

```
src/vawt_dmst/
  airfoil.py    AirfoilPolar: thin-airfoil lift, stall cap, flat-plate post-stall
  momentum.py   actuator-disc C_T(a), Glauert/Buhl correction, Betz/Newman ideal Cp
  dmst.py       Rotor, Flow, SolverSettings, solve(), sweep(), peak()
  config.py     TOML case files (baseline + variants), strict validation
  cli.py        `python -m vawt_dmst run|sweep`
tests/          pytest suite (textbook checks, conservation, trends, CLI)
examples/       team421_rotor.toml
```

---

## Your turn

Four challenges for Robert, roughly in order of difficulty. Each one should end with a new
pytest that would fail if you got it wrong.

### 1. ★☆☆ Strut drag (about 1 hour)

Team 421's rotor will need horizontal support struts, and their drag is a pure loss. Add an
optional `[struts]` table (`count_per_blade`, `chord`, `cd`) and subtract the strut power.
For a strut rotating in still air, the local speed is ωr, so

    P_strut = N · n_s · ∫₀ᴿ ½ ρ CD,s c_s (ω r)³ dr = N · n_s · ⅛ ρ CD,s c_s ω³ R⁴

*Test idea:* with zero struts Cp is unchanged. With struts, the drop in Cp matches the
closed form above to round-off. Then look at how much that drop moves λ_opt.

### 2. ★★☆ Finite-aspect-ratio lift slope (about 2 hours)

The blades are not infinitely long. Use Prandtl lifting-line theory to correct the lift
slope for aspect ratio AR = H / c:

    a = a0 / (1 + a0 / (π e AR))      (e ≈ 0.9)

and apply the matching induced drag. Make it switchable in `[airfoil]`.
*Test idea:* AR → ∞ recovers the current results. At AR = 13 (the baseline), Cp_max should
drop. Check that this correction depends on c separately from Nc, so it breaks the
"only solidity matters" result in a direction you can explain.

### 3. ★★☆ Real, Reynolds-dependent NACA 0018 data (half a day)

Replace the analytic polar with tabulated Sheldahl & Klimas (SAND80-2114) NACA 0018 data at
several Reynolds numbers, linearly interpolated in α and Re. Pick Re per blade element from
the local W (W c / ν), not from ωR alone. Read the tables from a CSV in `examples/`.
*Test idea:* build a table from `AirfoilPolar.coefficients` and confirm that the tabulated
path reproduces the analytic one. Then rerun the Team 421 comparison: with Re effects
included, does blade count start to matter?

### 4. ★★★ Dynamic stall, then validation against your own prototype (multi-week)

At λ ≈ 2–3, α swings well past static stall twice per revolution. Paraschivoiu's CARDAAV
code uses the Gormont dynamic-stall model with Berg's modification. Implement it as an
optional correction applied to (CL, CD) using the time rate of change of α along the blade
orbit. Then build the strongest test this project can have: measure Cp–λ on Team 421's
prototype (wind-tunnel or truck-mounted, with load-cell torque and a tachometer), store the
logs in `examples/`, write a parser for them, and add a test asserting that the model's
Cp_max and λ_opt agree with your measurements within stated uncertainty bands. Write up
which of the limitations above accounted for most of the gap.
