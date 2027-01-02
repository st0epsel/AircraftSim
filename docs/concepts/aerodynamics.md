# Aerodynamics

No CFD runs online. Every aircraft carries a **coefficient model**: a smooth function from flight state (α, β, rates, surface deflections, height) to six non-dimensional coefficients. Those are scaled by `q̄ S` (and by span `b` or chord `c` for moments) to give forces and moments. This page covers those models, where their numbers come from, and what happens near the stall and near the ground.

Code: [fixed_wing.py](../../src/aircraftsim/fdm/models/fixed_wing.py) (`LinearAero`), [assembled.py](../../src/aircraftsim/fdm/models/assembled.py) (`SweepAero`), [jsbsim_aero.py](../../src/aircraftsim/fdm/models/jsbsim_aero.py) (`JSBSimAero`), [tools/gen_flying_wing_aero.py](../../tools/gen_flying_wing_aero.py).

| Aircraft | Aero model | Source of the numbers |
|---|---|---|
| `aerosonde` | `LinearAero` | Beard & McLain, *Small Unmanned Aircraft*, App. E (2012 parameter set) |
| `flying_wing` | `LinearAero` | Lift, drag and pitching moment fitted to the design's CFD runs (SolidWorks Flow Simulation virtual wind tunnel, [data/flying_wing_cfd.json](../../src/aircraftsim/aircraft/data/flying_wing_cfd.json)); damping, lateral and elevon derivatives from AeroSandbox 4.2 (vortex lattice + NeuralFoil). [data/flying_wing.json](../../src/aircraftsim/aircraft/data/flying_wing.json) records the method per coefficient |
| `c172p` | `JSBSimAero` | JSBSim's c172p function trees, evaluated in JAX |
| your own (editor) | `SweepAero` | tables over α and β from the quick estimate or the [wind tunnel](wind-tunnel.md); see [aircraft editor](aircraft-editor.md#5-aerodynamics) |

## 1. Coefficient build-up (`LinearAero`)

Rates are non-dimensional: `p̂ = p b/2V`, `q̂ = q c/2V`, `r̂ = r b/2V`. Longitudinal coefficients are in stability axes, lateral ones in body axes (Beard & McLain ch. 4):

```
C_L = (1−σ)(C_L0 + C_Lα α) + σ · 2 sign(α) sin²α cos α + C_Lq q̂ + C_Lδe δe + C_Lδf δf
C_D = (1−σ)(C_D0 + C_L,lin² / (π e AR)) + σ (C_D0 + 2 sin²α) + C_Dq q̂ + C_Dδe |δe| + C_Dδf δf
C_m = C_m0 + C_mα sin α + C_mq q̂ + C_mδe δe + C_mδf δf
C_Y, C_l, C_n = C_x0 + C_xβ β + C_xp p̂ + C_xr r̂ + C_xδa δa + C_xδr δr
```

Our changes to the textbook model:

- The stall blend σ is applied to **drag** as well as lift. Past the stall, drag goes to the flat-plate value `2 sin²α` instead of growing as `C_L²`.
- `C_mα` multiplies `sin α`, not α, so the pitching moment stays bounded at α = 90°.
- `|δe|` is a smooth absolute value.
- Lift and induced drag are multiplied by the ground-effect factors (section 4).

Forces are rotated from stability axes into body axes. That is how the six coefficients become the force and moment in the [step](vehicle-dynamics.md#3-one-time-step).

**`SweepAero`** (aircraft from the editor) has the same six coefficients as smooth tables:

```
C = C_static(α, β) + Σ rates · C_rate(α) + Σ surfaces C_surface(α, δ)        about a point fixed in the airframe
```

- The static table is interpolated with cubic Hermite splines in both directions, so its slope is continuous.
- Each *physical* control surface has its own table. There is no detour over virtual ailerons and elevators.
- The flow is evaluated at the reference point, and the moments are carried over to the centre of gravity: `M_cg = M_ref + r × F`. Moving the battery needs no new tables.
- Outside the swept range the static table fades into three flat plates with the areas and centres of the real shape. Damping and surface effects continue at their last value.
- Surfaces behind a propeller see its jet as extra dynamic pressure, `T / A_disc`.

## 2. Lift, stall and post-stall

![C_L, C_D, C_m over α for the three aircraft](../../media/lift_drag_moment_vs_alpha.png)

**Stall blend.** Beard & McLain's sigmoid

```
σ(α) = 1 − sig(−M(α − α0)) · sig(M(α + α0))
```

is ≈ 0 in attached flow and ≈ 1 beyond ±α0. It blends the linear lift into flat-plate lift. M sets how abrupt the stall is: the Aerosonde uses 50, and the flying wing 27, fitted to its CFD lift curve (a soft stall, typical of a washed-out swept wing). Written this way it can't overflow, and its gradient is smooth everywhere, which is design rule 4 (smooth physics).

What the figure shows:

- **Flying wing:** α0 = 15.5° and M = 27 are a least-squares fit of the blend to the CFD lift at 0–12° (crosses in the figure). With the elevons undeflected the model's C_L peaks at 0.79 at 12°; the CFD gives 0.77 at 12° and is still rising. The CFD data end before the stall, so the post-stall part is an extrapolation. With the elevons trimmed up at low speed, the trimmed C_L,max is about 0.65, which gives a stall speed of about 9 m/s; the design sheet estimates 8.5 m/s.
- **Aerosonde:** the published α0 = 0.47 rad (27°) let the linear lift grow to C_L ≈ 2.4 before the blend took over, far above any real C_L,max for this class (about 1.2–1.4); the textbook parameters were never meant for flight near the stall. We use **α0 = 0.25 rad (14°)**: C_L,max = 1.26 at 11.6°, a stall speed of about 16 m/s at 11 kg. Trim and cruise behaviour are unchanged, because the blend is ≈ 0 there.
- **C172P:** JSBSim's tables, measured and estimated data that run through the stall break (C_L,max ≈ 1.47 at 16°).

**The C172P and JSBSim.** Aerodynamics, mass, inertia, gear, propeller tables and surface limits were taken over from [JSBSim](https://github.com/JSBSim-Team/jsbsim)'s `c172p` (version 1.3.3) into `aircraft/data/c172p.json`. The function trees stay in JSBSim's English units and are converted once at the end, because they name JSBSim's properties. Different on purpose: a smooth engine fitted to JSBSim's, the stall flag below, α̇ from a washout filter (RK4 stays explicit), and friction that stops the aircraft without a brake. JSBSim itself is no longer needed: its forces at 25 random states, four trims and the response to doublets are recorded in `tests/data/c172p_jsbsim.npz`, and the tests compare with them.

**Stall hysteresis (C172P).** Real wings stall at a higher α than the one where the flow reattaches. JSBSim models this with a flag, `aero/stall-hyst-norm`, that switches to 1 above α = 20.6° and back to 0 below 5.2°. It selects a lower, stalled lift curve. A hard switch is not differentiable, so our version replaces it with a smooth **bistable relaxation state**:

```
ḣ = k [ sig((α − α_max)/w) (1 − h)  −  sig((α_min − α)/w) h ],   k = 20 /s, w = 0.3°
```

Between the limits it holds its value, like the switch. At the limits it moves to the other branch within about 0.1 s.

![C172P lift through a slow stall and recovery](../../media/stall_hysteresis.png)

Going up, the lift follows the attached curve to C_L ≈ 1.47. Past 20.6° it drops onto the stalled curve. Coming down, it stays on the stalled branch (C_L ≈ 0.8–1.1) until α < 5.2°. This is why a stall recovery needs the nose well down.

**Not modelled:**
- dynamic stall (lift overshoot and delayed separation under fast α changes); the C172 has only α̇ terms
- asymmetric stall and wing drop, and therefore incipient spins
- buffet, i.e. the unsteady loads of separated, turbulent flow; only its time-averaged effect is in the coefficients
- Reynolds-number dependence of the stall angle

## 3. Drag and skin friction

The drag of an aircraft in level flight has two parts:

- **Parasitic drag `C_D0`:** skin friction on the wetted surfaces, plus form drag of thick bodies and interference. It grows with V².
- **Induced drag `C_L² / (π e AR)`:** the price of lift, caused by the trailing vortices. It falls with 1/V² in level flight.

![Drag polars and the drag breakdown of the flying wing](../../media/drag_polar_and_breakdown.png)

For the flying wing both parts come from the CFD runs, fitted at 0–8° (two speeds, 8.5 and 14 m/s):

- **`C_D0` = 0.020** and **`e` = 0.32**, from `C_D = C_D0 + C_L,lin² / (π e AR)`. The fit is good (rms 0.0018), but this `e` is not an Oswald factor: it lumps the induced drag with the rise of the sections' profile drag as lift grows, which at Re ≈ 2·10⁵ is large. The design sheet's estimate (`e` 0.76–0.87, `C_D` 0.013 at cruise) is far more optimistic than the CFD (`C_D` ≈ 0.034 at the cruise C_L of 0.27).
- **`C_Dδe` = 0.031** comes from AeroSandbox's AeroBuildup (NeuralFoil flap drag): the even part of `C_D(δe)` at ±5°, because the model applies it as `C_Dδe |δe|`. The odd part is the induced drag of the extra lift, which the polar already contains.

Minimum drag is at 12.4 m/s with L/D = 8.7 (figure). The CFD has no prop and no surface roughness, so a real airframe will be a little worse still.

`C_D0` is a constant taken at the design Reynolds number. Skin friction actually falls slowly with Re: `C_f ∝ Re^−0.2` turbulent, `Re^−0.5` laminar. Between 10 and 25 m/s that is a change of about −15 %, smaller than the uncertainty of the estimate itself. The C172 tables include JSBSim's own drag build-up, with flap, gear and α dependence.

**Pitching moment and CG of the flying wing.** The CFD moment is about the root leading edge. The model moves it to the CG with `C_m,cg = C_m,LE + (x_cg / c) · (C_L cos α + C_D sin α)`. The slope of `C_m,LE` against the normal-force coefficient puts the **neutral point 0.185 m aft of the root leading edge** (VLM: 0.190 m). The CG is set at a **static margin of 10 %** of the MAC (21 mm ahead of the neutral point, 0.164 m aft of the root LE). The battery's position in the pod closes the mass budget to put it there.

The CFD wing has a slightly nose-down `C_m,ac` ≈ −0.02: the 4.5° washout alone does not trim this sweep at positive lift. As on real flying wings, the elevons are **rigged reflexed**, with the trailing edge 6.6° up, so that the wing trims hands-off at 14 m/s cruise. The model's `δe` is measured from that rigged neutral: `C_L0` and `C_m0` include `C_Lδe` and `C_mδe` times the reflex (`elevon_reflex_deg` in the JSON).

**Elevon derivatives of the flying wing.** The vortex lattice models a flap as AVL does: the panel normals behind the hinge rotate with the deflection. The result is scaled by NeuralFoil's flap effectiveness τ = 0.45 over the thin-airfoil value of 0.61 for a 25 % chord flap. This is the viscous loss at Re ≈ 2·10⁵, applied to lift, moment and roll alike. Results: `C_Lδe` = 1.26, `C_mδe` = −0.57, `C_lδa` = 0.31, `C_nδa` = −0.03 (adverse yaw).

**Rate and lateral derivatives** come from the same vortex lattice, linearised at the cruise condition. The elevons are reflexed, at the α where the inviscid lift equals the cruise C_L. This matters for `C_lr` and `C_np`, which scale with the lift distribution. The 6° dihedral and the sweep give a strong dihedral effect, `C_lβ` = −0.18. The CFD runs were made on the same 6° geometry, so the fitted lift, drag and moment already include it. The winglets give the only weathercock stability, `C_nβ` = +0.039, and yaw damping. The design sheet does not specify winglets, so their size (15 cm tall, 10 cm tip chord) is our choice. It gives Level-1 Dutch-roll damping with some margin (12 cm would sit right at the limit); see the [mode table](vehicle-dynamics.md#5-dynamic-modes).

`tools/gen_flying_wing_aero.py --check` re-runs the lattice at three mesh resolutions; the derivatives agree within about 5 %. In the lattice only, the winglets sit 15 mm outboard of the tip. A winglet root on the tip's trailing vortex makes the lattice singular, and the derivatives then diverge with mesh refinement.

## 4. Ground effect — is it respected?

**Yes, for all three flying aircraft and for aircraft from the editor.**

Near the ground, the ground plane blocks the downwash and the wing-tip vortices. Induced drag falls, and the effective lift slope rises, as if the wing had a larger aspect ratio. This is the "floating" in the flare.

![Ground effect on lift and induced drag](../../media/ground_effect.png)

**`LinearAero`** (Aerosonde, flying wing) and **`SweepAero`** (editor) use two classic results. With `h` the wing's height above ground:

```
induced drag × φ(h),   φ = (16 h/b)² / (1 + (16 h/b)²)        (Wieselsberger, in McCormick 1995)
lift slope  × a(AR/φ) / a(AR),   a(A) = 2πA / (2 + √(A²(1 + tan²Λ½) + 4))   (Helmbold / DATCOM)
```

The second formula means the ground acts as an increase of the effective aspect ratio by 1/φ. A low-AR wing gains more lift from that (flying wing AR 6.0: +9 % at h = 0.1 b) than a high-AR one (Aerosonde AR 15: +3 %). The effect is negligible above about one span. `h = softplus(h_cg − z_wing)` stays smooth and non-negative. `k_ge = 0` switches the whole effect off, for comparison or randomisation.

**`JSBSimAero`** (C172P) uses JSBSim's own tables. `kCLge(h/b)` multiplies the wing-body and flap lift, up to 1.20 at h = 0. `kCDge(h/b)` multiplies the wing-body and flap drag, down to 0.48. Both are functions of `aero/h_b-mac-ft`, the height of the wing's MAC above ground over span. JSBSim applies the drag factor to all of the wing-body drag, not only the induced part.

**Not modelled:**
- the attitude dependence of h; a banked wing tip is closer to the ground than the CG suggests
- the nose-down pitch change from reduced downwash at the tail
- ground effect for rotors (see the [rotor page](rotors-and-propellers.md))

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Linear derivatives + sigmoid stall blend on lift *and* drag | done (`LinearAero`) | — |
| Aerosonde stall angle | done: α0 = 14° → C_L,max 1.26 (textbook 27° gave 2.4) | — |
| Flying wing: C_L, C_D, C_m fitted to CFD; rates, lateral and elevons from VLM | done, reproducible (`tools/gen_flying_wing_aero.py`, mesh-converged) | CFD beyond 12° (stall) and with winglets and prop: would replace the extrapolated stall and the VLM winglet effect |
| Flying-wing elevon reflex rigging | done (6.6° TE up, hands-off at 14 m/s) | — |
| C172 JSBSim trees, α̇ filter, smooth stall hysteresis | done, matches JSBSim to 10⁻³ q̄S | — |
| Reynolds-dependent C_D0 | constant at design Re | optional, if sys-ID shows a need |
| Smooth tables over α and β for aircraft from the editor | done (`SweepAero`) | — |
| Ground effect, lift and induced drag | done: `LinearAero`, `SweepAero` (formulas), `JSBSimAero` (tables) | — |
| Ground effect: bank and pitch dependence, tail downwash | not modelled | low priority |
| Dynamic stall, wing drop, buffet | not modelled | needed only for spin or aerobatic training |
