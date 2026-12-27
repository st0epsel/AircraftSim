# Atmosphere and turbulence

Code: [atmosphere.py](../../src/aircraftsim/fdm/atmosphere.py), `Environment` in [types.py](../../src/aircraftsim/fdm/types.py), the gust update in `step()` in [vehicle.py](../../src/aircraftsim/fdm/vehicle.py).

## 1. Standard atmosphere

`isa(h, ΔT)` is the US Standard Atmosphere 1976 for the troposphere (lapse rate 6.5 K/km) and the lower stratosphere (isothermal above 11 km):
- inputs: geometric altitude `h` and an optional temperature offset `env.delta_temperature` (hot or cold day)
- outputs: density, temperature, pressure and speed of sound
- `h` is clamped to [−1, 20] km, one of the documented hard clamps

Density enters every aerodynamic and propeller force through `q̄ = ½ρV²` and `ρ n² D⁴`. Engine power lapses with density (`σ^k`, see the [rotor page](rotors-and-propellers.md)).

## 2. Wind

`env.wind_ned` is a steady wind (the direction the air moves *to*), uniform in space. The aircraft feels it only through the relative wind, `v_rel = v − Rᵀ(wind + gust)`. Ground contact still uses the inertial velocity, so taking off into the wind behaves correctly. There is no wind shear and no boundary-layer profile.

## 3. Turbulence

Turbulence is a random gust velocity added to the wind. It is a state of the simulation (`state.gust`, NED, m/s), driven only by the explicit PRNG `key` passed to `step` (design rule 8), so every rollout is reproducible.

**The process.** One first-order Gauss–Markov (Ornstein–Uhlenbeck) filter per NED axis, with correlation time `τ = L/V` (Taylor's frozen-turbulence hypothesis: the aircraft flies through a fixed field at speed V):

```
g_{k+1} = a g_k + σ √(1 − a²) n_k,     a = exp(−V Δt / L),   n_k ~ N(0, 1)
```

This is the **exact** discretisation of the continuous process, not an Euler approximation. The variance is exactly σ² at any step size. V gets a 5 m/s floor, so a hovering quad still sees turbulence that changes in time.

**Its spectrum** is the Dryden *longitudinal* spectrum exactly:

```
Φ_u(f) = 4 σ² τ / (1 + (2π f τ)²)              (one-sided, per Hz)
```

The Dryden lateral and vertical spectra are second order, `2σ²τ (1 + 3x²)/(1 + x²)²` with `x = 2πfτ`. They have a little more power near the corner frequency, and a −20 dB/decade roll-off with 1.5× the level of the first-order process. Our first-order filter is the usual simplification for those axes. It has the same variance and the same corner frequency.

![Gust time series and spectra](../../media/turbulence.png)

The simulated spectra (Welch estimate over 600 s) lie on the analytic curves. The horizontal axes match Dryden longitudinal exactly, and the vertical axis lies slightly below Dryden vertical, as expected.

**Parameters** (`Environment`):

| Field | Default | Meaning |
|---|---|---|
| `turb_sigma` (3,) | `0, 0, 0` (off) | RMS gust per NED axis [m/s] |
| `turb_length` (3,) | `200, 200, 50` m | Length scales L_north, L_east, L_down |

MIL-F-8785C (and MIL-HDBK-1797) give the standard values. Below 1000 ft, with h in ft and W20 the wind speed at 20 ft:
- `L_w = h`, `L_u = L_v = h / (0.177 + 0.000823 h)^1.2`
- `σ_w = 0.1 W20`, `σ_u = σ_v = σ_w / (0.177 + 0.000823 h)^0.4`

This gives light turbulence `W20 = 15 kt`, moderate `30 kt`, severe `45 kt`. Above 2000 ft, `L = 1750 ft` and σ comes from an exceedance-probability table. The defaults above correspond to about 50 m altitude.

**Simplifications:**
1. The filters run along the **NED axes, not along the flight path**. For an aircraft flying north, "north" is the longitudinal component. For other headings, the horizontal components are statistically equivalent, because both use the same σ and L.
2. The gust is **uniform over the airframe**. There are no rotational gusts (`p_g`, `q_g`, `r_g` in MIL-F-8785C), which come from the gradient of the gust field across the span and the tail arm. A gust therefore doesn't roll the wing directly.
3. The gust is held constant during one physics step, i.e. zero-order hold across the RK4 stages. At 240 Hz that is far above the turbulence bandwidth (corner frequency V/2πL ≈ 0.02–0.1 Hz).
4. There are no discrete gusts (1-cosine) and no wind shear.

The live app runs without turbulence at the moment; it is set through `Environment` in scripts.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| ISA 1976 + temperature offset | done | — |
| Steady uniform wind | done | wind shear / boundary-layer profile (low priority) |
| Dryden-type turbulence, exact OU discretisation, keyed | done, first order on all axes | second-order Dryden filters for the lateral and vertical axes (optional) |
| MIL-F-8785C σ and L as functions of altitude and W20 | not in code: set σ and L by hand | helper `mil_f_8785c(h, w20) -> (sigma, length)`; live-app control for turbulence intensity |
| Rotational gusts, turbulence in wind axes | not modelled | needed before gust-rejection studies on roll |
| Discrete 1-cosine gusts | not modelled | planned in `fdm/perturbations.py` (test-time only) |
