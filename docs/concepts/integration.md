# Integration: why RK4, and could it be exact?

Code: [integrators.py](../../src/aircraftsim/fdm/integrators.py), `step` and `substeps` in [vehicle.py](../../src/aircraftsim/fdm/vehicle.py). The comparison integrators (RK2, semi-implicit Euler) and the reference solution live in [tools/make_figures.py](../../tools/make_figures.py).

**Short answer.** RK4 was not chosen because the thesis used it (it did, with 10 ms substeps). An exact solution doesn't exist for this model. At the step we use, RK4's error is already about six orders of magnitude below the model's own uncertainty, and in float32 it sits at the rounding floor. A more exact integrator would cost more and buy nothing we could measure. What actually sets the physics rate is **stability on the ground**, not accuracy.

## 1. What has to be integrated

The state `(rb, act, ext)` has 16–20 components. Its derivative contains:
- rotations, which are trigonometric in the attitude
- aerodynamics, quadratic in airspeed, with sigmoid stall blends and table look-ups
- propeller curves
- contact forces that switch on and off as the wheels touch

There is no closed-form solution for such a system. "Exact" can only mean one of three things:

| Option | What it is | Verdict |
|---|---|---|
| Exact discretisation of linear parts | Integrate a subsystem analytically: `x_{k+1} = e^{AΔt} x_k + …` | **We do this where it is exact and simple:** the turbulence filter uses `a = e^{−VΔt/L}`, so its variance is right at any step size. The actuator lag could be done the same way, but its rate limit makes it non-linear. |
| Matrix exponential of the linearised model | Exact for the linear model around trim | The error *of linearising* (metres within seconds of manoeuvring) is far larger than RK4's error. Useful for LQR design (`trim.linearize`), not for simulation. |
| Adaptive high-order solver to tolerance | e.g. DOP853 at 10⁻¹² | Exact to any tolerance, and we use it as the **reference** below. As a simulator it is unusable: variable cost per step and no real-time pacing (section 4). |

## 2. How large is the error?

Test case: the trimmed Aerosonde gets a constant roll and pull-up command (0.3 and 0.2 stick) and flies for 4 s. The error is the position after 4 s compared with DOP853 at 10⁻¹² tolerance, the same equations solved "exactly".

![Integrator convergence and accuracy per cost](../../media/integrator_convergence.png)

| Integrator | 60 Hz | 240 Hz (ours) | 960 Hz |
|---|---|---|---|
| explicit Euler (1st order) | 0.70 m | 0.17 m | 0.043 m |
| semi-implicit Euler (MuJoCo's default) | 0.57 m | 0.14 m | 0.036 m |
| midpoint RK2 | 9.3 mm | 0.57 mm | 35 µm |
| **RK4, float64** | 0.10 mm | **0.37 µm** | 1.5 nm |
| **RK4, float32** (our default) | 0.09 mm | **0.16 mm** | 0.09 mm |

The table reads as follows:
- **RK4 is 4th order.** Halving the step cuts the error 16×.
- **At equal cost RK4 wins by orders of magnitude.** RK4 at 240 Hz needs 960 evaluations per simulated second, as many as Euler at 960 Hz. Its error is 0.37 µm against Euler's 4.3 cm.
- **In float32, 240 Hz is already at the rounding floor.** Below about 0.1 mm, float32 rounding (about 10⁻⁷ relative, accumulated over 1000 steps) dominates. Smaller steps make it *worse*, because there are more roundings. A more accurate integrator cannot help in float32 at all. Float64 is available for validation (the `x64` test fixture).
- **The model is the real error source.** Coefficients are uncertain by 10–30 %. A 10 % change moves the same 4 s trajectory by 2.5 m (`C_mα`), 0.35 m (`C_D0`) or 7.2 m (roll damping `C_lp`). Integration error is about 10⁻⁷ of that.

## 3. What sets the step: stability

Explicit methods are stable only while every eigenvalue λ of the linearised dynamics, multiplied by Δt, lies inside the method's stability region.

![Stability regions and the models' eigenvalues](../../media/stability_regions.png)

| Vehicle | in the air: min Re(λΔt) | on its gear: min Re(λΔt) |
|---|---|---|
| Aerosonde, 240 Hz | −0.23 | **−1.93** |
| C172P, 240 Hz | −0.83 (5 ms actuator lag) | −0.83 |
| Flying wing, 240 Hz | −0.14 | −0.41 |
| Quad 250, 480 Hz | −0.25 | −0.42 |

The stability boundaries on the real axis:

| Method | Boundary |
|---|---|
| Euler | −2 |
| RK2 | −2 |
| RK4 | −2.79 |

The **stiffest mode is the Aerosonde sitting on its gear** (spring and damper on the wheels, λ ≈ −460 /s). At 240 Hz it uses 70 % of RK4's stability range. RK4 would become unstable on the ground below about 170 Hz, whatever the accuracy. In the air, 60 Hz would still be stable and accurate (0.1 mm).

So the physics rate is chosen for the contact model. Stiffer gear needs a faster rate or a softer contact. The stability margin is checked again whenever contact parameters change. The quad's 480 Hz is the loop rate of its onboard rate controller, as on a real flight controller, not a stability requirement.

## 4. Why fixed-step, explicit and RK4 in particular

**Fixed step** follows from what the simulator is for:
- **Real time:** a frame must take a bounded, predictable time.
- **`vmap` over thousands of environments:** they run in lockstep. Adaptive steps would make every environment wait for the slowest one.
- **`lax.scan` and BPTT:** the computation graph has a static shape. The gradient of a fixed-step rollout is the **exact derivative of the map we actually simulate** ("discretise, then differentiate"). An adaptive solver's accept/reject decisions are discontinuous in the parameters, which adds gradient noise.

**Explicit** because our stiffness is mild and local (the gear contact). An implicit method such as backward Euler or implicit midpoint would allow much larger steps on stiff contact. The price is a Newton solve with a Jacobian at every step and implicit-function gradients for BPTT, and backward Euler damps everything numerically (it is first order). Not worth it for a ~20-state vehicle.

**Semi-implicit (symplectic) Euler**, as in MuJoCo, updates velocities first and then positions with the new velocities. MuJoCo uses it because robots have many bodies, very stiff contacts, and undamped joints where energy behaviour matters more than accuracy. Our dynamics are dominated by aerodynamic damping, and its first-order accuracy is no better than Euler's (see the figure).

**RK4** is the classical choice of flight simulation (Stevens & Lewis use it throughout): fourth order, explicit, no tuning, four evaluations per step. It also differentiates cheaply: reverse mode through four stages costs the same as the forward pass, give or take a constant.

**The quaternion** is integrated as four numbers by RK4 and renormalised after each step. Lie-group integrators (RKMK, Crouch–Grossman), which keep it on the unit sphere exactly, would change the result at the 10⁻¹⁰ level.

**JSBSim**, for comparison, defaults to first-order Euler for the rotation and 2nd/3rd-order Adams–Bashforth for the translation, at 120 Hz (see [jsbsim.md](jsbsim.md)).

## 5. When a different integrator would pay off

- **Massive RL batches.** Midpoint RK2 at 240 Hz (0.6 mm in 4 s) halves the cost, but its stability boundary of −2 leaves almost no margin for the Aerosonde on the ground. Euler is not an option.
- **System identification from flight logs.** An adaptive solver with adjoint gradients (Diffrax) could fit parameters over long logs offline. That is an analysis tool, not the simulator step.
- **Much stiffer contact** (rigid gear, collisions with obstacles): consider semi-implicit treatment of the contact force alone.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Fixed-step RK4 on pytrees, `lax.scan` substeps | done (`integrators.rk4`, default) | — |
| Explicit Euler | available (`integrator="euler"`) | only for comparisons |
| RK2, semi-implicit Euler | only in `tools/make_figures.py` (comparison) | move to `integrators.py` if RL batches need RK2 |
| Exact OU discretisation of turbulence | done | — |
| Physics rate from stability: fixed-wing 240 Hz, quad 480 Hz | done | re-check λΔt (`make_figures.py stability_regions`) when contact stiffness changes |
| Separate control and physics rate | controller runs at the physics rate | `sim/rollout.py` (planned) |
