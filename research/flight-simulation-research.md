# Simulating fixed-wing aircraft and drones without online CFD: research summary

*AircraftSim, step 1. Compiled December 2026.*

This summary answers one question: **how should AircraftSim compute the forces on an aircraft each time step, given that online CFD is ruled out?** It covers the modelling options, where their coefficients come from, existing projects (RCForge among them), what differentiable simulation changes, and what your semester thesis implies for later training. It ends with the architecture the repo will implement.

Sources are linked inline. I did not verify everything first-hand; those claims are marked *(unverified)*. Claims about 2026 preprints come from their abstracts.

---

## TL;DR

* **Every serious real-time flight simulator avoids CFD.** They all use a **6-DOF rigid body** and get forces and moments from a **coefficient build-up**: aerodynamic coefficients looked up from tables or computed from stability derivatives, then scaled by dynamic pressure. Examples are JSBSim, X-Plane, RealFlight and the ArduPilot and PX4 SITL models. **CFD, wind tunnels and vortex-lattice codes run offline** to fill those tables. This is the standard method.
* **Choose fidelity per vehicle.**
  * Linear stability derivatives with a smooth post-stall blend suit small UAVs and RC planes. This is the Beard & McLain model.
  * Nonlinear α/β/Mach tables suit full-size aircraft and aerobatics. This is JSBSim's format.
  * Quadrotors use a rotor-thrust model plus rotor drag.
  * Learned residuals, as in NeuroBEM, can be added later from flight data.
* **No existing project meets all your requirements together.** The requirements: fixed-wing and multirotor, full-size and RC scale, GPU batching, *differentiability*, Gymnasium API, Linux and Windows support.
  * JSBSim is the reference for fixed-wing fidelity, but it is CPU-only and not differentiable.
  * Crazyflow, DiffAero and MuJoCo-Drones-Gym are GPU-batched or differentiable, but cover multirotors only.
  * NeuralPlane and FALCON-S are GPU-batched fixed-wing simulators, but neither is advertised as differentiable or as full-size and RC together.
* **Recommendation: a custom JAX FDM.**
  * **Core:** one 6-DOF rigid-body core with pluggable force models and table-driven aerodynamics. Every function is pure, smooth and NaN-safe, so `vmap` gives batched rollouts and `grad` gives BPTT, sys-ID and trim.
  * **Aero data:** imported from JSBSim XML for full-size aircraft and generated with AeroSandbox/AVL for RC models.
  * **Validation:** JSBSim is the non-differentiable oracle. MuJoCo checks the rigid-body equations, the same method as your thesis's Appendix A.
* **RCForge** is a good conceptual reference: JSON airframes, per-surface coefficients, a flat-plate post-stall blend and Gamepad-API input. Its code cannot be reused for GPU or differentiable training, because it is TypeScript running in a browser.
* **Your thesis's main lesson carries over.** Gradients exploding through an unstable closed loop decided whether training worked. The rollout API must therefore support truncated BPTT, per-episode gradient norms, separate control and physics rates, explicit delays, noisy partial observations and plant-class sampling from day one.

---

## 1. The fidelity ladder: how forces are computed without CFD

Every option below uses the same rigid-body equations: Newton–Euler in the body frame, with attitude as a quaternion. They differ only in how they produce the aerodynamic and propulsive **force and moment** at each step.

| Level | Model | Typical cost / step | Captures | Misses | Fit for RL | Fit for differentiability |
|---|---|---|---|---|---|---|
| 0 | **Point mass / 3-DOF** (lift and drag polar, bank-to-turn) | ~10 flops | Trajectories, energy, guidance | Attitude dynamics, stall, control surfaces | Guidance and outer loops only | Excellent (smooth). This is what *Back to Newton's Laws* used |
| 1 | **6-DOF + linear stability derivatives** (`C_L = C_L0 + C_Lα α + C_Lq q̄ + C_Lδe δe …`) | ~10² flops | Short period, phugoid, Dutch roll, spiral, roll subsidence near trim | Stall, large α/β, Mach effects | Very good for UAV/RC at moderate α | Excellent; add a smooth post-stall blend |
| 2 | **6-DOF + nonlinear coefficient tables** C(α, β, Mach, δ, h, …) | ~10³ flops (interpolation) | Stall, post-stall, high α, compressibility, ground effect, flap effects; the JSBSim and F-16 class | Unsteady aero (dynamic stall), wake interaction, unless tabulated | Very good | Good: multilinear interpolation is piecewise-differentiable, and cubic interpolation is C¹ |
| 3 | **Component / strip / blade-element models** (each surface or strip has its own local α, airfoil polar and prop wash) | ~10³–10⁴ flops | Spin, knife-edge, prop-wash over the tail, asymmetric stall, 3D-aerobatic RC flight; the RealFlight, YASim and RCForge class | Interference effects unless modelled; calibration is hard | Good | Good if polars are smooth (NeuralFoil-style surrogates) |
| 4 | **Learned or hybrid surrogate** (physics model plus NN residual, or a full neural FDM) | NN forward pass | Whatever the data contains, such as high-speed quad aero | Behaviour outside the data | Good | Native (NNs are differentiable) |
| — | Online CFD / panel or VLM per step | 10⁶+ | Everything, in principle | Real-time speed | ✗ | ✗ (excluded) |

Notes:

* **Level 1** is the textbook small-UAV model: Beard & McLain, *Small Unmanned Aircraft: Theory and Practice* (Princeton UP, 2012), which publishes a full Aerosonde parameter set. It blends linear lift into a flat-plate model past stall with a sigmoid: `C_L(α) = (1-σ(α)) (C_L0 + C_Lα α) + σ(α) · 2 sign(α) sin²α cos α`. That blend is already smooth, so it fits the differentiability rules as is.
* **Level 2** is the standard for full-size aircraft. The canonical public dataset is the F-16 wind-tunnel data of NASA TP-1538 (Nguyen et al., 1979), which is reproduced in Stevens, Lewis & Johnson, *Aircraft Control and Simulation* (3rd ed., Wiley 2015). JSBSim's aircraft are all defined this way: XML `<function>` trees of `<product>`, `<sum>` and `<table>` over properties such as `aero/alpha-rad`.
* **Level 3** is what makes RC simulators feel right during aerobatics. FlightGear's **YASim** is a variant: you give it geometry and a few performance points (cruise, approach), and it *solves* for coefficients that reproduce them ([YASim wiki](https://wiki.flightgear.org/YASim)). Strip models are also how you get spin and prop-wash behaviour that linear derivatives cannot represent.
* **Level 4** works best as a residual on top of physics. **NeuroBEM** ([Bauersfeld et al., RSS 2021](https://arxiv.org/abs/2106.08015)) combines blade-element-momentum theory with a small network fitted to motion-capture data at up to 65 km/h. Hybrid models generalise better than either part alone.

**For AircraftSim:** levels 1 and 2 share one code path. A linear-derivative model is a table-driven model with one-entry tables, so a single "coefficient build-up from tables" model covers both. A strip model (level 3) can be added later as a second fixed-wing force model, and a residual-NN hook (level 4) can be added once flight logs exist.

---

## 2. Where the coefficients come from (all offline)

### 2.1 Published data
| Source | What | Use for |
|---|---|---|
| **JSBSim aircraft library** (ships with `pip install jsbsim`; [repo](https://github.com/JSBSim-Team/jsbsim)) | Complete XML models of the c172p, F-16, 737, A320 and others: aero tables, mass, gear, engines | Full-size sample models; reference trajectories |
| **NASA TP-1538 / Stevens & Lewis F-16 tables** | Low-speed F-16 aero up to α ≈ 90°, including post-stall | High-α and relaxed-stability test case |
| **Beard & McLain Aerosonde parameters** | Full linear derivative set plus prop model | First small-UAV model |
| **UIUC Airfoil Coordinates Database** ([link](https://m-selig.ae.illinois.edu/ads/coord_database.html)) and **UIUC Propeller Data Site** ([link](https://m-selig.ae.illinois.edu/props/propDB.html)) | Airfoil geometry; measured C_T and C_P vs. advance ratio for small (RC) propellers | Low-Reynolds RC props and wings |
| NASA Generic Transport Model (GTM) papers | Transport-aircraft aero including upset and stall regimes | Later, for upset recovery *(data availability varies, unverified)* |

### 2.2 Offline tools that generate coefficients
| Tool | Method | Output | Notes |
|---|---|---|---|
| **AVL** ([Drela & Youngren, MIT](https://web.mit.edu/drela/Public/web/avl/)) | Vortex lattice + slender body | Stability derivatives, trim, eigenmodes | Standard for RC and UAV design; linear (pre-stall) only |
| **XFOIL** ([MIT](https://web.mit.edu/drela/Public/web/xfoil/)) | 2D panel + boundary layer | Airfoil polars at low Re | Feeds strip models; post-stall poor |
| **XFLR5** ([xflr5.tech](https://www.xflr5.tech/xflr5.htm)) | GUI for XFOIL + VLM/panel | Polars, derivatives, modes | Widely used in the RC community |
| **NeuralFoil** ([Sharpe](https://github.com/peterdsharpe/NeuralFoil), MIT) | NN surrogate of XFOIL | Polars in milliseconds, smooth | Its smoothness also makes it usable online in a strip model |
| **AeroSandbox** ([Sharpe](https://github.com/peterdsharpe/AeroSandbox), MIT) | Python: VLM, panel, semi-empirical "AeroBuildup", with CasADi autodiff | Coefficients over α/β grids, derivatives, mass properties | Plan: generate the RC trainer's tables here |
| **OpenVSP + VSPAERO** ([openvsp.org](https://openvsp.org), NASA) | Parametric geometry + VLM/panel | Derivatives, stability | Good when geometry already exists |
| **USAF Digital DATCOM** | Semi-empirical handbook methods | Derivatives over Mach/α for conventional layouts | Classic source for full-size aircraft; Fortran |
| **Offline CFD** (SU2, OpenFOAM) | RANS | Table points, especially post-stall | Expensive, but run once to fill gaps |
| **Post-stall extrapolation** (Viterna–Corrigan, flat plate) | Analytic | Coefficients from stall to ±180° α | Needed for any model that may spin or tumble |

### 2.3 System identification from flight data
For real airframes, identify coefficients from logs. ArduPilot and PX4 logs record IMU data, airspeed, servo outputs and GPS. The classical reference is Morelli & Klein, *Aircraft System Identification* (2nd ed., 2016), which covers equation-error and output-error methods. A **differentiable FDM turns output-error sys-ID into plain gradient descent**: minimise ‖simulated − logged‖² over the `params` pytree with `optax`. This is one of the strongest reasons for building a differentiable core.

---

## 3. Multirotor and VTOL modelling

The multirotor model needs much less aerodynamics, but rotor behaviour becomes the main concern.

* **Baseline:** thrust `T_i = k_T ω_i²`, yaw torque `Q_i = k_Q ω_i²`, and first-order motor lag `ω̇ = (ω_cmd − ω)/τ_m`, distributed through a mixer.
* **Next tier:** rotor drag, a force linear in body velocity (Faessler et al., 2018). Then induced-velocity and thrust loss in forward flight, ground effect, and battery voltage sag. **RotorPy** ([Folk et al., 2023](https://arxiv.org/abs/2306.04485)) is a clean Python reference implementing these effects, plus wind.
* **Hybrid:** NeuroBEM (see §1) for high-speed accuracy.
* **Hand flying needs a stabiliser.** A quad cannot be flown with raw motor commands. The sim needs a rate (Acro) PID loop and optionally an Angle mode, both inside the JAX step function. These are also your first classical controllers.
* **VTOL / quadplane:** fixed-wing aero plus lift rotors on the same rigid body. The pluggable force-model design handles this by summing the wrenches of several models.

---

## 4. Environment and numerics

* **Atmosphere:** ISA / US Standard Atmosphere 1976. Its closed-form layers are smooth within each layer, which suffices below 11 km.
* **Wind and turbulence:**
  * Dryden or von Kármán spectra (MIL-F-8785C, MIL-HDBK-1797; Beard & McLain ch. 4 gives Dryden transfer functions for small UAVs).
  * Discrete gusts ("1 − cos").
  * Wind shear near the ground.
  * Dryden is a linear filter driven by white noise, so it is differentiable given an explicit PRNG key.
* **Ground contact:**
  * JSBSim already models landing gear as **spring-damper contact points** with friction (`FGLGear`). That is the same approach as the soft-contact rule, so takeoff and landing need no impulses or event detection.
  * Friction uses `tanh(v/ε)` in place of `sign(v)`. This is the same trick as the Coulomb friction in your thesis (§3.1).
* **Integrators:**
  * Fixed-step RK4 at 100–500 Hz for flight.
  * Semi-implicit Euler where the ground springs are stiff.
  * Quaternion attitude, renormalised with a safe norm.
  * Adaptive-step solvers (e.g. diffrax) are not used in the core: they complicate batching and gradient flow, and fixed steps are what you deploy anyway.
* **Actuators:** first-order servo lag plus rate and position limits, plus delays. In your thesis, delay alone decided whether the plant could be stabilised.
* **Sensors:** IMU with bias and noise, GPS with latency, airspeed (pitot), barometer, magnetometer. Each is a function of the true state plus noise drawn from an explicit key.
* **Domain randomisation:** randomise mass, inertia, CG, coefficients, motor constants and delays per episode (Peng et al., 2018). The thesis made this a *plant class* with ±30% boxes, and the same machinery applies here.

---

## 5. Differentiable simulation for control: what it buys and what goes wrong

**What it buys.**

| Use | How a differentiable FDM provides it |
|---|---|
| **Trim and linearisation** | `jax.jacfwd` gives exact A and B matrices for LQR and gain scheduling, plus Newton trim. Useful immediately, for classical control |
| **Sys-ID** | Gradient descent on output error (§2.3) |
| **Policy learning by BPTT / analytic policy gradients** | **APG** ([Wiedemann et al., ICRA 2023](https://arxiv.org/abs/2209.13052)) trains quadrotor controllers by differentiating through the dynamics. [**Back to Newton's Laws**](https://arxiv.org/abs/2407.10648) (Zhang et al., 2024) learns vision-based agile flight up to 20 m/s through *point-mass* differentiable physics. [Heeg et al., 2024](https://arxiv.org/abs/2410.15979) learn quadrotor control from visual features with differentiable simulation. [**DiffAero**](https://arxiv.org/abs/2509.10247) (2025) is a GPU differentiable quadrotor simulator in PyTorch with BPTT, SHAC, PPO and Dreamer baselines |
| **Your thesis** | A Transformer in-context controller trained by backpropagating through the closed loop, without a teacher or a critic |

**What goes wrong.**

* **Exploding or chaotic gradients over long horizons.** The sensitivity is a product of closed-loop Jacobians (thesis Eq. 1.3). See [Metz et al., *Gradients are Not All You Need*, 2021](https://arxiv.org/abs/2111.05803).
* **Stiffness and discontinuities bias first-order gradients.** [Suh et al., ICML 2022](https://arxiv.org/abs/2202.00817), with a 2026 ICLR follow-up arguing that variance control matters most in practice.
* **Fixes:**
  * truncated BPTT and discounting (what your thesis found)
  * smooth physics (no impulses or hard `sign`)
  * gradient-norm clipping or rejection of individual exploding episodes
  * a learned critic past the truncation horizon: **SHAC** ([Xu et al., ICLR 2022](https://arxiv.org/abs/2204.07137)), the method your thesis outlook names
  * mixing analytic and likelihood-ratio gradients (Suh's α-order estimator)

**Tooling.**
* JAX: `jit`, `vmap`, `grad`, `lax.scan`, `jax.checkpoint`, with [Equinox](https://github.com/patrick-kidger/equinox) for modules and optax for optimisers.
* Fully on-GPU PPO in JAX: [PureJaxRL](https://github.com/luchris429/purejaxrl) and [Brax](https://github.com/google/brax).
* Alternatives: [MuJoCo MJX](https://mujoco.readthedocs.io/en/stable/mjx.html), which is differentiable in JAX but has no aerodynamics, and [NVIDIA Warp](https://github.com/NVIDIA/warp), which is differentiable, CUDA-centred and used by FALCON-S and warp-jsb.

---

## 6. Survey of existing projects

Legend: ✓ yes, ◐ partial or limited, ✗ no, ? not verified.

| Project | Vehicles | Flight model | GPU batch | Differentiable | API | OS | License | Status (Dec 2026) |
|---|---|---|---|---|---|---|---|---|
| **[JSBSim](https://github.com/JSBSim-Team/jsbsim)** | Fixed-wing (full-size, some UAV), rockets | Table-driven 6-DOF (level 2), spring-damper gear, detailed engines | ✗ (CPU, 1 env/process) | ✗ | C++, Python (`pip install jsbsim`, v1.3.3 Oct 2026) | Linux, Win, macOS | LGPL-2.1 (checked in the PyPI package's LICENSE.txt) | Active. **Reference standard** |
| [gymnasium-jsbsim](https://pypi.org/project/gymnasium-jsbsim/) / [Gym-JSBSim](https://github.com/Gor-Ren/gym-jsbsim) | Fixed-wing | JSBSim | ✗ | ✗ | Gymnasium; heading/altitude tasks; FlightGear viz | Linux | ? | Small fork, low activity |
| [jsbgym](https://pypi.org/project/jsbgym) | Fixed-wing | JSBSim | ✗ | ✗ | Gymnasium; FlightGear render | Early versions Windows-only | ? | 0.3.x |
| [LAG / CloseAirCombat](https://github.com/liuqh16/LAG) | Fighters | JSBSim | ✗ | ✗ | Gym; multi-agent air combat; Tacview | Linux | ? | Last update ~2025 |
| [QPlane](https://github.com/JDatPNW/QPlane) | Fixed-wing | X-Plane / JSBSim | ✗ (can't parallelise well) | ✗ | Gym, TensorFlow | — | ? | Inactive (~3 yrs) |
| **[PyFlyt](https://github.com/jjshoots/PyFlyt)** ([paper](https://arxiv.org/abs/2304.01305)) | Small fixed-wing (<10 kg), QuadX, rocket | PyBullet 6-DOF + custom aero; cascaded PID included | ✗ | ✗ | Gymnasium + PettingZoo, waypoint tasks | Linux, Win | MIT *(unverified)* | v1.x, maintained |
| **[NeuralPlane](https://github.com/xuecy22/NeuralPlane)** ([NeurIPS'24 D&B](https://proceedings.neurips.cc/paper_files/paper/2024/hash/af97b61e9fef8f55e32a2602af364d8c-Abstract.html)) | Fixed-wing | GPU FDM; 10⁶ parallel aircraft at 0.2 s/step | ✓ | ? (not advertised) | Templates, hierarchical RL + classical | Linux/GPU | ? | Research code |
| **[FALCON-S](https://arxiv.org/abs/2609.06046)** (2026) | Fixed-wing near the ground | 6-DOF, semi-empirical ground effect, actuators, sensor noise, disturbances | ✓ (Torch / Warp, CPU or GPU) | ◐ (Torch/Warp make it possible; not advertised) | Vectorised PPO/SAC/TD3 | Linux | ? | New |
| [warp-jsb / Pioneer FDM](https://pypi.org/project/warp-jsb/) | Fixed-wing (c172p) | JSBSim-style aero in Warp kernels; claims JSBSim 1.2.4 parity | ✓ | ✓ (claimed) | Python | CUDA | ? | v0.1.0, no public repo found. **Unverified** |
| [Fly-Craft](https://github.com/GongXudong/fly-craft) ([PyPI](https://pypi.org/project/flycraft/)) | Fixed-wing | Closed binary `.so`/`.dll` dynamics | ✗ | ✗ | Gymnasium, goal-conditioned velocity-vector control | Linux, Win | ? | ICLR'25 (VVC-Gym) |
| **[Crazyflow](https://github.com/utiasDSL/crazyflow)** ([paper](https://arxiv.org/abs/2606.01478)) | Quadrotors (Crazyflie family) | JAX, identified models | ✓ (~10⁸ steps/s) | ✓ | Gymnasium-style | Linux (GPU), CPU | ? (drone-models dep is MIT) | 2026, active |
| [MuJoCo-Drones-Gym](https://arxiv.org/abs/2606.08039) | Crazyflie quads | MuJoCo/MJX; ground effect, blade drag, downwash | ✓ (MJX) | ◐ (MJX/JAX) | Gymnasium, 7 tasks | Linux | ? | 2026 |
| [DiffAero](https://github.com/flyingbitac/diffaero) | Quadrotors | 4 differentiable dynamics models, GPU rendering | ✓ | ✓ | PyTorch; BPTT, SHAC, PPO, Dreamer | Linux/GPU | ? | 2025 |
| [OmniDrones](https://github.com/btx0424/OmniDrones) | Multirotors | Isaac Sim (PhysX) | ✓ | ✗ | Isaac / TorchRL | Linux + RTX GPU | ? | Heavyweight |
| [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones) | Crazyflie | PyBullet + explicit aero options | ✗ | ✗ | Gymnasium, SB3 | Linux, macOS, Win | MIT | Maintained |
| [RotorPy](https://github.com/spencerfolk/rotorpy) | Multirotors | Python, rotor drag, wind, sensors | ✗ | ✗ | Simulator plus Gym wrapper | All | MIT *(unverified)* | Maintained |
| [L2F / learning-to-fly](https://github.com/arplaboratory/learning-to-fly) ([RA-L'24](https://arxiv.org/abs/2311.13081)) | Quadrotors | C++ (RLtools), very fast | CPU-fast | ✗ | C++ | All | ? | Policy trained in 18 s on a laptop |
| [ArduPilot SITL](https://ardupilot.org/dev/docs/sitl-simulator-software-in-the-loop.html) | All types | Built-in simple models, or external JSBSim, RealFlight, Gazebo | ✗ | ✗ | MAVLink, real autopilot code | Linux, Win (WSL) | GPLv3 | Very active. **Best route to the real-autopilot loop** |
| PX4 SITL / [SIH](https://docs.px4.io/main/en/sim_sih/) | All types | Gazebo or built-in SIH | ✗ | ✗ | MAVLink | Linux | BSD-3 | Very active |
| FlightGear | Fixed-wing, helicopters | JSBSim / YASim | ✗ | ✗ | Property tree, network | All | GPL | Active. Useful as a pretty viewer |
| [AirSim](https://github.com/microsoft/AirSim) / [Colosseum](https://github.com/CodexLabsLLC/Colosseum) | Quads, cars | Unreal; simple multirotor physics | ✗ | ✗ | Python RPC | Win, Linux | MIT | AirSim **archived (2022)**; Colosseum is the community fork |
| [Flightmare](https://github.com/uzh-rpg/flightmare) | Quadrotors | Decoupled physics + Unity rendering | ◐ | ✗ | Gym-like | Linux | MIT *(unverified)* | Low activity |
| **[RCForge](https://github.com/adithya-s-k/RCForge)** | RC planes, quads, tricopter VTOL | Custom 6-DOF, per-surface coefficients, flat-plate post-stall, 120 Hz | ✗ | ✗ | Browser app + CLI (TypeScript) | Browser | MIT | v0.8, "experimental, presets not calibrated" |

**Reading the table:**
1. Differentiable and GPU-batched simulators exist **for multirotors**: Crazyflow, DiffAero, MuJoCo-Drones-Gym.
2. For **fixed-wing**, the GPU-batched simulators (NeuralPlane, FALCON-S) are new, cover one vehicle class each, and do not advertise differentiability. JSBSim remains the fidelity reference.
3. No single project covers **full-size and RC fixed-wing plus multirotors** with differentiability and a Gymnasium API.

That is the case for a custom core that borrows ideas from all of them and uses JSBSim as the check.

Two related works matter later:
* [**Hypernetwork-conditioned RL for fixed-wing under actuator failures**](https://arxiv.org/abs/2604.03392) (Marquis & Farhood, 2026). One PPO policy is conditioned by FiLM or LoRA on the fault and generalises to unseen time-varying faults. It is close in spirit to your plant-class or in-context setting, but uses explicit conditioning rather than inferring the plant from history.
* **ArduPilot SITL**, once you want to test policies against real autopilot code.

---

## 7. RCForge assessment

*Read from its README, `docs/architecture.md` and `docs/radio-setup.md`, not from the source code.*

* **What it is.** A TypeScript, Vite and three.js browser RC simulator, MIT-licensed, version 0.8 ("development/unreleased"), with about 18 stars and 98 commits. Aircraft are defined in JSON (validated with Zod) with component-level mass, battery, motor and servo data. Its physics core in `src/core/` is shared by the app and a CLI.
* **Physics.**
  * A custom 6-DOF model at a fixed 120 Hz: midpoint translation and an exponential-map quaternion update.
  * Aerodynamics are per-surface coefficient estimates with a flat-plate blend past stall (level 1 to 3 in §1). Optional imported finite-wing polar or Reynolds-indexed tables can replace them.
  * Prop wash and fuselage drag are coarse.
  * Ground contact uses sequential impulses.
  * JSBSim appears only as an offline comparison script.
  * The authors state the presets are **not calibrated** against real flight data.
* **Input.**
  * Gamepad API, for a trainer or USB adapter that enumerates as a joystick.
  * An Arduino bridge that decodes PPM/PWM and streams CRC-checked frames over Web Serial.
  * A RUN/STOP guard channel, and the flight pauses on signal loss.
* **What to borrow.**
  1. Airframes as **declarative JSON specs** with component mass build-up.
  2. The **surface-wise aero decomposition**, a natural level-3 model for RC aerobatics.
  3. Physics separated from rendering.
  4. Its **input path confirms our approach**: a radio in USB-joystick mode read through the browser Gamepad API, plus a failsafe on signal loss.
* **What not to reuse.**
  * The code itself: TypeScript in the browser, no batching, no autodiff, impulse contacts that break gradients.
  * Its uncalibrated presets as ground truth.
* **Verdict.** A useful design reference and a sanity check for "does it feel like an RC plane". Not a foundation for an RL or differentiable simulator.

---

## 8. Rendering and RC input

**Renderer options considered:**

| Option | Pros | Cons for us |
|---|---|---|
| [Rerun](https://rerun.io) | Excellent logging and timeline viewer, 2D and 3D, web viewer | No gamepad input, no HUD or cockpit view; best for offline analysis of rollouts |
| [viser](https://github.com/nerfstudio-project/viser) / [meshcat](https://github.com/meshcat-dev/meshcat-python) | Python-driven three.js in the browser | Python pushes the scene; the browser can't easily send gamepad data back; no HUD |
| FlightGear / Tacview | Realistic visuals / air-combat replays | Heavy external apps; awkward with WSL and headless setups |
| Godot / Unity / Unreal | Best visuals, native joystick support | Second language, a bridge process, heavy |
| **Custom three.js page + Python WebSocket server** | Full control: live chase/cockpit view, HUD, 2D top view, 3D cube, replay; **Gamepad API in the same page** | We maintain it, but it stays small |

**Chosen:** the custom three.js page. It also solves the WSL problem: the browser runs on Windows, reads the Pocket, and talks to the sim in WSL over `localhost`, so no USB passthrough is needed.

**Radiomaster Pocket / EdgeTX:**
* In *USB Joystick* mode the radio enumerates as a standard HID gamepad on Windows, Linux and macOS, with VID:PID **1209:4F54** ([EdgeTX: joystick mapping for game developers](https://manual.edgetx.org/edgetx-how-to/joystick-mapping-information-for-game-developers)).
* *Classic* mode maps the channels to axes and is enough here.
* Reconnect USB after changing the mapping, because the host caches the HID descriptor.
* EdgeTX has a reported axis asymmetry, an off-by-one around centre, so the viewer calibrates centre and endpoints per axis.
* The browser [Gamepad API](https://developer.mozilla.org/en-US/docs/Web/API/Gamepad_API) is polled, not event-driven, and reports axes in [−1, 1]. The mapping is non-standard, so the viewer needs a mapping UI.

---

## 9. What your thesis implies for aircraft training

*Source: your semester thesis, [Meta-Learned In-Context Control of Inverted Pendulums](Semester_Project_Report_TV_2026.pdf) (ETH IfA, 2026).*

1. **Whether training works depended on the gradient, not on the curriculum.** Trials with truncation T < 20 failed consistently, and T ≈ 30 steps with γ ≈ 0.97, clipping at 1.0 and a small effort penalty worked. After that, uniform DR matched ADR and DORAEMON. For aircraft:
   * **Open-loop instability is milder** than the pendulum's λ_u ≈ 4.9 s⁻¹ for most vehicles:
     * the quad at hover is a near-double-integrator in attitude
     * the fixed-wing spiral mode is slow and the phugoid lightly damped
     * the exception is relaxed-stability aircraft such as the F-16 at aft CG
   * **But the policy is part of the closed-loop Jacobian.** An aggressive policy makes a stable plant's closed loop unstable during training, which is the explosion mechanism your thesis observed.
   * **Time scales are wider.** The short period lasts about 1 s, but the phugoid takes 20–60 s and navigation minutes. A 30-step window at 50 Hz covers only 0.6 s, so BPTT can handle inner loops but not phugoid-scale or mission-scale credit assignment.
   * **Recommendation:** a hierarchical split with classical or BPTT inner loops and PPO or SHAC (critic) outer loops, which matches your outlook.
2. **Delays decide whether a plant can be stabilised.** The thesis's admissible phase lag `min_ω [ω τ_d + 2 arctan(λ_u/ω)]` grows with λ_u τ_d, and above about 2 no controller can stabilise the plant. At the 50–250 Hz rates used on aircraft and quads, λ_u τ_d stays small. **Actuator bandwidth** (servo lag, motor time constant) and **estimator latency** become the dominant delays. Because the thesis left delays unmodelled (§5.1), AircraftSim models measurement, compute and actuation delays from the start.
3. **Control rate.** Raising the rate lengthens horizons in steps, which raises the cost of T, H and γ for the same time span. Hence the sim separates `control_dt` from `physics_dt`: a policy at 50 Hz with physics at 500 Hz under zero-order hold, as in the thesis (20 Hz and 100 Hz there).
4. **Plant classes need machinery.** A ±x% box around nominal, per-parameter Beta distributions for DORAEMON, movable bounds for ADR, and test sets for the in-class plants, the 2·d box faces and out-of-class plants. With differentiable params, d cost / dψ comes for free, which enables the gradient-informed curricula suggested in your outlook.
5. **Context policies need observation history** (y, Δy, u_{k−1}, e) delivered as tokens. Costs are evaluated on the **true** state, and `stop_gradient` gates work as in thesis Eq. 3.14.
6. **Verify the equations against an independent engine to rounding error.** MuJoCo, as in Appendix A, checks the rigid-body core; JSBSim checks the aerodynamics.

---

## 10. Recommendation: the AircraftSim architecture

**Framework: JAX, CPU-first, GPU optional.**
* Plain `pip install jax` is the CPU build on Linux, WSL, native Windows and macOS. `jax[cuda12]` adds the GPU on Linux and WSL2 (CUDA reaches WSL through the Windows driver; [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)).
* The same code runs on the laptop, the 32-thread Xeon server (XLA CPU) and the RTX 3060 Ti in WSL.
* The cost is porting the PyTorch thesis stack to JAX when training starts. BPTT needs the sim and the policy in the same framework.

**Core design:**
```
State, Params, Controls = pytrees            # Params fully differentiable (mass, inertia, tables, motors, delays)
step(params, state, controls, key, dt)       # pure; RK4 / semi-implicit; vmap-able; grad-able
  ├─ rigid_body (6-DOF NED/body, quaternion)
  ├─ force models: fixed_wing (table build-up + sigmoid post-stall) | multirotor (ω², drag, motor lag) | sum for VTOL
  ├─ atmosphere (ISA, wind, Dryden with key) · ground (soft spring-damper gear, tanh friction)
  ├─ actuators (lag, rate limits) · delays (ring buffers) · sensors (noisy y = h(s) + ν)
  └─ onboard control (rate/angle PID, stabilised mode) in JAX
rollout(params, policy, state0, key, cfg)    # lax.scan; ZOH control_dt vs physics_dt; TBPTT random-phase cuts; per-episode grad norms
trim / linearise                             # Newton with jacfwd → A, B for LQR
ParamDistribution, test sets, perturbations  # plant classes; out-of-class stress tests
envs: gymnax-style functional env + Gymnasium VectorEnv adapter + history windows
```

**Sample models for step 1:**
1. **Aerosonde UAV.** Beard & McLain derivatives.
2. **RC trainer.** AeroSandbox/AVL tables.
3. **Cessna 172P.** Imported from JSBSim XML and validated against JSBSim.
4. **250-class quad.** With Acro and Angle modes.

**Validation:**
* `check_grads` everywhere, plus no NaN gradients at edge states (zero airspeed, inverted, deep stall, on the ground).
* MuJoCo rigid-body parity to unit roundoff.
* JSBSim trajectory and modal comparison for the c172.

**Viewer:**
* FastAPI WebSocket server and a three.js page with Live, 3D Cube, Top View and Gamepad tabs.
* The recorder works headless, so training on the server or Tower PC writes logs that are viewed later.

### Risks and open issues
| Risk | Mitigation |
|---|---|
| The JSBSim XML function-tree importer is larger than it looks (many operators, engine models) | Support the subset the c172p uses; simplify the engine into a fitted model; regression-test against JSBSim |
| Multilinear table kinks give discontinuous gradients | Offer C¹ cubic interpolation; keep kinks away from trim points; monitor gradient norms |
| Post-stall and spin fidelity at level 1 and 2 | Add a strip-theory model later; flat-plate blend for now |
| RC aero quality (AVL is linear; low-Re effects) | NeuralFoil/XFOIL polars, later sys-ID from flight logs |
| float32 position precision over large areas | Local origin; positions in metres stay below about 1 mm error within 10 km; x64 mode for validation |
| JAX compile times and memory for long BPTT | `lax.scan`, `jax.checkpoint`, truncation |
| Windows-native GPU | Not supported by JAX; use WSL2 (already the target) |
| Hand-flying feel | Tune against RCForge and RealFlight-style expectations; expo and deadband in the gamepad mapping |

---

## Further reading
* R. Beard, T. McLain, *Small Unmanned Aircraft: Theory and Practice*, Princeton UP, 2012.
* B. Stevens, F. Lewis, E. Johnson, *Aircraft Control and Simulation*, 3rd ed., Wiley, 2015.
* E. Morelli, V. Klein, *Aircraft System Identification: Theory and Practice*, 2nd ed., Sunflyte, 2016.
* J. Berndt, "JSBSim: An open source flight dynamics model in C++", AIAA MST 2004.
* L. Nguyen et al., NASA TP-1538, 1979: F-16 stall and post-stall wind-tunnel data.
* MIL-F-8785C / MIL-HDBK-1797: flying qualities, Dryden and von Kármán turbulence.
