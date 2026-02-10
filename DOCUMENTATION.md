# Pickup/Drop AIF — Detailed Documentation

This document explains the math, algorithms, and usage for the
pickup/drop Active Inference models in `pickup_drop_aif`.

## Problem setup

We model a pickup attempt for an object with unknown type:

- Object type: z ∈ {light, medium, heavy}
- Each type has a mass m(z)
- An action a corresponds to a grip strength g(a)

A trial produces a binary outcome:

- y = 1 (success) or y = 0 (failure)

## Shared generative model (world)

Lift success is modeled as a logistic function:

p(y=1 | a, z) = σ(α (g(a) - m(z)))
σ(x) = 1 / (1 + e^{-x})

This defines the lift success likelihood used by Model B.

Model A receives a separate observation: a noisy type sensor.
The sensor is modeled by a simple confusion matrix with accuracy ρ:

P(o = z | z) = ρ
P(o ≠ z | z) = (1 - ρ) / (K - 1)

### Force sensors, slip spikes, and damage

The world also generates a force observation:

f ~ N(μ_f, σ_f^2)
μ_f = m(z) + k_g g(a) + 1{slip} * s_slip + 1{damage} * s_damage

Damage probability increases with over-gripping:

P(damage) = σ(β (g(a) - (m(z) + margin)))

If damage occurs, success is forced to false.

## Bayesian update (Model A or B)

Both models maintain a categorical belief q(z) and update via Bayes.

For Model B (success/failure observation):

q'(z) ∝ q(z) p(y | a, z)

If y=0, the likelihood is 1 - p(y=1 | a, z).

For Model A (noisy type observation o):

q'(z) ∝ q(z) p(o | z)

For Model B with force observation:

q'(z) ∝ q(z) p(y | a, z) p(f | z, a, y, damage)

Uncertainty is tracked using categorical entropy:

H(q) = -∑ q(z) log q(z)

## Model A only (baseline)

- Actions are random
- Only updates its belief from sensor observations

Math:

a_t ~ Uniform(actions)
o_t ~ sensor(z)
q^A_{t+1}(z) ∝ q^A_t(z) p(o_t | z)

## Model B only (baseline)

Model B chooses actions using an expected free energy proxy:

Predict success:

p_s(a) = ∑ q^B(z) p(y=1 | a, z)

Expected information gain:

IG(a) = H(q^B) - E_y[H(q^B | y, a)]

Risk and effort:

Risk(a) = 1 - p_s(a)

Score to minimize:

G(a) = Risk(a) - w_IG IG(a) + w_E cost(a)

Model B selects a = argmin_a G(a), then updates its own belief using success/failure.

## Multi-AIF (combined)

Model B selects actions, and each model updates from its own observation.
Then a shared consensus posterior is formed and fed back to both agents:

a_t = argmin_a G(a; q^B_t)
q^B_{t+1}(z) ∝ q^B_t(z) p(y_t | a_t, z)
q^A_{t+1}(z) ∝ q^A_t(z) p(o_t | z)
q^shared(z) ∝ q^A_{t+1}(z) q^B_{t+1}(z)
q^A_{t+1} ← q^shared
q^B_{t+1} ← q^shared

This coupled loop is the multi-AIF condition.

## Message passing (Option D)

Model A sends a message (MAP type + confidence), and Model B biases its
action selection to avoid under-gripping the suggested type:

msg = (z_map, c) where z_map = argmax q^A, c = max q^A

G_msg(a) = G(a) + w_msg * c * max(0, m(z_map) - g(a))

Model B chooses a = argmin_a G_msg(a), then both agents update from their
own observations (no consensus fusion in this mode).

## Independent actions (Option E)

Model A and Model B act in parallel without sharing actions or posteriors:

- A chooses an action for sensing (random in this implementation) and receives
  a noisy type observation.
- B chooses its own lift action and observes success/failure.
- No belief fusion or message passing occurs.

Math (per step):

a^A_t ~ Uniform(actions)
o_t ~ sensor(z)
q^A_{t+1}(z) ∝ q^A_t(z) p(o_t | z)

a^B_t = argmin_a G(a; q^B_t)
q^B_{t+1}(z) ∝ q^B_t(z) p(y_t | a^B_t, z)

## Object-specific priors and online calibration

If no explicit Model A prior is provided, the simulation uses an
object-specific prior for the true type:

q_A(z) = prior_for_type(true_type; strength = 0.7)

Model A can also calibrate its sensor accuracy online:

ρ_{t+1} = clamp(ρ_t + lr * (1{correct} - ρ_t), 0.5, 0.99)

## High-level system diagram (math)

```mermaid
flowchart TD
    A[Model A belief qA(z)] -->|reports belief + entropy| B[Model B action selection]
    B -->|choose a = argmin G(a)| W[World dynamics]
    W -->|y ∈ {success, fail}| OB_B[Outcome for B]
    W -->|o = noisy type| OB_A[Sensor for A]
    OB_A -->|Bayes update| A
    OB_B -->|Bayes update| B
    A -->|qA| C[Consensus: qshared ∝ qA ⊙ qB]
    B -->|qB| C
    C -->|feedback| A
    C -->|feedback| B

    subgraph Math
        M1[p(success|a,z) = σ(α(g(a)-m(z)))]
        M2[qB'(z) ∝ qB(z)p(y|a,z)]
        M2b[qA'(z) ∝ qA(z)p(o|z)]
        M2c[qshared(z) ∝ qA'(z) qB'(z)]
        M3[H(q) = -∑ q log q]
        M4[G(a)=Risk- wIG·IG + wE·cost]
        M4b[G_msg(a)=G(a)+w_msg·c·max(0, m(z_map)-g(a))]
        M5[Risk(a)=1-p_s(a)]
        M6[IG(a)=H(q)-E_y[H(q|y,a)]]
    end
```

## Code-level flow (scripts)

```mermaid
flowchart TD
    R[scripts/run.jl] --> S[run_simulation]
    V[scripts/visualize.jl] --> C[run_comparison]
    C --> A1[run_model_a_only]
    C --> B1[run_model_b_only]
    C --> M1[run_simulation]
    C --> D1[run_simulation_message]
    C --> E1[run_simulation_independent]
```

## Function-level diagrams

### choose_action_b

```mermaid
flowchart TD
    B0[belief qB(z)] --> B1[Compute p_s(a)=∑ qB(z)p(success|a,z)]
    B1 --> B2[Posterior if success/fail]
    B2 --> B3[Expected entropy E[H(q|y,a)]]
    B3 --> B4[IG = H(q)-E[H(q|y,a)]]
    B1 --> B5[Risk = 1 - p_s(a)]
    B4 --> B6[Score G(a)=Risk - wIG·IG + wE·cost]
    B6 --> B7[Pick min G(a)]
```

### update_model_a!

```mermaid
flowchart TD
    A0[belief qA(z)] --> A1[p(o|z)]
    A1 --> A2[Bayes update: qA'(z) ∝ qA(z)p(o|z)]
```

### update_model_b!

```mermaid
flowchart TD
    B0[belief qB(z)] --> B1[p(success|a,z)]
    B1 --> B2[p(force|z,a,y,damage)]
    B2 --> B3[Bayes update: qB'(z) ∝ qB(z)p(y|a,z)p(f|z,a,y,damage)]
```

### world_step

```mermaid
flowchart TD
    W0[action a, mass m] --> W1[p = σ(α(g(a)-m))]
    W1 --> W2[Sample y ~ Bernoulli(p)]
    W3[true type z] --> W4[Sample o ~ sensor(z)]
    W1 --> W5[Sample damage ~ σ(β(g(a)-(m+margin)))]
    W2 --> W6[Force mean = m + k_g g + spikes]
    W6 --> W7[Sample f ~ N(mean, σ_f^2)]
```

### run_simulation

```mermaid
flowchart TD
    S0[init qA, qB] --> S1[choose_action_b]
    S1 --> S2[world_step -> y, o]
    S2 --> S3[update_model_b!]
    S2 --> S4[update_model_a!]
    S3 --> S6[consensus qshared ∝ qA ⊙ qB]
    S4 --> S6
    S6 --> S5[log histories]
    S3 --> S5[log histories]
    S4 --> S5
    S5 -->|repeat| S1
```

### run_model_a_only

```mermaid
flowchart TD
    A0[init qA] --> A1[random action]
    A1 --> A2[observe_type -> o]
    A2 --> A3[update_model_a!]
    A3 -->|repeat| A1
```

### run_model_b_only

```mermaid
flowchart TD
    B0[init qB] --> B1[choose_action_b]
    B1 --> B2[world_step -> y]
    B2 --> B3[update_model_b!]
    B3 -->|repeat| B1
```

### run_simulation_message

```mermaid
flowchart TD
    M0[init qA, qB] --> M1[message: MAP type + confidence]
    M1 --> M2[choose_action_b_message]
    M2 --> M3[world_step -> y, o]
    M3 --> M4[update_model_b!]
    M3 --> M5[update_model_a!]
    M4 --> M6[log histories]
    M5 --> M6
    M6 -->|repeat| M1
```

### run_comparison
### run_simulation_independent

```mermaid
flowchart TD
    I0[init qA, qB] --> I1[A chooses sensing action]
    I1 --> I2[A gets obs_type, update qA]
    I0 --> I3[B chooses lift action]
    I3 --> I4[B gets success, update qB]
    I2 --> I5[log histories]
    I4 --> I5
    I5 -->|repeat| I1
```

```mermaid
flowchart TD
    C0[for trial in 1..T] --> C1[run_model_a_only]
    C0 --> C2[run_model_b_only]
    C0 --> C3[run_simulation]
    C0 --> C4[run_simulation_message]
    C0 --> C5[run_simulation_independent]
    C1 --> C4[accumulate entropy_A]
    C2 --> C5[accumulate success_B]
    C3 --> C6[accumulate entropy_A + success]
    C4 --> C7[average]
    C5 --> C7
    C6 --> C7
```

## Usage

Run single simulation:

```bash
cd /home/manav/test/julia/pickup_drop_aif
julia scripts/run.jl
```

Generate comparison plot:

```bash
cd /home/manav/test/julia/pickup_drop_aif
julia scripts/visualize.jl
```

Outputs:

- `outputs/comparison.png` shows:
  - Model A only vs multi-AIF vs message passing vs independent actions (entropy)
  - Model B only vs multi-AIF vs message passing vs independent actions (success rate)

## MuJoCo backend

The MuJoCo backend replaces the abstract world dynamics with a physics
simulation of a simple gripper and object.

Files:

- `mujoco/gripper_world.xml`: minimal MJCF model
- `src/MuJoCoWorld.jl`: MuJoCo wrapper utilities
- `scripts/visualize_mujoco.jl`: visualizer with AIF controller

Observation mapping used in the MuJoCo backend:

- Success: object height > lift_height
- Force: norm of `sensordata[1:3]` (frameforce sensor)
- Damage: force > damage_force
- Model A sensor: still uses noisy type observation (simulated)

Run:

```bash
cd /home/manav/test/julia/pickup_drop_aif
julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate(); using MuJoCo; MuJoCo.install_visualiser()'
julia scripts/visualize_mujoco.jl
```

## Parameter notes

- world_sharpness: how deterministic the world is
- model_a_sensor_accuracy: A's sensor accuracy
- world_sensor_accuracy: sensor accuracy in the world generator
- model_b_sharpness: B's lift likelihood sharpness
- info_weight, effort_weight: tradeoffs in action selection
- msg_weight: penalty weight for message passing
- damage_margin: extra grip above mass before damage risk rises
- damage_sharpness: steepness of damage probability
- force_noise: force sensor noise
- grip_force_scale: how much grip affects force
- slip_spike: force spike on slip/failure
- damage_spike: additional spike when damaged
- calibration_lr: online sensor calibration rate
