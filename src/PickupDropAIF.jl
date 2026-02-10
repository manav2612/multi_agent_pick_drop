module PickupDropAIF

using Random
using Statistics

include("MuJoCoWorld.jl")
using .MuJoCoWorld

export run_simulation, run_simulation_mujoco, run_model_a_only, run_model_b_only,
       run_simulation_message, run_simulation_independent, run_comparison

const OBJECT_TYPES = [:light, :medium, :heavy]
const TYPE_MASS = Dict(:light => 1.0, :medium => 2.0, :heavy => 3.0)

const ACTIONS = [
    (name = :gentle, grip = 1.2, cost = 0.10),
    (name = :firm,   grip = 2.2, cost = 0.20),
    (name = :strong, grip = 3.2, cost = 0.35),
]

function normalize!(p::Vector{Float64})
    s = sum(p)
    if s <= 0
        fill!(p, 1.0 / length(p))
    else
        p ./= s
    end
    return p
end

function categorical_entropy(p::Vector{Float64})
    eps = 1e-12
    return -sum(pi -> pi * log(pi + eps), p)
end

function map_type_confidence(belief::Vector{Float64})
    idx = argmax(belief)
    return (type = OBJECT_TYPES[idx], confidence = belief[idx])
end

function normal_pdf(x::Real, μ::Real, σ::Real)
    denom = sqrt(2 * pi) * σ
    z = (x - μ) / σ
    return exp(-0.5 * z^2) / denom
end

function sample_categorical(probs::Vector{Float64}, rng::AbstractRNG)
    r = rand(rng)
    acc = 0.0
    for (i, p) in enumerate(probs)
        acc += p
        if r <= acc
            return i
        end
    end
    return length(probs)
end

success_prob(grip::Real, mass::Real; sharpness::Real = 3.0) =
    1.0 / (1.0 + exp(-sharpness * (grip - mass)))

function posterior_from_outcome(prior::Vector{Float64},
                                p_success::Vector{Float64},
                                success::Bool)
    post = similar(prior)
    if success
        for i in eachindex(prior)
            post[i] = prior[i] * p_success[i]
        end
    else
        for i in eachindex(prior)
            post[i] = prior[i] * (1.0 - p_success[i])
        end
    end
    return normalize!(post)
end

function posterior_from_observation(prior::Vector{Float64},
                                    likelihoods::Vector{Float64})
    post = similar(prior)
    for i in eachindex(prior)
        post[i] = prior[i] * likelihoods[i]
    end
    return normalize!(post)
end

function observation_probs_for_true(true_type::Symbol; accuracy::Real = 0.85)
    K = length(OBJECT_TYPES)
    probs = fill((1.0 - accuracy) / (K - 1), K)
    idx = findfirst(==(true_type), OBJECT_TYPES)
    probs[idx] = accuracy
    return probs
end

function observation_likelihoods(obs_type::Symbol; accuracy::Real = 0.85)
    K = length(OBJECT_TYPES)
    likelihoods = fill((1.0 - accuracy) / (K - 1), K)
    idx = findfirst(==(obs_type), OBJECT_TYPES)
    likelihoods[idx] = accuracy
    return likelihoods
end

function consensus_belief(belief_a::Vector{Float64}, belief_b::Vector{Float64})
    shared = belief_a .* belief_b
    return normalize!(shared)
end

function prior_for_type(true_type::Symbol; strength::Real = 0.7)
    K = length(OBJECT_TYPES)
    base = (1.0 - strength) / (K - 1)
    prior = fill(base, K)
    idx = findfirst(==(true_type), OBJECT_TYPES)
    prior[idx] = strength
    return prior
end

function choose_action_b(belief_mass::Vector{Float64},
                         masses::Vector{Float64},
                         actions::AbstractVector{<:NamedTuple};
                         sharpness::Real = 2.5,
                         info_weight::Real = 0.7,
                         effort_weight::Real = 0.4)
    H_prior = categorical_entropy(belief_mass)
    best_action = actions[1]
    best_score = Inf

    for action in actions
        p_success = [success_prob(action.grip, m; sharpness = sharpness) for m in masses]
        p_s = sum(belief_mass[i] * p_success[i] for i in eachindex(masses))

        post_s = posterior_from_outcome(belief_mass, p_success, true)
        post_f = posterior_from_outcome(belief_mass, p_success, false)
        expected_entropy = p_s * categorical_entropy(post_s) +
                           (1.0 - p_s) * categorical_entropy(post_f)
        info_gain = H_prior - expected_entropy

        risk = 1.0 - p_s
        score = risk - info_weight * info_gain + effort_weight * action.cost

        if score < best_score
            best_score = score
            best_action = action
        end
    end

    return best_action
end

function choose_action_b_message(belief_mass::Vector{Float64},
                                 masses::Vector{Float64},
                                 actions::AbstractVector{<:NamedTuple},
                                 msg_type::Symbol,
                                 msg_confidence::Real;
                                 sharpness::Real = 2.5,
                                 info_weight::Real = 0.7,
                                 effort_weight::Real = 0.4,
                                 msg_weight::Real = 0.8)
    H_prior = categorical_entropy(belief_mass)
    best_action = actions[1]
    best_score = Inf
    msg_mass = TYPE_MASS[msg_type]

    for action in actions
        p_success = [success_prob(action.grip, m; sharpness = sharpness) for m in masses]
        p_s = sum(belief_mass[i] * p_success[i] for i in eachindex(masses))

        post_s = posterior_from_outcome(belief_mass, p_success, true)
        post_f = posterior_from_outcome(belief_mass, p_success, false)
        expected_entropy = p_s * categorical_entropy(post_s) +
                           (1.0 - p_s) * categorical_entropy(post_f)
        info_gain = H_prior - expected_entropy

        risk = 1.0 - p_s
        msg_penalty = msg_weight * msg_confidence * max(0.0, msg_mass - action.grip)
        score = risk - info_weight * info_gain + effort_weight * action.cost + msg_penalty

        if score < best_score
            best_score = score
            best_action = action
        end
    end

    return best_action
end

function update_model_a!(belief_a::Vector{Float64},
                         obs_type::Symbol;
                         accuracy::Real = 0.85)
    likelihoods = observation_likelihoods(obs_type; accuracy = accuracy)
    belief_a .= posterior_from_observation(belief_a, likelihoods)
    return nothing
end

function update_model_b!(belief_b::Vector{Float64},
                         masses::Vector{Float64},
                         action::NamedTuple,
                         success::Bool;
                         sharpness::Real = 2.5,
                         force_obs::Union{Nothing, Real} = nothing,
                         force_noise::Real = 0.2,
                         grip_force_scale::Real = 0.1,
                         slip_spike::Real = 0.6,
                         damage_spike::Real = 1.2,
                         damaged::Bool = false)
    p_success = [success_prob(action.grip, m; sharpness = sharpness) for m in masses]
    if force_obs === nothing
        belief_b .= posterior_from_outcome(belief_b, p_success, success)
        return nothing
    end

    likelihoods = similar(belief_b)
    for (i, m) in enumerate(masses)
        mean_force = m + grip_force_scale * action.grip
        if !success
            mean_force += slip_spike
        end
        if damaged
            mean_force += damage_spike
        end
        force_like = normal_pdf(force_obs, mean_force, force_noise)
        outcome_like = success ? p_success[i] : (1.0 - p_success[i])
        likelihoods[i] = outcome_like * force_like
    end
    belief_b .= posterior_from_observation(belief_b, likelihoods)
    return nothing
end

function world_step(object_mass::Real,
                    true_type::Symbol,
                    action::NamedTuple;
                    sharpness::Real = 3.0,
                    sensor_accuracy::Real = 0.85,
                    damage_margin::Real = 0.4,
                    damage_sharpness::Real = 6.0,
                    force_noise::Real = 0.2,
                    grip_force_scale::Real = 0.1,
                    slip_spike::Real = 0.6,
                    damage_spike::Real = 1.2,
                    rng::AbstractRNG = Random.default_rng())
    p = success_prob(action.grip, object_mass; sharpness = sharpness)
    damage_prob = 1.0 / (1.0 + exp(-damage_sharpness * (action.grip - (object_mass + damage_margin))))
    damaged = rand(rng) < damage_prob
    success = (!damaged) && (rand(rng) < p)
    probs = observation_probs_for_true(true_type; accuracy = sensor_accuracy)
    obs_type = OBJECT_TYPES[sample_categorical(probs, rng)]
    mean_force = object_mass + grip_force_scale * action.grip
    if !success
        mean_force += slip_spike
    end
    if damaged
        mean_force += damage_spike
    end
    force_obs = mean_force + force_noise * randn(rng)
    return (success = success,
            obs_type = obs_type,
            force = force_obs,
            damaged = damaged)
end

function observe_type(true_type::Symbol;
                      sensor_accuracy::Real = 0.85,
                      rng::AbstractRNG = Random.default_rng())
    probs = observation_probs_for_true(true_type; accuracy = sensor_accuracy)
    obs_type = OBJECT_TYPES[sample_categorical(probs, rng)]
    return obs_type
end

function choose_action_random(rng::AbstractRNG)
    return ACTIONS[rand(rng, 1:length(ACTIONS))]
end

function run_simulation(; steps::Int = 25,
                        true_type::Symbol = :medium,
                        rng::AbstractRNG = Random.default_rng(),
                        model_a_prior::Union{Nothing, Vector{Float64}} = nothing,
                        model_b_prior::Union{Nothing, Vector{Float64}} = nothing,
                        world_sharpness::Real = 3.0,
                        world_sensor_accuracy::Real = 0.85,
                        model_a_sharpness::Real = 3.0,
                        model_a_sensor_accuracy::Real = 0.85,
                        calibration_lr::Real = 0.05,
                        calibrate_sensor::Bool = true,
                        object_priors::Union{Nothing, Dict{Symbol, Vector{Float64}}} = nothing,
                        sensor_accuracy_by_type::Union{Nothing, Dict{Symbol, Float64}} = nothing,
                        damage_margin::Real = 0.4,
                        damage_sharpness::Real = 6.0,
                        force_noise::Real = 0.2,
                        grip_force_scale::Real = 0.1,
                        slip_spike::Real = 0.6,
                        damage_spike::Real = 1.2,
                        model_b_sharpness::Real = 2.5,
                        info_weight::Real = 0.7,
                        effort_weight::Real = 0.4)
    object_mass = TYPE_MASS[true_type]
    masses = [TYPE_MASS[t] for t in OBJECT_TYPES]

    if model_a_prior === nothing
        belief_a = object_priors === nothing ? prior_for_type(true_type) :
                   copy(get(object_priors, true_type, prior_for_type(true_type)))
    else
        belief_a = copy(model_a_prior)
    end
    belief_b = model_b_prior === nothing ? fill(1.0 / length(masses), length(masses)) :
               copy(model_b_prior)
    normalize!(belief_a)
    normalize!(belief_b)

    action_history = Vector{Symbol}(undef, steps)
    success_history = Vector{Bool}(undef, steps)
    belief_a_history = Matrix{Float64}(undef, length(OBJECT_TYPES), steps)
    belief_b_history = Matrix{Float64}(undef, length(masses), steps)
    entropy_a = Vector{Float64}(undef, steps)
    entropy_b = Vector{Float64}(undef, steps)

    sensor_acc = model_a_sensor_accuracy
    for k in 1:steps
        entropy_a[k] = categorical_entropy(belief_a)
        entropy_b[k] = categorical_entropy(belief_b)

        action = choose_action_b(belief_b, masses, ACTIONS;
                                 sharpness = model_b_sharpness,
                                 info_weight = info_weight,
                                 effort_weight = effort_weight)
        world_acc = sensor_accuracy_by_type === nothing ? world_sensor_accuracy :
                    get(sensor_accuracy_by_type, true_type, world_sensor_accuracy)
        outcome = world_step(object_mass, true_type, action;
                             sharpness = world_sharpness,
                             sensor_accuracy = world_acc,
                             damage_margin = damage_margin,
                             damage_sharpness = damage_sharpness,
                             force_noise = force_noise,
                             grip_force_scale = grip_force_scale,
                             slip_spike = slip_spike,
                             damage_spike = damage_spike,
                             rng = rng)
        success = outcome.success
        obs_type = outcome.obs_type
        force_obs = outcome.force
        damaged = outcome.damaged

        update_model_b!(belief_b, masses, action, success;
                        sharpness = model_b_sharpness,
                        force_obs = force_obs,
                        force_noise = force_noise,
                        grip_force_scale = grip_force_scale,
                        slip_spike = slip_spike,
                        damage_spike = damage_spike,
                        damaged = damaged)
        update_model_a!(belief_a, obs_type;
                        accuracy = sensor_acc)
        if calibrate_sensor
            correct = obs_type == true_type ? 1.0 : 0.0
            sensor_acc = clamp(sensor_acc + calibration_lr * (correct - sensor_acc), 0.5, 0.99)
        end
        shared = consensus_belief(belief_a, belief_b)
        belief_a .= shared
        belief_b .= shared

        action_history[k] = action.name
        success_history[k] = success
        belief_a_history[:, k] .= belief_a
        belief_b_history[:, k] .= belief_b
    end

    return (object_type = true_type,
            object_mass = object_mass,
            actions = action_history,
            success = success_history,
            belief_A = belief_a,
            belief_B = belief_b,
            belief_A_history = belief_a_history,
            belief_B_history = belief_b_history,
            entropy_A = entropy_a,
            entropy_B = entropy_b,
            object_types = OBJECT_TYPES,
            mass_hypotheses = masses)
end

function run_simulation_message(; steps::Int = 25,
                                true_type::Symbol = :medium,
                                rng::AbstractRNG = Random.default_rng(),
                                model_a_prior::Union{Nothing, Vector{Float64}} = nothing,
                                model_b_prior::Union{Nothing, Vector{Float64}} = nothing,
                                world_sharpness::Real = 3.0,
                                world_sensor_accuracy::Real = 0.85,
                                model_a_sharpness::Real = 3.0,
                                model_a_sensor_accuracy::Real = 0.85,
                                calibration_lr::Real = 0.05,
                                calibrate_sensor::Bool = true,
                                object_priors::Union{Nothing, Dict{Symbol, Vector{Float64}}} = nothing,
                                sensor_accuracy_by_type::Union{Nothing, Dict{Symbol, Float64}} = nothing,
                                damage_margin::Real = 0.4,
                                damage_sharpness::Real = 6.0,
                                force_noise::Real = 0.2,
                                grip_force_scale::Real = 0.1,
                                slip_spike::Real = 0.6,
                                damage_spike::Real = 1.2,
                                model_b_sharpness::Real = 2.5,
                                info_weight::Real = 0.7,
                                effort_weight::Real = 0.4,
                                msg_weight::Real = 0.8)
    object_mass = TYPE_MASS[true_type]
    masses = [TYPE_MASS[t] for t in OBJECT_TYPES]

    if model_a_prior === nothing
        belief_a = object_priors === nothing ? prior_for_type(true_type) :
                   copy(get(object_priors, true_type, prior_for_type(true_type)))
    else
        belief_a = copy(model_a_prior)
    end
    belief_b = model_b_prior === nothing ? fill(1.0 / length(masses), length(masses)) :
               copy(model_b_prior)
    normalize!(belief_a)
    normalize!(belief_b)

    action_history = Vector{Symbol}(undef, steps)
    success_history = Vector{Bool}(undef, steps)
    belief_a_history = Matrix{Float64}(undef, length(OBJECT_TYPES), steps)
    belief_b_history = Matrix{Float64}(undef, length(masses), steps)
    entropy_a = Vector{Float64}(undef, steps)
    entropy_b = Vector{Float64}(undef, steps)

    sensor_acc = model_a_sensor_accuracy
    for k in 1:steps
        entropy_a[k] = categorical_entropy(belief_a)
        entropy_b[k] = categorical_entropy(belief_b)

        msg = map_type_confidence(belief_a)
        action = choose_action_b_message(belief_b, masses, ACTIONS, msg.type, msg.confidence;
                                         sharpness = model_b_sharpness,
                                         info_weight = info_weight,
                                         effort_weight = effort_weight,
                                         msg_weight = msg_weight)
        world_acc = sensor_accuracy_by_type === nothing ? world_sensor_accuracy :
                    get(sensor_accuracy_by_type, true_type, world_sensor_accuracy)
        outcome = world_step(object_mass, true_type, action;
                             sharpness = world_sharpness,
                             sensor_accuracy = world_acc,
                             damage_margin = damage_margin,
                             damage_sharpness = damage_sharpness,
                             force_noise = force_noise,
                             grip_force_scale = grip_force_scale,
                             slip_spike = slip_spike,
                             damage_spike = damage_spike,
                             rng = rng)
        success = outcome.success
        obs_type = outcome.obs_type
        force_obs = outcome.force
        damaged = outcome.damaged

        update_model_b!(belief_b, masses, action, success;
                        sharpness = model_b_sharpness,
                        force_obs = force_obs,
                        force_noise = force_noise,
                        grip_force_scale = grip_force_scale,
                        slip_spike = slip_spike,
                        damage_spike = damage_spike,
                        damaged = damaged)
        update_model_a!(belief_a, obs_type;
                        accuracy = sensor_acc)
        if calibrate_sensor
            correct = obs_type == true_type ? 1.0 : 0.0
            sensor_acc = clamp(sensor_acc + calibration_lr * (correct - sensor_acc), 0.5, 0.99)
        end

        action_history[k] = action.name
        success_history[k] = success
        belief_a_history[:, k] .= belief_a
        belief_b_history[:, k] .= belief_b
    end

    return (object_type = true_type,
            object_mass = object_mass,
            actions = action_history,
            success = success_history,
            belief_A = belief_a,
            belief_B = belief_b,
            belief_A_history = belief_a_history,
            belief_B_history = belief_b_history,
            entropy_A = entropy_a,
            entropy_B = entropy_b,
            object_types = OBJECT_TYPES,
            mass_hypotheses = masses)
end

function run_simulation_mujoco(; steps::Int = 200,
                               true_type::Symbol = :medium,
                               rng::AbstractRNG = Random.default_rng(),
                               model_a_prior::Union{Nothing, Vector{Float64}} = nothing,
                               model_b_prior::Union{Nothing, Vector{Float64}} = nothing,
                               model_a_sensor_accuracy::Real = 0.85,
                               calibration_lr::Real = 0.05,
                               calibrate_sensor::Bool = true,
                               object_priors::Union{Nothing, Dict{Symbol, Vector{Float64}}} = nothing,
                               sensor_accuracy_by_type::Union{Nothing, Dict{Symbol, Float64}} = nothing,
                               model_b_sharpness::Real = 2.5,
                               info_weight::Real = 0.7,
                               effort_weight::Real = 0.4,
                               grip_min::Real = 1.0,
                               grip_max::Real = 3.5,
                               nsteps::Int = 5,
                               lift_height::Real = 0.06,
                               damage_force::Real = 3.0,
                               force_noise::Real = 0.2,
                               grip_force_scale::Real = 0.1,
                               slip_spike::Real = 0.0,
                               damage_spike::Real = 0.0,
                               mjcf_path::AbstractString = MuJoCoWorld.default_mjcf_path(),
                               obj_body_name::AbstractString = "object")
    masses = [TYPE_MASS[t] for t in OBJECT_TYPES]

    if model_a_prior === nothing
        belief_a = object_priors === nothing ? prior_for_type(true_type) :
                   copy(get(object_priors, true_type, prior_for_type(true_type)))
    else
        belief_a = copy(model_a_prior)
    end
    belief_b = model_b_prior === nothing ? fill(1.0 / length(masses), length(masses)) :
               copy(model_b_prior)
    normalize!(belief_a)
    normalize!(belief_b)

    world = MuJoCoWorld.load_world(mjcf_path; obj_body_name = obj_body_name)
    MuJoCoWorld.reset_world!(world)

    action_history = Vector{Symbol}(undef, steps)
    success_history = Vector{Bool}(undef, steps)
    belief_a_history = Matrix{Float64}(undef, length(OBJECT_TYPES), steps)
    belief_b_history = Matrix{Float64}(undef, length(masses), steps)
    entropy_a = Vector{Float64}(undef, steps)
    entropy_b = Vector{Float64}(undef, steps)
    force_history = Vector{Float64}(undef, steps)
    height_history = Vector{Float64}(undef, steps)
    damage_history = Vector{Bool}(undef, steps)

    sensor_acc = model_a_sensor_accuracy
    for k in 1:steps
        entropy_a[k] = categorical_entropy(belief_a)
        entropy_b[k] = categorical_entropy(belief_b)

        action = choose_action_b(belief_b, masses, ACTIONS;
                                 sharpness = model_b_sharpness,
                                 info_weight = info_weight,
                                 effort_weight = effort_weight)
        ctrl = MuJoCoWorld.control_from_grip(action.grip;
                                             grip_min = grip_min,
                                             grip_max = grip_max)
        world.data.ctrl .= ctrl
        MuJoCoWorld.step_world!(world; nsteps = nsteps)

        obs = MuJoCoWorld.read_observation(world;
                                           lift_height = lift_height,
                                           damage_force = damage_force)
        success = obs.success
        force_obs = obs.force
        damaged = obs.damaged

        update_model_b!(belief_b, masses, action, success;
                        sharpness = model_b_sharpness,
                        force_obs = force_obs,
                        force_noise = force_noise,
                        grip_force_scale = grip_force_scale,
                        slip_spike = slip_spike,
                        damage_spike = damage_spike,
                        damaged = damaged)

        world_acc = sensor_accuracy_by_type === nothing ? model_a_sensor_accuracy :
                    get(sensor_accuracy_by_type, true_type, model_a_sensor_accuracy)
        obs_type = observe_type(true_type;
                                sensor_accuracy = world_acc,
                                rng = rng)
        update_model_a!(belief_a, obs_type;
                        accuracy = sensor_acc)
        if calibrate_sensor
            correct = obs_type == true_type ? 1.0 : 0.0
            sensor_acc = clamp(sensor_acc + calibration_lr * (correct - sensor_acc), 0.5, 0.99)
        end
        shared = consensus_belief(belief_a, belief_b)
        belief_a .= shared
        belief_b .= shared

        action_history[k] = action.name
        success_history[k] = success
        belief_a_history[:, k] .= belief_a
        belief_b_history[:, k] .= belief_b
        force_history[k] = force_obs
        height_history[k] = obs.height
        damage_history[k] = damaged
    end

    return (object_type = true_type,
            actions = action_history,
            success = success_history,
            belief_A = belief_a,
            belief_B = belief_b,
            belief_A_history = belief_a_history,
            belief_B_history = belief_b_history,
            entropy_A = entropy_a,
            entropy_B = entropy_b,
            force_history = force_history,
            height_history = height_history,
            damaged = damage_history,
            object_types = OBJECT_TYPES,
            mass_hypotheses = masses)
end

function run_simulation_independent(; steps::Int = 25,
                                    true_type::Symbol = :medium,
                                    rng::AbstractRNG = Random.default_rng(),
                                    model_a_prior::Union{Nothing, Vector{Float64}} = nothing,
                                    model_b_prior::Union{Nothing, Vector{Float64}} = nothing,
                                    world_sharpness::Real = 3.0,
                                    world_sensor_accuracy::Real = 0.85,
                                    model_a_sensor_accuracy::Real = 0.85,
                                    calibration_lr::Real = 0.05,
                                    calibrate_sensor::Bool = true,
                                    object_priors::Union{Nothing, Dict{Symbol, Vector{Float64}}} = nothing,
                                    sensor_accuracy_by_type::Union{Nothing, Dict{Symbol, Float64}} = nothing,
                                    damage_margin::Real = 0.4,
                                    damage_sharpness::Real = 6.0,
                                    force_noise::Real = 0.2,
                                    grip_force_scale::Real = 0.1,
                                    slip_spike::Real = 0.6,
                                    damage_spike::Real = 1.2,
                                    model_b_sharpness::Real = 2.5,
                                    info_weight::Real = 0.7,
                                    effort_weight::Real = 0.4)
    object_mass = TYPE_MASS[true_type]
    masses = [TYPE_MASS[t] for t in OBJECT_TYPES]

    if model_a_prior === nothing
        belief_a = object_priors === nothing ? prior_for_type(true_type) :
                   copy(get(object_priors, true_type, prior_for_type(true_type)))
    else
        belief_a = copy(model_a_prior)
    end
    belief_b = model_b_prior === nothing ? fill(1.0 / length(masses), length(masses)) :
               copy(model_b_prior)
    normalize!(belief_a)
    normalize!(belief_b)

    action_a_history = Vector{Symbol}(undef, steps)
    action_b_history = Vector{Symbol}(undef, steps)
    success_history = Vector{Bool}(undef, steps)
    belief_a_history = Matrix{Float64}(undef, length(OBJECT_TYPES), steps)
    belief_b_history = Matrix{Float64}(undef, length(masses), steps)
    entropy_a = Vector{Float64}(undef, steps)
    entropy_b = Vector{Float64}(undef, steps)

    sensor_acc = model_a_sensor_accuracy
    for k in 1:steps
        entropy_a[k] = categorical_entropy(belief_a)
        entropy_b[k] = categorical_entropy(belief_b)

        action_a = choose_action_random(rng)
        world_acc = sensor_accuracy_by_type === nothing ? world_sensor_accuracy :
                    get(sensor_accuracy_by_type, true_type, world_sensor_accuracy)
        obs_type = observe_type(true_type;
                                sensor_accuracy = world_acc,
                                rng = rng)
        update_model_a!(belief_a, obs_type;
                        accuracy = sensor_acc)
        if calibrate_sensor
            correct = obs_type == true_type ? 1.0 : 0.0
            sensor_acc = clamp(sensor_acc + calibration_lr * (correct - sensor_acc), 0.5, 0.99)
        end

        action_b = choose_action_b(belief_b, masses, ACTIONS;
                                   sharpness = model_b_sharpness,
                                   info_weight = info_weight,
                                   effort_weight = effort_weight)
        outcome = world_step(object_mass, true_type, action_b;
                             sharpness = world_sharpness,
                             sensor_accuracy = world_acc,
                             damage_margin = damage_margin,
                             damage_sharpness = damage_sharpness,
                             force_noise = force_noise,
                             grip_force_scale = grip_force_scale,
                             slip_spike = slip_spike,
                             damage_spike = damage_spike,
                             rng = rng)
        update_model_b!(belief_b, masses, action_b, outcome.success;
                        sharpness = model_b_sharpness,
                        force_obs = outcome.force,
                        force_noise = force_noise,
                        grip_force_scale = grip_force_scale,
                        slip_spike = slip_spike,
                        damage_spike = damage_spike,
                        damaged = outcome.damaged)

        action_a_history[k] = action_a.name
        action_b_history[k] = action_b.name
        success_history[k] = outcome.success
        belief_a_history[:, k] .= belief_a
        belief_b_history[:, k] .= belief_b
    end

    return (object_type = true_type,
            object_mass = object_mass,
            actions_A = action_a_history,
            actions_B = action_b_history,
            success = success_history,
            belief_A = belief_a,
            belief_B = belief_b,
            belief_A_history = belief_a_history,
            belief_B_history = belief_b_history,
            entropy_A = entropy_a,
            entropy_B = entropy_b,
            object_types = OBJECT_TYPES,
            mass_hypotheses = masses)
end

function run_model_a_only(; steps::Int = 25,
                          true_type::Symbol = :medium,
                          rng::AbstractRNG = Random.default_rng(),
                          model_a_prior::Union{Nothing, Vector{Float64}} = nothing,
                          world_sharpness::Real = 3.0,
                          world_sensor_accuracy::Real = 0.85,
                          model_a_sensor_accuracy::Real = 0.85,
                          calibration_lr::Real = 0.05,
                          calibrate_sensor::Bool = true,
                          object_priors::Union{Nothing, Dict{Symbol, Vector{Float64}}} = nothing,
                          sensor_accuracy_by_type::Union{Nothing, Dict{Symbol, Float64}} = nothing)
    object_mass = TYPE_MASS[true_type]

    if model_a_prior === nothing
        belief_a = object_priors === nothing ? prior_for_type(true_type) :
                   copy(get(object_priors, true_type, prior_for_type(true_type)))
    else
        belief_a = copy(model_a_prior)
    end
    normalize!(belief_a)

    action_history = Vector{Symbol}(undef, steps)
    success_history = Vector{Bool}(undef, steps)
    belief_a_history = Matrix{Float64}(undef, length(OBJECT_TYPES), steps)
    entropy_a = Vector{Float64}(undef, steps)

    sensor_acc = model_a_sensor_accuracy
    for k in 1:steps
        entropy_a[k] = categorical_entropy(belief_a)
        action = choose_action_random(rng)
        world_acc = sensor_accuracy_by_type === nothing ? world_sensor_accuracy :
                    get(sensor_accuracy_by_type, true_type, world_sensor_accuracy)
        obs_type = observe_type(true_type;
                                sensor_accuracy = world_acc,
                                rng = rng)
        update_model_a!(belief_a, obs_type;
                        accuracy = sensor_acc)
        if calibrate_sensor
            correct = obs_type == true_type ? 1.0 : 0.0
            sensor_acc = clamp(sensor_acc + calibration_lr * (correct - sensor_acc), 0.5, 0.99)
        end

        action_history[k] = action.name
        success_history[k] = false
        belief_a_history[:, k] .= belief_a
    end

    return (object_type = true_type,
            object_mass = object_mass,
            actions = action_history,
            success = success_history,
            belief_A = belief_a,
            belief_A_history = belief_a_history,
            entropy_A = entropy_a,
            object_types = OBJECT_TYPES)
end

function run_model_b_only(; steps::Int = 25,
                          true_type::Symbol = :medium,
                          rng::AbstractRNG = Random.default_rng(),
                          model_b_prior::Union{Nothing, Vector{Float64}} = nothing,
                          world_sharpness::Real = 3.0,
                          world_sensor_accuracy::Real = 0.85,
                          damage_margin::Real = 0.4,
                          damage_sharpness::Real = 6.0,
                          force_noise::Real = 0.2,
                          grip_force_scale::Real = 0.1,
                          slip_spike::Real = 0.6,
                          damage_spike::Real = 1.2,
                          model_b_sharpness::Real = 2.5,
                          info_weight::Real = 0.7,
                          effort_weight::Real = 0.4)
    object_mass = TYPE_MASS[true_type]
    masses = [TYPE_MASS[t] for t in OBJECT_TYPES]

    belief_b = model_b_prior === nothing ? fill(1.0 / length(masses), length(masses)) :
               copy(model_b_prior)
    normalize!(belief_b)

    action_history = Vector{Symbol}(undef, steps)
    success_history = Vector{Bool}(undef, steps)
    belief_b_history = Matrix{Float64}(undef, length(masses), steps)
    entropy_b = Vector{Float64}(undef, steps)

    for k in 1:steps
        entropy_b[k] = categorical_entropy(belief_b)
        action = choose_action_b(belief_b, masses, ACTIONS;
                                 sharpness = model_b_sharpness,
                                 info_weight = info_weight,
                                 effort_weight = effort_weight)
        outcome = world_step(object_mass, true_type, action;
                             sharpness = world_sharpness,
                             sensor_accuracy = world_sensor_accuracy,
                             damage_margin = damage_margin,
                             damage_sharpness = damage_sharpness,
                             force_noise = force_noise,
                             grip_force_scale = grip_force_scale,
                             slip_spike = slip_spike,
                             damage_spike = damage_spike,
                             rng = rng)
        update_model_b!(belief_b, masses, action, outcome.success;
                        sharpness = model_b_sharpness,
                        force_obs = outcome.force,
                        force_noise = force_noise,
                        grip_force_scale = grip_force_scale,
                        slip_spike = slip_spike,
                        damage_spike = damage_spike,
                        damaged = outcome.damaged)

        action_history[k] = action.name
        success_history[k] = outcome.success
        belief_b_history[:, k] .= belief_b
    end

    return (object_type = true_type,
            object_mass = object_mass,
            actions = action_history,
            success = success_history,
            belief_B = belief_b,
            belief_B_history = belief_b_history,
            entropy_B = entropy_b,
            mass_hypotheses = masses)
end

function run_comparison(; steps::Int = 25,
                        trials::Int = 30,
                        true_type::Symbol = :medium,
                        seed::Int = 7,
                        info_weight::Real = 0.7,
                        effort_weight::Real = 0.4,
                        msg_weight::Real = 0.8,
                        model_b_sharpness::Real = 2.5)
    entropy_a_only = zeros(steps)
    entropy_multi = zeros(steps)
    entropy_message = zeros(steps)
    entropy_independent = zeros(steps)
    success_b_only = zeros(steps)
    success_multi = zeros(steps)
    success_message = zeros(steps)
    success_independent = zeros(steps)

    for t in 1:trials
        rng = MersenneTwister(seed + t)
        res_a = run_model_a_only(steps = steps, true_type = true_type, rng = rng)
        res_b = run_model_b_only(steps = steps, true_type = true_type, rng = rng,
                                 model_b_sharpness = model_b_sharpness,
                                 info_weight = info_weight,
                                 effort_weight = effort_weight)
        res_m = run_simulation(steps = steps, true_type = true_type, rng = rng,
                               model_b_sharpness = model_b_sharpness,
                               info_weight = info_weight,
                               effort_weight = effort_weight)
        res_msg = run_simulation_message(steps = steps, true_type = true_type, rng = rng,
                                         model_b_sharpness = model_b_sharpness,
                                         info_weight = info_weight,
                                         effort_weight = effort_weight,
                                         msg_weight = msg_weight)
        res_ind = run_simulation_independent(steps = steps, true_type = true_type, rng = rng,
                                             model_b_sharpness = model_b_sharpness,
                                             info_weight = info_weight,
                                             effort_weight = effort_weight)

        entropy_a_only .+= res_a.entropy_A
        entropy_multi .+= res_m.entropy_A
        entropy_message .+= res_msg.entropy_A
        entropy_independent .+= res_ind.entropy_A
        success_b_only .+= res_b.success
        success_multi .+= res_m.success
        success_message .+= res_msg.success
        success_independent .+= res_ind.success
    end

    entropy_a_only ./= trials
    entropy_multi ./= trials
    entropy_message ./= trials
    entropy_independent ./= trials
    success_b_only ./= trials
    success_multi ./= trials
    success_message ./= trials
    success_independent ./= trials

    return (entropy_a_only = entropy_a_only,
            entropy_multi = entropy_multi,
            entropy_message = entropy_message,
            entropy_independent = entropy_independent,
            success_b_only = success_b_only,
            success_multi = success_multi,
            success_message = success_message,
            success_independent = success_independent)
end

end
