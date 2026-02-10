using Pkg

Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.resolve()
Pkg.instantiate()

using MuJoCo
using MuJoCo.Wrappers.NamedAccess: body, actuator
using PickupDropAIF
using Random
using Statistics
using Plots

MuJoCo.init_visualiser()

const VizExt = if isdefined(Base, :get_extension)
    Base.get_extension(MuJoCo, :VisualiserExt)
else
    MuJoCo.VisualiserExt
end

VizExt === nothing && error("MuJoCo Visualiser extension not loaded. Ensure MuJoCo.init_visualiser() succeeds.")

struct Mission
    name::String
    true_type::Symbol
    steps::Int
    success_reward::Float64
    damage_penalty::Float64
    uncertainty_penalty::Float64
end

missions = [
    Mission("Light object warmup", :light, 300, 1.0, 0.5, 0.2),
    Mission("Medium precision", :medium, 400, 1.2, 0.7, 0.25),
    Mission("Heavy control", :heavy, 500, 1.5, 1.0, 0.3),
]

current_mission_idx = Ref(1)
current_mission = Ref(missions[current_mission_idx[]])

mjcf_path = joinpath(@__DIR__, "..", "mujoco", "franka_pick_place.xml")
model = MuJoCo.load_model(mjcf_path)
data = MuJoCo.init_data(model)
MuJoCo.reset!(model, data)

const JOINT_ACTUATORS = [
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
]
const FINGER_ACTUATORS = [
    "panda_finger_joint1",
    "panda_finger_joint2",
]
const ACTUATOR_IDS = Dict(
    name => actuator(model, name).id + 1
    for name in vcat(JOINT_ACTUATORS, FINGER_ACTUATORS)
)

function set_actuator!(d, name::AbstractString, value::Real)
    d.ctrl[ACTUATOR_IDS[name]] = value
    return nothing
end

const masses = [PickupDropAIF.TYPE_MASS[t] for t in PickupDropAIF.OBJECT_TYPES]
belief_a = PickupDropAIF.prior_for_type(current_mission[].true_type)
belief_b = fill(1.0 / length(masses), length(masses))
PickupDropAIF.normalize!(belief_a)
PickupDropAIF.normalize!(belief_b)

sensor_acc = Ref(0.85)
calibrate_sensor = true
calibration_lr = 0.05
world_acc = 0.85

lift_height = 0.06
damage_force = 3.0
grip_min = 1.0
grip_max = 3.5
force_noise = 0.2
grip_force_scale = 0.1

const POSE_TARGETS = Dict(
    :home => [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8],
    :pregrasp => [0.3, -0.7, 0.0, -1.8, 0.0, 1.6, 0.8],
    :grasp => [0.3, -0.9, 0.0, -2.1, 0.0, 1.8, 0.8],
    :lift => [0.3, -0.6, 0.0, -1.6, 0.0, 1.6, 0.8],
    :predrop => [-0.5, -0.6, 0.2, -1.6, 0.0, 1.4, 0.6],
    :drop => [-0.5, -0.8, 0.2, -1.9, 0.0, 1.6, 0.6],
    :retreat => [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8],
)
const PHASE_SEQUENCE = [:home, :pregrasp, :grasp, :lift, :predrop, :drop, :retreat]
const PHASE_STEPS = Dict(
    :home => 80,
    :pregrasp => 80,
    :grasp => 60,
    :lift => 80,
    :predrop => 80,
    :drop => 60,
    :retreat => 80,
)
const GRIPPER_OPEN = 0.04
const GRIPPER_CLOSED = 0.0

step_counter = Ref(0)
success_count = Ref(0)
damage_count = Ref(0)
score = Ref(0.0)
mission_complete = Ref(false)
reset_requested = Ref(false)
next_mission_requested = Ref(false)

hud_mission_name = Ref(current_mission[].name)
hud_mission_steps = Ref(current_mission[].steps)
hud_entropy = Ref(0.0)
hud_action_name = Ref("")
hud_action_grip = Ref(0.0)
hud_phase = Ref(string(PHASE_SEQUENCE[1]))

entropy_history = Float64[]
success_history = Bool[]
damage_history = Bool[]

last_action = Ref(PickupDropAIF.ACTIONS[1])
rng = MersenneTwister(7)
phase_idx = Ref(1)
phase_step = Ref(0)

function apply_pose!(d, pose::Vector{Float64})
    for (i, name) in enumerate(JOINT_ACTUATORS)
        set_actuator!(d, name, pose[i])
    end
    return nothing
end

function apply_gripper!(d, target::Real)
    for name in FINGER_ACTUATORS
        set_actuator!(d, name, target)
    end
    return nothing
end

function current_phase()
    return PHASE_SEQUENCE[phase_idx[]]
end

function advance_phase!()
    phase_idx[] = phase_idx[] % length(PHASE_SEQUENCE) + 1
    phase_step[] = 0
    hud_phase[] = string(current_phase())
    return nothing
end

function reset_mission!(mission::Mission)
    MuJoCo.reset!(model, data)
    step_counter[] = 0
    success_count[] = 0
    damage_count[] = 0
    score[] = 0.0
    mission_complete[] = false

    empty!(entropy_history)
    empty!(success_history)
    empty!(damage_history)

    belief_a .= PickupDropAIF.prior_for_type(mission.true_type)
    belief_b .= 1.0 / length(masses)
    PickupDropAIF.normalize!(belief_a)
    PickupDropAIF.normalize!(belief_b)

    sensor_acc[] = 0.85
    last_action[] = PickupDropAIF.ACTIONS[1]
    hud_entropy[] = 0.0
    hud_action_name[] = ""
    hud_action_grip[] = 0.0
    hud_mission_name[] = mission.name
    hud_mission_steps[] = mission.steps
    phase_idx[] = 1
    phase_step[] = 0
    hud_phase[] = string(current_phase())
    return nothing
end

reset_mission!(current_mission[])

function controller!(m, d)
    if reset_requested[]
        reset_requested[] = false
        reset_mission!(current_mission[])
    end

    if next_mission_requested[]
        next_mission_requested[] = false
        current_mission_idx[] = mod1(current_mission_idx[] + 1, length(missions))
        current_mission[] = missions[current_mission_idx[]]
        reset_mission!(current_mission[])
    end

    mission = current_mission[]
    if step_counter[] >= mission.steps
        mission_complete[] = true
        apply_pose!(d, POSE_TARGETS[:home])
        apply_gripper!(d, GRIPPER_OPEN)
        return nothing
    end

    obj = body(m, "object")
    height = d.xpos[obj.id + 1, 3]
    success = height > lift_height
    force = (isnothing(d.sensordata) || isempty(d.sensordata)) ? 0.0 :
            sqrt(sum(d.sensordata[1:min(3, length(d.sensordata))] .^ 2))
    damaged = force > damage_force

    PickupDropAIF.update_model_b!(belief_b, masses, last_action[], success;
                                  force_obs = force,
                                  force_noise = force_noise,
                                  grip_force_scale = grip_force_scale,
                                  slip_spike = 0.0,
                                  damage_spike = 0.0,
                                  damaged = damaged)

    obs_type = PickupDropAIF.observe_type(mission.true_type;
                                          sensor_accuracy = world_acc,
                                          rng = rng)
    PickupDropAIF.update_model_a!(belief_a, obs_type;
                                  accuracy = sensor_acc[])
    if calibrate_sensor
        correct = obs_type == mission.true_type ? 1.0 : 0.0
        sensor_acc[] = clamp(sensor_acc[] + calibration_lr * (correct - sensor_acc[]), 0.5, 0.99)
    end

    shared = PickupDropAIF.consensus_belief(belief_a, belief_b)
    belief_a .= shared
    belief_b .= shared

    action = PickupDropAIF.choose_action_b(belief_b, masses, PickupDropAIF.ACTIONS)
    last_action[] = action

    phase_step[] += 1
    if phase_step[] > PHASE_STEPS[current_phase()]
        advance_phase!()
    end

    pose = POSE_TARGETS[current_phase()]
    apply_pose!(d, pose)

    gripper_target = (current_phase() in (:grasp, :lift, :predrop, :drop)) ? GRIPPER_CLOSED : GRIPPER_OPEN
    apply_gripper!(d, gripper_target)

    hud_action_name[] = "scripted"
    hud_action_grip[] = gripper_target

    step_counter[] += 1
    push!(entropy_history, PickupDropAIF.categorical_entropy(belief_a))
    push!(success_history, success)
    push!(damage_history, damaged)
    hud_entropy[] = entropy_history[end]
    if success
        success_count[] += 1
        score[] += mission.success_reward
    end
    if damaged
        damage_count[] += 1
        score[] -= mission.damage_penalty
    end
    score[] -= mission.uncertainty_penalty * entropy_history[end]
    return nothing
end

function VizExt.setup!(ui, p, x::VizExt.Controller)
    ui.showinfo = true
    return ui
end

function VizExt.modeinfo(io1, io2, ui, p, x::VizExt.Controller)
    println(io1, "Realtime Factor")
    println(io2, string(round(x.realtimefactor; digits = 2), "x"))

    println(io1, "Mission")
    println(io2, hud_mission_name[])

    println(io1, "Progress")
    println(io2, string(step_counter[], "/", hud_mission_steps[]))

    println(io1, "Status")
    println(io2, mission_complete[] ? "Complete" : "Running")

    println(io1, "Action")
    println(io2, string(hud_action_name[], " (grip=", round(hud_action_grip[]; digits = 2), ")"))

    println(io1, "Phase")
    println(io2, hud_phase[])

    println(io1, "Score")
    println(io2, round(score[]; digits = 3))

    println(io1, "Success/Damage")
    println(io2, string(success_count[], "/", damage_count[]))

    println(io1, "Entropy")
    println(io2, round(hud_entropy[]; digits = 3))
    return nothing
end

function VizExt.handlers(ui, p, x::VizExt.Controller)
    return [
        VizExt.onkey(
            VizExt.GLFW.KEY_R,
            what = "Reset mission",
        ) do s, ev
            VizExt.ispress_or_repeat(ev.action) && (reset_requested[] = true)
        end,
        VizExt.onkey(
            VizExt.GLFW.KEY_N,
            what = "Next mission",
        ) do s, ev
            VizExt.ispress_or_repeat(ev.action) && (next_mission_requested[] = true)
        end,
    ]
end

println("Launching MuJoCo visualizer... close window when ready.")
MuJoCo.visualise!(model, data, controller = controller!)

println("\nMission complete: ", current_mission[].name)
println("Steps: ", step_counter[])
println("Successes: ", success_count[])
println("Damages: ", damage_count[])
println("Final score: ", round(score[]; digits = 3))

xs = 1:length(entropy_history)
p1 = plot(xs, entropy_history; xlabel = "step", ylabel = "entropy",
          title = "Belief uncertainty", linewidth = 2)
p2 = plot(xs, cumsum(success_history); xlabel = "step", ylabel = "successes",
          title = "Cumulative successes", linewidth = 2)
p3 = plot(xs, cumsum(damage_history); xlabel = "step", ylabel = "damages",
          title = "Cumulative damages", linewidth = 2)

fig = plot(p1, p2, p3; layout = (3, 1), size = (900, 900))
outpath = joinpath(@__DIR__, "..", "outputs", "mission_summary.png")
savefig(fig, outpath)
println("Saved plot: ", outpath)
