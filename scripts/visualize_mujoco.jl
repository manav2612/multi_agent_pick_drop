using Pkg

#region agent log helpers
function _dbg_escape(s::AbstractString)
    return replace(s, "\"" => "\\\"")
end

function _dbg_log(hypothesis_id::AbstractString, location::AbstractString,
                  message::AbstractString; data::AbstractString = "")
    ts = round(Int, time() * 1000)
    json = "{\"sessionId\":\"debug-session\",\"runId\":\"pre-fix\",\"hypothesisId\":\"$(hypothesis_id)\"," *
           "\"location\":\"$(_dbg_escape(location))\",\"message\":\"$(_dbg_escape(message))\"," *
           "\"data\":\"$(_dbg_escape(data))\",\"timestamp\":$(ts)}\n"
    open("/home/manav/test/julia/.cursor/debug.log", "a") do io
        write(io, json)
    end
end
#endregion

_dbg_log("H0", "visualize_mujoco.jl:1", "script_start",
         data = "pwd=$(pwd())")

Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.resolve()
Pkg.instantiate()

using MuJoCo
using PickupDropAIF
using Random

#region agent log helpers
function _dbg_escape(s::AbstractString)
    return replace(s, "\"" => "\\\"")
end

function _dbg_log(hypothesis_id::AbstractString, location::AbstractString,
                  message::AbstractString; data::AbstractString = "")
    ts = round(Int, time() * 1000)
    json = "{\"sessionId\":\"debug-session\",\"runId\":\"pre-fix\",\"hypothesisId\":\"$(hypothesis_id)\"," *
           "\"location\":\"$(_dbg_escape(location))\",\"message\":\"$(_dbg_escape(message))\"," *
           "\"data\":\"$(_dbg_escape(data))\",\"timestamp\":$(ts)}\n"
    open("/home/manav/test/julia/.cursor/debug.log", "a") do io
        write(io, json)
    end
end
#endregion

# Run once per environment if needed:
# MuJoCo.install_visualiser()
_dbg_log("H0", "visualize_mujoco.jl:33", "init_visualiser_start")
MuJoCo.init_visualiser()
_dbg_log("H0", "visualize_mujoco.jl:35", "init_visualiser_done")

mjcf_path = joinpath(@__DIR__, "..", "mujoco", "gripper_world.xml")
_dbg_log("H0", "visualize_mujoco.jl:38", "load_model_start", data = "path=$(mjcf_path)")
model = MuJoCo.load_model(mjcf_path)
data = MuJoCo.init_data(model)
_dbg_log("H0", "visualize_mujoco.jl:41", "load_model_done",
         data = "nu=$(model.nu),nsens=$(model.nsensor)")
MuJoCo.reset!(model, data)

# AIF settings
true_type = :heavy
masses = [PickupDropAIF.TYPE_MASS[t] for t in PickupDropAIF.OBJECT_TYPES]

belief_a = PickupDropAIF.prior_for_type(true_type)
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

last_action = Ref(PickupDropAIF.ACTIONS[1])
rng = MersenneTwister(7)

function controller!(m, d)
    obj = MuJoCo.Wrappers.NamedAccess.body(m, "object")
    height = obj.xpos[3]
    success = height > lift_height
    force = isempty(d.sensordata) ? 0.0 : sqrt(sum(d.sensordata[1:3] .^ 2))
    damaged = force > damage_force
    _dbg_log("H1", "visualize_mujoco.jl:49", "observations",
             data = "height=$(height),success=$(success),force=$(force),damaged=$(damaged),senslen=$(length(d.sensordata))")

    PickupDropAIF.update_model_b!(belief_b, masses, last_action[], success;
                                  force_obs = force,
                                  force_noise = force_noise,
                                  grip_force_scale = grip_force_scale,
                                  slip_spike = 0.0,
                                  damage_spike = 0.0,
                                  damaged = damaged)
    _dbg_log("H2", "visualize_mujoco.jl:60", "belief_b_updated",
             data = "b=$(join(round.(belief_b; digits=3),\",\"))")

    obs_type = PickupDropAIF.observe_type(true_type;
                                          sensor_accuracy = world_acc,
                                          rng = rng)
    PickupDropAIF.update_model_a!(belief_a, obs_type;
                                  accuracy = sensor_acc[])
    if calibrate_sensor
        correct = obs_type == true_type ? 1.0 : 0.0
        sensor_acc[] = clamp(sensor_acc[] + calibration_lr * (correct - sensor_acc[]), 0.5, 0.99)
    end
    _dbg_log("H3", "visualize_mujoco.jl:74", "belief_a_updated",
             data = "obs=$(obs_type),acc=$(sensor_acc[]),a=$(join(round.(belief_a; digits=3),\",\"))")

    shared = PickupDropAIF.consensus_belief(belief_a, belief_b)
    belief_a .= shared
    belief_b .= shared

    action = PickupDropAIF.choose_action_b(belief_b, masses, PickupDropAIF.ACTIONS)
    last_action[] = action
    ctrl = PickupDropAIF.MuJoCoWorld.control_from_grip(action.grip;
                                                       grip_min = grip_min,
                                                       grip_max = grip_max)
    d.ctrl .= ctrl
    _dbg_log("H4", "visualize_mujoco.jl:85", "ctrl_set",
             data = "action=$(action.name),grip=$(action.grip),ctrl=$(ctrl)")
    return nothing
end

MuJoCo.visualise!(model, data, controller = controller!)
