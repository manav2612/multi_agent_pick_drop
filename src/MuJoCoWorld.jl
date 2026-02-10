module MuJoCoWorld

using MuJoCo
using MuJoCo.Wrappers.NamedAccess: body

export MuJoCoState, default_mjcf_path, load_world, reset_world!, step_world!,
       control_from_grip, get_object_height, get_force_magnitude, read_observation

struct MuJoCoState
    model::MuJoCo.Model
    data::MuJoCo.Data
    obj_body_name::String
end

function default_mjcf_path()
    return normpath(joinpath(@__DIR__, "..", "mujoco", "franka_pick_place.xml"))
end

function load_world(path::AbstractString = default_mjcf_path();
                    obj_body_name::AbstractString = "object")
    model = MuJoCo.load_model(path)
    data = MuJoCo.init_data(model)
    return MuJoCoState(model, data, obj_body_name)
end

function reset_world!(state::MuJoCoState)
    MuJoCo.reset!(state.model, state.data)
    return nothing
end

function control_from_grip(grip::Real; grip_min::Real = 1.0, grip_max::Real = 3.5)
    ctrl = 2 * (grip - grip_min) / (grip_max - grip_min) - 1
    return clamp(ctrl, -1.0, 1.0)
end

function step_world!(state::MuJoCoState; nsteps::Int = 5)
    for _ in 1:nsteps
        MuJoCo.step!(state.model, state.data)
    end
    return nothing
end

function get_object_height(state::MuJoCoState)
    obj = body(state.model, state.obj_body_name)
    return state.data.xpos[obj.id + 1, 3]
end

function get_force_magnitude(state::MuJoCoState)
    if isempty(state.data.sensordata)
        return 0.0
    end
    if length(state.data.sensordata) >= 3
        fx = state.data.sensordata[1]
        fy = state.data.sensordata[2]
        fz = state.data.sensordata[3]
        return sqrt(fx^2 + fy^2 + fz^2)
    end
    return state.data.sensordata[1]
end

function read_observation(state::MuJoCoState;
                          lift_height::Real = 0.06,
                          damage_force::Real = 3.0)
    height = get_object_height(state)
    success = height > lift_height
    force = get_force_magnitude(state)
    damaged = force > damage_force
    return (success = success,
            force = force,
            damaged = damaged,
            height = height)
end

end
