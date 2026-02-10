using Pkg

Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

using PickupDropAIF
using Random
using Statistics
using Plots
using REPL.TerminalMenus

function score_from_results(res)
    mean_success = mean(res.success_multi)
    mean_entropy = mean(res.entropy_multi)
    return mean_success - mean_entropy
end

function run_and_plot(; steps::Int, trials::Int, true_type::Symbol,
                      info_weight::Real, effort_weight::Real, msg_weight::Real,
                      model_b_sharpness::Real, outpath::AbstractString)
    res = run_comparison(steps = steps,
                         trials = trials,
                         true_type = true_type,
                         info_weight = info_weight,
                         effort_weight = effort_weight,
                         msg_weight = msg_weight,
                         model_b_sharpness = model_b_sharpness)
    xs = 1:steps

    p1 = plot(xs, res.entropy_a_only; label = "Model A only",
              linewidth = 2, xlabel = "step", ylabel = "entropy",
              title = "Belief uncertainty")
    plot!(p1, xs, res.entropy_multi; label = "Multi-AIF", linewidth = 2, linestyle = :dash)
    plot!(p1, xs, res.entropy_message; label = "Message", linewidth = 2, linestyle = :dot)
    plot!(p1, xs, res.entropy_independent; label = "Independent", linewidth = 2, linestyle = :dashdot)

    p2 = plot(xs, res.success_b_only; label = "Model B only",
              linewidth = 2, xlabel = "step", ylabel = "P(success)",
              title = "Success rate")
    plot!(p2, xs, res.success_multi; label = "Multi-AIF", linewidth = 2, linestyle = :dash)
    plot!(p2, xs, res.success_message; label = "Message", linewidth = 2, linestyle = :dot)
    plot!(p2, xs, res.success_independent; label = "Independent", linewidth = 2, linestyle = :dashdot)

    fig = plot(p1, p2; layout = (2, 1), size = (900, 700))
    savefig(fig, outpath)
    return res
end

function grid_tune(; steps::Int, trials::Int, true_type::Symbol)
    info_grid = [0.3, 0.6, 0.9, 1.2]
    effort_grid = [0.1, 0.3, 0.5]
    msg_grid = [0.3, 0.8, 1.2]
    sharpness_grid = [2.0, 2.5, 3.0]

    best = (score = -Inf, info = 0.7, effort = 0.4, msg = 0.8, sharp = 2.5)
    for info in info_grid, effort in effort_grid, msg in msg_grid, sharp in sharpness_grid
        res = run_comparison(steps = steps,
                             trials = trials,
                             true_type = true_type,
                             info_weight = info,
                             effort_weight = effort,
                             msg_weight = msg,
                             model_b_sharpness = sharp)
        score = score_from_results(res)
        if score > best.score
            best = (score = score, info = info, effort = effort, msg = msg, sharp = sharp)
        end
    end
    return best
end

function random_search(; steps::Int, trials::Int, true_type::Symbol, iters::Int = 30)
    rng = MersenneTwister(7)
    best = (score = -Inf, info = 0.7, effort = 0.4, msg = 0.8, sharp = 2.5)
    for _ in 1:iters
        info = rand(rng) * 1.5
        effort = 0.05 + rand(rng) * 0.6
        msg = rand(rng) * 1.5
        sharp = 1.5 + rand(rng) * 2.0
        res = run_comparison(steps = steps,
                             trials = trials,
                             true_type = true_type,
                             info_weight = info,
                             effort_weight = effort,
                             msg_weight = msg,
                             model_b_sharpness = sharp)
        score = score_from_results(res)
        if score > best.score
            best = (score = score, info = info, effort = effort, msg = msg, sharp = sharp)
        end
    end
    return best
end

menu = RadioMenu([
    "Batch compare (single run)",
    "Tune parameters (grid)",
    "Learn policy (random search)"
])
choice = request("Select training mode:", menu)

println("Steps (default 30): ")
steps = try parse(Int, readline()) catch; 30 end
println("Trials (default 40): ")
trials = try parse(Int, readline()) catch; 40 end
println("True type (light/medium/heavy, default heavy): ")
tt = strip(lowercase(readline()))
true_type = tt == "light" ? :light : tt == "medium" ? :medium : :heavy

outpath = joinpath(@__DIR__, "..", "outputs", "train_best.png")

if choice == 1
    println("Running batch comparison...")
    res = run_and_plot(steps = steps, trials = trials, true_type = true_type,
                       info_weight = 0.7, effort_weight = 0.4, msg_weight = 0.8,
                       model_b_sharpness = 2.5, outpath = outpath)
    println("Saved plot: ", outpath)
    println("Score (multi-AIF): ", round(score_from_results(res); digits = 3))
elseif choice == 2
    println("Grid tuning...")
    best = grid_tune(steps = steps, trials = trials, true_type = true_type)
    println("Best params: info=", best.info, ", effort=", best.effort,
            ", msg=", best.msg, ", sharp=", best.sharp,
            " | score=", round(best.score; digits = 3))
    run_and_plot(steps = steps, trials = trials, true_type = true_type,
                 info_weight = best.info, effort_weight = best.effort,
                 msg_weight = best.msg, model_b_sharpness = best.sharp,
                 outpath = outpath)
    println("Saved plot: ", outpath)
else
    println("Random search...")
    best = random_search(steps = steps, trials = trials, true_type = true_type, iters = 30)
    println("Best params: info=", best.info, ", effort=", best.effort,
            ", msg=", best.msg, ", sharp=", best.sharp,
            " | score=", round(best.score; digits = 3))
    run_and_plot(steps = steps, trials = trials, true_type = true_type,
                 info_weight = best.info, effort_weight = best.effort,
                 msg_weight = best.msg, model_b_sharpness = best.sharp,
                 outpath = outpath)
    println("Saved plot: ", outpath)
end
