using Pkg

Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.resolve()
Pkg.instantiate()

using PickupDropAIF
using Plots
using Statistics

steps = 30
trials = 40

results = run_comparison(steps = steps, trials = trials, true_type = :heavy)
xs = 1:steps

function summarize_method(name::AbstractString, entropy::AbstractVector{<:Real},
                          success::AbstractVector{<:Real})
    mean_entropy = mean(entropy)
    mean_success = mean(success)
    score = mean_success - mean_entropy
    return (name = name,
            mean_entropy = mean_entropy,
            mean_success = mean_success,
            score = score)
end

methods = [
    summarize_method("Multi-AIF", results.entropy_multi, results.success_multi),
    summarize_method("Message passing", results.entropy_message, results.success_message),
    summarize_method("Independent actions", results.entropy_independent, results.success_independent),
]
best_idx = findmax(m -> m.score, methods)[2]
best = methods[best_idx]
worst_idx = findmin(m -> m.score, methods)[2]
worst = methods[worst_idx]

p1 = plot(xs, results.entropy_a_only; label = "Model A only (random actions)",
          linewidth = 2, xlabel = "step", ylabel = "entropy",
          title = "Model A belief uncertainty")
plot!(p1, xs, results.entropy_multi; label = "Multi-AIF (A + B)",
      linewidth = 2, linestyle = :dash)
plot!(p1, xs, results.entropy_message; label = "Message passing",
      linewidth = 2, linestyle = :dot)
plot!(p1, xs, results.entropy_independent; label = "Independent actions",
      linewidth = 2, linestyle = :dashdot)

p2 = plot(xs, results.success_b_only; label = "Model B only",
          linewidth = 2, xlabel = "step", ylabel = "P(success)",
          title = "Lift success rate")
plot!(p2, xs, results.success_multi; label = "Multi-AIF (A + B)",
      linewidth = 2, linestyle = :dash)
plot!(p2, xs, results.success_message; label = "Message passing",
      linewidth = 2, linestyle = :dot)
plot!(p2, xs, results.success_independent; label = "Independent actions",
      linewidth = 2, linestyle = :dashdot)

fig = plot(p1, p2; layout = (2, 1), size = (900, 700))
outpath = joinpath(@__DIR__, "..", "outputs", "comparison.png")
savefig(fig, outpath)

println("Saved plot: ", outpath)
println()
println("Best (heuristic) among joint methods based on score = mean_success - mean_entropy:")
println("  ", best.name,
        " | mean_success = ", round(best.mean_success; digits = 3),
        " | mean_entropy = ", round(best.mean_entropy; digits = 3),
        " | score = ", round(best.score; digits = 3))
println("Why: higher success and lower uncertainty yield a larger score.")
println()
println("Worst (heuristic) among joint methods based on score = mean_success - mean_entropy:")
println("  ", worst.name,
        " | mean_success = ", round(worst.mean_success; digits = 3),
        " | mean_entropy = ", round(worst.mean_entropy; digits = 3),
        " | score = ", round(worst.score; digits = 3))
println("Why: lower success and higher uncertainty yield a smaller score.")
