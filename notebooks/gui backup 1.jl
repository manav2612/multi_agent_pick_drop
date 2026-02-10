### A Pluto.jl notebook ###
# v0.19.46

using Markdown
using InteractiveUtils

# ╔═╡ 9a7a2d60-9eab-4bdb-9b3b-1b9af86c7c1f
begin
    using Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))
    Pkg.resolve()
    Pkg.instantiate()
end

# ╔═╡ f180a3e6-0b23-4dd4-9b19-4f9c2ce3b2fb
begin
    using PlutoUI
    using PickupDropAIF
    using Plots
    using Random
    using Statistics
end

# ╔═╡ 0d4c8d13-1c3c-4d6e-9a55-53c9b6b79b1d
md"""
# Pickup/Drop AIF GUI

Interactive controls for comparing Multi-AIF, Message Passing, and
Independent Actions, plus baselines.
"""

# ╔═╡ d4fd8c3c-8a77-4e4f-8c5d-5b6c1a90f47b
begin
    @bind steps Slider(10:2:60, default = 30, show_value = true)
end

# ╔═╡ 0f8c4a10-7a23-4b14-8b1a-927da4c8c5c1
begin
    @bind trials Slider(10:5:100, default = 40, show_value = true)
end

# ╔═╡ 48d21a8a-79b9-45b0-a5b2-0e8e5fb59680
begin
    @bind true_type Select([:light, :medium, :heavy], default = :heavy)
end

# ╔═╡ e9e1f3b4-2c1c-4b7a-9d9c-1f2b8b2c69a5
begin
    results = run_comparison(steps = steps, trials = trials, true_type = true_type)
    xs = 1:steps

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

    plot(p1, p2; layout = (2, 1), size = (900, 700))
end

# ╔═╡ 5d1f0e4b-2c4c-4c98-8a8d-2d8b98f1b5d7
begin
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
    worst_idx = findmin(m -> m.score, methods)[2]
    best = methods[best_idx]
    worst = methods[worst_idx]

    md"""
**Best (heuristic)**: $(best.name)

- mean_success = $(round(best.mean_success; digits = 3))
- mean_entropy = $(round(best.mean_entropy; digits = 3))
- score = $(round(best.score; digits = 3))

**Worst (heuristic)**: $(worst.name)

- mean_success = $(round(worst.mean_success; digits = 3))
- mean_entropy = $(round(worst.mean_entropy; digits = 3))
- score = $(round(worst.score; digits = 3))
"""
end

# ╔═╡ Cell order:
# ╠═╡ 9a7a2d60-9eab-4bdb-9b3b-1b9af86c7c1f
# ╠═╡ f180a3e6-0b23-4dd4-9b19-4f9c2ce3b2fb
# ╠═╡ 0d4c8d13-1c3c-4d6e-9a55-53c9b6b79b1d
# ╠═╡ d4fd8c3c-8a77-4e4f-8c5d-5b6c1a90f47b
# ╠═╡ 0f8c4a10-7a23-4b14-8b1a-927da4c8c5c1
# ╠═╡ 48d21a8a-79b9-45b0-a5b2-0e8e5fb59680
# ╠═╡ e9e1f3b4-2c1c-4b7a-9d9c-1f2b8b2c69a5
# ╠═╡ 5d1f0e4b-2c4c-4c98-8a8d-2d8b98f1b5d7
