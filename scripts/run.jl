using Pkg

Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

using PickupDropAIF
using Random

function fmt_belief(belief::AbstractVector{<:Real})
    return "[" * join(round.(belief; digits = 2), ", ") * "]"
end

rng = MersenneTwister(7)
result = run_simulation(steps = 25, true_type = :heavy, rng = rng)

println("Object type (hidden): ", result.object_type)
println("Object types: ", result.object_types)
println()
println("step | action  | success | A belief (type)     | A entropy | B belief (mass)     | B entropy")
println("-----|---------|---------|---------------------|-----------|----------------------|----------")

for k in eachindex(result.actions)
    action = result.actions[k]
    success = result.success[k] ? "yes" : "no"
    belief_a = fmt_belief(result.belief_A_history[:, k])
    belief_b = fmt_belief(result.belief_B_history[:, k])
    entropy_a = round(result.entropy_A[k]; digits = 3)
    entropy_b = round(result.entropy_B[k]; digits = 3)

    println(lpad(k, 4), " | ",
            rpad(String(action), 7), " | ",
            rpad(success, 7), " | ",
            rpad(belief_a, 19), " | ",
            lpad(entropy_a, 9), " | ",
            rpad(belief_b, 20), " | ",
            lpad(entropy_b, 8))
end

println()
println("Final Model A belief: ", fmt_belief(result.belief_A))
println("Final Model B belief: ", fmt_belief(result.belief_B))
