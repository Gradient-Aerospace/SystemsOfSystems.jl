module TestErrorReports

using Test
using Logging
using SystemsOfSystems
using TypeAbbreviatedErrors: show_error

# A small value with an exponentially growing type reproduces the problem without a
# complicated aircraft or solver. Each level repeats its child's type inside a tuple.
struct NestedErrorValue{T}
    value::T
end

function nested_error_value(depth)
    depth == 0 && return 1
    child = nested_error_value(depth - 1)
    return NestedErrorValue((child, child))
end

Base.@noinline fail_with_nested_type(value) = sin(value)

function nested_failure_rates(t, model)
    t >= 0.02 && fail_with_nested_type(model.nested)
    return RatesOutput(; rates = (; position = 0.))
end

@testset "Mid-simulation errors use readable console reports" begin

    # Fail after the solver has advanced, exercising the real simulation catch path with
    # a normal logger. The failure object must remain usable for a full report afterward.
    description = ModelDescription(;
        constants = (; nested = nested_error_value(8)),
        continuous_states = (; position = 0.),
    )
    output = IOBuffer()
    history = with_logger(ConsoleLogger(output)) do
        simulate(
            description; init_fcn = (t, params, seed) -> params,
            rates_fcn = nested_failure_rates, t = 0. : 0.01 : 0.05,
        )
    end
    @test history.stop isa SystemsOfSystems.EncounteredError
    @test history.stop.exception isa MethodError
    @test history.t_stop > 0.
    logged = String(take!(output))
    @test occursin("The simulation encountered an error.", logged)
    @test occursin("nested_failure_rates", logged)
    @test occursin("Type parameters abbreviated.", logged)

    # Simulation failures retain their original diagnostic, while live and portable stop
    # summaries and cleanup diagnostics delegate to the standalone formatter.
    stop = history.stop
    compact = sprint(show_error, stop.exception, stop.trace)
    @test SystemsOfSystems.details(stop) == compact
    @test SystemsOfSystems.details(SystemsOfSystems.TerminationSummary(stop)) == compact
    cleanup = SystemsOfSystems.CleanupError("resource /output", stop.exception, stop.trace)
    @test SystemsOfSystems.cleanup_details(cleanup) == compact
    @test SystemsOfSystems.cleanup_details(SystemsOfSystems.CleanupErrorSummary(cleanup)) ==
        compact

end

end # module TestErrorReports
