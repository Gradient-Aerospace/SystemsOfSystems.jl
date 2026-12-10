module TestErrorReports

using Test
using Logging
using SystemsOfSystems
using SystemsOfSystems.ErrorReports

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

function captured_nested_error()
    try
        fail_with_nested_type(nested_error_value(8))
    catch exception
        return ErrorReport(exception, catch_backtrace())
    end
end

@testset "Readable errors preserve full diagnostics" begin

    # Both the MethodError message and its stack-frame signatures contain nested types.
    # Abbreviation must leave the actual error and source locations useful to the reader.
    report = captured_nested_error()
    compact = sprint(show_error, report)
    full = sprint(io -> show_error(io, report; full = true))
    @test report.exception isa MethodError
    @test occursin("no method matching sin", compact)
    @test occursin("fail_with_nested_type", compact)
    @test occursin("test_error_reports.jl", compact)
    @test occursin("Type parameters abbreviated.", compact)
    @test !occursin("Type parameters abbreviated.", full)
    @test length(compact) < length(full) ÷ 3

    # The explicit full mode must override a caller's existing abbreviated IO context.
    buffer = IOBuffer()
    context = IOContext(buffer, :stacktrace_types_limited => Ref(false))
    show_error(context, report; full = true)
    @test String(take!(buffer)) == full

    # Ordinary exceptions do not acquire an unnecessary truncation notice, and a missing
    # trace is valid when a caller only has the exception object available.
    @test sprint(show_error, ErrorException("Simple failure")) == "Simple failure"
    @test sprint(showerror, report) == compact

    # Standard console logging renders the wrapper without changing the current logger's
    # configuration. Custom loggers can still inspect the original exception and trace.
    console_output = IOBuffer()
    with_logger(ConsoleLogger(console_output)) do
        @error "Expected failure" exception = report
    end
    logged = String(take!(console_output))
    @test occursin("Type parameters abbreviated.", logged)
    @test length(logged) < length(full) ÷ 3
    logger = Test.TestLogger()
    with_logger(logger) do
        @error "Expected failure" exception = report
    end
    @test only(logger.logs).kwargs[:exception] === report

    # Portable summaries are readable too, while live failures keep their original data.
    stop = SystemsOfSystems.EncounteredError(0.5, report.exception, stacktrace(report.trace))
    @test SystemsOfSystems.details(stop) == compact
    @test SystemsOfSystems.details(SystemsOfSystems.TerminationSummary(stop)) == compact
    cleanup = SystemsOfSystems.CleanupError("resource /output", report.exception, stop.trace)
    @test SystemsOfSystems.cleanup_details(cleanup) == compact

end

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
    full = sprint(io -> show_error(io, history.stop.exception, history.stop.trace; full = true))
    @test length(logged) < length(full) ÷ 3

end

end # module TestErrorReports
