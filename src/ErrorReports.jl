"""
Readable exception reports that abbreviate deeply nested type parameters while retaining
the original exception and stack trace for full diagnostics.
"""
module ErrorReports

export ErrorReport, show_error

"""
    ErrorReport(exception, trace)

An exception and its original backtrace, displayed with abbreviated type parameters.
This wrapper lets ordinary Julia loggers print readable errors without replacing the
caller's logger. The original objects remain available as `exception` and `trace`.
It is intended for reporting a caught exception, rather than throwing a new one.

`show_error(io, report; full = true)` prints the full diagnostic.
"""
struct ErrorReport <: Exception
    exception::Any
    trace::Any
end

"""
    show_error(io, exception, trace = nothing; full = false)
    show_error(io, report::ErrorReport; full = false)

Print an exception and its backtrace, abbreviating nested type parameters with `{…}`.
Function names, stack frames, and source locations are retained. If abbreviation occurs,
the report includes a short note explaining how to request the full diagnostic.

`trace` can be a raw backtrace or a vector of stack frames; `nothing` omits the backtrace.
With `full = true`, type parameters and containers are printed without these display limits.
Neither form modifies the exception or backtrace.
"""
function show_error(io::IO, exception, trace = nothing; full::Bool = false)

    # Julia's REPL enables this context flag when displaying errors. Keep its internal
    # spelling here so console logging, saved reports, and summaries share that behavior.
    limited = Ref(false)
    context = IOContext(
        io,
        :compact => !full,
        :limit => !full,
        :stacktrace_types_limited => (full ? nothing : limited),
    )
    showerror(context, exception, trace; backtrace = !isnothing(trace))

    if limited[]
        print(
            io, "\nType parameters abbreviated. ",
            "Use ErrorReports.show_error(...; full = true) for full details.",
        )
    end
    return nothing

end

function show_error(io::IO, report::ErrorReport; full::Bool = false)
    return show_error(io, report.exception, report.trace; full)
end

function Base.showerror(io::IO, report::ErrorReport)
    return show_error(io, report)
end

end # module ErrorReports
