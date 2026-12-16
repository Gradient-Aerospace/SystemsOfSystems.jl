module TestOrientationInterpolation

using Test
import Orientations
using SystemsOfSystems: TimeSeries

@testset "TimeSeries delegates orientation interpolation to Orientations" begin

    a = Orientations.erpx(0.3)
    b = Orientations.erpy(0.7)
    attitude = TimeSeries(;
        title = "Attitude", time = [2., 6.], data = [a, b],
        time_dimension = "Time" => "s", path = "/attitude",
    )

    # Use Orientations itself as the reference for a query one quarter of the
    # way through the interval, independent of its interpolation algorithm.
    @test attitude(3.) == Orientations.interpolate(a, b, 0.25)

end

end
