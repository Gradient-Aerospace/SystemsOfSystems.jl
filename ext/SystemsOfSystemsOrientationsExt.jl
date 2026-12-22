module SystemsOfSystemsOrientationsExt

import Orientations
import SystemsOfSystems

function SystemsOfSystems.linear_interpolation(a::T, b::T, f) where {
    T <: Orientations.AbstractOrientation,
}
    return Orientations.interpolate(a, b, f)
end

end
