module Processes

export inner_update_fields!

include("preconditioners.jl")
include("update_state.jl")
include("update_velocities.jl")
include("saturation.jl")

end