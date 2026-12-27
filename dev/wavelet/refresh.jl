"""
    refresh!(ws)

After updating geometry, fracture history and cover on the host and workers,
refresh the local submodel and correction boxes. Keep the Haar space and
shelf footprint fixed. The next velocity solve refactors numerically.
Masks, material parameters, bed and solver settings must remain fixed.
Rebuild instead when switching laws or when the basis no longer works well.
"""
function refresh!(ws)
    (;model,c,boxes,saved,opening)=ws
    ws.closed[] && error("Wavelet workspace is closed")
    st=model.fracture.state
    gh=model.fields.gh
    any(>=(.5),st.history)==opening || error("Rebuild when entering or leaving the opening regime")
    floating=gh.mask .& (gh.grounded_fraction.==0)
    fresh=opening ? AP.auto_boxes(model) : AP.select_boxes(gh.mask,floating .& (gh.h .< 40);
        corner_size=(16,16),straight_size=(16,16))
    if hasproperty(c.b,:p)
        (;sub,I,J)=c.b.p
        copyto!(sub.fields.gh.h,view(gh.h,I,J))
        copyto!(sub.fracture.state.cover,view(st.cover,I,J))
        copyto!(sub.fracture.state.history,view(st.history,I,J))
        P.update_surface_elevation!(sub)
        P.update_geometry_on_uv_grids!(sub)
        P.update_height_above_floatation!(sub)
        P.update_grounded_fraction_on_huv_grids!(sub)
        P.update_dsdh!(sub)
    end
    empty!(boxes)
    append!(boxes,fresh)
    copyto!(saved.thickness,gh.h)
    copyto!(saved.cover,st.cover)
    copyto!(saved.history,st.history)
    nothing
end
