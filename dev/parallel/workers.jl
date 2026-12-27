# Workers have their own CPU copy of the fixed geometry. The solver uses a
# dedicated communicator and synchronous messages. A worker holds one local
# factorisation and never writes to the basin model.
function serve_patches!(m,comm)
    MPI.Comm_rank(comm)>0 || error("Only nonzero ranks serve patches")
    p = nothing
    try
        while true
            msg = MPI.recv(comm;source=0,tag=301)
            msg===:stop && break
            reply = try
                if msg===:reset
                    isnothing(p) || P.release_direct!(p.w.direct.solver)
                    p = nothing
                    :ready
                else
                    isnothing(p) && (p = PN.make_patch(m,msg.box))
                    (p.I,p.J)==msg.box && length(p.ind)==length(msg.y) || error("Inconsistent patch")
                    PN.sync_values!(p,msg.u,msg.v,msg.y,msg.r,msg.nb)
                    info = PN.local_solve!(p,msg.y,msg.nb,msg.limit,msg.goal)
                    (; info, y=msg.y)
                end
            catch err
                sprint(showerror,err,catch_backtrace())
            end
            MPI.send(reply,comm;dest=0,tag=302)
        end
    finally
        isnothing(p) || P.release_direct!(p.w.direct.solver)
    end
    nothing
end
function stop_workers!(comm)
    for i=1:MPI.Comm_size(comm)-1
        MPI.send(:stop,comm;dest=i,tag=301)
    end
end
function reset_workers!(comm,patches)
    isnothing(comm) && return
    for i=1:min(MPI.Comm_size(comm)-1,length(patches))
        MPI.send(:reset,comm;dest=i,tag=301)
        MPI.recv(comm;source=i,tag=302)===:ready || error("Patch release failed")
    end
end
function corrections!(patches,comm,m,x,r,nb,limit,goal)
    todo = findall(p->norm(view(r,p.ind))>=goal*nb,patches)
    workers = isnothing(comm) ? 0 : MPI.Comm_size(comm)-1
    total = (0,0,0)
    for id in todo
        id>workers && continue
        p = patches[id]
        msg = (; box=(p.I,p.J),u=m.fields.gu.u[p.U,p.J],v=m.fields.gv.v[p.I,p.V],
                 y=x[p.ind],r=r[p.ind],nb,limit,goal)
        MPI.send(msg,comm;dest=id,tag=301)
    end
    # Drain all remote replies before propagating a solver exception.
    failure = nothing
    for id in todo
        id>workers && continue
        ans = MPI.recv(comm;source=id,tag=302)
        if ans isa AbstractString
            failure = ans
        else
            x[patches[id].ind] = ans.y
            total = total .+ ans.info
        end
    end
    isnothing(failure) || error(failure)
    for id in todo
        id<=workers && continue
        total = total .+ PN.correct!(m,patches[id],x,r,nb,limit,goal)
    end
    total
end
