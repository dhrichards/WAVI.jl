# Boxes are one-based cell ranges including four prescribed halo cells.
# Merge close interiors so no two workers update coupled unknowns.
function merge_neighbours!(boxes)
    close(a,b) = first(a) <= last(b)-6 && first(b) <= last(a)-6
    hull(a,b) = min(first(a),first(b)):max(last(a),last(b))
    i = 1
    while i <= length(boxes)
        a = boxes[i]
        j = findfirst(k -> k != i && all(close.(a,boxes[k])), eachindex(boxes))
        if isnothing(j)
            i += 1
        else
            boxes[i] = hull.(a,boxes[j])
            deleteat!(boxes,j)
            i = 1
        end
    end
    sort!(boxes,by=b->-length(b[1])*length(b[2]))
end

function clusters(points,radius)
    pool = copy(points)
    groups = Vector{eltype(points)}[]
    while !isempty(pool)
        group = [pop!(pool)]
        for u in group
            for k in length(pool):-1:1
                nearby(u,pool[k],radius) && push!(group,splice!(pool,k))
            end
        end
        push!(groups,group)
    end
    groups
end
nearby(a,b,r) = max(abs(a[1]-b[1]),abs(a[2]-b[2])) <= r

"""
Group active, floating front cells using grid distances. Dimensions in
cells are tuned for the Pine Island 1 km case. No reference solution or
fixed box coordinates enter the selector. Re-evaluate it on each solve.
"""
function select_boxes(H,active; reach=12, near=7, pad=5,
                      corner_size=(40,28), straight_size=(16,20))
    @assert size(H)==size(active) && reach>=near>=1 && pad>=5
    @assert all(x->x>=12 && x%4==0,(corner_size...,straight_size...))
    corners = CartesianIndex{2}[]
    edge = CartesianIndex{2}[]
    ice(i,j) = checkbounds(Bool,H,i,j) && H[i,j]
    for ix in findall(active)
        i,j = Tuple(ix)
        H[ix] || continue
        a = xor(ice(i-1,j),ice(i+1,j))
        b = xor(ice(i,j-1),ice(i,j+1))
        (a || b) && push!(edge,ix)
        (a && b) && push!(corners,ix)
    end
    paired = filter(a->any(b->a!=b && nearby(a,b,near),corners),corners)
    straight = filter(a->!any(b->nearby(a,b,near),corners),edge)
    # Round outwards on a four-cell lattice. Centre a minimum sized box
    # on short runs, biasing corner patches towards the next lattice line.
    function fit(a,b,n,m,bias)
        lo = 4fld(a-pad-1,4)+1
        hi = 4cld(b+pad,4)
        if hi-lo+1 < m
            hi = 4fld(a+b+m-1+bias,8)
            lo = hi-m+1
        end
        max(lo,1):min(n,hi)
    end
    boxes = Tuple{UnitRange{Int},UnitRange{Int}}[]
    for (points,radius,width,bias) in ((paired,reach,corner_size,7),(straight,1,straight_size,3))
        for group in clusters(points,radius)
            length(group)>=2 || continue
            box = ntuple(k->fit(extrema(u->u[k],group)...,size(H,k),width[k],bias),2)
            any(I->length(I)<=8,box) && continue
            any(u->all(k->u[k] in box[k][5:end-4],1:2),group) && push!(boxes,box)
        end
    end
    merge_neighbours!(boxes)
end

function auto_boxes(m; kwargs...)
    gh = m.fields.gh
    active = (m.fracture.state.history.>=.5) .& (gh.grounded_fraction.==0)
    select_boxes(gh.mask,active; kwargs...)
end
