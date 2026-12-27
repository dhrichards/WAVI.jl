function smoother(m;T=Float64)
    s=WAVI.Utilities.stencil_scratch!(m)
    nu=m.fields.gu.ni
    n=nu+m.fields.gv.ni
    u=s.gu_inner_index_map
    v=s.gv_inner_index_map
    U(i,j)=checkbounds(Bool,u,i,j) ? Int(u[i,j]) : 0
    V(i,j)=(checkbounds(Bool,v,i,j) && v[i,j]!=0) ? nu+Int(v[i,j]) : 0
    code=zeros(Int8,n)
    gs=zeros(Int8,n)
    for (a,idx) in enumerate(W.gs_colour_index_lists(m.fields.gu,m.fields.gv))
        gs[idx].=a
    end
    for (A,f,shift) in ((u,U,0),(v,V,5))
        for xy in CartesianIndices(A)
            i,j=Tuple(xy)
            k=f(i,j)
            k==0 && continue
            code[k]=1+shift+mod(i+2j,5)
        end
    end
    # The five-point same-component star and four opposite-component
    # neighbours have distinct colours in the ten matrix probes.
    @assert all(>(0),code)
    col=zeros(Int32,10,n)
    for (A,f,first) in ((u,U,true),(v,V,false))
        for xy in CartesianIndices(A)
            i,j=Tuple(xy)
            k=f(i,j)
            k==0 && continue
            same=(k,f(i-1,j),f(i+1,j),f(i,j-1),f(i,j+1))
            cross=first ? (V(i-1,j),V(i,j),V(i-1,j+1),V(i,j+1)) :
                          (U(i,j-1),U(i+1,j-1),U(i,j),U(i+1,j))
            for b in (same...,cross...)
                b==0 && continue
                c=code[b]
                @assert col[c,k]==0 && (k==b || gs[k]!=gs[b])
                col[c,k]=b
            end
        end
    end
    order=Int32.(sortperm(gs))
    weight=zeros(T,n,8)
    index=zeros(Int32,n,8)
    sample=zeros(Int32,n,9)
    for (l,k) in enumerate(order)
        a=0
        sample[l,9]=code[k]
        for j=1:10
            col[j,k]==k && continue
            col[j,k]>0 || continue
            a+=1
            sample[l,a]=j
            index[l,a]=col[j,k]
        end
        index[l,a+1:end].=k
    end
    (;order=CuArray(order),n,offsets=cumsum([0;[count(==(i),gs) for i=1:4]]),
        code=CuArray(code),sample=CuArray(sample),index=CuArray(index),weight=CuArray(weight),
        probe=CUDA.zeros(Float64,n),values=CUDA.zeros(Float64,n,10),invdiag=CUDA.zeros(Float64,n),
        r=CUDA.zeros(Float64,n),tmp=CUDA.zeros(Float64,n))
end

function fill_weights!(order,weight,invdiag,sample,values,shift)
    l=tid()
    if l<=length(order)
        @inbounds begin
            i=abs(order[l])
            d=values[i,sample[l,9]]
            v=1/(d-shift*abs(d))
            invdiag[l]=v
            for k=1:8
                j=sample[l,k]
                weight[l,k]=j==0 ? 0. : -values[i,j]*v
            end
        end
    end
    return
end

function update_smoother!(s,op,shift)
    for c in 1:10
        @. s.probe=Float64(s.code==c)
        mul!(view(s.values,:,c),op,s.probe)
    end
    @cuda threads=256 blocks=cld(s.n,256) fill_weights!(s.order,s.weight,s.invdiag,s.sample,s.values,shift)
    nothing
end

function gs!(x,b,order,index,weight,invdiag,start,stop,omega,r,::Val{resid}) where resid
    l=tid()+start
    @inbounds if l<=stop
        i=abs(order[l])
        !resid && order[l]<0 && return
        value=b[i]*invdiag[l]
        for k in 1:8
            value=muladd(Float64(weight[l,k]),x[index[l,k]],value)
        end
        if resid
            r[i]=(value-x[i])/invdiag[l]
        else
            x[i]=omega==1. ? value : muladd(omega,value-x[i],x[i])
        end
    end
    return
end


function smooth!(x,s,b,iterations,omega,reverse)
    order=reverse ? (4,2,3,1) : (1,3,2,4)
    for _ in 1:iterations, colour in order
        a=s.offsets[colour];z=s.offsets[colour+1]
        z==a && continue
        @cuda threads=256 blocks=cld(z-a,256) gs!(x,b,s.order,s.index,s.weight,s.invdiag,Int32(a),Int32(z),omega,s.r,Val(false))
    end
    nothing
end

function gsres!(x,s,b)
    @cuda threads=256 blocks=cld(s.n,256) gs!(x,b,s.order,s.index,s.weight,s.invdiag,Int32(0),Int32(s.n),1.,s.r,Val(true))
    s.r
end

function precond!(x,c,s,b,it,omega,host)
    fill!(x,0.)
    smooth!(x,s,b,it,omega,false)
    gsres!(x,s,b)
    apply!(c.lu.b,c.restrict,s.r)
    solve!(c,host)
    apply!(x,c.prolong,c.lu.x,true)
    smooth!(x,s,b,it,omega,true)
    x
end
