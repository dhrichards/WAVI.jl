# Principal constitutive derivative. Work in the orthogonal invariants
# t = exx + eyy, s = exx - eyy, z = hypot(s, gamma). In the strain plane
# the transverse divided difference d/z accounts for rotation of the axes.
@inline function _opening_partials(X, b, k, q, dX, db)
    dk = -k * (2X*dX + 1.5b*db) / (3q)
    dm = (1.5dX + 0.75db)*k + (1.5X + 0.75b)*dk
    dd = (0.5dX - 0.75db)*k + (0.5X - 0.75b)*dk
    return dm, dd
end

@inline function _principal_tangent(t,z,tf,A,beta)
    ef = A*tf^3
    a, b = (t+z)/(2ef), (t-z)/(2ef)
    _, d, op, mode, x = _principal_opening(a,b,beta)
    fac = tf/ef
    X = a + 0.5b - op
    q = max(X^2 + 0.75b^2, floatmin(Float64))
    xt, xz = 0.75, 0.25
    if mode == 2
        f, df, _, dop = opening_curve(x,beta)
        mt = 2df * (9/16) / (3f^2*df + (9/16)*dop)
        return fac*mt, 0.0, 0.0, 0.0, 0.0
    elseif mode == 1
        f, df, _, dop = opening_curve(x,beta)
        # Implicit differentiation of f^3 = X^3/q, X = p - op(x).
        r = X^2/q
        ux = r*(3 - 2r)
        denom = 3f^2*df + dop*ux
        Bterm = 0.75b*X*r/q
        xt -= dop * (0.75ux - Bterm) / denom
        xz -= dop * (0.25ux + Bterm) / denom
    elseif mode < 0
        return NaN, NaN, NaN, NaN, NaN
    end
    k = 1/cbrt(q)
    mt, dt = _opening_partials(X,b,k,q,xt,0.5)
    mz, dz = _opening_partials(X,b,k,q,xz,-0.5)
    rot = mode == 0 ? 0.5k : d/(z/ef)
    return fac*mt, fac*mz, fac*dt, fac*dz, fac*rot
end

"""
    saturation_tangent(exx, eyy, gamma, Tf, A, beta=1e-6)

Return the nine entries, in row order, of the derivative of (Rxx,Ryy,Rxy)
with respect to (exx,eyy,gamma). Gamma is engineering shear. At a switch
the derivative is taken on the branch selected by saturation_response.
"""
@inline function saturation_tangent(exx, eyy, gamma, Tf, A, beta=1.e-6)
    t, s = exx+eyy, exx-eyy
    z = sqrt(s^2 + gamma^2)
    mt, mz, dt, dz, rot = _principal_tangent(t,z,Tf,A,beta)
    c = z == 0 ? 1. : s/z
    l = z == 0 ? 0. : gamma/z
    ss = rot + (dz-rot)*c*c
    sg = (dz-rot)*c*l
    gg = rot + (dz-rot)*l*l
    return (mt+(mz+dt)*c+ss, mt+(dt-mz)*c-ss, mz*l+sg,
            mt+(mz-dt)*c-ss, mt-(dt+mz)*c+ss, mz*l-sg,
            dt*l+sg, dt*l-sg, gg)
end
