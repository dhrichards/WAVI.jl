# Rounded shared-opening law. This file has no package dependencies. Both
# backends use precisely this scalar code. Units are Pa, m and years.
const ROUNDING_WIDTH = 0.8131  # least-squares fit to the 49 Kraken extension stresses
const PLATEAU_OPENING = (1 + ROUNDING_WIDTH)^3 - 1

# R = [mean + normal   shear; shear   mean - normal].
@inline function tensile_stress(mean, radius, nu)
    axial = max(mean + radius, 0.0)
    transverse = max((1 - 2nu) * mean - radius, 0.0)
    return sqrt(axial^2 + transverse^2 / (1 - 2nu))
end

# Parameter x is the unregularised 1-D Glen trial stress divided by Tf.
# Keep the same opening parameter when the plateau has a small positive slope.
@inline function opening_curve(x, beta)
    w = ROUNDING_WIDTH
    y = max(1 + w - x, 0.0)
    f = 1 - y^2 / (4w)
    df = y / (2w)
    op = max(x^3 - f^3, 0.0)
    dop = 3 * (x^2 - f^2 * df)
    if op > PLATEAU_OPENING
        f += beta * (op - PLATEAU_OPENING)
        df += beta * dop
    end
    return f, df, op, dop
end

# a >= b are principal *total* strain rates in units of A Tf^3. One
# direction opens until the residual ice rates coincide, then both open.
# Return principal stress mean and half difference divided by Tf, the
# dimensionless trace of opening and the number of opening directions.
@inline function _principal_opening(a, b, beta)
    p = a + 0.5b
    B = 0.75b^2
    scale = cbrt(max(p^2 + B, floatmin(Float64)))
    trial = p / scale
    lower = 1 - ROUNDING_WIDTH
    if trial <= lower
        return 1.5 * (a + b) / scale, 0.5 * (a - b) / scale, 0.0, 0, trial
    end
    upper = max(1 + ROUNDING_WIDTH, cbrt(1 + max(p, a + b)))
    x = min(trial, upper)
    for _ in 1:72
        f, df, op, dop = opening_curve(x, beta)
        two = op > a - b
        X = p - op
        den = X^2 + B
        if two
            v, dv = (9/16) * (a + b - op), 9/16
        elseif iszero(B)
            v, dv = X, 1.0
        else
            q = X^2 / den
            v, dv = X * q, q * (3 - 2q)
        end
        # Solve f^3 = v for the remaining Glen creep using safeguarded Newton.
        r = f^3 - v
        if abs(r) <= 1e-14 * max(1.0, abs(v)) || upper - lower <= 1.2e-15 * x
            if two
                return 2f, 0.0, op, 2, x
            end
            k = 1 / cbrt(den)
            return (1.5X + 0.75b) * k, (0.5X - 0.75b) * k, op, 1, x
        end
        if r > 0
            upper = x
        else
            lower = x
        end
        candidate = x - r / (3 * f^2 * df + dop * dv)
        x = lower < candidate < upper ? candidate : 0.5 * (lower + upper)
    end
    # Exceptions cannot be raised from a device kernel. Propagate failure to
    # the momentum residual and reject this solve on the host.
    return NaN, NaN, NaN, -1, NaN
end

@inline function principal_opening(a, b, beta)
    m, d, op, branch, _ = _principal_opening(a, b, beta)
    return m, d, op, branch
end

"""
    saturation_response(exx, eyy, gamma, Tf, A, beta=1e-6)

Resistive stresses (Rxx, Ryy, Rxy) in Pa, trace of opening in yr⁻¹, and
branch (0, 1 or 2) for an already fractured floating cell. Pass engineering
shear gamma = du/dy + dv/dx, Tf = rho_i g H (1 - rho_i/rho_w)/4 and the
Glen factor A in Pa⁻³ yr⁻¹. The opening axes follow the principal stresses.
"""
@inline function saturation_response(exx, eyy, gamma, Tf, A, beta=1.0e-6)
    t = exx + eyy
    s = exx - eyy
    z = sqrt(s^2 + gamma^2)
    ef = A * Tf^3
    m, d, op, branch = principal_opening((t + z)/(2ef), (t - z)/(2ef), beta)
    # At a repeated eigenvalue the stress is isotropic.
    factor = iszero(z) ? 0.0 : Tf * d / z
    return Tf * m + factor * s, Tf * m - factor * s, factor * gamma, ef * op, branch
end
