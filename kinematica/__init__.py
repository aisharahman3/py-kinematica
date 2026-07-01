__version__ = "0.8.2"

"""Ballistics helpers.  Vacuum solutions are closed form; with drag we fall back
to a fixed-step RK4 integrator (see Marion & Thornton, ch. 2)."""
from math import sin, cos, radians, hypot

g0 = 9.80665

def time_of_flight(v0, theta_deg, g=g0):
    return 2 * v0 * sin(radians(theta_deg)) / g

def max_height(v0, theta_deg, g=g0):
    vy = v0 * sin(radians(theta_deg))
    return vy * vy / (2 * g)

def horizontal_range(v0, theta_deg, g=g0):
    return v0 * v0 * sin(2 * radians(theta_deg)) / g

def position(v0, theta_deg, t, g=g0):
    a = radians(theta_deg)
    return v0 * cos(a) * t, v0 * sin(a) * t - 0.5 * g * t * t

def range_with_drag(v0, theta_deg, mass, k, g=g0, dt=1e-3):
    # k is the drag coefficient in F_drag = -k*|v|*v (quadratic regime)
    if mass <= 0:
        raise ValueError("mass must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")
    a = radians(theta_deg)
    x, y = 0.0, 0.0
    vx, vy = v0 * cos(a), v0 * sin(a)

    def deriv(s):
        _x, _y, _vx, _vy = s
        v = hypot(_vx, _vy)
        return (_vx, _vy, -k * v * _vx / mass, -g - k * v * _vy / mass)

    s = (x, y, vx, vy)
    t = 0.0
    prev, t_prev = s, t
    while s[1] >= 0.0 or t < dt:
        prev, t_prev = s, t
        k1 = deriv(s)
        k2 = deriv(tuple(si + 0.5 * dt * ki for si, ki in zip(s, k1)))
        k3 = deriv(tuple(si + 0.5 * dt * ki for si, ki in zip(s, k2)))
        k4 = deriv(tuple(si + dt * ki for si, ki in zip(s, k3)))
        s = tuple(si + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
                  for si, a1, a2, a3, a4 in zip(s, k1, k2, k3, k4))
        t += dt

    # The loop overshoots: prev is the last state with y >= 0 and s the first
    # with y < 0.  Linearly interpolate the crossing back to y = 0.
    dy = prev[1] - s[1]
    if dy == 0.0:
        return s[0], t
    frac = prev[1] / dy
    x_land = prev[0] + frac * (s[0] - prev[0])
    t_land = t_prev + frac * (t - t_prev)
    return x_land, t_land
