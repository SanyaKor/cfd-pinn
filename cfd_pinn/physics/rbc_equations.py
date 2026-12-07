"""RBC equations evaluated from precomputed physical derivatives.

The derivative provider exposes coords and grad(field, axes).
These functions do not create or configure a derivative calculator.
"""

import torch

AXES = ("x", "y", "t", "Pr", "Ra")
FIELDS = ("ux", "uy", "p", "b")

@torch.no_grad()
def compute_coefficients(coordinates):

    pr = coordinates[:, AXES.index("Pr")]
    ra = coordinates[:, AXES.index("Ra")]

    return torch.sqrt(pr / ra), torch.rsqrt(ra * pr)


def prepare_coefficients(frames):

    reference = frames[0]
    shared = compute_coefficients(reference)

    return [shared if torch.equal(frame[:, 3:5], reference[:, 3:5])
            else compute_coefficients(frame) for frame in frames]


def continuity_residual(derivatives):

    # Equation 1: incompressibility (u = ux, v = uy).
    # du/dx + dv/dy = 0.

    dudx = derivatives.get("ux", ["x"])
    dvdy = derivatives.get("uy", ["y"])

    return dudx + dvdy

def momentum_residuals(derivatives, nu=None):

    if nu is None:
        nu, _ = compute_coefficients(derivatives.coords)

    u, v = derivatives.get("ux"), derivatives.get("uy")

    # Equation 2a: horizontal momentum.
    # du/dt + u*du/dx + v*du/dy = -dp/dx + nu*laplacian(u).

    dudt = derivatives.get("ux", ["t"])
    dudx = derivatives.get("ux", ["x"])
    dudy = derivatives.get("ux", ["y"])

    dpdx = derivatives.get("p", ["x"])
    dudxx = derivatives.get("ux", ["x", "x"])
    dudyy = derivatives.get("ux", ["y", "y"])

    momentum_x = dudt + u * dudx + v * dudy + dpdx - nu * (dudxx + dudyy)

    # Equation 2b: vertical momentum, including buoyancy b.
    # dv/dt + u*dv/dx + v*dv/dy = -dp/dy + nu*laplacian(v) + b.

    dvdt = derivatives.get("uy", ["t"])
    dvdx = derivatives.get("uy", ["x"])
    dvdy = derivatives.get("uy", ["y"])

    dpdy = derivatives.get("p", ["y"])
    dvdxx = derivatives.get("uy", ["x", "x"])
    dvdyy = derivatives.get("uy", ["y", "y"])

    # derivative with blank axes - just field
    b = derivatives.get("b")

    momentum_y = dvdt + u * dvdx + v * dvdy + dpdy - nu * (dvdxx + dvdyy) - b
    return momentum_x, momentum_y

def temperature_residual(derivatives, kappa=None):

    # Equation 3: temperature / buoyancy transport.
    # db/dt + u*db/dx + v*db/dy = kappa*laplacian(b)

    if kappa is None:
        _, kappa = compute_coefficients(derivatives.coords)

    dbdt = derivatives.get("b", ["t"])
    dbdx = derivatives.get("b", ["x"])
    dbdy = derivatives.get("b", ["y"])

    ux = derivatives.get("ux")
    uy = derivatives.get("uy")

    dbdxx = derivatives.get("b", ["x", "x"])
    dbdyy = derivatives.get("b", ["y", "y"])

    return dbdt + ux * dbdx + uy * dbdy - kappa * (dbdxx + dbdyy)

def residuals(derivatives, coefficients=None):

    nu, kappa = coefficients if coefficients is not None else compute_coefficients(derivatives.coords)
    return {
        "continuity": (continuity_residual(derivatives),),
        "momentum": momentum_residuals(derivatives, nu),
        "temperature": (temperature_residual(derivatives, kappa),),
    }
