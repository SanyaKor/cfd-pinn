from cfd_pinn.physics.base import PhysicsSystem
import torch
from cfd_pinn.physics.cache_grad import CacheGrad

class IncompressibleLES(PhysicsSystem):

    def residuals(self, coordinates: torch.Tensor, prediction: torch.Tensor, nut_values: torch.Tensor):

        uy = prediction[:, 0]
        uz = prediction[:, 1]
        p = prediction[:, 2]

        grad_uy = self.gradient(uy, coordinates)
        grad_uz = self.gradient(uz, coordinates)
        grad_p = self.gradient(p, coordinates)

        uy_y = grad_uy[:, 0]
        uy_z = grad_uy[:, 1]
        uy_t = grad_uy[:, 2]

        uz_y = grad_uz[:, 0]
        uz_z = grad_uz[:, 1]
        uz_t = grad_uz[:, 2]

        p_y = grad_p[:, 0]
        p_z = grad_p[:, 1]

        uy_yy = self.gradient(uy_y, coordinates)[:, 0]
        uy_zz = self.gradient(uy_z, coordinates)[:, 1]
        uz_yy = self.gradient(uz_y, coordinates)[:, 0]
        uz_zz = self.gradient(uz_z, coordinates)[:, 1]

        continuity = uy_y + uz_z

        #### NU = 1.5e-5  check out physical properties in constant folder
        nu_effective = 1.5e-5 + nut_values

        momentum_y = (
            uy_t + uy * uy_y + uz * uy_z + p_y
            - nu_effective * (uy_yy + uy_zz)
        )

        momentum_z = (
            uz_t + uy * uz_y + uz * uz_z + p_z
            - nu_effective * (uz_yy + uz_zz)
        )

        return continuity, momentum_y, momentum_z




class IncompressibleLESRBC(PhysicsSystem):
    axes = ("x", "y", "t", "Pr", "Ra")
    fields = ("ux", "uy", "p", "b")


    def __init__(self, *, use_jvp=False):
        self.cachegrad = CacheGrad(fields=self.fields, axes=self.axes, use_jvp=use_jvp)

    def bind(self, coordinates, prediction, *, predict_fn=None):
        self.cachegrad.bind(coordinates, prediction, predict_fn=predict_fn)

    def set_predict_fn(self, predict_fn):
        """Configure the physical prediction callback once before training."""
        self.cachegrad.default_predict_fn = predict_fn

    def continuity_residual(self):
        # Equation 1: incompressibility (u = ux, v = uy).
        # du/dx + dv/dy = 0.
        return self.cachegrad.grad("ux", ["x"]) + self.cachegrad.grad("uy", ["y"])

    def momentum_residuals(self):
        diff = self.cachegrad
        coordinates = diff.coords

        nu = torch.sqrt(coordinates[:, self.axes.index("Pr")] / coordinates[:, self.axes.index("Ra")])
        u, v = diff.grad("ux"), diff.grad("uy")

        # Equation 2a: horizontal momentum.
        # du/dt + u*du/dx + v*du/dy = -dp/dx + nu*laplacian(u).

        momentum_x = (
            diff.grad("ux", ["t"]) + u * diff.grad("ux", ["x"]) + v * diff.grad("ux", ["y"])
            + diff.grad("p", ["x"])
            - nu * (diff.grad("ux", ["x", "x"]) + diff.grad("ux", ["y", "y"]))
        )

        # Equation 2b: vertical momentum, including buoyancy b.
        # dv/dt + u*dv/dx + v*dv/dy = -dp/dy + nu*laplacian(v) + b.

        momentum_y = (
            diff.grad("uy", ["t"]) + u * diff.grad("uy", ["x"]) + v * diff.grad("uy", ["y"])
            + diff.grad("p", ["y"])
            - nu * (diff.grad("uy", ["x", "x"]) + diff.grad("uy", ["y", "y"])) - diff.grad("b")
        )
        return momentum_x, momentum_y

    def temperature_residual(self):

        # Equation 3: temperature / buoyancy transport.
        # db/dt + u*db/dx + v*db/dy = kappa*laplacian(b)

        diff = self.cachegrad
        coordinates = diff.coords
        kappa = torch.rsqrt(coordinates[:, self.axes.index("Ra")] * coordinates[:, self.axes.index("Pr")])

        return (
            diff.grad("b", ["t"]) + diff.grad("ux") * diff.grad("b", ["x"])
            + diff.grad("uy") * diff.grad("b", ["y"])
            - kappa * (diff.grad("b", ["x", "x"]) + diff.grad("b", ["y", "y"]))
        )

    def residuals(self, coordinates, prediction, nut_values=None, *,
                  predict_fn=None):
        """Return all PDE residuals, independently of training loss weights."""
        self.bind(coordinates, prediction, predict_fn=predict_fn)
        return {
            "continuity": (self.continuity_residual(),),
            "momentum": self.momentum_residuals(),
            "temperature": (self.temperature_residual(),),
        }
