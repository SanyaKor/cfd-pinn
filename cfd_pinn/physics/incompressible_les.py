from cfd_pinn.physics.physics_system import PhysicsSystem
import torch
from cfd_pinn.physics import rbc_equations

class IncompressibleLESRBC(PhysicsSystem):
    axes = rbc_equations.AXES
    fields = rbc_equations.FIELDS

    def residuals(self, derivatives, *, coefficients=None):
        """Assemble RBC equations from physical values and manual derivatives."""
        return rbc_equations.residuals(derivatives, coefficients)

