"""Physical values and coordinate derivatives used by RBC equations."""
from dataclasses import dataclass
import torch
from cfd_pinn.physics import rbc_equations


@dataclass
class Derivatives:
    """Retrieve values and already computed derivatives."""

    coords: torch.Tensor
    values: torch.Tensor
    first: torch.Tensor   # [dx, dy, dt], each shaped [points, fields].
    second: torch.Tensor  # [dxx, dyy], each shaped [points, fields].

    def get(self, field, wrt=()):
        column = rbc_equations.FIELDS.index(field)
        if isinstance(wrt, str):
            raise TypeError("Pass axes as a sequence, for example ['x']")
        axes = tuple(wrt)
        if not axes:
            return self.values[:, column]
        if axes in (('x',), ('y',), ('t',)):
            return self.first[('x', 'y', 't').index(axes[0]), :, column]
        if axes in (('x', 'x'), ('y', 'y')):
            return self.second[('x', 'y').index(axes[0]), :, column]
        raise ValueError(f'Unsupported derivative: {axes}')
