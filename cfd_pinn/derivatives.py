"""Physical field values and coordinate derivatives computed by PINN."""
from dataclasses import dataclass
import torch
from cfd_pinn.physics import rbc_equations

@dataclass
class Derivatives:
    """Store computed derivatives and expose the grad() interface used by PDEs."""

    coords: torch.Tensor
    values: torch.Tensor
    first: torch.Tensor   # [dx, dy, dt], each shaped [points, fields].
    second: torch.Tensor  # [dxx, dyy], each shaped [points, fields].

    def get(self, field, wrt=()):
        column = rbc_equations.FIELDS.index(field)
        axes = tuple(wrt)
        if not axes:
            return self.values[:, column]
        if axes in (('x',), ('y',), ('t',)):
            index = ('x', 'y', 't').index(axes[0])
            return self.first[index, :, column]
        if axes in (('x', 'x'), ('y', 'y')):
            index = ('x', 'y').index(axes[0])
            return self.second[index, :, column]
        raise ValueError(f'Unsupported derivative: {axes}')

