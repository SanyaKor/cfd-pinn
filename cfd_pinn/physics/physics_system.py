import torch
from abc import ABC, abstractmethod

class PhysicsSystem(ABC):

    @abstractmethod
    def residuals(self, derivatives, *, coefficients=None):
        raise NotImplementedError

    @staticmethod
    def gradient(value: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        return torch.autograd.grad(
            value, coordinates,
            grad_outputs=torch.ones_like(value),
            create_graph=True,
            retain_graph=True
        )[0]
