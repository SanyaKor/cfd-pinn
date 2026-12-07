from collections.abc import Sequence
from copy import copy

import torch


class CacheGrad:
    """Derivatives for independent rows; bind again after each new forward."""

    def __init__(self, fields: tuple[str, ...], axes: tuple[str, ...]):
        for names in (fields, axes):
            if not names or len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
                raise ValueError("Fields and axes must contain unique, nonempty names")

        self.field_indices = {name: index for index, name in enumerate(fields)}
        self.coordinate_indices = {name: index for index, name in enumerate(axes)}

        self.coords = None
        self.rows = None

        self.cache = {}  # (field, derivative axes) -> values for every row.

    def bind(self, coords: torch.Tensor, prediction: torch.Tensor):

        if not coords.requires_grad:
            raise ValueError("Enable coords.requires_grad before computing predictions")

        self.coords = coords
        self.rows = None
        self.cache.clear()

        for field, column in self.field_indices.items():
            self.cache[field, ()] = prediction[:, column]

    def for_rows(self, rows: slice):
        """Select output rows without copying tensors or derivative caches."""
        selected = copy(self)
        selected.rows = rows
        return selected

    def grad(self, field: str, wrt: Sequence[str] = ()) -> torch.Tensor:

        if self.coords is None:
            raise RuntimeError("Call bind before grad")
        if isinstance(wrt, str):
            raise TypeError("Pass axes as a sequence, for example ['x']")

        axes = tuple(wrt)
        key = (field, axes)

        if key not in self.cache:

            if field not in self.field_indices or any(a not in self.coordinate_indices for a in axes):
                raise ValueError(f"Unknown field or derivative axes: {key}")
            self._autograd(field, axes)
        result = self.cache[key]

        return result if self.rows is None else result[self.rows]

    # Match the value/derivative accessor used by manual results and custom BCs.
    get = grad

    def _autograd(self, field, axes):

        for order, axis in enumerate(axes):
            prefix = axes[:order]

            if (field, prefix + (axis,)) in self.cache:
                continue

            previous = self.cache[field, prefix]
            gradient = None

            if previous.requires_grad:
                gradient = torch.autograd.grad(
                    previous, self.coords, grad_outputs=torch.ones_like(previous),
                    create_graph=True, allow_unused=True,
                )[0]
            # Keep zero derivatives differentiable for constant/linear fields.

            if gradient is None:
                gradient = self.coords * 0.0 + previous.sum() * 0.0

            for name, column in self.coordinate_indices.items():
                self.cache[field, prefix + (name,)] = gradient[:, column]
