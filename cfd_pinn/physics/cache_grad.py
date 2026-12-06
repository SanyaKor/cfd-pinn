from collections.abc import Callable, Sequence
from copy import copy

import torch
from torch.func import jvp


class CacheGrad:
    """Derivatives for independent rows; bind again after each new forward."""

    def __init__(self, fields: tuple[str, ...], axes: tuple[str, ...], *, use_jvp=False):
        for names in (fields, axes):
            if not names or len(set(names)) != len(names) or any(not isinstance(n, str) or not n for n in names):
                raise ValueError("Fields and axes must contain unique, nonempty names")

        self.field_indices = {name: index for index, name in enumerate(fields)}
        self.coordinate_indices = {name: index for index, name in enumerate(axes)}

        self.use_jvp = use_jvp

        self.coords = None
        self.predict_fn = None
        self.default_predict_fn = None
        self.rows = None

        self.cache = {}  # (field, derivative axes) -> values for every row.

    def bind(self,
             coords: torch.Tensor,
             prediction: torch.Tensor,
             *,
             predict_fn: Callable[[torch.Tensor],
             torch.Tensor] | None = None):

        if not coords.requires_grad:
            raise ValueError("Enable coords.requires_grad before computing predictions")

        self.coords = coords
        self.predict_fn = self.default_predict_fn if predict_fn is None else predict_fn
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
            if self.use_jvp and len(axes) >= 2:
                self._jvp(axes)
            else:
                self._autograd(field, axes)
        result = self.cache[key]

        return result if self.rows is None else result[self.rows]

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

    def _jvp(self, axes):
        if self.predict_fn is None:
            raise ValueError("JVP derivatives require predict_fn in bind")

        function = self.predict_fn

        for axis in axes:
            direction = torch.zeros_like(self.coords)
            direction[:, self.coordinate_indices[axis]] = 1

            def derivative(points, fn=function, tangent=direction):
                return jvp(fn, (points,), (tangent,))[1]

            function = derivative

        # A requested order is computed once for all fields, including for BC.
        values = function(self.coords)
        for field, column in self.field_indices.items():
            self.cache[field, axes] = values[:, column]
