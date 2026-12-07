"""Boundary conditions with explicit value and derivative calculations."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum

import torch

from cfd_pinn.physics.cache_grad import CacheGrad

class Boundary(Enum):
    TOP = 1
    BOTTOM = 2
    LEFT = 3
    RIGHT = 4
    CAR = 5


@dataclass(kw_only=True)
class BoundaryCondition(ABC):
    fields: tuple[str, ...]  # Network output columns.
    axes: tuple[str, ...]    # Coordinate columns.
    boundary: Boundary
    coordinates: torch.Tensor

    def __post_init__(self):
        for names in (self.fields, self.axes):
            if not names or any(not isinstance(name, str) or not name for name in names):
                raise ValueError("Fields and axes must contain nonempty names")
            if len(set(names)) != len(names):
                raise ValueError("Fields and axes must contain unique names")

    @abstractmethod
    def residual(self, network: torch.nn.Module) -> torch.Tensor:
        """Compute one residual row per boundary point."""

    def loss(self, network: torch.nn.Module) -> torch.Tensor:
        return self.loss_from_residual(self.residual(network))

    def loss_from_residual(self, residual: torch.Tensor) -> torch.Tensor:
        """Use the same validation and reduction for individual and batched calls."""
        if not isinstance(residual, torch.Tensor) or residual.ndim == 0 or residual.numel() == 0:
            raise ValueError("Residual must be a nonempty tensor with one row per point")

        if residual.shape[0] != len(self.coordinates):
            raise ValueError("Residual must have one row per point")

        return residual.square().mean()

    def _predict(self, network, coordinates):

        if coordinates.ndim != 2 or coordinates.shape[1] != len(self.axes) or len(coordinates) == 0:
            raise ValueError(f"Expected nonempty coordinates with columns {self.axes}")

        prediction = network.predict_physical(coordinates)

        if prediction.shape != (len(coordinates), len(self.fields)):
            raise ValueError(f"Expected network output with columns {self.fields}")

        return prediction

    def _derivatives(self, coordinates, prediction, network):
        derivatives = CacheGrad(fields=self.fields, axes=self.axes)
        derivatives.bind(coordinates, prediction)
        return derivatives


@dataclass(kw_only=True)
class ValueCondition(BoundaryCondition):
    field: str
    value: float

    def residual(self, network: torch.nn.Module) -> torch.Tensor:
        prediction = self._predict(network, self.coordinates)
        return self.function(prediction, None)

    def function(self, prediction, derivatives):
        return prediction[:, self.fields.index(self.field)] - self.value


@dataclass(kw_only=True)
class FunctionCondition(BoundaryCondition):
    # Return residuals, not target values. Read values from prediction directly.
    function: Callable[[torch.Tensor, CacheGrad], torch.Tensor]

    def residual(self, network: torch.nn.Module) -> torch.Tensor:
        coordinates = self.coordinates.detach().clone().requires_grad_(True)
        prediction = self._predict(network, coordinates)
        derivatives = self._derivatives(coordinates, prediction, network)
        return self.function(prediction, derivatives)


@dataclass(kw_only=True)
class PeriodicCondition(BoundaryCondition):
    """Match row-aligned points; the caller supplies the pairing.

    derivative_orders=((),) matches values only; ((), ("x",)) also matches
    first x derivatives. Loss averages over points, fields and orders.
    """

    paired_boundary: Boundary
    paired_coordinates: torch.Tensor
    periodic_fields: tuple[str, ...]
    derivative_orders: tuple[tuple[str, ...], ...] = ((),)

    def __post_init__(self):
        super().__post_init__()

        if not self.periodic_fields or not self.derivative_orders:
            raise ValueError("Select at least one periodic field and derivative order")

        if self.coordinates.shape != self.paired_coordinates.shape:
            raise ValueError("Periodic coordinates must have matching shapes and paired rows")

    def residual(self, network: torch.nn.Module) -> torch.Tensor:

        left, right = self.coordinates, self.paired_coordinates

        if any(self.derivative_orders):
            left = left.detach().clone().requires_grad_(True)
            right = right.detach().clone().requires_grad_(True)

        left_prediction = self._predict(network, left)
        right_prediction = self._predict(network, right)

        left_derivatives = right_derivatives = None
        if any(self.derivative_orders):
            left_derivatives = self._derivatives(left, left_prediction, network)
            right_derivatives = self._derivatives(right, right_prediction, network)

        return self.residual_from_predictions(
            left_prediction, right_prediction, left_derivatives, right_derivatives
        )

    def residual_from_predictions(self, left_prediction, right_prediction,
                                  left_derivatives=None, right_derivatives=None):
        """Use the same residual and reduction for individual and packed pairs."""
        residuals = []

        for field in self.periodic_fields:
            column = self.fields.index(field)
            for order in self.derivative_orders:
                if order:
                    residual = left_derivatives.grad(field, order) - right_derivatives.grad(field, order)
                else:
                    residual = left_prediction[:, column] - right_prediction[:, column]
                residuals.append(residual)

        return torch.stack(residuals, dim=1)


def compute_boundary_loss(network: torch.nn.Module, conditions: Sequence[BoundaryCondition]) -> torch.Tensor:
    if not conditions:
        raise ValueError("At least one boundary condition is required")
    losses = [condition.loss(network) for condition in conditions]
    return torch.stack(losses).sum()


@dataclass(kw_only=True)
class BoundaryConditions:
    """Create and collect conditions with a shared field and axis layout."""

    fields: tuple[str, ...]
    axes: tuple[str, ...]
    conditions: list[BoundaryCondition] = field(default_factory=list, init=False)

    def add(self, condition_type: type[BoundaryCondition], **kwargs) -> BoundaryCondition:
        condition = condition_type(fields=self.fields, axes=self.axes, **kwargs)
        self.conditions.append(condition)
        return condition

    def add_many(self, conditions: Sequence[tuple[type[BoundaryCondition], dict]]) -> list[BoundaryCondition]:
        """Append (condition class, parameters) pairs with the shared layout."""
        created = [
            condition_type(fields=self.fields, axes=self.axes, **parameters)
            for condition_type, parameters in conditions
        ]
        self.conditions.extend(created)
        return created

    def loss(self, network: torch.nn.Module) -> torch.Tensor:
        return compute_boundary_loss(network, self.conditions)


@dataclass
class BoundaryBatch:
    """One frame: combined points per boundary and conditions with their row ranges."""

    fields: tuple[str, ...]
    axes: tuple[str, ...]
    simulation_count: int
    coordinates: dict[Boundary, torch.Tensor]

    # Entries are (simulation index, rows in the combined tensor, condition).
    conditions: dict[Boundary, list[tuple[int, slice, BoundaryCondition]]]
    separate_conditions: list[tuple[int, BoundaryCondition]]
    periodic_coordinates: torch.Tensor | None = None
    # Entries are (simulation index, left rows, right rows, condition).
    periodic_conditions: list[tuple[int, slice, slice, PeriodicCondition]] = field(default_factory=list)

    def to(self, device) -> None:
        for boundary, points in self.coordinates.items():
            points = points.to(device)
            self.coordinates[boundary] = points
            for _, rows, condition in self.conditions[boundary]:
                condition.coordinates = points[rows]

        for _, condition in self.separate_conditions:
            condition.coordinates = condition.coordinates.to(device)
            if isinstance(condition, PeriodicCondition):
                condition.paired_coordinates = condition.paired_coordinates.to(device)

        if self.periodic_coordinates is not None:
            self.periodic_coordinates = self.periodic_coordinates.to(device)
            for _, left, right, condition in self.periodic_conditions:
                condition.coordinates = self.periodic_coordinates[left]
                condition.paired_coordinates = self.periodic_coordinates[right]


def compute_batched_boundary_loss(network, frame: BoundaryBatch):
    """Share wall forwards and one periodic forward; network rows must be independent."""
    losses = [[] for _ in range(frame.simulation_count)]

    for boundary, points in frame.coordinates.items():
        needs_derivatives = any(isinstance(condition, FunctionCondition)
                                for _, _, condition in frame.conditions[boundary])
        coords = points.detach().requires_grad_(needs_derivatives)
        prediction = network.predict_physical(coords)
        derivatives = None
        if needs_derivatives:
            derivatives = CacheGrad(fields=frame.fields, axes=frame.axes)
            derivatives.bind(coords, prediction)

        for simulation_index, rows, condition in frame.conditions[boundary]:
            selected = derivatives.for_rows(rows) if derivatives is not None else None
            residual = condition.function(prediction[rows], selected)
            losses[simulation_index].append(condition.loss_from_residual(residual))

    if frame.periodic_conditions:
        needs_derivatives = any(any(condition.derivative_orders)
                                for _, _, _, condition in frame.periodic_conditions)
        coords = frame.periodic_coordinates.detach().requires_grad_(needs_derivatives)
        prediction = frame.periodic_conditions[0][3]._predict(network, coords)
        derivatives = None
        if needs_derivatives:
            derivatives = CacheGrad(fields=frame.fields, axes=frame.axes)
            derivatives.bind(coords, prediction)

        for simulation_index, left, right, condition in frame.periodic_conditions:
            residual = condition.residual_from_predictions(
                prediction[left], prediction[right],
                derivatives.for_rows(left) if derivatives is not None else None,
                derivatives.for_rows(right) if derivatives is not None else None,
            )
            losses[simulation_index].append(condition.loss_from_residual(residual))

    for simulation_index, condition in frame.separate_conditions:
        losses[simulation_index].append(condition.loss(network))

    return torch.stack([torch.stack(values).sum() for values in losses])
