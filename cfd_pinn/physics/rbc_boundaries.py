"""Explicit RBC conditions, separate from loading data and sampling points."""
from cfd_pinn.physics.boundary_conditions import (
    Boundary, BoundaryConditions, ValueCondition, PeriodicCondition,
)


AXES = ("x", "y", "t")
FIELDS = ("ux", "uy", "p", "b")

def create_boundaries(points):

    boundarys = BoundaryConditions(fields=FIELDS, axes=AXES)
    boundarys.add_many([
        (
            ValueCondition,
            dict(
                boundary=Boundary.BOTTOM,
                coordinates=points[Boundary.BOTTOM],
                field="ux", value=0.0
            )
        ),
        (
            ValueCondition,
            dict(
                boundary=Boundary.BOTTOM,
                coordinates=points[Boundary.BOTTOM],
                field="uy", value=0.0)
        ),
        (
            ValueCondition,
            dict(
                boundary=Boundary.BOTTOM,
                coordinates=points[Boundary.BOTTOM],
                field="b",
                value=1.0
            )
        ),
        (
            ValueCondition,
            dict(
                boundary=Boundary.TOP,
                coordinates=points[Boundary.TOP],
                field="ux",
                value=0.0
            )
        ),
        (
            ValueCondition,
            dict(
                boundary=Boundary.TOP,
                coordinates=points[Boundary.TOP],
                field="uy",
                value=0.0
            )
        ),
        (
            ValueCondition,
            dict(
                boundary=Boundary.TOP,
                coordinates=points[Boundary.TOP],
                field="b",
                value=0.0
            )
        ),
        (
            PeriodicCondition,
            dict(
                boundary=Boundary.LEFT,
                coordinates=points[Boundary.LEFT],
                paired_boundary=Boundary.RIGHT,
                paired_coordinates=points[Boundary.RIGHT],
                periodic_fields=FIELDS,
                derivative_orders=((), ("x",))
            )
        )
    ])
    return boundarys
