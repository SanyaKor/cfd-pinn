import h5py
import torch

from pathlib import Path
from collections.abc import Mapping

import numpy as np

from cfd_pinn.data.VTKData import VTKData
from cfd_pinn.data.simulations import Simulation

from cfd_pinn.physics.boundary_conditions import Boundary
from cfd_pinn.physics.rbc_boundaries import create_boundaries

from cfd_pinn.physics.car_boundaries import  create_car_boundaries


def load_simulations(data_root: Path, cases: Mapping[str, float]) -> list[Simulation]:
    simulations = []

    for case_name, velocity in cases.items():
        case_path = data_root / case_name / "postProcessing" / "cutPlane"

        if not case_path.is_dir():
            raise FileNotFoundError(f"No such folder: {case_path}")

        snapshots = VTKData.read_time_series(case_path)

        coords = []
        fields = []
        nut = []
        boundaries = []

        for time, data in snapshots:
            time_column = np.full((len(data.points), 1), time)

            coords.append(np.column_stack((data.points[:, [1, 2]], time_column)))
            fields.append(
                np.column_stack((
                    data.fields["U"][:, [1, 2]],
                    data.fields["p"][:, 0],
                ))
            )
            nut.append(data.fields["nut"][:, 0])

            boundaries.append(create_car_boundaries([(time, data)], velocity=velocity))

        if not coords:
            raise ValueError(f"No snapshots found : {case_path}")

        simulations.append(
            Simulation(
                axes=("y", "z", "t"),
                parameters={"velocity": velocity},
                coords=coords,
                fields=fields,
                nut=nut,
                boundaries=boundaries
            )
        )

    return simulations




def load_rbc_simulations(data_root: Path, snapshot_indices: list[int] | None = None) -> list[Simulation]:
    """Read a prepared file or directory, optionally selecting frame indices."""

    data_root = Path(data_root)
    paths = [data_root] if data_root.is_file() else sorted(data_root.glob("*.hdf5"))
    if not paths:
        raise FileNotFoundError(f"No RBC files found: {data_root}")

    simulations = []
    for path in paths:
        coords, fields, nut, boundaries = [], [], [], []
        with h5py.File(path, "r") as f:
            if f["t0_fields/buoyancy"].shape[0] != 1:
                raise ValueError(f"Expected one prepared trajectory: {path}")
            ra = float(f["scalars/Rayleigh"][()])
            pr = float(f["scalars/Prandtl"][()])
            x = f["dimensions/x"][:]
            y = f["dimensions/y"][:]
            xx, yy = np.meshgrid(x, y, indexing="ij")

            times = f["dimensions/time"][:]
            indices = list(range(len(times))) if snapshot_indices is None else list(snapshot_indices)
            if not indices or len(set(indices)) != len(indices):
                raise ValueError("Snapshot indices must be nonempty and unique")
            if any(not isinstance(index, int) or not 0 <= index < len(times) for index in indices):
                raise ValueError(f"Invalid snapshot indices: {indices}")
            for index in indices:
                time = times[index]
                velocity = f["t1_fields/velocity"][0, index]
                pressure = f["t0_fields/pressure"][0, index]
                buoyancy = f["t0_fields/buoyancy"][0, index]
                coords.append(np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, time))))
                fields.append(np.column_stack((velocity.reshape(-1, 2), pressure.ravel(), buoyancy.ravel())))
                # RBC has no eddy viscosity; Simulation currently requires this array.
                nut.append(np.zeros(xx.size, dtype=np.float32))

                # Physical walls are at y=0 and y=1, not the outer collocation nodes.
                points = {
                    Boundary.BOTTOM: np.column_stack((x, np.zeros_like(x), np.full(x.size, time))),
                    Boundary.TOP: np.column_stack((x, np.ones_like(x), np.full(x.size, time))),
                    Boundary.LEFT: np.column_stack((np.zeros_like(y), y, np.full(y.size, time))),
                    Boundary.RIGHT: np.column_stack((np.full(y.size, 4.0), y, np.full(y.size, time))),
                }
                points = {side: torch.tensor(values, dtype=torch.float32) for side, values in points.items()}
                boundaries.append(create_boundaries(points))

        simulations.append(Simulation(
            axes=("x", "y", "t"), parameters={"Ra": ra, "Pr": pr},
            coords=coords, fields=fields, nut=nut, boundaries=boundaries,
        ))
    return simulations
