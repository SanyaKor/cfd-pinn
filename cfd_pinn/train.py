from collections.abc import Sequence
from time import perf_counter

import torch

from cfd_pinn.physics.boundary_conditions import compute_batched_boundary_loss
from cfd_pinn.physics.physics_system import PhysicsSystem
from cfd_pinn.physics.rbc_equations import prepare_coefficients
from cfd_pinn.pinn import PINN
from cfd_pinn.data.batches import SimulationBatch

def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()

def train(
    network: PINN,
    optimizer: torch.optim.Optimizer,
    *,
    physics: PhysicsSystem,
    batches: Sequence[SimulationBatch],
    epochs: int,
    continuity_weight: float,
    momentum_weight: float,
    temperature_weight: float,
    boundary_weight: float = 1.0,
    completed_epochs=0,
):
    """Train prepared batches with equal simulation and frame weights.

    The optimizer selects Adam-style steps or L-BFGS with repeated closure calls.
    An epoch is one optimizer.step(); L-BFGS may run several internal iterations.
    Batches must be fixed, on the model device, and process rows independently.
    Adam metrics describe weights before the step; L-BFGS metrics describe accepted
    weights after the step (one extra forward evaluation, without weight backward).
    """

    if not batches:
        raise ValueError("At least one batch is required")

    simulation_ids = [sim_id for batch in batches for sim_id in batch.simulation_ids]

    n_simulations = len(simulation_ids)

    if len(set(simulation_ids)) != n_simulations:
        raise ValueError("Simulation IDs must be unique; give repeated copies distinct IDs")

    loss_names = ("data", "physics", "continuity", "momentum", "temperature", "boundary", "total")
    history = {
        "total": [],
        "samples": {
            sim_id: {name: [] for name in loss_names}
            for sim_id in simulation_ids
        }
    }

    physics_weights = dict(continuity=continuity_weight,
                           momentum=momentum_weight,
                           temperature=temperature_weight)

    network.train()
    parameters = tuple(p for p in network.parameters() if p.requires_grad)

    batch_layout = [
        (batch, len(batch.simulation_ids), len(batch.coords),
         len(batch.simulation_ids) / (n_simulations * len(batch.coords)),
         prepare_coefficients(batch.coords))
        for batch in batches
    ]

    def evaluate(backward):
        batch_metrics = []

        for batch, batch_size, n_frames, weight, frame_coefficients in batch_layout:

            n_points = batch.points_per_frame
            metric_sums = batch.targets[0].new_zeros((batch_size, len(loss_names)))

            for frame_index in range(n_frames):

                coords = batch.coords[frame_index].detach()
                targets = batch.targets[frame_index]

                prediction, derivatives = network.forward_with_derivatives(coords)

                residuals = physics.residuals(
                    derivatives, coefficients=frame_coefficients[frame_index])

                data_loss = (prediction - targets).square().reshape(batch_size, -1).mean(dim=1)

                physics_losses = {}

                for name, components in residuals.items():

                    component_losses = [r.square().reshape(batch_size, n_points).mean(dim=1)
                                        for r in components]

                    physics_losses[name] = (component_losses[0] if len(component_losses) == 1
                                            else torch.stack(component_losses).mean(dim=0))

                physics_loss = sum(physics_weights[name] * loss
                                   for name, loss in physics_losses.items())

                total_loss = data_loss + physics_loss
                if backward:
                    (total_loss.mean() * weight).backward(inputs=parameters)

                boundary_loss = torch.zeros_like(data_loss)
                if boundary_weight != 0:
                    boundary_loss = compute_batched_boundary_loss(
                        network,
                        batch.boundaries[frame_index]
                    )

                    if backward:
                        (boundary_weight * boundary_loss.mean() * weight).backward(inputs=parameters)

                # Accumulate all simulations and metrics together, without
                # creating autograd graphs or launching per-scalar operations.
                with torch.no_grad():
                    reported_total = (total_loss + boundary_weight * boundary_loss
                                      if boundary_weight != 0 else total_loss)

                    frame_metrics = torch.stack((
                        data_loss, physics_loss,
                        physics_losses["continuity"], physics_losses["momentum"],
                        physics_losses["temperature"], boundary_loss, reported_total,
                    ), dim=1)

                    metric_sums.add_(frame_metrics)

                # Also release graphs during the post-step metrics evaluation.
                del prediction, derivatives, residuals, data_loss, physics_losses
                del components, component_losses, physics_loss, total_loss, boundary_loss

            batch_metrics.append(metric_sums.div_(n_frames))

        return torch.cat(batch_metrics)

    is_lbfgs = isinstance(optimizer, torch.optim.LBFGS)
    device = next(network.parameters()).device
    synchronize(device)
    training_started = perf_counter()

    for epoch in range(1, epochs + 1):
        closure_calls = 0
        batch_metrics = None

        def closure():
            nonlocal batch_metrics, closure_calls
            closure_calls += 1
            optimizer.zero_grad(set_to_none=True)
            batch_metrics = evaluate(backward=True)
            return batch_metrics[:, -1].mean()

        if is_lbfgs:
            optimizer.step(closure)
            # The last line-search trial is not necessarily the accepted point.
            batch_metrics = evaluate(backward=False)
        else:
            closure()
            optimizer.step()

        epoch_metrics = batch_metrics.cpu().tolist()

        for sim_id, metrics in zip(simulation_ids, epoch_metrics):
            for name, value in zip(loss_names, metrics):
                history["samples"][sim_id][name].append(value)

        epoch_total = sum(row[-1] for row in epoch_metrics) / n_simulations
        history["total"].append(epoch_total)
        epoch_physics = sum(row[1] for row in epoch_metrics) / n_simulations
        epoch_bc = sum(row[-2] for row in epoch_metrics) / n_simulations

        details = f"; L-BFGS closure calls={closure_calls}" if is_lbfgs else ""
        print(
            f"[Epoch {completed_epochs + epoch:04d}] Mean total={epoch_total:.3e}; "
            f"Physics loss={epoch_physics:.3e}; BC loss={epoch_bc:.3e}{details}",
            flush=True,
        )

    # Include completion of the final optimizer step on the accelerator.
    synchronize(device)

    elapsed = perf_counter() - training_started
    history["training_seconds"] = elapsed
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)

    print(
        f"Training time: {hours:02d}:{minutes:02d}:{seconds:02d} ({elapsed:.2f} s)",
        flush=True,
    )

    return history
