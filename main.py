from pathlib import Path

import torch
from cfd_pinn.normalizer import Normalizer, Mode
from cfd_pinn.pinn import PINN
from cfd_pinn.train import train
from cfd_pinn.checkpoint import load_checkpoint, save_checkpoint

from cfd_pinn.physics.incompressible_les import IncompressibleLESRBC
import config
from cfd_pinn.data.loader import load_rbc_simulations
from cfd_pinn.data.batches import prepare_batches


def run(config=config):
    interval = getattr(config, "CHECKPOINT_INTERVAL", None)
    if interval is not None and (isinstance(interval, bool) or not isinstance(interval, int) or interval < 1):
        raise ValueError("CHECKPOINT_INTERVAL must be a positive integer or None")
    if config.EPOCHS < 0:
        raise ValueError("EPOCHS must be nonnegative")
    torch.manual_seed(config.SEED)

    simulations = load_rbc_simulations(config.RBC_FILE, snapshot_indices=config.SNAPSHOT_INDICES)
    normalizer = Normalizer()

    saved = load_checkpoint(
        config.RESUME_CHECKPOINT,
        simulations=simulations,
        snapshot_indices=config.SNAPSHOT_INDICES
    )

    if saved is not None:
        normalizer.parameters = saved["normalizer"]
        # IDs are allocated per process; preserve checkpoint history keys on resume.
        for sim, saved_id in zip(simulations, saved["history"]["samples"]):
            sim.id = saved_id
    else:
        normalizer.fit(
            "coordinates",
            torch.cat([coords for sim in simulations for coords in sim.coords]),
            Mode.MIN_MAX
        )
        normalizer.fit(
            "fields",
            torch.cat([fields for sim in simulations for fields in sim.fields]),
            Mode.MAX_ABS
        )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")


    print(f"Device: {device}")

    for sim in simulations:
        sim.fields_normalized = [normalizer.transform("fields", fields) for fields in sim.fields]

    batches = prepare_batches(simulations, config.SIMULATIONS_PER_BATCH)

    normalizer.to(device)
    for batch in batches:
        batch.to(device)

    physics = IncompressibleLESRBC()
    network = PINN(
        n_input=5,
        n_output=4,
        n_hidden=config.N_HIDDEN,
        n_hidden_layers=config.N_HIDDEN_LAYERS,
        normalizer=normalizer,
    ).to(device)


    optimizer = torch.optim.Adam(network.parameters(), lr=config.LEARNING_RATE)

    previous_epochs = 0
    if saved is not None:
        network.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = config.LEARNING_RATE
        previous_epochs = saved.get("total_epochs", saved["epochs"])
        print(f"Resumed after {previous_epochs} epochs; running {config.EPOCHS} more")

    if getattr(config, "COMPILE_PHYSICS", False):
        network.forward_with_derivatives = torch.compile(network.forward_with_derivatives)
        print("Compiled physics forward; BC uses eager forward and CacheGrad")

    print(f"Frames: {len(config.SNAPSHOT_INDICES)}; epochs: {config.EPOCHS}; "
          f"checkpoint interval: {interval}; BC weight: {config.BOUNDARY_WEIGHT}")
    print(f"Checkpoint destination: {config.CHECKPOINT_PATH}")

    history = saved["history"] if saved is not None else None
    completed = previous_epochs
    target = previous_epochs + config.EPOCHS
    # Run at least once for EPOCHS=0 to retain initial-checkpoint support.
    while True:
        steps = target - completed
        if interval is not None:
            steps = min(steps, interval - completed % interval)
        segment = train(
            network=network,
            optimizer=optimizer,
            physics=physics,
            batches=batches,
            epochs=steps,
            continuity_weight=config.CONTINUITY_WEIGHT,
            momentum_weight=config.MOMENTUM_WEIGHT,
            temperature_weight=config.TEMPERATURE_WEIGHT,
            boundary_weight=config.BOUNDARY_WEIGHT,
            completed_epochs=completed,
        )


        if history is not None:
            segment["total"] = history["total"] + segment["total"]
            for sim_id, metrics in segment["samples"].items():
                for name, values in metrics.items():
                    metrics[name] = history["samples"][sim_id][name] + values
            segment["training_seconds"] += history.get("training_seconds", 0.0)
        history = segment
        completed += steps
        final_path = Path(config.CHECKPOINT_PATH)
        paths = []
        if interval is not None and steps > 0:
            paths.append(final_path.with_name(f"{final_path.stem}_epoch{completed}{final_path.suffix}"))
        if completed == target:
            paths.append(final_path)
        for path in paths:
            save_checkpoint(
                path, network=network, optimizer=optimizer, normalizer=normalizer,
                history=history, simulations=simulations, config=config,
                completed_epochs=completed,
            )
        if completed == target:
            break

    return network, simulations, history


if __name__ == "__main__":
    run()
