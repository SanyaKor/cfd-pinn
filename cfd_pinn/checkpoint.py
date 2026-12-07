from pathlib import Path

import torch

def load_checkpoint(checkpoint_path, *, simulations, snapshot_indices):
    """Load a compatible Adam checkpoint, or return None for a fresh run."""
    if checkpoint_path is None:
        return None
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if saved["training_cases"] != [sim.parameters for sim in simulations]:
        raise ValueError("Checkpoint uses different training cases")
    if saved.get("snapshot_indices") != snapshot_indices:
        raise ValueError("Checkpoint uses different snapshots")
    if saved.get("training_config", {}).get("optimizer", "Adam") != "Adam":
        raise ValueError("Resume requires an Adam checkpoint")
    return saved


def save_checkpoint(checkpoint_path, *, network, optimizer, normalizer,
                    history, simulations, config, completed_epochs):
    """Save training state and metadata, replacing the destination after writing."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")

    torch.save(
        {
            "model": network.state_dict(),
            "optimizer": optimizer.state_dict(),
            "normalizer": normalizer.parameters,
            "history": history,
            "model_config": {
                "n_input": 5,
                "n_output": 4,
                "n_hidden": config.N_HIDDEN,
                "n_hidden_layers": config.N_HIDDEN_LAYERS,
            },
            "training_config": {
                "optimizer": "Adam",
                "derivatives": "manual",
                "compile_physics": getattr(config, "COMPILE_PHYSICS", False),
                "seed": getattr(config, "SEED", None),
                "resume_from": str(config.RESUME_CHECKPOINT) if config.RESUME_CHECKPOINT else None,
                "temperature_weight": config.TEMPERATURE_WEIGHT,
                "epochs": config.EPOCHS,
                "learning_rate": config.LEARNING_RATE,
                "simulations_per_batch": config.SIMULATIONS_PER_BATCH,
                "continuity_weight": config.CONTINUITY_WEIGHT,
                "momentum_weight": config.MOMENTUM_WEIGHT,
                "boundary_weight": config.BOUNDARY_WEIGHT,
            },
            "training_cases": [sim.parameters for sim in simulations],
            "snapshot_indices": config.SNAPSHOT_INDICES,
            "epochs": completed_epochs,
            "simulation_parameters": {
                sim.id: sim.parameters
                for sim in simulations
            },
        },
        temporary_path
    )
    temporary_path.replace(checkpoint_path)

    print(f"Saved checkpoint: {checkpoint_path}")
