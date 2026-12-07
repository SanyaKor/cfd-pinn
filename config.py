from pathlib import Path

ROOT = Path(__file__).resolve().parent
RBC_FILE = ROOT / "samples" / "rbc" / "train" / "rayleigh_benard_Rayleigh_1e6_Prandtl_1.hdf5"
SNAPSHOT_INDICES = list(range(50, 150))

N_HIDDEN = 64
N_HIDDEN_LAYERS = 3
EPOCHS = 20000  # Additional epochs: resume at 20000 and finish at 40000.
LEARNING_RATE = 1e-3
SIMULATIONS_PER_BATCH = 1
COMPILE_PHYSICS = True

CONTINUITY_WEIGHT = 0.001
MOMENTUM_WEIGHT = 0.002
TEMPERATURE_WEIGHT = 0.001
BOUNDARY_WEIGHT = 0.1

CHECKPOINT_PATH = ROOT / "outputs" / "rbc_resume_20000_to_40000" / "physics.pt"
CHECKPOINT_INTERVAL = 2500  # Epochs between saves; None saves only at the end.
RESUME_CHECKPOINT = ROOT / "outputs" / "physics_20000.pt"

SEED = 40
