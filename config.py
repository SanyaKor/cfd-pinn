from pathlib import Path

ROOT = Path(__file__).resolve().parent
RBC_FILE = ROOT / "samples" / "rbc" / "train" / "rayleigh_benard_Rayleigh_1e6_Prandtl_1.hdf5"
SNAPSHOT_INDICES = list(range(95, 106))

N_HIDDEN = 64
N_HIDDEN_LAYERS = 3
EPOCHS = 1000  # Additional epochs for this run.
LEARNING_RATE = 1e-3
SIMULATIONS_PER_BATCH = 8
USE_JVP = True  # Autograd for first derivatives; nested JVP for higher orders.

CONTINUITY_WEIGHT = 0.001
MOMENTUM_WEIGHT = 0.002
TEMPERATURE_WEIGHT = 0.001
BOUNDARY_WEIGHT = 0.0  # Keep BC disabled in both arms to isolate the PDE loss.

CHECKPOINT_PATH = ROOT / "outputs" / "rbc_width64_jvp_physics_from_scratch_1000.pt"
CHECKPOINT_INTERVAL = 500  # Epochs between saves; None saves only at the end.
RESUME_CHECKPOINT = None

SEED = 40
