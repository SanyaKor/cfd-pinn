"""Benchmark Adam or L-BFGS with selectable physics and BC, excluding warmup and I/O."""
import argparse
from copy import copy, deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import median

import torch
import h5py

import config
from cfd_pinn.data.loader import load_rbc_simulations
from cfd_pinn.data.batches import prepare_batches
from cfd_pinn.normalizer import Normalizer, Mode
from cfd_pinn.pinn import PINN
from cfd_pinn.physics.incompressible_les import IncompressibleLESRBC
from cfd_pinn.train import train


def benchmark(output, *,
              epochs=20,
              warmup=10,
              repeats=1,
              device='cuda',
              physics="on",
              bc="on",
              simulations=8,
              batch_size=None,
              optimizer='adam'):

    optimizer_name = 'lbfgs' if optimizer == 'bfgs' else optimizer
    if optimizer_name not in ('adam', 'lbfgs'):
        raise ValueError('optimizer must be adam or lbfgs (alias bfgs)')

    copies = simulations
    batch_size = config.SIMULATIONS_PER_BATCH if batch_size is None else batch_size
    if copies < 1 or batch_size < 1:
        raise ValueError('simulations and batch-size must be positive')
    if epochs < 1 or warmup < 1 or repeats < 1:
        raise ValueError('epochs, warmup and repeats must be positive')

    if physics not in ('on', 'off') or bc not in ('on', 'off'):
        raise ValueError('physics and bc must be on or off')

    configured_physics_weights = [config.CONTINUITY_WEIGHT, config.MOMENTUM_WEIGHT,
                                  config.TEMPERATURE_WEIGHT]
    configured_bc_weight = config.BOUNDARY_WEIGHT

    if any(not math.isfinite(w) or w < 0 for w in [*configured_physics_weights, configured_bc_weight]):
        raise ValueError('Loss weights in config must be finite and nonnegative')
    if physics != 'off' and not any(configured_physics_weights):
        raise ValueError('Physics is enabled but all physics weights in config.py are zero')

    if bc != 'off' and configured_bc_weight == 0:
        raise ValueError('BC is enabled but BOUNDARY_WEIGHT in config.py is zero; set a positive weight or use --bc off')
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; benchmark will not silently fall back to CPU')

    torch.manual_seed(config.SEED)
    frames = list(config.SNAPSHOT_INDICES)
    frame_count = len(frames)
    simulations = load_rbc_simulations(config.RBC_FILE, snapshot_indices=frames)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    normalizer = Normalizer()
    normalizer.fit('coordinates', torch.cat([v for s in simulations for v in s.coords]), Mode.MIN_MAX)

    if frame_count == 1:
        # A single timestamp has zero span: use neighboring timestamps for scaling
        # only, without loading their fields or adding them to the training set.
        with h5py.File(config.RBC_FILE, 'r') as source:
            times = source['dimensions/time'][:]
        lo, hi = max(0, frames[0] - 1), min(len(times) - 1, frames[0] + 1)
        span = float(times[hi] - times[lo])

        if span <= 0:
            raise ValueError('Single-frame benchmark requires distinct neighboring timestamps')

        normalizer.parameters['coordinates']['min'][2] = float(times[lo])
        normalizer.parameters['coordinates']['span'][2] = span

    normalizer.fit('fields', torch.cat([v for s in simulations for v in s.fields]), Mode.MAX_ABS)

    for sim in simulations:
        sim.fields_normalized = [normalizer.transform('fields', v) for v in sim.fields]

    # Share loaded tensors, but give each copy its own identity for metrics.
    simulations = [copy(sim) for _ in range(copies) for sim in simulations]
    for simulation_id, sim in enumerate(simulations, start=1):
        sim.id = simulation_id
    batches = prepare_batches(simulations, batch_size)
    for batch in batches:
        batch.to(device)

    normalizer.to(device)

    #torch.set_float32_matmul_precision("high")

    network = PINN(n_input=5, n_output=4, n_hidden=config.N_HIDDEN, n_hidden_layers=config.N_HIDDEN_LAYERS,
                   normalizer=normalizer).to(device)

    network.forward_with_derivatives = torch.compile(
        network.forward_with_derivatives
    )


    physics_system = IncompressibleLESRBC()

    if optimizer_name == 'lbfgs':
        optimizer = torch.optim.LBFGS(network.parameters(), line_search_fn='strong_wolfe')
    else:
        optimizer = torch.optim.Adam(network.parameters(), lr=config.LEARNING_RATE)
    optimizer_options = {k: v for k, v in optimizer.param_groups[0].items() if k != 'params'}
    learning_rate = optimizer.param_groups[0]['lr']
    initial_model = deepcopy(network.state_dict())
    initial_optimizer = deepcopy(optimizer.state_dict())

    def reset():
        network.load_state_dict(initial_model)
        optimizer.load_state_dict(deepcopy(initial_optimizer))
        optimizer.zero_grad(set_to_none=True)

    use_physics, use_bc = physics == 'on', bc == 'on'
    arm = f'physics_{physics}_bc_{bc}'
    weight = configured_bc_weight if use_bc else 0.0
    physics_weights = configured_physics_weights if use_physics else [0., 0., 0.]
    options = dict(batches=batches, physics=physics_system, **dict(zip(
        ('continuity_weight', 'momentum_weight', 'temperature_weight'), physics_weights)))

    report = dict(frames=frames, frame_count=frame_count, physics=physics, bc=bc,
                  optimizer=optimizer_name, optimizer_options=optimizer_options,
                  epoch_definition='One optimizer.step; L-BFGS may perform multiple internal iterations.',
                  derivatives="manual",
                  time_normalization={
                      'min': float(normalizer.parameters['coordinates']['min'][2]),
                      'span': float(normalizer.parameters['coordinates']['span'][2])},
                  epochs_per_measurement=epochs, warmup_epochs=warmup,
                  repeats=repeats, device=str(device), torch_version=str(torch.__version__),
                  gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  model=dict(n_hidden=config.N_HIDDEN, n_hidden_layers=config.N_HIDDEN_LAYERS, activation='tanh'),
                  learning_rate=learning_rate, seed=config.SEED,
                  simulations_per_batch=batch_size,
                  simulation_count=len(simulations),
                  simulation_ids=[sim.id for sim in simulations],
                  physics_weights=configured_physics_weights, boundary_weight=configured_bc_weight,
                  points_per_frame=[b.points_per_frame for b in batches],
                  note='Same initial weights and fresh optimizer state for each measurement. Warmup updates discarded. '
                       'Training timer includes forward, backward, optimizer, synchronization and epoch logging; '
                       'excludes loading, normalization, warmup and checkpoint I/O. '
                       'All PDE residuals are computed even with physics=off (zero loss weights). '
                       'L-BFGS includes repeated closures and one post-step metrics evaluation per step. '
                       'This starts from random weights, not config.RESUME_CHECKPOINT, and measures cost, not BC quality.',
                  measurements=[])

    def save():
        temporary = output / 'report.json.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(output / 'report.json')

    save()

    device_label = f'{device} ({report["gpu_name"]})' if report['gpu_name'] else str(device)
    print(
        '\n' + '=' * 60 + '\n'
        '  TRAINING BENCHMARK\n'
        + '-' * 60 + '\n'
        f'  Device       : {device_label}\n'
        f'  Optimizer    : {optimizer_name.upper()} (lr={learning_rate:g})\n'
        f'  Frames       : {frame_count} from config.SNAPSHOT_INDICES\n'
        f'  Simulations  : {len(simulations)}\n'
        f'  Batch size   : {batch_size} ({len(batches)} batches)\n'
        f'  Physics / BC : {physics} / {bc}\n'
        f'  Warmup       : {warmup} optimizer steps (excluded)\n'
        f'  Measurement  : {epochs} optimizer steps x {repeats} repeats\n'
        f'  Report       : {output / "report.json"}\n'
        + '=' * 60 + '\n'
        '  For comparable timings, run without other GPU training jobs.\n',
        flush=True,
    )
    for repeat in range(repeats):
        reset()
        print(f'{arm}: warmup (excluded)', flush=True)
        train(network, optimizer, epochs=warmup, boundary_weight=weight, **options)
        reset()
        print(f'{arm}: measured {epochs} optimizer steps from identical initial state', flush=True)
        history = train(network, optimizer, epochs=epochs, boundary_weight=weight, **options)
        seconds = history['training_seconds']
        closure_evaluations = (optimizer.state[next(network.parameters())].get('func_evals', 0)
                               if optimizer_name == 'lbfgs' else epochs)
        report['measurements'].append(dict(
            repeat=repeat+1, arm=arm, physics_enabled=use_physics,
            physics_weights=physics_weights, boundary_weight=weight, training_seconds=seconds,
            seconds_per_epoch=seconds/epochs,
            closure_evaluations=closure_evaluations,
            post_step_metric_evaluations=epochs if optimizer_name == 'lbfgs' else 0,
            last_losses={str(sid): {k: v[-1] for k, v in losses.items()}
                         for sid, losses in history['samples'].items()}))
        save()

    seconds_per_epoch = median(m['seconds_per_epoch'] for m in report['measurements'])
    report['summary'] = dict(seconds_per_epoch={arm: seconds_per_epoch})
    save()

    print(json.dumps(report['summary'], indent=2), flush=True)
    print(f'Saved: {output / "report.json"}', flush=True)

    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=20, help='Measured optimizer steps (outer steps for L-BFGS)')
    parser.add_argument('--optimizer', choices=('adam', 'lbfgs', 'bfgs'), default='adam')
    parser.add_argument('--physics', choices=('on', 'off'), default='on')
    parser.add_argument('--no-physics', dest='physics', action='store_const', const='off')
    parser.add_argument('--bc', choices=('on', 'off'), default='on')
    parser.add_argument('--no-bc', dest='bc', action='store_const', const='off')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=1, help='Independent measurements from identical initial state')
    parser.add_argument('--simulations', type=int, default=8, help='Copies of the trajectory loaded once')
    parser.add_argument('--batch-size', type=int, default=None, help='Simulations per batch; defaults to config')
    parser.add_argument('--device', choices=('cuda', 'cpu', 'mps'), default='cuda')
    parser.add_argument('--output', type=Path, default=config.ROOT / 'outputs' /
                        datetime.now().strftime('benchmark_%Y%m%d_%H%M%S_%f'))

    args = parser.parse_args()
    benchmark(args.output, epochs=args.epochs, warmup=args.warmup,
              repeats=args.repeats, device=args.device,
              physics=args.physics, bc=args.bc,
              simulations=args.simulations, batch_size=args.batch_size,
              optimizer=args.optimizer)
