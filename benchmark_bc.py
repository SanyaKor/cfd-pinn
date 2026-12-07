"""Benchmark data training with selectable physics and BC, excluding warmup and I/O."""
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
              start_frame=75,
              end_frame=124,
              physics="on",
              bc="both",
              simulations=8,
              batch_size=None):

    copies = simulations
    batch_size = config.SIMULATIONS_PER_BATCH if batch_size is None else batch_size
    if copies < 1 or batch_size < 1:
        raise ValueError('simulations and batch-size must be positive')
    if epochs < 1 or warmup < 1 or repeats < 1:
        raise ValueError('epochs, warmup and repeats must be positive')

    if physics not in ('on', 'off', 'both') or bc not in ('on', 'off', 'both'):
        raise ValueError('physics and bc must be on, off or both')

    configured_physics_weights = [config.CONTINUITY_WEIGHT, config.MOMENTUM_WEIGHT,
                                  config.TEMPERATURE_WEIGHT]
    configured_bc_weight = config.BOUNDARY_WEIGHT

    if any(not math.isfinite(w) or w < 0 for w in [*configured_physics_weights, configured_bc_weight]):
        raise ValueError('Loss weights in config must be finite and nonnegative')
    if physics != 'off' and not any(configured_physics_weights):
        raise ValueError('Physics is enabled but all physics weights in config.py are zero')

    if bc != 'off' and configured_bc_weight == 0:
        raise ValueError('BC is enabled but BOUNDARY_WEIGHT in config.py is zero; set a positive weight or use --bc off')
    if start_frame < 0 or end_frame < start_frame:
        raise ValueError('Require 0 <= start-frame <= end-frame (inclusive)')

    with h5py.File(config.RBC_FILE, 'r') as source:
        times = source['dimensions/time'][:]
    if end_frame >= len(times):
        raise ValueError(f'Requested frames {start_frame}–{end_frame}; '
                         f'available range is 0–{len(times) - 1}')

    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; benchmark will not silently fall back to CPU')

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(config.SEED)
    frames = list(range(start_frame, end_frame + 1))
    frame_count = len(frames)

    simulations = load_rbc_simulations(config.RBC_FILE, snapshot_indices=frames)

    normalizer = Normalizer()
    normalizer.fit('coordinates', torch.cat([v for s in simulations for v in s.coords]), Mode.MIN_MAX)

    if frame_count == 1:
        # A single timestamp has zero span: use neighboring timestamps for scaling
        # only, without loading their fields or adding them to the training set.
        lo, hi = max(0, start_frame - 1), min(len(times) - 1, start_frame + 1)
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

    optimizer = torch.optim.Adam(network.parameters(), lr=config.LEARNING_RATE)
    initial_model = deepcopy(network.state_dict())
    initial_optimizer = deepcopy(optimizer.state_dict())

    def reset():
        network.load_state_dict(initial_model)
        optimizer.load_state_dict(deepcopy(initial_optimizer))
        optimizer.zero_grad(set_to_none=True)

    def modes(value):
        return (False, True) if value == 'both' else (value == 'on',)

    cases = [(f'physics_{"on" if use_physics else "off"}_bc_{"on" if use_bc else "off"}', use_physics, use_bc)
             for use_physics in modes(physics) for use_bc in modes(bc)]
    
    report = dict(frames=frames, frame_count=frame_count, start_frame=start_frame,
                  end_frame=end_frame, physics=physics, bc=bc,
                  derivatives="manual",
                  time_normalization={
                      'min': float(normalizer.parameters['coordinates']['min'][2]),
                      'span': float(normalizer.parameters['coordinates']['span'][2])},
                  epochs_per_measurement=epochs, warmup_epochs=warmup,
                  repeats=repeats, device=str(device), torch_version=str(torch.__version__),
                  gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  model=dict(n_hidden=config.N_HIDDEN, n_hidden_layers=config.N_HIDDEN_LAYERS, activation='tanh'),
                  learning_rate=config.LEARNING_RATE, seed=config.SEED,
                  simulations_per_batch=batch_size,
                  simulation_count=len(simulations),
                  simulation_ids=[sim.id for sim in simulations],
                  physics_weights=configured_physics_weights, boundary_weight=configured_bc_weight,
                  points_per_frame=[b.points_per_frame for b in batches],
                  note='Same initial weights and fresh Adam for each measurement. Warmup updates discarded. '
                       'Training timer includes forward, backward, optimizer, synchronization and epoch logging; '
                       'excludes loading, normalization, warmup and checkpoint I/O. '
                       'All PDE residuals are computed even with physics=off (zero loss weights). '
                       'This measures cost, not BC quality.',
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
        f'  Frames       : {frame_count} ({frames[0]}–{frames[-1]})\n'
        f'  Simulations  : {len(simulations)}\n'
        f'  Batch size   : {batch_size} ({len(batches)} batches)\n'
        f'  Physics / BC : {physics} / {bc}\n'
        f'  Warmup       : {warmup} epochs (excluded)\n'
        f'  Measurement  : {epochs} epochs x {repeats} repeats\n'
        f'  Report       : {output / "report.json"}\n'
        + '=' * 60 + '\n'
        '  For comparable timings, run without other GPU training jobs.\n',
        flush=True,
    )

    for repeat in range(repeats):

        order = cases
        if repeat % 2:
            order = order[::-1]

        for arm, use_physics, use_bc in order:
            weight = configured_bc_weight if use_bc else 0.0
            physics_weights = configured_physics_weights if use_physics else [0., 0., 0.]
            options = dict(batches=batches, physics=physics_system, **dict(zip(
                ('continuity_weight', 'momentum_weight', 'temperature_weight'), physics_weights)))
            reset()
            print(f'{arm}: warmup (excluded)', flush=True)
            train(network, optimizer, epochs=warmup, boundary_weight=weight, **options)
            reset()
            print(f'{arm}: measured {epochs} epochs from identical initial state', flush=True)
            history = train(network, optimizer, epochs=epochs, boundary_weight=weight, **options)
            seconds = history['training_seconds']
            report['measurements'].append(dict(
                repeat=repeat+1, arm=arm, physics_enabled=use_physics,
                physics_weights=physics_weights, boundary_weight=weight, training_seconds=seconds,
                seconds_per_epoch=seconds/epochs,
                last_losses={str(sid): {k: v[-1] for k, v in losses.items()}
                             for sid, losses in history['samples'].items()}))
            save()

    timings = {arm: median(m['seconds_per_epoch'] for m in report['measurements'] if m['arm']==arm)
               for arm, _, _ in cases}
    
    comparisons = {}

    for component in ('physics', 'bc'):
        for arm, use_physics, use_bc in cases:
            if (component == 'physics' and use_physics) or (component == 'bc' and use_bc):
                baseline = arm.replace(f'{component}_on', f'{component}_off')
                if baseline in timings:
                    off, on = timings[baseline], timings[arm]
                    comparisons[f'{baseline} -> {arm}'] = dict(
                        slowdown_factor=on/off, overhead_percent=100*(on/off-1),
                        extra_seconds_per_epoch=on-off)

    report['summary'] = dict(seconds_per_epoch=timings, comparisons=comparisons)
    save()

    print(json.dumps(report['summary'], indent=2), flush=True)
    print(f'Saved: {output / "report.json"}', flush=True)

    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--end-frame', type=int, default=124, help='Last frame index, inclusive')
    parser.add_argument('--physics', choices=('on', 'off', 'both'), default='on')
    parser.add_argument('--no-physics', dest='physics', action='store_const', const='off')
    parser.add_argument('--bc', choices=('on', 'off', 'both'), default='both')
    parser.add_argument('--no-bc', dest='bc', action='store_const', const='off')
    parser.add_argument('--start-frame', type=int, default=75, help='First frame index (zero-based)')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=1, help='Use 2 to also measure in reverse arm order')
    parser.add_argument('--simulations', type=int, default=8, help='Copies of the trajectory loaded once')
    parser.add_argument('--batch-size', type=int, default=None, help='Simulations per batch; defaults to config')
    parser.add_argument('--device', choices=('cuda', 'cpu', 'mps'), default='cuda')
    parser.add_argument('--output', type=Path, default=config.ROOT / 'outputs' /
                        datetime.now().strftime('bc_benchmark_%Y%m%d_%H%M%S_%f'))

    args = parser.parse_args()
    benchmark(args.output, epochs=args.epochs, warmup=args.warmup,
              repeats=args.repeats, device=args.device,
              start_frame=args.start_frame, end_frame=args.end_frame,
              physics=args.physics, bc=args.bc,
              simulations=args.simulations, batch_size=args.batch_size)
