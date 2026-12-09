import jax

jax.config.update("jax_enable_x64", True)

import time
from dataclasses import replace

from diffrax import SaveAt
from jax import numpy as jnp

from adaptive_snn.simulation_configs.pendulum import (
    PendulumParams,
    build_pendulum_config,
    make_training_save_fn,
)
from adaptive_snn.utils.results import save_results
from adaptive_snn.utils.runner import simulate_in_chunks
from scripts.snellius._templates.experiment import load_variant, run_parser


def train(params: PendulumParams, settings, output_file: str):
    """Train params for every seed in settings.seeds, in one batch. Results are saved per seed and chunk to
    <output_file>_seed_<seed>_chunk_<chunk>.npz, with an info file that records the params (see results.find_runs)."""
    save_fn = make_training_save_fn(params)
    configs, base_files = [], []
    for seed in settings.seeds:
        cfg = build_pendulum_config(
            replace(params, seed=seed), t1=settings.chunk_times[-1]
        )
        cfg.settings = settings
        configs.append(cfg)
        base_files.append(f"{output_file}_seed_{seed}")

    def make_save_at(t0, t1):
        return SaveAt(
            ts=jnp.linspace(t0, t1, int(settings.saves_per_second * (t1 - t0))),
            fn=save_fn,
        )

    start_time = time.time()
    n_chunks = len(settings.chunk_times) - 1
    print(
        f"Starting simulation with {len(configs)} parallel runs in {n_chunks} chunks."
    )
    start_chunk = time.time()
    for chunk, sol in simulate_in_chunks(configs, settings.chunk_times, make_save_at):
        for cfg, base_file in zip(configs, base_files):
            cfg.save_file = f"{base_file}_chunk_{chunk}"
        save_results(configs, sol, final_state=True)
        print(
            f"Simulation ({chunk + 1}/{n_chunks}) took {time.time() - start_chunk:.2f} seconds."
        )
        start_chunk = time.time()

    print(f"Total simulation time: {time.time() - start_time:.2f} seconds.")


def main():
    """Train the pendulum network of one variant of an experiment, for all seeds of its settings in one batch.

    Used by pendulum_main and its ablations: python -m scripts.snellius.pendulum_main.run --experiment <module>
    --variant <name>. The settings must have seeds, chunk_times and saves_per_second (see pendulum_main/experiment.py).
    """
    print(f"Jax is using device: {jax.devices()[0]}")
    parser = run_parser("Train the pendulum network of one variant of an experiment")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke test: 100 neurons, 2 seeds, two chunks of 0.4 s",
    )
    args = parser.parse_args()
    _, params, settings = load_variant(args)
    if args.smoke:
        params = replace(params, N_neurons=100)
        settings = replace(
            settings, seeds=settings.seeds[:2], chunk_times=(0.0, 0.4, 0.8)
        )
    train(params, settings, args.output_file)


if __name__ == "__main__":
    main()
