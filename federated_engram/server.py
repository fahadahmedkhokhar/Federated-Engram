"""Flower coordinator for secure slot-wise weighted aggregation."""

from dataclasses import asdict

import numpy as np
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import LegacyContext, ServerApp, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.server.workflow import DefaultWorkflow, SecAggPlusWorkflow

from .checkpoints import save_shared
from .config import Environment, MemoryConfig, run_directory, site_config
from .transport import ServerOptimizer, UpdateGate


class SlotStrategy(FedAvg):
    def __init__(self, config, spec, gate, checkpoint):
        self.spec, self.gate, self.checkpoint = spec, gate, checkpoint
        # Clinical tabular runs keep every round for validation-only model selection.
        self.adni = config.get("dataset-kind", "speech") in {"adni", "nacc"}
        self.table = np.zeros(spec.shape, dtype=np.float32)
        self.optimizer = ServerOptimizer.from_run(config, gate, spec.shape)
        # Record every site's backbone so evaluation can rebuild heterogeneous clients.
        self.sites = [asdict(site_config(config, site)) for site in range(config["min-available"])]
        minimum = config["min-fit"]
        if minimum < 3 or config["min-available"] < minimum or not 0 < config["fraction-fit"] <= 1:
            raise ValueError("Secure rounds require at least three sampled clients")
        super().__init__(
            fraction_fit=config["fraction-fit"],
            min_fit_clients=minimum,
            min_available_clients=config["min-available"],
            fraction_evaluate=0.0,
            initial_parameters=ndarrays_to_parameters([self.table]),
            on_fit_config_fn=lambda round_number: {"server-round": round_number},
        )

    def configure_fit(self, server_round, parameters, client_manager):
        # In the exact-weight mode, keep the worst-case quantization error
        # below half of the smallest nonzero weight and avoid modular wrap.
        available = client_manager.num_available()
        sampled, _ = self.num_fit_clients(available)
        clipping = self.gate.clipping_range(4 * self.spec.rows)
        if sampled >= 1024 or (
            not self.gate.noise_multiplier
            and sampled * 2 * clipping / 2**22 >= 0.5 / self.gate.max_examples
        ):
            raise ValueError("Cohort exceeds this SecAgg+ quantization configuration")
        return super().configure_fit(server_round, parameters, client_manager)

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}
        # SecAgg+ gives every FitRes the same decoded aggregate.
        aggregate, = parameters_to_ndarrays(results[0][1].parameters)
        self.table = self.optimizer.merge(self.table, aggregate * len(results))
        save_shared(self.checkpoint, self.spec, self.table, server_round, self.sites)
        if self.adni:
            save_shared(self.checkpoint.parent / f"round-{server_round:02d}" / "shared.npz",
                        self.spec, self.table, server_round, self.sites)
        return ndarrays_to_parameters([self.table]), {}


class CohortWorkflow(SecAggPlusWorkflow):
    def unmask_stage(self, grid, context, state):
        if len(state.active_node_ids) < 3:
            return False
        return super().unmask_stage(grid, context, state)


app = ServerApp()


@app.main()
def main(grid, context):
    config = context.run_config
    if config["rounds"] < 1:
        raise ValueError("At least one federation round is required")
    spec = MemoryConfig.from_run(config)
    gate = UpdateGate.from_run(config)
    directory = run_directory(Environment.load(), config["run-name"])
    checkpoint = directory / "shared.npz"
    # A fresh run avoids pairing a new global table with old private weights.
    directory.mkdir(parents=True, exist_ok=False)
    strategy = SlotStrategy(config, spec, gate, checkpoint)
    legacy = LegacyContext(context, config=ServerConfig(num_rounds=config["rounds"]), strategy=strategy)
    workflow = CohortWorkflow(
        num_shares=1.0, reconstruction_threshold=0.67, max_weight=1.0,
        clipping_range=gate.clipping_range(4 * spec.rows), timeout=1800,
    )
    DefaultWorkflow(fit_workflow=workflow)(grid, legacy)
    if not checkpoint.exists():
        raise RuntimeError("No secure round completed")
