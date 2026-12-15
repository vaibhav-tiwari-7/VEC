import os
import json
from typing import Dict, List

import numpy as np

from train_model import create_environment
from ddpg_model.ddpg import DDPG
from reporting import VECReporter


def load_model(model_path: str) -> tuple[DDPG, Dict]:
    """
    Load the trained DDPG model and environment parameters.
    """

    with open(
        os.path.join(model_path, "env_params.json"),
        "r"
    ) as f:
        env_params = json.load(f)

    model = DDPG(
        state_dim=env_params["state_dim"],
        action_dim=env_params["action_dim"]
    )

    model.load(
        os.path.join(
            model_path,
            "ddpg_best.pth"
        )
    )

    return model, env_params


def get_offload_ratios(
    action: np.ndarray,
    vehicle_id: int,
    num_services: int
) -> List[float]:
    """
    Extract Local, Edge and Cloud offloading ratios.
    """

    start_idx = (
        num_services
        + (vehicle_id * num_services)
    )

    end_idx = start_idx + num_services

    oV = action[start_idx:end_idx]

    oE = action[-num_services:]

    edge_ratio = oV * (1.0 - oE)

    cloud_ratio = oV * oE

    local_ratio = 1.0 - oV

    return [
        float(local_ratio.mean()),
        float(edge_ratio.mean()),
        float(cloud_ratio.mean())
    ]


def print_task_details(
    task_id: int,
    vehicle_id: int,
    size: float,
    delay: float,
    energy: float,
    offload_ratios: List[float]
):
    """
    Print task execution information.
    """

    print("\n" + "=" * 50)

    print(
        f"Task {task_id:3d} | "
        f"Vehicle {vehicle_id:2d}"
    )

    print("-" * 50)

    print(
        f"Task Size:          {size:6.2f} MB"
    )

    print(
        f"Processing Time:    {delay:6.3f} s"
    )

    print(
        f"Energy Used:        {energy:6.3f} J"
    )

    print("\nOffloading Distribution:")

    print(
        f"   Local Execution: {offload_ratios[0]:6.2%}"
    )

    print(
        f"   Edge Execution:  {offload_ratios[1]:6.2%}"
    )

    print(
        f"   Cloud Execution: {offload_ratios[2]:6.2%}"
    )

    print("=" * 50)


def main():

    # -----------------------------------------------------
    # DEMO CONFIGURATION
    # -----------------------------------------------------

    # Keep 10 vehicles because the trained DDPG model
    # was created for this vehicle configuration.
    num_vehicles = 10

    # Small workload for fast demonstration.
    # 10 vehicles x 5 tasks = 50 total tasks.
    task_ranges = [5]

    # Only compare the two approaches required for
    # the current demonstration.
    approaches = [
        "ddpg",
        "random"
    ]

    print("\n")
    print("=" * 60)
    print("VEC-OPTIMIZER - CONTROLLED DEMONSTRATION")
    print("=" * 60)

    print(
        f"Number of Vehicles : {num_vehicles}"
    )

    print(
        f"Tasks per Vehicle   : {task_ranges[0]}"
    )

    print(
        f"Total Tasks/Model   : "
        f"{num_vehicles * task_ranges[0]}"
    )

    print(
        f"Models Tested       : "
        f"{', '.join(approaches).upper()}"
    )

    print("=" * 60)

    # -----------------------------------------------------
    # RUN SIMULATIONS
    # -----------------------------------------------------

    for tpv in task_ranges:

        print(
            f"\nTesting with "
            f"{tpv} tasks per vehicle"
        )

        print("-" * 50)

        for approach in approaches:

            print(
                f"\nRunning "
                f"{approach.upper()} model..."
            )

            run_simulation(
                approach,
                num_vehicles,
                tpv
            )


def run_simulation(
    approach: str,
    num_vehicles: int,
    tpv: int
):
    """
    Run one controlled simulation.
    """

    # -----------------------------------------------------
    # CREATE ENVIRONMENT
    # -----------------------------------------------------

    env = create_environment(
        num_vehicles=num_vehicles,
        tasks_per_vehicle=tpv,
        task_size_min_mb=10.0,
        task_size_max_mb=40.0
    )

    # -----------------------------------------------------
    # SELECT MODEL
    # -----------------------------------------------------

    if approach == "ddpg":

        try:

            model, _ = load_model(
                "results"
            )

            def select_action(state):

                return model.select_action(
                    state,
                    add_noise=False
                )

        except Exception as e:

            print(
                f"DDPG model could not be loaded: {e}"
            )

            return

    elif approach == "random":

        def select_action(state):

            return np.random.rand(
                env.action_space.shape[0]
            ).astype(
                np.float32
            )

    else:

        raise ValueError(
            f"Unsupported approach: {approach}"
        )

    # -----------------------------------------------------
    # INITIALIZE METRICS
    # -----------------------------------------------------

    total_delay = 0.0
    total_energy = 0.0
    num_tasks = 0

    task_id = 0

    cache_hits = 0
    cache_misses = 0

    local_execs = 0
    edge_execs = 0
    cloud_execs = 0

    server_utils = [
        0.0
        for _ in range(
            env.num_edge_servers
        )
    ]

    # -----------------------------------------------------
    # REPORTER
    # -----------------------------------------------------

    reporter = VECReporter(
        approach=approach,
        scenario={
            "tasks_per_vehicle": tpv,
            "num_vehicles": num_vehicles,
            "num_edge_servers": env.num_edge_servers,
            "task_size_range_mb": [
                10.0,
                40.0
            ]
        }
    )

    # -----------------------------------------------------
    # RESET ENVIRONMENT
    # -----------------------------------------------------

    state, _ = env.reset()

    print("\n")
    print(
        f"Starting {approach.upper()} simulation"
    )

    print("-" * 50)

    # -----------------------------------------------------
    # SIMULATION
    # -----------------------------------------------------

    try:

        while True:

            action = select_action(
                state
            )

            next_state, reward, done, _, info = env.step(
                action
            )

            # ---------------------------------------------
            # COLLECT GLOBAL METRICS
            # ---------------------------------------------

            total_delay += info.get(
                "total_delay",
                0.0
            )

            total_energy += info.get(
                "total_energy",
                0.0
            )

            num_tasks += info.get(
                "num_tasks",
                0
            )

            cache_hits += info.get(
                "edge_cache_hits",
                0
            )

            cache_misses += info.get(
                "edge_cache_misses",
                0
            )

            local_execs += info.get(
                "local_executions",
                0
            )

            edge_execs += info.get(
                "edge_executions",
                0
            )

            cloud_execs += info.get(
                "cloud_executions",
                0
            )

            # ---------------------------------------------
            # SERVER METRICS
            # ---------------------------------------------

            server_utilization = info.get(
                "server_utilization",
                []
            )

            bandwidth_usage = info.get(
                "bandwidth_usage",
                []
            )

            for i, util in enumerate(
                server_utilization
            ):

                if i < len(server_utils):

                    server_utils[i] = max(
                        server_utils[i],
                        util
                    )

                    bandwidth = (
                        bandwidth_usage[i]
                        if i < len(bandwidth_usage)
                        else 0.0
                    )

                    reporter.update_server_utilization(
                        i,
                        util,
                        bandwidth
                    )

            # ---------------------------------------------
            # CACHE METRICS
            # ---------------------------------------------

            reporter.update_cache_metrics(
                info.get(
                    "edge_cache_hits",
                    0
                ),
                info.get(
                    "edge_cache_misses",
                    0
                )
            )

            # ---------------------------------------------
            # TASK DETAILS
            # ---------------------------------------------

            tasks = info.get(
                "tasks",
                []
            )

            if tasks:

                for task in tasks:

                    task_id += 1

                    vehicle_id = task.get(
                        "vehicle_id",
                        0
                    )

                    ratios = task.get(
                        "ratios",
                        {}
                    )

                    offload_ratios = [
                        float(
                            ratios.get(
                                "local",
                                0.0
                            )
                        ),
                        float(
                            ratios.get(
                                "edge",
                                0.0
                            )
                        ),
                        float(
                            ratios.get(
                                "cloud",
                                0.0
                            )
                        )
                    ]

                    size = float(
                        task.get(
                            "size_mb",
                            0.0
                        )
                    )

                    delay = float(
                        task.get(
                            "delay_s",
                            0.0
                        )
                    )

                    energy = float(
                        task.get(
                            "energy_j",
                            0.0
                        )
                    )

                    print_task_details(
                        task_id,
                        vehicle_id,
                        size,
                        delay,
                        energy,
                        offload_ratios
                    )

                    reporter.add_task(
                        task_id,
                        vehicle_id,
                        size,
                        delay,
                        energy,
                        offload_ratios
                    )

            # ---------------------------------------------
            # STOP CONDITION
            # ---------------------------------------------

            if done:

                break

            state = next_state

    except KeyboardInterrupt:

        print(
            "\nSimulation interrupted by user."
        )

    finally:

        # -------------------------------------------------
        # ALWAYS GENERATE REPORT
        # -------------------------------------------------

        print(
            "\nGenerating performance reports..."
        )

        try:

            reporter.generate_graphs()

        except Exception as e:

            print(
                f"Graph generation warning: {e}"
            )

        try:

            reporter.generate_report()

        except Exception as e:

            print(
                f"Report generation failed: {e}"
            )

        print(
            "\nReport saved to:"
        )

        print(
            reporter.report_dir
        )

        print(
            "\nSimulation finished:"
        )

        print(
            f"{approach.upper()} | "
            f"{tpv} tasks/vehicle | "
            f"{num_tasks} tasks processed"
        )

        print("-" * 50)


if __name__ == "__main__":
    main() 