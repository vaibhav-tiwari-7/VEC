import os
import json
from datetime import datetime

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


class VECReporter:

    def __init__(
        self,
        output_dir="results",
        approach="ddpg",
        scenario=None
    ):
        """
        Initialize the VEC reporter.

        approach:
            ddpg, a2c, random, fcfs

        scenario:
            Dictionary containing scenario information such as:
            tasks_per_vehicle, num_vehicles, num_edge_servers
        """

        self.output_dir = output_dir
        self.timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        self.approach = str(approach)
        self.scenario = (
            scenario
            if isinstance(scenario, dict)
            else {}
        )

        # Tasks per vehicle
        tpv = self.scenario.get(
            "tasks_per_vehicle"
        )

        tpv_suffix = (
            f"_tpv{tpv}"
            if tpv is not None
            else ""
        )

        # Create report directory
        self.report_dir = os.path.join(
            self.output_dir,
            f"report_{self.timestamp}_"
            f"{self.approach}{tpv_suffix}"
        )

        os.makedirs(
            self.report_dir,
            exist_ok=True
        )

        # Metrics storage
        self.metrics = {
            "tasks": [],
            "delays": [],
            "energy": [],
            "offloading": [],
            "cache": [],
            "server_util": []
        }


    # -----------------------------------------------------
    # TASK RECORD
    # -----------------------------------------------------

    def add_task(
        self,
        task_id,
        vehicle_id,
        size,
        delay,
        energy,
        offload_ratios
    ):
        """
        Add a task execution record.
        """

        try:
            local_ratio = float(
                offload_ratios[0]
            )
        except Exception:
            local_ratio = 0.0

        try:
            edge_ratio = float(
                offload_ratios[1]
            )
        except Exception:
            edge_ratio = 0.0

        try:
            cloud_ratio = float(
                offload_ratios[2]
            )
        except Exception:
            cloud_ratio = 0.0

        self.metrics["tasks"].append({
            "task_id": task_id,
            "vehicle_id": vehicle_id,
            "size": float(size),
            "delay": float(delay),
            "energy": float(energy),
            "local_ratio": local_ratio,
            "edge_ratio": edge_ratio,
            "cloud_ratio": cloud_ratio
        })


    # -----------------------------------------------------
    # SERVER UTILIZATION
    # -----------------------------------------------------

    def update_server_utilization(
        self,
        server_id,
        utilization,
        bandwidth
    ):
        """
        Store edge server utilization
        and bandwidth information.
        """

        self.metrics["server_util"].append({
            "server_id": server_id,
            "utilization": float(
                utilization
            ),
            "bandwidth": float(
                bandwidth
            )
        })


    # -----------------------------------------------------
    # CACHE METRICS
    # -----------------------------------------------------

    def update_cache_metrics(
        self,
        hits,
        misses
    ):
        """
        Store cache hit/miss information.
        """

        hits = int(hits)
        misses = int(misses)

        total = hits + misses

        hit_rate = (
            hits / total
            if total > 0
            else 0.0
        )

        self.metrics["cache"].append({
            "hits": hits,
            "misses": misses,
            "hit_rate": float(hit_rate)
        })


    # -----------------------------------------------------
    # DATAFRAME
    # -----------------------------------------------------

    def _get_task_dataframe(self):
        """
        Convert task records into a safe DataFrame.
        """

        columns = [
            "task_id",
            "vehicle_id",
            "size",
            "delay",
            "energy",
            "local_ratio",
            "edge_ratio",
            "cloud_ratio"
        ]

        if not self.metrics["tasks"]:
            return pd.DataFrame(
                columns=columns
            )

        df = pd.DataFrame(
            self.metrics["tasks"]
        )

        for column in [
            "size",
            "delay",
            "energy",
            "local_ratio",
            "edge_ratio",
            "cloud_ratio"
        ]:

            if column in df.columns:
                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

        return df


    # -----------------------------------------------------
    # SAFE STATISTICS
    # -----------------------------------------------------

    @staticmethod
    def _safe_mean(series):
        try:

            if series is None:
                return 0.0

            values = pd.to_numeric(
                series,
                errors="coerce"
            )

            if values.dropna().empty:
                return 0.0

            return float(
                values.mean()
            )

        except Exception:
            return 0.0


    @staticmethod
    def _safe_sum(series):
        try:

            if series is None:
                return 0.0

            values = pd.to_numeric(
                series,
                errors="coerce"
            )

            if values.dropna().empty:
                return 0.0

            return float(
                values.sum()
            )

        except Exception:
            return 0.0


    @staticmethod
    def _safe_min(series):
        try:

            values = pd.to_numeric(
                series,
                errors="coerce"
            ).dropna()

            if values.empty:
                return 0.0

            return float(
                values.min()
            )

        except Exception:
            return 0.0


    @staticmethod
    def _safe_max(series):
        try:

            values = pd.to_numeric(
                series,
                errors="coerce"
            ).dropna()

            if values.empty:
                return 0.0

            return float(
                values.max()
            )

        except Exception:
            return 0.0


    @staticmethod
    def _safe_std(series):
        try:

            values = pd.to_numeric(
                series,
                errors="coerce"
            ).dropna()

            if len(values) <= 1:
                return 0.0

            return float(
                values.std()
            )

        except Exception:
            return 0.0


    # -----------------------------------------------------
    # GENERATE GRAPHS
    # -----------------------------------------------------

    def generate_graphs(self):
        """
        Generate visualization graphs.

        Each graph is handled independently so that
        failure of one graph does not stop report creation.
        """

        df_tasks = self._get_task_dataframe()

        # If there are no tasks, create no graphs.
        if df_tasks.empty:
            print(
                "Warning: No task data available "
                "for graph generation."
            )
            return

        # -------------------------------------------------
        # 1. TASK PROCESSING DISTRIBUTION
        # -------------------------------------------------

        try:

            if "delay" in df_tasks.columns:

                plt.figure(
                    figsize=(10, 6)
                )

                plt.hist(
                    df_tasks["delay"].dropna(),
                    bins=30
                )

                plt.title(
                    "Distribution of Task Processing Times"
                )

                plt.xlabel(
                    "Processing Time (s)"
                )

                plt.ylabel(
                    "Number of Tasks"
                )

                plt.tight_layout()

                plt.savefig(
                    os.path.join(
                        self.report_dir,
                        "task_processing_dist.png"
                    )
                )

                plt.close("all")

        except Exception as e:

            print(
                f"Warning: Task processing graph failed: {e}"
            )

            plt.close("all")


        # -------------------------------------------------
        # 2. ENERGY VS TASK SIZE
        # -------------------------------------------------

        try:

            if (
                "size" in df_tasks.columns
                and "energy" in df_tasks.columns
            ):

                valid = df_tasks[
                    ["size", "energy"]
                ].dropna()

                if not valid.empty:

                    plt.figure(
                        figsize=(10, 6)
                    )

                    plt.scatter(
                        valid["size"],
                        valid["energy"],
                        alpha=0.7
                    )

                    plt.title(
                        "Energy Consumption vs Task Size"
                    )

                    plt.xlabel(
                        "Task Size (MB)"
                    )

                    plt.ylabel(
                        "Energy Consumption (J)"
                    )

                    plt.tight_layout()

                    plt.savefig(
                        os.path.join(
                            self.report_dir,
                            "energy_pattern.png"
                        )
                    )

                    plt.close("all")

        except Exception as e:

            print(
                f"Warning: Energy graph failed: {e}"
            )

            plt.close("all")


        # -------------------------------------------------
        # 3. OFFLOADING TRENDS
        # -------------------------------------------------

        try:

            columns = [
                "local_ratio",
                "edge_ratio",
                "cloud_ratio"
            ]

            if all(
                column in df_tasks.columns
                for column in columns
            ):

                offload_df = (
                    df_tasks[columns]
                    .rolling(
                        window=20,
                        min_periods=1
                    )
                    .mean()
                )

                plt.figure(
                    figsize=(12, 6)
                )

                plt.plot(
                    offload_df["local_ratio"],
                    label="Local"
                )

                plt.plot(
                    offload_df["edge_ratio"],
                    label="Edge"
                )

                plt.plot(
                    offload_df["cloud_ratio"],
                    label="Cloud"
                )

                plt.title(
                    "Offloading Distribution Trends"
                )

                plt.xlabel(
                    "Task Number"
                )

                plt.ylabel(
                    "Offloading Ratio"
                )

                plt.legend()

                plt.tight_layout()

                plt.savefig(
                    os.path.join(
                        self.report_dir,
                        "offloading_trends.png"
                    )
                )

                plt.close("all")

        except Exception as e:

            print(
                f"Warning: Offloading graph failed: {e}"
            )

            plt.close("all")


        # -------------------------------------------------
        # 4. VEHICLE LOAD DISTRIBUTION
        # -------------------------------------------------

        try:

            if "vehicle_id" in df_tasks.columns:

                vehicle_loads = (
                    df_tasks
                    .groupby("vehicle_id")
                    .size()
                )

                if not vehicle_loads.empty:

                    plt.figure(
                        figsize=(10, 6)
                    )

                    plt.bar(
                        vehicle_loads.index.astype(str),
                        vehicle_loads.values
                    )

                    plt.title(
                        "Task Distribution Across Vehicles"
                    )

                    plt.xlabel(
                        "Vehicle ID"
                    )

                    plt.ylabel(
                        "Number of Tasks"
                    )

                    plt.tight_layout()

                    plt.savefig(
                        os.path.join(
                            self.report_dir,
                            "vehicle_loads.png"
                        )
                    )

                    plt.close("all")

        except Exception as e:

            print(
                f"Warning: Vehicle load graph failed: {e}"
            )

            plt.close("all")


        # -------------------------------------------------
        # 5. PERFORMANCE TRENDS
        # -------------------------------------------------

        try:

            if (
                "delay" in df_tasks.columns
                and "energy" in df_tasks.columns
            ):

                delay_series = (
                    df_tasks["delay"]
                    .rolling(
                        window=20,
                        min_periods=1
                    )
                    .mean()
                )

                energy_series = (
                    df_tasks["energy"]
                    .rolling(
                        window=20,
                        min_periods=1
                    )
                    .mean()
                )

                fig, axes = plt.subplots(
                    2,
                    1,
                    figsize=(12, 10)
                )

                axes[0].plot(
                    delay_series
                )

                axes[0].set_title(
                    "Average Processing Time Trend"
                )

                axes[0].set_xlabel(
                    "Task Number"
                )

                axes[0].set_ylabel(
                    "Processing Time (s)"
                )

                axes[1].plot(
                    energy_series
                )

                axes[1].set_title(
                    "Average Energy Consumption Trend"
                )

                axes[1].set_xlabel(
                    "Task Number"
                )

                axes[1].set_ylabel(
                    "Energy (J)"
                )

                plt.tight_layout()

                plt.savefig(
                    os.path.join(
                        self.report_dir,
                        "performance_trends.png"
                    )
                )

                plt.close("all")

        except Exception as e:

            print(
                f"Warning: Performance graph failed: {e}"
            )

            plt.close("all")


        # -------------------------------------------------
        # 6. CACHE PERFORMANCE
        # -------------------------------------------------

        try:

            if self.metrics["cache"]:

                df_cache = pd.DataFrame(
                    self.metrics["cache"]
                )

                if not df_cache.empty:

                    plt.figure(
                        figsize=(10, 6)
                    )

                    plt.plot(
                        df_cache["hit_rate"],
                        label="Cache Hit Rate"
                    )

                    plt.title(
                        "Cache Hit Rate Over Time"
                    )

                    plt.xlabel(
                        "Measurement"
                    )

                    plt.ylabel(
                        "Hit Rate"
                    )

                    plt.ylim(
                        0,
                        1
                    )

                    plt.legend()

                    plt.tight_layout()

                    plt.savefig(
                        os.path.join(
                            self.report_dir,
                            "cache_performance.png"
                        )
                    )

                    plt.close("all")

        except Exception as e:

            print(
                f"Warning: Cache graph failed: {e}"
            )

            plt.close("all")


        # -------------------------------------------------
        # 7. ADDITIONAL METRICS
        # -------------------------------------------------

        try:

            fig, axes = plt.subplots(
                2,
                2,
                figsize=(15, 10)
            )

            # ---------------------------------------------
            # Server Utilization
            # ---------------------------------------------

            server_data = self.metrics[
                "server_util"
            ]

            if server_data:

                server_df = pd.DataFrame(
                    server_data
                )

                for server_id in sorted(
                    server_df["server_id"].unique()
                ):

                    data = server_df[
                        server_df["server_id"]
                        == server_id
                    ]

                    axes[0, 0].plot(
                        data["utilization"].values,
                        label=f"Server {server_id}"
                    )

                axes[0, 0].set_title(
                    "Edge Server Utilization"
                )

                axes[0, 0].set_xlabel(
                    "Measurement"
                )

                axes[0, 0].set_ylabel(
                    "Utilization"
                )

                axes[0, 0].legend()

            else:

                axes[0, 0].text(
                    0.5,
                    0.5,
                    "No server utilization data",
                    ha="center",
                    va="center"
                )

                axes[0, 0].set_title(
                    "Edge Server Utilization"
                )


            # ---------------------------------------------
            # Execution Distribution
            # ---------------------------------------------

            local_total = (
                df_tasks["local_ratio"]
                .sum()
                if "local_ratio" in df_tasks.columns
                else 0
            )

            edge_total = (
                df_tasks["edge_ratio"]
                .sum()
                if "edge_ratio" in df_tasks.columns
                else 0
            )

            cloud_total = (
                df_tasks["cloud_ratio"]
                .sum()
                if "cloud_ratio" in df_tasks.columns
                else 0
            )

            execution_data = [
                local_total,
                edge_total,
                cloud_total
            ]

            if sum(execution_data) > 0:

                axes[0, 1].pie(
                    execution_data,
                    labels=[
                        "Local",
                        "Edge",
                        "Cloud"
                    ],
                    autopct="%1.1f%%"
                )

            else:

                axes[0, 1].text(
                    0.5,
                    0.5,
                    "No execution data",
                    ha="center",
                    va="center"
                )

            axes[0, 1].set_title(
                "Task Execution Distribution"
            )


            # ---------------------------------------------
            # Bandwidth Usage
            # ---------------------------------------------

            if server_data:

                server_df = pd.DataFrame(
                    server_data
                )

                for server_id in sorted(
                    server_df["server_id"].unique()
                ):

                    data = server_df[
                        server_df["server_id"]
                        == server_id
                    ]

                    axes[1, 0].plot(
                        data["bandwidth"].values,
                        label=f"Server {server_id}"
                    )

                axes[1, 0].set_title(
                    "Edge Server Bandwidth Usage"
                )

                axes[1, 0].set_xlabel(
                    "Measurement"
                )

                axes[1, 0].set_ylabel(
                    "Bandwidth"
                )

                axes[1, 0].legend()

            else:

                axes[1, 0].text(
                    0.5,
                    0.5,
                    "No bandwidth data",
                    ha="center",
                    va="center"
                )

                axes[1, 0].set_title(
                    "Edge Server Bandwidth Usage"
                )


            # ---------------------------------------------
            # Energy Distribution
            # ---------------------------------------------

            if "energy" in df_tasks.columns:

                energy_values = (
                    pd.to_numeric(
                        df_tasks["energy"],
                        errors="coerce"
                    )
                    .dropna()
                )

                if not energy_values.empty:

                    axes[1, 1].hist(
                        energy_values,
                        bins=30
                    )

                else:

                    axes[1, 1].text(
                        0.5,
                        0.5,
                        "No energy data",
                        ha="center",
                        va="center"
                    )

            axes[1, 1].set_title(
                "Energy Consumption Distribution"
            )

            axes[1, 1].set_xlabel(
                "Energy Consumption (J)"
            )

            axes[1, 1].set_ylabel(
                "Frequency"
            )

            plt.tight_layout()

            plt.savefig(
                os.path.join(
                    self.report_dir,
                    "additional_metrics.png"
                )
            )

            plt.close("all")

        except Exception as e:

            print(
                f"Warning: Additional metrics graph failed: {e}"
            )

            plt.close("all")


    # -----------------------------------------------------
    # GENERATE JSON REPORT
    # -----------------------------------------------------

    def generate_report(self):
        """
        Generate execution_report.json and summary.txt.

        This method is independent of graph generation.
        """

        df_tasks = self._get_task_dataframe()

        total_tasks = len(df_tasks)

        # ---------------------------------------------
        # Basic statistics
        # ---------------------------------------------

        average_delay = (
            self._safe_mean(
                df_tasks["delay"]
            )
            if "delay" in df_tasks.columns
            else 0.0
        )

        average_energy = (
            self._safe_mean(
                df_tasks["energy"]
            )
            if "energy" in df_tasks.columns
            else 0.0
        )

        total_energy = (
            self._safe_sum(
                df_tasks["energy"]
            )
            if "energy" in df_tasks.columns
            else 0.0
        )

        # ---------------------------------------------
        # Offloading statistics
        # ---------------------------------------------

        local_ratio = (
            self._safe_mean(
                df_tasks["local_ratio"]
            )
            if "local_ratio" in df_tasks.columns
            else 0.0
        )

        edge_ratio = (
            self._safe_mean(
                df_tasks["edge_ratio"]
            )
            if "edge_ratio" in df_tasks.columns
            else 0.0
        )

        cloud_ratio = (
            self._safe_mean(
                df_tasks["cloud_ratio"]
            )
            if "cloud_ratio" in df_tasks.columns
            else 0.0
        )

        # ---------------------------------------------
        # Cache statistics
        # ---------------------------------------------

        total_cache_hits = 0
        total_cache_misses = 0

        if self.metrics["cache"]:

            for item in self.metrics["cache"]:

                total_cache_hits += int(
                    item.get("hits", 0)
                )

                total_cache_misses += int(
                    item.get("misses", 0)
                )

        cache_total = (
            total_cache_hits
            + total_cache_misses
        )

        cache_hit_rate = (
            total_cache_hits / cache_total
            if cache_total > 0
            else 0.0
        )

        # ---------------------------------------------
        # Report structure
        # ---------------------------------------------

        report = {
            "execution_timestamp": self.timestamp,

            "approach": self.approach,

            "scenario": self.scenario,

            "summary_statistics": {

                "total_tasks": int(
                    total_tasks
                ),

                "average_delay": float(
                    average_delay
                ),

                "average_energy": float(
                    average_energy
                ),

                "total_energy": float(
                    total_energy
                ),

                "offloading_distribution": {

                    "local": float(
                        local_ratio
                    ),

                    "edge": float(
                        edge_ratio
                    ),

                    "cloud": float(
                        cloud_ratio
                    )
                },

                "cache_statistics": {

                    "hits": int(
                        total_cache_hits
                    ),

                    "misses": int(
                        total_cache_misses
                    ),

                    "hit_rate": float(
                        cache_hit_rate
                    )
                }
            },

            "performance_metrics": {

                "delay": {

                    "min": self._safe_min(
                        df_tasks["delay"]
                    )
                    if "delay" in df_tasks.columns
                    else 0.0,

                    "max": self._safe_max(
                        df_tasks["delay"]
                    )
                    if "delay" in df_tasks.columns
                    else 0.0,

                    "std": self._safe_std(
                        df_tasks["delay"]
                    )
                    if "delay" in df_tasks.columns
                    else 0.0
                },

                "energy": {

                    "min": self._safe_min(
                        df_tasks["energy"]
                    )
                    if "energy" in df_tasks.columns
                    else 0.0,

                    "max": self._safe_max(
                        df_tasks["energy"]
                    )
                    if "energy" in df_tasks.columns
                    else 0.0,

                    "std": self._safe_std(
                        df_tasks["energy"]
                    )
                    if "energy" in df_tasks.columns
                    else 0.0
                }
            }
        }

        # ---------------------------------------------
        # Save JSON report
        # ---------------------------------------------

        report_file = os.path.join(
            self.report_dir,
            "execution_report.json"
        )

        with open(
            report_file,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                report,
                f,
                indent=4
            )

        # ---------------------------------------------
        # Human-readable summary
        # ---------------------------------------------

        summary = f"""
VEC Simulation Execution Report
===============================

Timestamp:
{self.timestamp}

Approach:
{self.approach}

Scenario:
{json.dumps(self.scenario, indent=2)}


Task Statistics
---------------

Total Tasks Processed:
{total_tasks}

Average Processing Time:
{average_delay:.3f} s

Average Energy Consumption:
{average_energy:.3f} J

Total Energy Consumption:
{total_energy:.3f} J


Offloading Distribution
-----------------------

Local Execution:
{local_ratio:.2%}

Edge Execution:
{edge_ratio:.2%}

Cloud Execution:
{cloud_ratio:.2%}


Cache Performance
-----------------

Cache Hits:
{total_cache_hits}

Cache Misses:
{total_cache_misses}

Cache Hit Rate:
{cache_hit_rate:.2%}


Performance Metrics
-------------------

Processing Time:

Minimum:
{report["performance_metrics"]["delay"]["min"]:.3f} s

Maximum:
{report["performance_metrics"]["delay"]["max"]:.3f} s

Standard Deviation:
{report["performance_metrics"]["delay"]["std"]:.3f} s


Energy Consumption:

Minimum:
{report["performance_metrics"]["energy"]["min"]:.3f} J

Maximum:
{report["performance_metrics"]["energy"]["max"]:.3f} J

Standard Deviation:
{report["performance_metrics"]["energy"]["std"]:.3f} J
"""

        summary_file = os.path.join(
            self.report_dir,
            "summary.txt"
        )

        with open(
            summary_file,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                summary.strip()
            )

        print(
            f"Report generated successfully: "
            f"{report_file}"
        )

        return report 