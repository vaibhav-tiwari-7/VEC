import streamlit as st
import json
import os
from glob import glob
from datetime import datetime

import pandas as pd
import numpy as np
import plotly.graph_objects as go


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="VEC Simulation Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------------------------
# REPORT LOADING
# ---------------------------------------------------------

def load_report_data(report_dir):
    """
    Load execution_report.json safely.

    Supports:
    - Dictionary JSON
    - JSON stored as a string
    - List of dictionaries
    """

    report_file = os.path.join(report_dir, "execution_report.json")

    if not os.path.exists(report_file):
        raise FileNotFoundError(
            f"execution_report.json not found in {report_dir}"
        )

    with open(report_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Sometimes JSON may contain another JSON string
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            raise ValueError(
                f"Invalid report format in {report_file}"
            )

    # If report is a list, try to find a dictionary
    if isinstance(data, list):

        dict_items = [
            item for item in data
            if isinstance(item, dict)
        ]

        if len(dict_items) == 1:
            data = dict_items[0]

        elif len(dict_items) > 1:
            # Try to construct a summary from task records
            data = build_report_from_task_records(dict_items)

        else:
            raise ValueError(
                f"Report contains no valid dictionary data: {report_file}"
            )

    if not isinstance(data, dict):
        raise ValueError(
            f"Unsupported report format in {report_file}"
        )

    return data


# ---------------------------------------------------------
# BUILD REPORT FROM TASK RECORDS
# ---------------------------------------------------------

def build_report_from_task_records(records):
    """
    Build a dashboard-compatible report if the JSON contains
    individual task records instead of a summary dictionary.
    """

    delays = []
    energies = []

    local_values = []
    edge_values = []
    cloud_values = []

    for record in records:

        if not isinstance(record, dict):
            continue

        # Delay
        delay = (
            record.get("delay")
            or record.get("processing_time")
            or record.get("processing_delay")
        )

        if isinstance(delay, (int, float)):
            delays.append(float(delay))

        # Energy
        energy = (
            record.get("energy")
            or record.get("energy_used")
            or record.get("energy_consumption")
        )

        if isinstance(energy, (int, float)):
            energies.append(float(energy))

        # Offloading distribution
        offloading = record.get("offloading_distribution")

        if isinstance(offloading, dict):

            local = offloading.get("local", 0)
            edge = offloading.get("edge", 0)
            cloud = offloading.get("cloud", 0)

            if isinstance(local, (int, float)):
                local_values.append(float(local))

            if isinstance(edge, (int, float)):
                edge_values.append(float(edge))

            if isinstance(cloud, (int, float)):
                cloud_values.append(float(cloud))

        else:

            local = record.get("local_ratio", 0)
            edge = record.get("edge_ratio", 0)
            cloud = record.get("cloud_ratio", 0)

            if isinstance(local, (int, float)):
                local_values.append(float(local))

            if isinstance(edge, (int, float)):
                edge_values.append(float(edge))

            if isinstance(cloud, (int, float)):
                cloud_values.append(float(cloud))

    total_tasks = len(records)

    average_delay = (
        float(np.mean(delays))
        if delays else 0.0
    )

    average_energy = (
        float(np.mean(energies))
        if energies else 0.0
    )

    total_energy = (
        float(np.sum(energies))
        if energies else 0.0
    )

    offloading_distribution = {
        "local": float(np.mean(local_values)) if local_values else 0.0,
        "edge": float(np.mean(edge_values)) if edge_values else 0.0,
        "cloud": float(np.mean(cloud_values)) if cloud_values else 0.0
    }

    return {
        "approach": "unknown",
        "scenario": {},
        "summary_statistics": {
            "total_tasks": total_tasks,
            "average_delay": average_delay,
            "average_energy": average_energy,
            "total_energy": total_energy,
            "offloading_distribution": offloading_distribution
        },
        "task_records": records
    }


# ---------------------------------------------------------
# SAFE VALUE HELPERS
# ---------------------------------------------------------

def safe_dict(value):
    if isinstance(value, dict):
        return value
    return {}


def safe_number(value, default=0.0):
    if isinstance(value, (int, float)):
        return float(value)

    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def get_offloading_distribution(report):
    summary = safe_dict(report.get("summary_statistics"))
    distribution = safe_dict(
        summary.get("offloading_distribution")
    )

    return {
        "local": safe_number(
            distribution.get("local", 0)
        ),
        "edge": safe_number(
            distribution.get("edge", 0)
        ),
        "cloud": safe_number(
            distribution.get("cloud", 0)
        )
    }


# ---------------------------------------------------------
# SUMMARY FUNCTION
# ---------------------------------------------------------

def summarize(report):

    summary = safe_dict(
        report.get("summary_statistics")
    )

    scenario = safe_dict(
        report.get("scenario")
    )

    offloading = get_offloading_distribution(report)

    return {
        "approach": str(
            report.get("approach", "unknown")
        ),
        "tasks": safe_number(
            summary.get("total_tasks", 0)
        ),
        "avg_delay": safe_number(
            summary.get("average_delay", 0)
        ),
        "avg_energy": safe_number(
            summary.get("average_energy", 0)
        ),
        "total_energy": safe_number(
            summary.get("total_energy", 0)
        ),
        "local": offloading["local"],
        "edge": offloading["edge"],
        "cloud": offloading["cloud"],
        "tpv": scenario.get(
            "tasks_per_vehicle"
        )
    }


# ---------------------------------------------------------
# OFFLOADING PIE CHART
# ---------------------------------------------------------

def create_offloading_pie_chart(report_data):

    offload_dist = get_offloading_distribution(
        report_data
    )

    values = [
        offload_dist["local"],
        offload_dist["edge"],
        offload_dist["cloud"]
    ]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=[
                    "Local",
                    "Edge",
                    "Cloud"
                ],
                values=values,
                hole=0.3
            )
        ]
    )

    fig.update_layout(
        title="Task Offloading Distribution"
    )

    return fig


# ---------------------------------------------------------
# REPORT NAME
# ---------------------------------------------------------

def format_report_name(report_path):
    return os.path.basename(report_path)


# ---------------------------------------------------------
# MAIN DASHBOARD
# ---------------------------------------------------------

def main():

    st.title("VEC Simulation Dashboard")

    st.markdown(
        "### Comprehensive Performance Analysis for Vehicle Edge Computing"
    )

    # -----------------------------------------------------
    # SIDEBAR
    # -----------------------------------------------------

    st.sidebar.title("Dashboard Controls")

    st.sidebar.markdown("---")

    # Find report directories
    report_dirs = sorted(
        glob("results/report_*")
    )

    if not report_dirs:

        st.error(
            "No simulation reports found."
        )

        st.info(
            "Please generate simulation results first."
        )

        return

    # -----------------------------------------------------
    # LOAD REPORT METADATA
    # -----------------------------------------------------

    meta = []
    valid_reports = []

    for report_path in report_dirs:

        try:

            data = load_report_data(
                report_path
            )

            summary = summarize(data)

            meta.append({
                "path": report_path,
                "approach": summary["approach"].lower(),
                "tpv": summary["tpv"],
                "timestamp": data.get(
                    "execution_timestamp",
                    "unknown"
                )
            })

            valid_reports.append(
                report_path
            )

        except Exception as e:

            st.sidebar.warning(
                f"Skipped invalid report: "
                f"{os.path.basename(report_path)}"
            )

    if not valid_reports:

        st.error(
            "No valid simulation reports were found."
        )

        st.info(
            "Check the files inside the results/report_* folders."
        )

        return

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    approaches = sorted(
        {
            m["approach"]
            for m in meta
            if m["approach"] != "unknown"
        }
    )

    tpvs = sorted(
        {
            m["tpv"]
            for m in meta
            if m["tpv"] is not None
        }
    )

    st.sidebar.markdown("### Summary")

    st.sidebar.metric(
        "Total Reports",
        len(valid_reports)
    )

    st.sidebar.metric(
        "Models Tested",
        len(approaches)
    )

    st.sidebar.metric(
        "Task Ranges",
        len(tpvs)
    )

    # -----------------------------------------------------
    # FILTERS
    # -----------------------------------------------------

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Filters")

    if approaches:

        selected_approaches = st.sidebar.multiselect(
            "Select Models",
            approaches,
            default=approaches
        )

    else:

        selected_approaches = []

    if tpvs:

        selected_tpvs = st.sidebar.multiselect(
            "Select Task Ranges",
            tpvs,
            default=tpvs
        )

    else:

        selected_tpvs = []

    # -----------------------------------------------------
    # FILTER REPORTS
    # -----------------------------------------------------

    filtered_reports = []

    for item in meta:

        approach_match = (
            not selected_approaches
            or item["approach"] in selected_approaches
        )

        tpv_match = (
            not selected_tpvs
            or item["tpv"] in selected_tpvs
        )

        if approach_match and tpv_match:

            filtered_reports.append(
                item["path"]
            )

    # -----------------------------------------------------
    # COMPARISON MODE
    # -----------------------------------------------------

    st.sidebar.markdown("---")

    compare_mode = st.sidebar.checkbox(
        "Comparison Mode",
        value=True
    )

    if compare_mode:

        compare_reports = st.sidebar.multiselect(
            "Select Reports to Compare",
            filtered_reports,
            default=filtered_reports[:4],
            format_func=format_report_name
        )

    else:

        if filtered_reports:

            selected_report = st.sidebar.selectbox(
                "Select Single Report",
                filtered_reports,
                format_func=format_report_name
            )

            compare_reports = [
                selected_report
            ]

        else:

            compare_reports = []

    # -----------------------------------------------------
    # MAIN CONTENT
    # -----------------------------------------------------

    comparison_data = []

    if compare_reports:

        for report_path in compare_reports:

            try:

                data = load_report_data(
                    report_path
                )

                comparison_data.append(
                    data
                )

            except Exception as e:

                st.warning(
                    f"Could not load "
                    f"{format_report_name(report_path)}: {e}"
                )

    # -----------------------------------------------------
    # COMPARISON VIEW
    # -----------------------------------------------------

    if compare_mode:

        if not comparison_data:

            st.info(
                "Select at least one valid report."
            )

            return

        st.markdown(
            "## Model Comparison Analysis"
        )

        rows = []

        for data in comparison_data:

            summary = summarize(data)

            rows.append({
                "Model": summary["approach"].upper(),
                "Tasks/Vehicle": (
                    summary["tpv"]
                    if summary["tpv"] is not None
                    else "N/A"
                ),
                "Total Tasks": int(
                    summary["tasks"]
                ),
                "Avg Delay (s)": round(
                    summary["avg_delay"],
                    3
                ),
                "Avg Energy (J)": round(
                    summary["avg_energy"],
                    3
                ),
                "Total Energy (J)": round(
                    summary["total_energy"],
                    3
                ),
                "Local %": round(
                    summary["local"] * 100,
                    2
                ),
                "Edge %": round(
                    summary["edge"] * 100,
                    2
                ),
                "Cloud %": round(
                    summary["cloud"] * 100,
                    2
                )
            })

        df = pd.DataFrame(rows)

        st.dataframe(
            df,
            use_container_width=True
        )

        # -------------------------------------------------
        # DELAY AND ENERGY
        # -------------------------------------------------

        col1, col2 = st.columns(2)

        with col1:

            st.subheader(
                "Average Delay Comparison"
            )

            delay_df = df[
                ["Model", "Avg Delay (s)"]
            ].set_index("Model")

            st.bar_chart(
                delay_df
            )

        with col2:

            st.subheader(
                "Average Energy Comparison"
            )

            energy_df = df[
                ["Model", "Avg Energy (J)"]
            ].set_index("Model")

            st.bar_chart(
                energy_df
            )

        # -------------------------------------------------
        # OFFLOADING
        # -------------------------------------------------

        st.subheader(
            "Offloading Distribution"
        )

        offload_df = df[
            [
                "Model",
                "Local %",
                "Edge %",
                "Cloud %"
            ]
        ].set_index("Model")

        st.bar_chart(
            offload_df
        )

        # -------------------------------------------------
        # DDPG SECTION
        # -------------------------------------------------

        ddpg_df = df[
            df["Model"].str.upper() == "DDPG"
        ]

        if not ddpg_df.empty:

            st.markdown("---")

            st.subheader(
                "DDPG Model Analysis"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.markdown(
                    "#### DDPG Performance by Task Range"
                )

                ddpg_range = ddpg_df[
                    [
                        "Tasks/Vehicle",
                        "Avg Delay (s)"
                    ]
                ]

                ddpg_range = ddpg_range[
                    ddpg_range["Tasks/Vehicle"] != "N/A"
                ]

                if not ddpg_range.empty:

                    ddpg_range = (
                        ddpg_range
                        .set_index("Tasks/Vehicle")
                    )

                    st.bar_chart(
                        ddpg_range
                    )

                else:

                    st.info(
                        "Task range information is not available."
                    )

            with col2:

                st.markdown(
                    "#### DDPG Energy by Task Range"
                )

                ddpg_energy = ddpg_df[
                    [
                        "Tasks/Vehicle",
                        "Avg Energy (J)"
                    ]
                ]

                ddpg_energy = ddpg_energy[
                    ddpg_energy["Tasks/Vehicle"] != "N/A"
                ]

                if not ddpg_energy.empty:

                    ddpg_energy = (
                        ddpg_energy
                        .set_index("Tasks/Vehicle")
                    )

                    st.bar_chart(
                        ddpg_energy
                    )

                else:

                    st.info(
                        "Task range information is not available."
                    )

    # -----------------------------------------------------
    # SINGLE REPORT VIEW
    # -----------------------------------------------------

    else:

        if not comparison_data:

            st.info(
                "No report selected."
            )

            return

        report_data = comparison_data[0]

        summary = summarize(
            report_data
        )

        st.markdown(
            "## Performance Summary"
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Total Tasks",
                int(summary["tasks"])
            )

        with col2:

            st.metric(
                "Average Delay",
                f"{summary['avg_delay']:.3f} s"
            )

        with col3:

            st.metric(
                "Average Energy",
                f"{summary['avg_energy']:.3f} J"
            )

        with col4:

            st.metric(
                "Total Energy",
                f"{summary['total_energy']:.3f} J"
            )

        st.markdown("---")

        # Offloading pie chart

        st.subheader(
            "Task Offloading Distribution"
        )

        fig = create_offloading_pie_chart(
            report_data
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Detailed information

        with st.expander(
            "View Report Details"
        ):

            st.json(
                report_data
            )

    # -----------------------------------------------------
    # EXPORT
    # -----------------------------------------------------

    st.markdown("---")

    st.subheader(
        "Export Results"
    )

    if comparison_data:

        export_rows = []

        for data in comparison_data:

            summary = summarize(data)

            export_rows.append({
                "Model": summary["approach"].upper(),
                "Tasks_Per_Vehicle": (
                    summary["tpv"]
                    if summary["tpv"] is not None
                    else "N/A"
                ),
                "Total_Tasks": int(
                    summary["tasks"]
                ),
                "Average_Delay_s": summary[
                    "avg_delay"
                ],
                "Average_Energy_J": summary[
                    "avg_energy"
                ],
                "Total_Energy_J": summary[
                    "total_energy"
                ],
                "Local_Execution_%": summary[
                    "local"
                ] * 100,
                "Edge_Execution_%": summary[
                    "edge"
                ] * 100,
                "Cloud_Execution_%": summary[
                    "cloud"
                ] * 100
            })

        export_df = pd.DataFrame(
            export_rows
        )

        csv_data = export_df.to_csv(
            index=False
        )

        st.download_button(
            label="Download Comparison Results as CSV",
            data=csv_data,
            file_name=(
                "vec_simulation_comparison_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            ),
            mime="text/csv"
        )


# ---------------------------------------------------------
# RUN APPLICATION
# ---------------------------------------------------------

if __name__ == "__main__":
    main()