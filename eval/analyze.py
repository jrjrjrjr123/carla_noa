#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA NOA - Benchmark Analysis & Report Generator

Reads benchmark results (results.json) and per-run CSV logs to produce:
  1. Summary statistics table (markdown)
  2. Per-scenario detailed metrics
  3. Optional matplotlib charts (if matplotlib is available)

Usage:
    python eval/analyze.py                                  # Analyze latest benchmark
    python eval/analyze.py --dir outputs/benchmark/20260714_120000  # Specific run
    python eval/analyze.py --csv outputs/ego_log.csv        # Analyze single CSV log
"""

import sys
import os
import json
import math
import argparse
from datetime import datetime

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
# analyze.py lives at carla_noa/eval/analyze.py, so carla_noa dir is one level up
_noa_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    import matplotlib
    matplotlib.use('Agg')  # Headless backend
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# Try numpy as fallback if no pandas
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


# ---------------------------------------------------------------------------
# CSV Reader (works with or without pandas)
# ---------------------------------------------------------------------------
def read_csv(filepath):
    """Read CSV file and return list of dicts (rows)."""
    if not os.path.exists(filepath):
        return []
    import csv
    rows = []
    with open(filepath, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def read_csv_df(filepath):
    """Read CSV with pandas."""
    if not HAS_PANDAS or not os.path.exists(filepath):
        return None
    return pd.read_csv(filepath)


# ---------------------------------------------------------------------------
# Metric Computations
# ---------------------------------------------------------------------------
def compute_ego_metrics(ego_rows):
    """Compute control-layer metrics from ego_log rows."""
    if not ego_rows:
        return {}

    n = len(ego_rows)
    speeds = [float(r.get('speed_ms', 0)) for r in ego_rows]
    throttles = [float(r.get('throttle', 0)) for r in ego_rows]
    brakes = [float(r.get('brake', 0)) for r in ego_rows]
    steers = [float(r.get('steer', 0)) for r in ego_rows]

    # Speed stats
    max_speed = max(speeds)
    avg_speed = sum(speeds) / n

    # Brake analysis
    brake_active = [b > 0.3 for b in brakes]
    max_brake = max(brakes)

    # Jerk (approximation from speed changes)
    accels = []
    for i in range(1, len(speeds)):
        accels.append((speeds[i] - speeds[i-1]) / 0.05)  # dv/dt, dt=0.05s
    jerks = []
    for i in range(1, len(accels)):
        jerks.append(abs(accels[i] - accels[i-1]) / 0.05)  # da/dt

    max_decel = min(accels) if accels else 0.0
    avg_jerk = sum(jerks) / len(jerks) if jerks else 0.0
    p95_jerk = sorted(jerks)[int(len(jerks) * 0.95)] if len(jerks) > 20 else avg_jerk

    # Steering smoothness
    steer_diffs = [abs(steers[i] - steers[i-1]) for i in range(1, len(steers))]
    steer_smoothness = sum(steer_diffs) / len(steer_diffs) if steer_diffs else 0.0

    # Distance traveled (integrate speed)
    distance = sum(s * 0.05 for s in speeds)

    # AEB activation ratio
    aeb_frames = sum(1 for r in ego_rows if r.get('aeb_active', '0') == '1')
    aeb_ratio = aeb_frames / n

    return {
        'num_frames': n,
        'duration_s': round(n * 0.05, 2),
        'distance_m': round(distance, 1),
        'avg_speed_ms': round(avg_speed, 2),
        'max_speed_ms': round(max_speed, 2),
        'max_brake': round(max_brake, 3),
        'max_decel_ms2': round(max_decel, 2),
        'avg_jerk_ms3': round(avg_jerk, 2),
        'p95_jerk_ms3': round(p95_jerk, 2),
        'steer_smoothness': round(steer_smoothness, 4),
        'aeb_activation_ratio': round(aeb_ratio, 3),
    }


def compute_perception_metrics(perc_rows):
    """Compute perception-layer metrics from perception.csv rows."""
    if not perc_rows:
        return {}

    n = len(perc_rows)
    distances = [float(r.get('rel_dist_m', 999)) for r in perc_rows if float(r.get('rel_dist_m', 999)) > 0]
    ttc_values = [float(r.get('ttc_s', 999)) for r in perc_rows if float(r.get('ttc_s', 999)) < 100]
    confidences = [float(r.get('confidence', 0)) for r in perc_rows]

    # Minimum TTC (safety metric)
    min_ttc = min(ttc_values) if ttc_values else 999.0
    ttc_violations = sum(1 for t in ttc_values if t < 1.0)

    # Close approach count
    close_approaches = sum(1 for d in distances if d < 2.0)

    # Average confidence
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

    # Unique objects tracked
    obj_ids = set(r.get('obj_id', '') for r in perc_rows)

    return {
        'total_detections': n,
        'unique_objects': len(obj_ids),
        'avg_distance_m': round(sum(distances) / len(distances), 1) if distances else None,
        'min_distance_m': round(min(distances), 1) if distances else None,
        'min_ttc_s': round(min_ttc, 2) if min_ttc < 100 else None,
        'ttc_violations_lt_1s': ttc_violations,
        'close_approaches_lt_2m': close_approaches,
        'avg_confidence': round(avg_conf, 3),
    }


def compute_aeb_detailed(ego_rows):
    """Compute AEB-specific detailed metrics from a single run."""
    if not ego_rows:
        return {}

    speeds = [float(r.get('speed_ms', 0)) for r in ego_rows]
    brakes = [float(r.get('brake', 0)) for r in ego_rows]

    # Find first brake application (brake > 0.5)
    first_brake_idx = -1
    for i, b in enumerate(brakes):
        if b > 0.5:
            first_brake_idx = i
            break

    if first_brake_idx < 0:
        return {'brake_applied': False}

    # Find stop point (speed < 0.5 m/s after braking)
    stop_idx = -1
    for i in range(first_brake_idx, len(speeds)):
        if speeds[i] < 0.5:
            stop_idx = i
            break

    # Brake response time
    brake_response_s = first_brake_idx * 0.05

    # Braking distance (integrate speed from brake to stop)
    braking_dist = 0.0
    if stop_idx > 0:
        for i in range(first_brake_idx, stop_idx):
            braking_dist += speeds[i] * 0.05

    # Max deceleration during braking
    braking_accels = []
    for i in range(max(0, first_brake_idx - 1), min(len(speeds) - 1, stop_idx + 1)):
        braking_accels.append((speeds[i+1] - speeds[i]) / 0.05)
    max_decel = min(braking_accels) if braking_accels else 0.0

    return {
        'brake_applied': True,
        'brake_response_s': round(brake_response_s, 3),
        'braking_distance_m': round(braking_dist, 1),
        'stop_time_s': round(stop_idx * 0.05, 2) if stop_idx > 0 else None,
        'max_decel_ms2': round(max_decel, 2),
        'speed_at_brake_ms': round(speeds[first_brake_idx], 2),
    }


def compute_overtake_detailed(ego_rows):
    """Compute overtake-specific metrics."""
    if not ego_rows:
        return {}

    speeds = [float(r.get('speed_ms', 0)) for r in ego_rows]
    steers = [float(r.get('steer', 0)) for r in ego_rows]

    # Detect lane change via significant steering
    lc_threshold = 0.1
    steering_active = [abs(s) > lc_threshold for s in steers]

    # Count steering transitions
    transitions = 0
    for i in range(1, len(steering_active)):
        if steering_active[i] and not steering_active[i-1]:
            transitions += 1

    # Time spent in lane change (steering active)
    lc_ticks = sum(steering_active)
    lc_duration = lc_ticks * 0.05

    # Speed during overtake
    avg_speed_during = sum(speeds) / len(speeds) if speeds else 0
    min_speed = min(speeds) if speeds else 0

    return {
        'lane_change_count': transitions,
        'lane_change_duration_s': round(lc_duration, 2),
        'avg_speed_during_ms': round(avg_speed_during, 2),
        'min_speed_ms': round(min_speed, 2),
    }


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------
def generate_report(benchmark_dir):
    """Generate comprehensive analysis report."""
    results_path = os.path.join(benchmark_dir, 'results.json')
    if not os.path.exists(results_path):
        print(f"  ERROR: results.json not found at {results_path}")
        return

    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    summary = data.get('summary', {})
    runs = data.get('runs', [])
    config = data.get('config', {})

    lines = []
    lines.append("## CARLA NOA Benchmark Report")
    lines.append("")
    lines.append(f"**Date:** {config.get('timestamp', 'N/A')}")
    lines.append(f"**Runs per scenario:** {config.get('num_runs', 'N/A')}")
    lines.append("")

    # ---- Summary Table ----
    lines.append("### Scenario Results Summary")
    lines.append("")
    lines.append("| Scenario | Pass Rate | Collisions | Avg Duration | Avg Distance | Avg Brake Response |")
    lines.append("|----------|-----------|------------|--------------|--------------|--------------------|")

    scenario_names = {
        'scenario_aeb': 'AEB Ghost Probe',
        'scenario_overtake': 'Overtake',
        'scenario_traffic_light': 'Traffic Light',
        'scenario_obstacle': 'Static Obstacle',
    }

    for sc_key, sc_label in scenario_names.items():
        if sc_key not in summary:
            continue
        s = summary[sc_key]
        dur = f"{s['avg_duration_s']:.1f}s" if s.get('avg_duration_s') else '-'
        dist = f"{s['avg_distance_m']:.1f}m" if s.get('avg_distance_m') else '-'
        br = f"{s['avg_brake_response_s']:.3f}s" if s.get('avg_brake_response_s') else '-'
        lines.append(f"| {sc_label} | {s['pass_count']}/{s['total_runs']} ({s['pass_rate']:.0f}%) "
                     f"| {s['collision_count']} | {dur} | {dist} | {br} |")

    if 'overall' in summary:
        o = summary['overall']
        lines.append(f"| **OVERALL** | **{o['pass_count']}/{o['total_runs']} ({o['pass_rate']:.0f}%)** "
                     f"| **{o['collision_count']}** | - | - | - |")

    lines.append("")

    # ---- Per-scenario detailed analysis ----
    # Check if per-run CSV logs exist
    run_dirs = []
    for entry in sorted(os.listdir(benchmark_dir)):
        run_path = os.path.join(benchmark_dir, entry)
        if os.path.isdir(run_path) and os.path.exists(os.path.join(run_path, 'ego_log.csv')):
            run_dirs.append(run_path)

    if run_dirs:
        lines.append("### Detailed Per-Scenario Metrics (from CSV logs)")
        lines.append("")

        # Group run dirs by scenario
        scenario_runs = {}
        for rd in run_dirs:
            dirname = os.path.basename(rd)
            # Extract scenario name directly from directory name (format: scenario_xxx_NN)
            matched = False
            for sc_key in ['scenario_aeb', 'scenario_overtake', 'scenario_traffic_light',
                           'scenario_obstacle']:
                if dirname.startswith(sc_key + '_'):
                    if sc_key not in scenario_runs:
                        scenario_runs[sc_key] = []
                    scenario_runs[sc_key].append(rd)
                    matched = True
                    break
            if not matched:
                # Fallback: try matching by timestamp
                for r in runs:
                    if r.get('timestamp', '') in dirname:
                        sc = r.get('scenario', 'unknown')
                        if sc not in scenario_runs:
                            scenario_runs[sc] = []
                        scenario_runs[sc].append(rd)
                        break

        for sc_key, sc_label in scenario_names.items():
            if sc_key not in scenario_runs:
                continue

            ego_metrics_list = []
            perc_metrics_list = []
            aeb_details = []
            ot_details = []

            for rd in scenario_runs[sc_key]:
                ego_csv = os.path.join(rd, 'ego_log.csv')
                perc_csv = os.path.join(rd, 'perception.csv')

                ego_rows = read_csv(ego_csv)
                perc_rows = read_csv(perc_csv)

                if ego_rows:
                    ego_metrics_list.append(compute_ego_metrics(ego_rows))

                    if sc_key == 'scenario_aeb':
                        aeb_details.append(compute_aeb_detailed(ego_rows))
                    elif sc_key == 'scenario_overtake':
                        ot_details.append(compute_overtake_detailed(ego_rows))

                if perc_rows:
                    perc_metrics_list.append(compute_perception_metrics(perc_rows))

            if not ego_metrics_list:
                continue

            lines.append(f"**{sc_label}** ({len(ego_metrics_list)} runs with CSV data)")
            lines.append("")

            # Aggregate ego metrics
            avg_duration = sum(m['duration_s'] for m in ego_metrics_list) / len(ego_metrics_list)
            avg_distance = sum(m['distance_m'] for m in ego_metrics_list) / len(ego_metrics_list)
            avg_max_speed = sum(m['max_speed_ms'] for m in ego_metrics_list) / len(ego_metrics_list)
            avg_max_decel = sum(m['max_decel_ms2'] for m in ego_metrics_list) / len(ego_metrics_list)
            avg_jerk = sum(m['p95_jerk_ms3'] for m in ego_metrics_list) / len(ego_metrics_list)
            avg_steer = sum(m['steer_smoothness'] for m in ego_metrics_list) / len(ego_metrics_list)

            lines.append(f"- Avg duration: {avg_duration:.1f}s")
            lines.append(f"- Avg distance: {avg_distance:.1f}m")
            lines.append(f"- Avg max speed: {avg_max_speed:.1f} m/s ({avg_max_speed*3.6:.0f} km/h)")
            lines.append(f"- Avg max deceleration: {avg_max_decel:.2f} m/s2")
            lines.append(f"- Avg P95 jerk: {avg_jerk:.2f} m/s3")
            lines.append(f"- Avg steering smoothness: {avg_steer:.4f}")

            # Scenario-specific details
            if sc_key == 'scenario_aeb' and aeb_details:
                br_list = [d['brake_response_s'] for d in aeb_details if d.get('brake_applied')]
                bd_list = [d['braking_distance_m'] for d in aeb_details if d.get('brake_applied')]
                md_list = [d['max_decel_ms2'] for d in aeb_details if d.get('brake_applied')]
                if br_list:
                    lines.append(f"- Brake response time: avg {sum(br_list)/len(br_list):.3f}s, "
                                 f"min {min(br_list):.3f}s, max {max(br_list):.3f}s")
                if bd_list:
                    lines.append(f"- Braking distance: avg {sum(bd_list)/len(bd_list):.1f}m")
                if md_list:
                    lines.append(f"- Max deceleration: {min(md_list):.2f} m/s2")

            if sc_key == 'scenario_overtake' and ot_details:
                lc_list = [d['lane_change_count'] for d in ot_details]
                ld_list = [d['lane_change_duration_s'] for d in ot_details]
                lines.append(f"- Lane changes: avg {sum(lc_list)/len(lc_list):.1f}")
                lines.append(f"- Lane change duration: avg {sum(ld_list)/len(ld_list):.1f}s")

            # Perception metrics
            if perc_metrics_list:
                avg_min_ttc = [m['min_ttc_s'] for m in perc_metrics_list if m.get('min_ttc_s') is not None]
                ttc_viol = sum(m['ttc_violations_lt_1s'] for m in perc_metrics_list)
                close_app = sum(m['close_approaches_lt_2m'] for m in perc_metrics_list)
                if avg_min_ttc:
                    lines.append(f"- Min TTC (avg across runs): {sum(avg_min_ttc)/len(avg_min_ttc):.2f}s")
                lines.append(f"- TTC violations (<1s): {ttc_viol}")
                lines.append(f"- Close approaches (<2m): {close_app}")

            lines.append("")

    # ---- System Performance ----
    lines.append("### System Performance")
    lines.append("")

    # Compute from all ego CSVs
    all_frame_times = []
    for rd in run_dirs:
        ego_csv = os.path.join(rd, 'ego_log.csv')
        ego_rows = read_csv(ego_csv)
        all_frame_times.append(len(ego_rows))

    total_frames = sum(all_frame_times) if all_frame_times else 0
    if total_frames > 0:
        lines.append(f"- Total frames logged: {total_frames}")
        lines.append(f"- Total simulation time: {total_frames * 0.05:.1f}s")

    lines.append("")

    # ---- Pass/Fail Criteria Reference ----
    lines.append("### Pass/Fail Criteria Reference")
    lines.append("")
    lines.append("| Scenario | Pass Criteria |")
    lines.append("|----------|---------------|")
    lines.append("| AEB Ghost Probe | No collision + brake applied + ego stopped |")
    lines.append("| Overtake | No collision + ego passed NPC within timeout |")
    lines.append("| Traffic Light | No collision + ego stopped before stop line |")
    lines.append("| Static Obstacle | No collision + ego bypassed obstacle |")
    lines.append("")

    # Write report
    report_path = os.path.join(benchmark_dir, 'report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print(f"\n  Report saved to: {report_path}")
    return report_path


def generate_charts(benchmark_dir):
    """Generate matplotlib charts if available."""
    if not HAS_MATPLOTLIB:
        print("  matplotlib not available, skipping charts.")
        return

    results_path = os.path.join(benchmark_dir, 'results.json')
    if not os.path.exists(results_path):
        return

    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    summary = data.get('summary', {})
    runs = data.get('runs', [])

    charts_dir = os.path.join(benchmark_dir, 'charts')
    os.makedirs(charts_dir, exist_ok=True)

    scenario_short = {
        'scenario_aeb': 'AEB',
        'scenario_overtake': 'Overtake',
        'scenario_traffic_light': 'TrafficLight',
        'scenario_obstacle': 'Obstacle',
    }

    # ---- Chart 1: Pass Rate Bar Chart ----
    sc_labels = []
    pass_rates = []
    collision_counts = []
    for sc_key in ['scenario_aeb', 'scenario_overtake', 'scenario_traffic_light',
                    'scenario_obstacle']:
        if sc_key in summary:
            sc_labels.append(scenario_short.get(sc_key, sc_key))
            pass_rates.append(summary[sc_key]['pass_rate'])
            collision_counts.append(summary[sc_key]['collision_count'])

    if sc_labels:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        colors = ['#2ecc71' if r >= 80 else '#f39c12' if r >= 50 else '#e74c3c' for r in pass_rates]
        ax1.bar(sc_labels, pass_rates, color=colors, edgecolor='black', linewidth=0.5)
        ax1.set_ylabel('Pass Rate (%)')
        ax1.set_title('Scenario Pass Rates')
        ax1.set_ylim(0, 105)
        for i, (label, rate) in enumerate(zip(sc_labels, pass_rates)):
            ax1.text(i, rate + 2, f'{rate:.0f}%', ha='center', fontweight='bold')

        ax2.bar(sc_labels, collision_counts, color='#e74c3c', edgecolor='black', linewidth=0.5)
        ax2.set_ylabel('Collision Count')
        ax2.set_title('Collisions per Scenario')
        for i, (label, count) in enumerate(zip(sc_labels, collision_counts)):
            ax2.text(i, count + 0.2, str(count), ha='center', fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(charts_dir, 'pass_rates.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Chart saved: {os.path.join(charts_dir, 'pass_rates.png')}")

    # ---- Chart 2: Duration Distribution ----
    durations_by_scenario = {}
    for r in runs:
        sc = r.get('scenario', 'unknown')
        dur = r.get('duration_s', 0)
        if sc not in durations_by_scenario:
            durations_by_scenario[sc] = []
        durations_by_scenario[sc].append(dur)

    if durations_by_scenario:
        fig, ax = plt.subplots(figsize=(10, 5))
        data_to_plot = []
        labels_to_plot = []
        for sc_key in ['scenario_aeb', 'scenario_overtake', 'scenario_traffic_light',
                        'scenario_obstacle']:
            if sc_key in durations_by_scenario:
                data_to_plot.append(durations_by_scenario[sc_key])
                labels_to_plot.append(scenario_short.get(sc_key, sc_key))

        if data_to_plot:
            bp = ax.boxplot(data_to_plot, labels=labels_to_plot, patch_artist=True)
            colors_box = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']
            for patch, color in zip(bp['boxes'], colors_box[:len(data_to_plot)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)
            ax.set_ylabel('Duration (s)')
            ax.set_title('Scenario Duration Distribution')
            plt.tight_layout()
            plt.savefig(os.path.join(charts_dir, 'duration_distribution.png'), dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  Chart saved: {os.path.join(charts_dir, 'duration_distribution.png')}")

    # ---- Chart 3: Speed Profiles (from CSV) ----
    run_dirs = []
    for entry in sorted(os.listdir(benchmark_dir)):
        run_path = os.path.join(benchmark_dir, entry)
        if os.path.isdir(run_path) and os.path.exists(os.path.join(run_path, 'ego_log.csv')):
            run_dirs.append(run_path)

    if run_dirs and HAS_PANDAS:
        # Plot speed profiles for AEB scenario (most interesting)
        aeb_runs = [rd for rd in run_dirs if 'aeb' in os.path.basename(rd).lower()]
        if not aeb_runs:
            # Try to match from results
            aeb_runs = []
            for i, r in enumerate(runs):
                if r.get('scenario') == 'scenario_aeb' and i < len(run_dirs):
                    aeb_runs.append(run_dirs[i])

        if aeb_runs:
            fig, ax = plt.subplots(figsize=(10, 5))
            for rd in aeb_runs[:10]:  # Limit to 10 runs
                ego_csv = os.path.join(rd, 'ego_log.csv')
                df = pd.read_csv(ego_csv)
                if 'speed_ms' in df.columns:
                    speeds = df['speed_ms'].values
                    time_axis = [i * 0.05 for i in range(len(speeds))]
                    ax.plot(time_axis, speeds, alpha=0.4, linewidth=0.8)

            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Speed (m/s)')
            ax.set_title('AEB Scenario - Speed Profiles (per run)')
            ax.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='Stop')
            ax.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(charts_dir, 'aeb_speed_profiles.png'), dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  Chart saved: {os.path.join(charts_dir, 'aeb_speed_profiles.png')}")


# ---------------------------------------------------------------------------
# Single CSV Analysis (standalone mode)
# ---------------------------------------------------------------------------
def analyze_single_csv(csv_path):
    """Analyze a single ego_log.csv file."""
    if not os.path.exists(csv_path):
        print(f"  ERROR: File not found: {csv_path}")
        return

    ego_rows = read_csv(csv_path)
    if not ego_rows:
        print(f"  ERROR: No data in {csv_path}")
        return

    metrics = compute_ego_metrics(ego_rows)
    aeb_detail = compute_aeb_detailed(ego_rows)

    print(f"\n  Analysis of: {csv_path}")
    print(f"  {'='*50}")
    print(f"  Frames: {metrics['num_frames']}")
    print(f"  Duration: {metrics['duration_s']}s")
    print(f"  Distance: {metrics['distance_m']}m")
    print(f"  Avg speed: {metrics['avg_speed_ms']} m/s ({metrics['avg_speed_ms']*3.6:.0f} km/h)")
    print(f"  Max speed: {metrics['max_speed_ms']} m/s ({metrics['max_speed_ms']*3.6:.0f} km/h)")
    print(f"  Max brake: {metrics['max_brake']}")
    print(f"  Max decel: {metrics['max_decel_ms2']} m/s2")
    print(f"  P95 jerk: {metrics['p95_jerk_ms3']} m/s3")
    print(f"  Steer smoothness: {metrics['steer_smoothness']}")
    print(f"  AEB activation: {metrics['aeb_activation_ratio']*100:.1f}%")

    if aeb_detail.get('brake_applied'):
        print(f"\n  AEB Details:")
        print(f"    Brake response: {aeb_detail['brake_response_s']}s")
        print(f"    Braking distance: {aeb_detail['braking_distance_m']}m")
        print(f"    Max deceleration: {aeb_detail['max_decel_ms2']} m/s2")
        print(f"    Speed at brake: {aeb_detail['speed_at_brake_ms']} m/s")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='CARLA NOA Benchmark Analyzer')
    parser.add_argument('--dir', type=str, default=None,
                        help='Benchmark output directory (default: latest)')
    parser.add_argument('--csv', type=str, default=None,
                        help='Analyze a single ego_log.csv file')
    parser.add_argument('--no-charts', action='store_true',
                        help='Skip chart generation')
    args = parser.parse_args()

    # Single CSV mode
    if args.csv:
        analyze_single_csv(args.csv)
        return

    # Benchmark analysis mode
    benchmark_base = os.path.join(_noa_dir, 'outputs', 'benchmark')

    if args.dir:
        benchmark_dir = args.dir
        if not os.path.isabs(benchmark_dir):
            benchmark_dir = os.path.join(_noa_dir, benchmark_dir)
    else:
        # Find latest benchmark directory
        if not os.path.exists(benchmark_base):
            print(f"  ERROR: No benchmark results found at {benchmark_base}")
            print(f"  Run 'python eval/benchmark.py' first.")
            return
        dirs = sorted([d for d in os.listdir(benchmark_base)
                       if os.path.isdir(os.path.join(benchmark_base, d))])
        if not dirs:
            print(f"  ERROR: No benchmark results found at {benchmark_base}")
            return
        benchmark_dir = os.path.join(benchmark_base, dirs[-1])

    print(f"\n  Analyzing: {benchmark_dir}")

    # Generate report
    report_path = generate_report(benchmark_dir)
    if report_path:
        print(f"\n  Report: {report_path}")

    # Generate charts
    if not args.no_charts:
        generate_charts(benchmark_dir)

    print(f"\n  Done.\n")


if __name__ == '__main__':
    main()
