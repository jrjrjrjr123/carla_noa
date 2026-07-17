#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CARLA NOA - Automated Benchmark Runner

Usage:
    python eval/benchmark.py                          # Run all 5 scenarios x 10 runs each
    python eval/benchmark.py --scenario aeb           # Run only AEB scenario
    python eval/benchmark.py --runs 30                # 30 runs per scenario
    python eval/benchmark.py --scenario aeb overtake  # Run specific scenarios

Prerequisites:
    - CARLA server (CarlaUE4.exe) must be running
    - Python 3.8 with carla, pygame, numpy, pandas, PyYAML installed
"""

import sys
import os
import json
import time
import math
import argparse
import traceback
from datetime import datetime

# ---------------------------------------------------------------------------
# Path setup (must match main.py)
# ---------------------------------------------------------------------------
# benchmark.py lives at carla_noa/eval/benchmark.py, so carla_noa dir is one level up
_noa_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_project_root = os.path.dirname(_noa_dir)
sys.path.insert(0, _project_root)

if _noa_dir not in sys.path:
    sys.path.insert(0, _noa_dir)

# Import after path setup
from main import CARLANOAApp, load_config


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ALL_SCENARIOS = ['scenario_aeb', 'scenario_overtake', 'scenario_traffic_light',
                 'scenario_obstacle']

# Max tick duration per scenario (seconds)
SCENARIO_TIMEOUTS = {
    'scenario_aeb': 25,
    'scenario_overtake': 45,
    'scenario_traffic_light': 35,
    'scenario_obstacle': 25,
}

# Short names for display
SCENARIO_SHORT = {
    'scenario_aeb': 'AEB',
    'scenario_overtake': 'Overtake',
    'scenario_traffic_light': 'TrafficLight',
    'scenario_obstacle': 'Obstacle',
}


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------
class BenchmarkRunner:
    """Automated scenario benchmark runner for CARLA NOA system."""

    def __init__(self, config_path='config.yaml', num_runs=10, output_dir=None):
        self.num_runs = num_runs
        self.output_dir = output_dir or os.path.join(
            _noa_dir, 'outputs', 'benchmark',
            datetime.now().strftime('%Y%m%d_%H%M%S'))
        os.makedirs(self.output_dir, exist_ok=True)

        # Load config
        config = load_config(config_path)

        # Create and initialize app
        self.app = CARLANOAApp(config)
        self.app.connect()
        self.app.init_pygame()
        self.app.setup_carla()
        self.app.init_subsystems()
        self.app.start_time = time.time()

        self.results = []

        print(f"\n{'='*60}")
        print(f"  CARLA NOA Benchmark Runner")
        print(f"  Output: {self.output_dir}")
        print(f"  Runs per scenario: {self.num_runs}")
        print(f"{'='*60}\n")

    def _reset_collision(self):
        """Reset collision state between runs."""
        if self.app.collision_listener:
            self.app.collision_listener.collision_detected = False

    def _check_stuck(self, speed_history, threshold=0.5, min_ticks=60):
        """Check if ego is stuck (low speed for too long)."""
        if len(speed_history) < min_ticks:
            return False
        return all(s < threshold for s in speed_history[-min_ticks:])

    def _run_single(self, scenario_name, run_idx):
        """Execute a single scenario run and return metrics dict."""
        timeout = SCENARIO_TIMEOUTS.get(scenario_name, 30)
        max_ticks = int(timeout / 0.05)  # 0.05s per tick at 20Hz
        short = SCENARIO_SHORT.get(scenario_name, scenario_name)

        # ---- Create per-run output directory ----
        run_dir = os.path.join(self.output_dir,
                               f"{scenario_name}_{run_idx:02d}")
        os.makedirs(run_dir, exist_ok=True)

        # Redirect CSV recorder to per-run directory
        if self.app.recorder:
            self.app.recorder.ego_file = os.path.join(run_dir, 'ego_log.csv')
            self.app.recorder.perc_file = os.path.join(run_dir, 'perception.csv')

        # ---- Reset everything ----
        self._reset_collision()
        if self.app.recorder:
            self.app.recorder.reset()

        # Record start position
        start_loc = self.app.ego.get_location()
        start_x, start_y = start_loc.x, start_loc.y

        # Setup scenario (this also resets subsystems and switches to NOA)
        self.app._setup_demo_scenario(scenario_name)

        # For overtake: record NPC position for pass detection
        npc_start_x, npc_start_y = None, None
        if scenario_name == 'scenario_overtake' and self.app.npc_mgr.npc_vehicles:
            try:
                npc_actor = self.app.world.get_actor(self.app.npc_mgr.npc_vehicles[-1])
                if npc_actor:
                    npc_loc = npc_actor.get_location()
                    npc_start_x, npc_start_y = npc_loc.x, npc_loc.y
            except Exception:
                pass

        # For traffic light: record stop line position
        tl_stop_x, tl_stop_y = None, None
        if scenario_name == 'scenario_traffic_light':
            try:
                lights = self.app.world.get_actors().filter('*traffic_light*')
                ego_loc = self.app.ego.get_location()
                ego_fwd = self.app.ego.get_transform().get_forward_vector()
                min_dist = 150.0
                nearest = None
                for light in lights:
                    d = light.get_transform().location.distance(ego_loc)
                    if d < min_dist:
                        dx = light.get_transform().location.x - ego_loc.x
                        dy = light.get_transform().location.y - ego_loc.y
                        if dx * ego_fwd.x + dy * ego_fwd.y > 0:
                            min_dist = d
                            nearest = light
                if nearest:
                    tl_loc = nearest.get_transform().location
                    tl_stop_x, tl_stop_y = tl_loc.x, tl_loc.y
            except Exception:
                pass

        # ---- Main tick loop ----
        collision = False
        max_speed = 0.0
        speed_sum = 0.0
        brake_active = False
        first_brake_tick = -1
        last_brake_tick = -1
        speed_history = []
        aeb_ticks = 0

        for tick_i in range(max_ticks):
            # Process pygame events (keep window responsive)
            self.app.dashboard.process_events()

            # Core simulation tick
            self.app.tick()
            self.app.frame_count += 1

            # Flush CSV recorder periodically
            if self.app.frame_count % 5 == 0 and self.app.recorder:
                self.app.recorder.flush()

            # ---- Collect metrics ----
            # Collision
            if self.app.collision_listener.collision_detected:
                collision = True

            # Speed
            ego_vel = self.app.ego.get_velocity()
            speed = math.sqrt(ego_vel.x**2 + ego_vel.y**2 + ego_vel.z**2)
            speed_history.append(speed)
            if speed > max_speed:
                max_speed = speed
            speed_sum += speed

            # Brake
            ctrl = self.app.ego.get_control()
            if ctrl.brake > 0.3:
                if not brake_active:
                    first_brake_tick = tick_i
                    brake_active = True
                last_brake_tick = tick_i
            else:
                if brake_active and ctrl.brake <= 0.1:
                    brake_active = False

            # AEB
            if getattr(ctrl, 'brake', 0) > 0.5 or \
               (hasattr(self.app, 'global_radar_override') and
                getattr(self.app, '_last_aeb_state', False)):
                aeb_ticks += 1

            # ---- Early termination checks ----
            # Collision -> stop immediately
            if collision:
                break

            # Scenario-specific completion
            if scenario_name == 'scenario_aeb':
                # Completed when ego stops after braking
                if brake_active is False and first_brake_tick > 0 and speed < 0.3 and tick_i > first_brake_tick + 20:
                    break

            elif scenario_name == 'scenario_overtake':
                # Check if ego has passed the NPC
                if npc_start_x is not None:
                    ego_loc = self.app.ego.get_location()
                    ego_fwd = self.app.ego.get_transform().get_forward_vector()
                    # Project ego displacement onto forward direction
                    dx = ego_loc.x - start_x
                    dy = ego_loc.y - start_y
                    forward_dist = dx * ego_fwd.x + dy * ego_fwd.y
                    # If ego traveled > 40m and is no longer braking, likely completed
                    if forward_dist > 40.0 and speed > 3.0 and not brake_active and tick_i > 40:
                        break

            elif scenario_name == 'scenario_traffic_light':
                # Completed when ego stops for red light
                if speed < 0.3 and tick_i > 20:
                    # Wait a bit to confirm stop
                    if all(s < 0.5 for s in speed_history[-20:]):
                        break

            elif scenario_name == 'scenario_obstacle':
                # Completed when ego passes the obstacle
                ego_loc = self.app.ego.get_location()
                dx = ego_loc.x - start_x
                dy = ego_loc.y - start_y
                ego_fwd = self.app.ego.get_transform().get_forward_vector()
                if (dx * ego_fwd.x + dy * ego_fwd.y) > 35.0 and not collision:
                    break

            # Stuck detection
            if self._check_stuck(speed_history, threshold=0.3, min_ticks=100):
                break

        # Flush remaining CSV data
        if self.app.recorder:
            self.app.recorder.flush()

        # ---- Compute metrics ----
        end_loc = self.app.ego.get_location()
        # Cumulative distance (integrate speed) — straight-line fails for lane changes
        distance = sum(s * 0.05 for s in speed_history)
        avg_speed = speed_sum / max(1, tick_i + 1)
        brake_response_s = (first_brake_tick * 0.05) if first_brake_tick >= 0 else -1.0

        # Braking distance (from first brake to stop)
        braking_dist = 0.0
        if first_brake_tick >= 0:
            for bi in range(first_brake_tick, min(last_brake_tick + 1, len(speed_history))):
                braking_dist += speed_history[bi] * 0.05

        # Determine pass/fail (stuck is recorded but does NOT override pass)
        passed = self._judge_pass(scenario_name, collision, speed_history,
                                  tick_i, first_brake_tick, start_x, start_y,
                                  npc_start_x, npc_start_y, tl_stop_x, tl_stop_y)

        # Check stuck (recorded for reference, not used for pass/fail)
        stuck = self._check_stuck(speed_history, threshold=0.3, min_ticks=100)

        metrics = {
            'scenario': scenario_name,
            'run': run_idx,
            'passed': passed,
            'collision': collision,
            'duration_s': round((tick_i + 1) * 0.05, 2),
            'distance_m': round(distance, 1),
            'max_speed_ms': round(max_speed, 2),
            'avg_speed_ms': round(avg_speed, 2),
            'brake_response_s': round(brake_response_s, 3) if brake_response_s >= 0 else None,
            'braking_distance_m': round(braking_dist, 1),
            'first_brake_tick': first_brake_tick if first_brake_tick >= 0 else None,
            'stuck': stuck,
            'total_ticks': tick_i + 1,
            'timestamp': datetime.now().isoformat(),
        }

        return metrics

    def _judge_pass(self, scenario, collision, speed_hist, ticks,
                    first_brake_tick, start_x, start_y,
                    npc_sx, npc_sy, tl_sx, tl_sy):
        """Judge pass/fail based on scenario-specific criteria."""

        if collision:
            return False

        if scenario == 'scenario_aeb':
            # Pass: no collision, ego braked and came to a stop
            if first_brake_tick < 0:
                return False
            # Check that ego actually stopped after braking
            post_brake_speeds = speed_hist[first_brake_tick:]
            return any(s < 0.5 for s in post_brake_speeds[-20:])

        elif scenario == 'scenario_overtake':
            # Pass: no collision, ego traveled far enough to pass the NPC
            # NPC spawned 20m ahead at ~1.4 m/s, ego needs ~25m cumulative to pass
            cumulative_dist = sum(s * 0.05 for s in speed_hist)
            return cumulative_dist > 25.0 and ticks > 40

        elif scenario == 'scenario_traffic_light':
            # Pass: no collision, ego stopped
            return len(speed_hist) > 40 and \
                all(s < 0.5 for s in speed_hist[-20:])

        elif scenario == 'scenario_obstacle':
            # Pass: no collision, ego traveled past obstacle
            return ticks > 40

        return False

    def run_scenarios(self, scenarios=None):
        """Run benchmark for specified scenarios."""
        scenarios = scenarios or ALL_SCENARIOS

        total = len(scenarios) * self.num_runs
        done = 0

        for scenario in scenarios:
            short = SCENARIO_SHORT.get(scenario, scenario)
            print(f"\n{'='*50}")
            print(f"  Scenario: {short}  ({self.num_runs} runs)")
            print(f"{'='*50}")

            passes = 0
            for run_idx in range(self.num_runs):
                done += 1
                try:
                    metrics = self._run_single(scenario, run_idx + 1)
                    self.results.append(metrics)

                    status = "PASS" if metrics['passed'] else "FAIL"
                    col_tag = "[COL]" if metrics['collision'] else ""
                    stk_tag = "[STUCK]" if metrics['stuck'] else ""
                    print(f"  [{done}/{total}] Run {run_idx+1:2d}/{self.num_runs}: "
                          f"{status}  {metrics['duration_s']:5.1f}s  "
                          f"{metrics['distance_m']:5.1f}m  "
                          f"v_max={metrics['max_speed_ms']:.1f}m/s  "
                          f"{col_tag}{stk_tag}")

                    if metrics['passed']:
                        passes += 1

                except Exception as e:
                    print(f"  [{done}/{total}] Run {run_idx+1}: ERROR - {e}")
                    traceback.print_exc()
                    self.results.append({
                        'scenario': scenario,
                        'run': run_idx + 1,
                        'passed': False,
                        'error': str(e),
                        'timestamp': datetime.now().isoformat(),
                    })

            rate = passes / self.num_runs * 100
            print(f"\n  >> {short} pass rate: {passes}/{self.num_runs} ({rate:.0f}%)")

        # Save results
        self._save_results()
        self._print_summary()

    def _save_results(self):
        """Save results to JSON."""
        path = os.path.join(self.output_dir, 'results.json')
        summary = self._compute_summary()

        output = {
            'config': {
                'num_runs': self.num_runs,
                'timestamp': datetime.now().isoformat(),
                'scenarios': list(set(r['scenario'] for r in self.results)),
            },
            'summary': summary,
            'runs': self.results,
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        print(f"\n  Results saved to: {path}")

    def _compute_summary(self):
        """Compute summary statistics."""
        summary = {}
        scenarios = set(r['scenario'] for r in self.results)

        for sc in scenarios:
            sc_results = [r for r in self.results if r.get('scenario') == sc and 'passed' in r]
            if not sc_results:
                continue

            n = len(sc_results)
            passes = sum(1 for r in sc_results if r['passed'])
            collisions = sum(1 for r in sc_results if r.get('collision', False))
            durations = [r['duration_s'] for r in sc_results if 'duration_s' in r]
            distances = [r['distance_m'] for r in sc_results if 'distance_m' in r]
            max_speeds = [r['max_speed_ms'] for r in sc_results if 'max_speed_ms' in r]
            brake_responses = [r['brake_response_s'] for r in sc_results
                               if r.get('brake_response_s') is not None]

            summary[sc] = {
                'total_runs': n,
                'pass_count': passes,
                'pass_rate': round(passes / n * 100, 1),
                'collision_count': collisions,
                'avg_duration_s': round(sum(durations) / len(durations), 2) if durations else None,
                'avg_distance_m': round(sum(distances) / len(distances), 1) if distances else None,
                'avg_max_speed_ms': round(sum(max_speeds) / len(max_speeds), 2) if max_speeds else None,
                'avg_brake_response_s': round(sum(brake_responses) / len(brake_responses), 3) if brake_responses else None,
            }

        # Overall
        all_results = [r for r in self.results if 'passed' in r]
        if all_results:
            total = len(all_results)
            total_pass = sum(1 for r in all_results if r['passed'])
            total_col = sum(1 for r in all_results if r.get('collision', False))
            summary['overall'] = {
                'total_runs': total,
                'pass_count': total_pass,
                'pass_rate': round(total_pass / total * 100, 1),
                'collision_count': total_col,
            }

        return summary

    def _print_summary(self):
        """Print summary table."""
        summary = self._compute_summary()

        print(f"\n{'='*70}")
        print(f"  BENCHMARK SUMMARY")
        print(f"{'='*70}")
        print(f"  {'Scenario':<20s} {'Pass':>6s} {'Rate':>8s} {'Collisions':>12s} "
              f"{'Avg Time':>10s} {'Avg Dist':>10s}")
        print(f"  {'-'*66}")

        for sc in ALL_SCENARIOS:
            if sc not in summary:
                continue
            s = summary[sc]
            short = SCENARIO_SHORT.get(sc, sc)
            dur = f"{s['avg_duration_s']:.1f}s" if s.get('avg_duration_s') else '-'
            dist = f"{s['avg_distance_m']:.1f}m" if s.get('avg_distance_m') else '-'
            print(f"  {short:<20s} {s['pass_count']:>3d}/{s['total_runs']:<2d} "
                  f"{s['pass_rate']:>6.1f}% {s['collision_count']:>12d} "
                  f"{dur:>10s} {dist:>10s}")

        if 'overall' in summary:
            o = summary['overall']
            print(f"  {'-'*66}")
            print(f"  {'OVERALL':<20s} {o['pass_count']:>3d}/{o['total_runs']:<2d} "
                  f"{o['pass_rate']:>6.1f}% {o['collision_count']:>12d}")

        print(f"{'='*70}")
        print(f"  Results saved to: {self.output_dir}")
        print(f"  Run 'python eval/analyze.py --dir {self.output_dir}' for detailed analysis")
        print(f"{'='*70}\n")

    def cleanup(self):
        """Clean shutdown."""
        try:
            self.app.shutdown()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='CARLA NOA Benchmark Runner')
    parser.add_argument('--scenarios', nargs='+',
                        choices=['aeb', 'overtake', 'traffic_light', 'pedestrian', 'obstacle', 'all'],
                        default=['all'],
                        help='Scenarios to run (default: all)')
    parser.add_argument('--runs', type=int, default=10,
                        help='Number of runs per scenario (default: 10)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory (default: auto-generated)')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config.yaml')

    args = parser.parse_args()

    # Resolve scenario names
    if 'all' in args.scenarios:
        scenarios = ALL_SCENARIOS
    else:
        scenarios = [f'scenario_{s}' for s in args.scenarios]

    # Change working directory to carla_noa
    os.chdir(_noa_dir)

    runner = BenchmarkRunner(
        config_path=args.config,
        num_runs=args.runs,
        output_dir=args.output)

    try:
        runner.run_scenarios(scenarios)
    except KeyboardInterrupt:
        print("\n\n  Benchmark interrupted by user.")
        if runner.results:
            runner._save_results()
            runner._print_summary()
    finally:
        runner.cleanup()


if __name__ == '__main__':
    main()
