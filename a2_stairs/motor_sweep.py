"""Matched A2 motor sensitivity experiment on the 20-step LiDAR task."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from .validation import acceptance


GROUPS = (('base', 0, 0), ('A', 2, 2), ('B', 4, 5), ('C', 6, 8), ('D', 10, 10), ('E', 20, 15))
CENTER = 'x+0.00_y+0.00_yaw+0'


def summarize(root):
    rows, reasons = [], {}
    expected = None
    reference = None
    for label, delay, tau in GROUPS:
        path = root/label
        batch = json.loads((path/'batch.json').read_text())
        cases = batch['cases']
        poses = {r['case']: (r['dx_m'], r['dy_m'], r['yaw_deg']) for r in cases}
        if expected is None:
            expected = poses
        if len(poses) != 27 or len(cases) != 27 or poses != expected or poses.get(CENTER) != (0, 0, 0):
            raise ValueError(f'{label}: unmatched starting poses')
        for case in cases:
            config = json.loads((path/case['case']/'settings.json').read_text())
            fixed = {k: v for k, v in config.items()
                     if not k.startswith('motor_') and k not in ('dx_m', 'dy_m', 'yaw_deg', 'timing')}
            timing = config.get('timing', {})
            if timing.get('compensate') or timing.get('feedback_ms') or timing.get('map_ms'):
                raise ValueError(f'{label}: motor sweep requires motor-only delays')
            if reference is None:
                reference = fixed
            if (fixed != reference or config['terrain_source'] != 'lidar_xyz' or config['controller'] != 'v3'
                    or config['target_speed'] != .30 or config['steps'] != 20
                    or (config['dx_m'], config['dy_m'], config['yaw_deg']) != poses[case['case']]
                    or (config['motor_delay_ms'], config['motor_tau_ms']) != (delay, tau)
                    or (case['motor_delay_ms'], case['motor_tau_ms']) != (delay, tau)):
                raise ValueError(f"{label}/{case['case']}: unexpected experiment settings")
        passed = [r for r in cases if r['success']]
        center = next(r for r in cases if r['case'] == CENTER)
        reasons[label] = dict(Counter(r['reason'] for r in cases))
        rows.append(dict(group=label, delay_ms=delay, tau_ms=tau, total=len(cases),
                         summit=len(passed), accepted=sum(map(acceptance, cases)),
                         switched_to_crawl=sum(r['crawl_fallback'] for r in cases),
                         summit_median_speed_mps=median(r['mid_speed_mps'] for r in passed) if passed else None,
                         summit_median_time_s=median(r['sim_time_s'] for r in passed) if passed else None,
                         median_end_s=median(r['sim_time_s'] for r in cases),
                         median_unplanned_loss_s=median(r['unplanned_loss_s'] for r in cases),
                         median_peak_roll_deg=median(r['peak_roll_deg'] for r in cases),
                         median_motor_rmse_Nm=median(r['motor_rmse_Nm'] for r in cases),
                         center_result=center['reason'], center_end_s=center['sim_time_s'],
                         center_speed_mps=center.get('mid_speed_mps'), center_peak_roll_deg=center['peak_roll_deg'],
                         center_unplanned_loss_s=center['unplanned_loss_s'],
                         center_motor_rmse_Nm=center['motor_rmse_Nm']))
    with (root/'motor_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(groups=rows, reasons=reasons)
    (root/'motor_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--report-only', action='store_true')
    mode.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('Expected at least one worker')
    if not args.report_only:
        args.out.mkdir(parents=True, exist_ok=args.resume)
        for label, delay, tau in GROUPS:
            output = args.out/label
            cmd = [sys.executable, '-m', 'a2_stairs.batch', '--controller', 'v3', '--terrain', 'lidar',
                   '--steps', '20', '--target-speed', '.30', '--jobs', str(args.jobs),
                   '--motor-delay-ms', str(delay), '--motor-tau-ms', str(tau), '--out', str(output)]
            if args.resume:
                cmd.append('--resume')
            # Batch exit 1 denotes a completed grid with failed acceptance checks.
            status = subprocess.run(cmd).returncode
            if status not in (0, 1) or not (output/'batch.json').exists():
                raise RuntimeError(f'{label}: batch did not complete, exit code {status}')
    for row in summarize(args.out):
        print(f"{row['group']:>4}    summit {row['summit']:2}/27    accepted {row['accepted']:2}/27"
              f"    switched to crawl {row['switched_to_crawl']:2}/27")


if __name__ == '__main__':
    main()
