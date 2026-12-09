"""Screen fixed-speed checkpoints with the same full strict G2 cohorts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys

from .probe_alignment import G2_LIMITS, SPEED28_FINAL_COHORTS, SPEED28_TARGET_SPEED


HIP_IDS = (0, 3, 6, 9)
SELECTION_COHORTS = (("isaac", 46), ("isaac", 73), ("mujoco", 46))


def probe(checkpoint, backend, seed, directory):
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{backend}_seed{seed}.json"
    log = output.with_suffix(".log")
    command = [sys.executable, "-u", "-m", "rc2027_bridge_ppo.probe_alignment", "g2",
               "--backend", backend, "--seed", str(seed), "--checkpoint", str(checkpoint), "--out", str(output)]
    with log.open("w", encoding="utf-8") as stream:
        status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
    if status not in (0, 1) or not output.is_file():
        raise RuntimeError(f"G2 did not produce a report; see {log}")
    report = json.loads(output.read_text(encoding="utf-8"))
    if (report["backend"] != backend or report["seed"] != seed
            or report["max_wheel_speed_rad_s"] != 28. or report["wheel_mapping"] != "turn_priority"
            or report["width_m"] != .4 or report["passed"] != (status == 0)):
        raise RuntimeError(f"Unexpected G2 report: {output}")
    return report


def cohort_summary(report):
    return dict(backend=report["backend"], seed=report["seed"], update=report["update"],
                fixed_successes=sum(run["outcome"] == "success" for run in report["runs"]),
                random_successes=report["random_successes"], low_height_timeouts=report["low_height_timeouts"],
                random_mean_speed_m_s=report["random_mean_speed_m_s"],
                strict_g2_passed=report["passed"], worst_half_track_run=report["worst_half_track_run"],
                **{metric: report[metric] for metric in G2_LIMITS})


def mujoco_non_regression(report, baseline_width):
    limits = dict(G2_LIMITS, max_half_track_m_on_span=baseline_width)
    return (report["fixed_successes"] == 5 and report["random_successes"] == 64
            and report["low_height_timeouts"] == 0
            and all(report[key] is not None and report[key] <= limit for key, limit in limits.items())
            and report["random_mean_speed_m_s"] >= SPEED28_TARGET_SPEED)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_cohort_csv(path, cohorts):
    rows = [dict(candidate=name, **{key: value for key, value in cohort.items() if key != "worst_half_track_run"})
            for name, cohort in cohorts]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_bias_candidates(checkpoint, directory):
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    original = source["policy"]["actor.4.bias"].clone()
    vectors = {f"mirror_{offset:.2f}": (-offset, offset, -offset, offset)
               for offset in (.15, .30, .50, .75, 1.)}
    vectors.update(diagonal_1=(-.30, .10, -.05, .60), diagonal_2=(-.45, .15, -.10, .90))
    for name, values in vectors.items():
        bias = original.clone()
        bias[list(HIP_IDS)] += bias.new_tensor(values)
        source["policy"]["actor.4.bias"] = bias
        torch.save(source, directory / f"{name}.pt")
    return vectors


def first_round_sort(report):
    speed = report["random_mean_speed_m_s"] or 0.
    width = report["max_half_track_m_on_span"]
    return (not (report["strict_g2_passed"] and speed >= 1.665),
            -(report["fixed_successes"] + report["random_successes"]),
            report["low_height_timeouts"], speed < 1.665, speed < SPEED28_TARGET_SPEED,
            width is None, width or 0., -speed)


def screen_biases(checkpoint, baseline, out, workers):
    if not (baseline.parent / "phase0_summary.json").is_file():
        raise ValueError("Phase 0 summary is required before Phase 1")
    baseline_width = json.loads(baseline.read_text(encoding="utf-8"))["max_half_track_m_on_span"]
    candidates = out / "checkpoints"
    vectors = make_bias_candidates(checkpoint, candidates)

    def run(job):
        stage, name, backend, seed = job
        return name, cohort_summary(probe(candidates / f"{name}.pt", backend, seed, out / stage / name))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        first = dict(pool.map(run, (("round1", name, "isaac", 46) for name in vectors)))
        write_cohort_csv(out / "round1.csv", first.items())
        ranked = sorted(first, key=lambda name: first_round_sort(first[name]))
        shortlist = ranked[:3]
        second = {name: [] for name in shortlist}
        jobs = (("round2", name, backend, seed) for name in shortlist for backend, seed in SELECTION_COHORTS)
        for name, report in pool.map(run, jobs):
            second[name].append(report)
    write_cohort_csv(out / "round2.csv", ((name, r) for name in shortlist for r in second[name]))

    rankings = []
    for name in shortlist:
        *isaac, mujoco = second[name]
        speed = sum(r["random_mean_speed_m_s"] or 0. for r in isaac) / len(isaac)
        width = max(r["max_half_track_m_on_span"] or float("inf") for r in isaac)
        gates = dict(isaac_all_pass=all(r["strict_g2_passed"] for r in isaac),
                     isaac_speed_pass=speed >= SPEED28_TARGET_SPEED,
                     mujoco_non_regression=mujoco_non_regression(mujoco, baseline_width))
        rankings.append(dict(candidate=name, checkpoint=str(candidates / f"{name}.pt"),
                             hip_bias_logits=vectors[name], isaac_speed_mean_m_s=speed,
                             isaac_worst_half_track_m=width if width != float("inf") else None,
                             passed=all(gates.values()), gates=gates, cohorts=second[name]))
    rankings.sort(key=lambda item: (
        not item["passed"], not item["gates"]["isaac_all_pass"],
        not item["gates"]["isaac_speed_pass"], not item["gates"]["mujoco_non_regression"],
        item["isaac_worst_half_track_m"] is None, item["isaac_worst_half_track_m"] or 0.,
        -item["isaac_speed_mean_m_s"]))
    write_json(out / "phase1_summary.json", dict(
        phase=1, baseline=str(checkpoint), phase1_passed=rankings[0]["passed"],
        next_phase=3 if rankings[0]["passed"] else 2,
        selected_checkpoint=rankings[0]["checkpoint"] if rankings[0]["passed"] else None,
        first_round_order=ranked, bias_vectors=vectors, rankings=rankings))


def screen_offsets(checkpoint, original, phase0, out):
    import torch

    m1_report = json.loads((out / "m1_selected" / "mujoco_seed46.json").read_text(encoding="utf-8"))
    if m1_report["checkpoint"] != str(checkpoint):
        raise ValueError("Phase 3 must use the M1-selected checkpoint")
    if m1_report["max_half_track_m_on_span"] <= .175:
        write_json(out / "phase3_summary.json", dict(
            phase=3, next_phase=4, selected_checkpoint=str(checkpoint), offset_rad=0.,
            cohorts=[cohort_summary(m1_report)], reason="M1 policy already meets the MuJoCo width gate"))
        return
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    offset_dir = out / "checkpoints"
    offset_dir.mkdir(parents=True, exist_ok=True)
    original_zero = offset_dir / "original_explicit_zero.pt"
    original_state = torch.load(original, map_location="cpu", weights_only=True)
    torch.save(dict(original_state, hip_inward_offset_rad=0.), original_zero)

    def evaluate(job):
        policy, backend, seed, directory = job
        return probe(policy, backend, seed, directory)

    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = ((original_zero, backend, seed, out / "zero_regression")
                 for backend, seed in SELECTION_COHORTS)
        zero_report = []
        for result in pool.map(evaluate, tasks):
            name = f"{result['backend']}_seed{result['seed']}"
            baseline = json.loads((phase0 / (name + ".json")).read_text(encoding="utf-8"))
            unchanged = all(result[key] == value for key, value in baseline.items() if key != "checkpoint")
            if not unchanged:
                raise RuntimeError(f"Explicit zero changed the original baseline measurements for {name}")
            zero_report.append(dict(cohort=name, rollouts=69, all_existing_report_fields_identical=unchanged))
        write_json(out / "zero_regression.json", zero_report)
        scanned = []
        for offset in (.02, .04, .06, .08, .10):
            policy = offset_dir / f"offset_{offset:.2f}rad.pt"
            torch.save(dict(source, hip_inward_offset_rad=offset), policy)
            jobs = ((policy, backend, seed, out / policy.stem) for backend, seed in SELECTION_COHORTS)
            cohorts = [cohort_summary(result) for result in pool.map(evaluate, jobs)]
            passed = all(r["strict_g2_passed"] and r["random_mean_speed_m_s"] >= SPEED28_TARGET_SPEED
                         for r in cohorts)
            worst = max((r["max_half_track_m_on_span"] for r in cohorts
                         if r["max_half_track_m_on_span"] is not None), default=None)
            scanned.append(dict(candidate=policy.stem, checkpoint=str(policy), hip_inward_offset_rad=offset,
                                passed=passed, worst_half_track_m=worst, cohorts=cohorts))
            write_json(out / "offset_scan.json", scanned)
    write_cohort_csv(out / "offset_scan.csv", ((row["candidate"], cohort)
                                              for row in scanned for cohort in row["cohorts"]))
    viable = [row for row in scanned if row["passed"]]
    with_margin = [row for row in viable if row["worst_half_track_m"] <= .174]
    preferred = with_margin or viable
    selected = preferred[0] if preferred else None
    write_json(out / "phase3_summary.json", dict(
        phase=3, original_m1_checkpoint=str(checkpoint), first_mujoco_check=cohort_summary(m1_report),
        zero_regression=zero_report, offset_scan=scanned,
        provisional_m2_pass=selected is not None, next_phase=4 if selected else None,
        selected_checkpoint=selected["checkpoint"] if selected else None,
        selection_rule="Smallest dual-pass offset, prioritizing at least 1 mm of worst-case width margin."))


def verify_new_seeds(checkpoint, selection, out, workers):
    phase3 = json.loads(selection.read_text(encoding="utf-8"))
    if phase3["next_phase"] != 4:
        raise ValueError("Phase 3 must select a checkpoint before Phase 4")
    selected = Path(phase3["selected_checkpoint"])
    if checkpoint.read_bytes() != selected.read_bytes():
        raise ValueError("Phase 4 checkpoint differs from the selected Phase 3 checkpoint")

    def run(pair):
        backend, seed = pair
        return cohort_summary(probe(checkpoint, backend, seed, out / "python_checkpoint"))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        reports = list(pool.map(run, SPEED28_FINAL_COHORTS))
    write_cohort_csv(out / "python_cohorts.csv", ((checkpoint.stem, report) for report in reports))
    passed = all(row["strict_g2_passed"] and row["random_mean_speed_m_s"] >= SPEED28_TARGET_SPEED
                 for row in reports)
    write_json(out / "python_preexport_summary.json", dict(
        phase=4, checkpoint=str(checkpoint), all_cohorts_g2_and_speed_passed=passed, cohorts=reports))
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--mujoco-baseline", type=Path)
    modes.add_argument("--phase3-original", type=Path, help="original 28 rad/s checkpoint for zero regression")
    modes.add_argument("--phase3-summary", type=Path, help="verify five Phase 4 cohorts for the selected checkpoint")
    parser.add_argument("--phase0", type=Path, help="Phase 0 cohort reports for zero regression")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.phase3_original is not None:
        if args.phase0 is None:
            parser.error("--phase3-original requires --phase0")
        screen_offsets(args.checkpoint, args.phase3_original, args.phase0, args.out)
    elif args.phase3_summary is not None:
        return 0 if verify_new_seeds(args.checkpoint, args.phase3_summary, args.out, args.workers) else 1
    else:
        screen_biases(args.checkpoint, args.mujoco_baseline, args.out, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
