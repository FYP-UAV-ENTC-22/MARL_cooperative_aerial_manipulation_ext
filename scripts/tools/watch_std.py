"""Watch the two-phase S500 + PX4 hover training (scripts/skrl/train_two_phase.sh) and stop it if it goes wrong.

Every --interval seconds (5 minutes) it reads the TensorBoard events of the phase-1 run, then of the phase-2 run once
that starts, and appends the timestep, policy std, payload position error and environment steps per second to
logs/skrl/watch.log. It stops the training
  - at its first log point at or after timestep 15,000 of phase 1, if the policy std is above 0.85 (it starts at 1 and
    stuck near that ceiling when the entropy bonus outweighed the reward), or
  - at any time, if a loss is NaN,
by killing train_two_phase.sh and train_resumable.sh first, so that nothing restarts, then train.py. It exits when no
training process is left.

Needs only the tensorboard package. train_two_phase.sh starts it in tmux window "watch"; by hand, from any directory:
    python scripts/tools/watch_std.py --since 2026-12-03_21-00-00
"""

import argparse
import math
import os
import signal
import time
from datetime import datetime

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# tags as skrl and the hover env write them (checked on the 30 Nov 2026 run)
STD_TAG = "Policy / Standard deviation (falcon1)"
POSITION_ERROR_TAG = "Metrics/pose_command/position_error"  # payload to commanded position (m), mean over envs
LOSS_PREFIX = "Loss / "  # Policy, Value and Entropy loss
SCRIPTS = ("train_two_phase.sh", "train_resumable.sh", "train.py")  # killed in this order

repo = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
parser = argparse.ArgumentParser(description="Log the two-phase hover training and stop it if it goes wrong.")
parser.add_argument(
    "--since",
    default=datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
    help="Only runs started at or after this time, as their directory names start: YYYY-mm-dd_HH-MM-SS (default: now).",
)
parser.add_argument("--root", default=os.path.join(repo, "logs/skrl/mappo_castor_s500_px4_hover"))
parser.add_argument("--phases", nargs="+", default=["s500_px4_v3_p1", "s500_px4_v3_p2"], help="Experiment names.")
parser.add_argument("--log", default=os.path.join(repo, "logs/skrl/watch.log"))
parser.add_argument("--interval", type=float, default=300.0, help="Seconds between log points.")
parser.add_argument("--std_check_timestep", type=int, default=15000)
parser.add_argument("--std_max", type=float, default=0.85)
parser.add_argument("--startup_timeout", type=float, default=1800.0, help="Give up if no training starts by then (s).")
parser.add_argument("--repo", default=repo, help="Only training processes running in this directory are watched.")
args = parser.parse_args()
args.repo = os.path.realpath(args.repo)


def log(message):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}"
    print(line, flush=True)
    with open(args.log, "a") as file:
        file.write(line + "\n")


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as file:
            return file.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def training_processes():
    """{script: [pid, ...]} of the training scripts running in --repo."""
    found = {script: [] for script in SCRIPTS}
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as file:
                argv = [arg.decode(errors="replace") for arg in file.read().split(b"\0") if arg]
            cwd = os.readlink(f"/proc/{entry}/cwd")
        except OSError:
            continue
        if cwd != args.repo or not argv or not alive(entry):
            continue
        program = os.path.basename(argv[0])
        for script in SCRIPTS:
            # "bash scripts/skrl/train_resumable.sh ...", "python -u scripts/skrl/train.py ...": match the script as a
            # whole argument, so neither a shell whose command line mentions it nor an editor that has it open counts
            interpreter = program == "bash" if script.endswith(".sh") else program.startswith("python")
            path = f"scripts/skrl/{script}"
            if interpreter and any(arg == path or arg.endswith("/" + path) for arg in argv[1:3] if " " not in arg):
                found[script].append(int(entry))
    return found


def kill(pids, grace):
    """SIGTERM, then SIGKILL whatever is still alive after `grace` seconds; returns the pids that survived both."""
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 10.0)):
        for pid in pids:
            if alive(pid):
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
        deadline = time.time() + wait
        while time.time() < deadline and any(alive(pid) for pid in pids):
            time.sleep(0.5)
    return [pid for pid in pids if alive(pid)]


def stop_training(reason):
    log(f"STOP: {reason}")
    for script, grace in (("train_two_phase.sh", 5.0), ("train_resumable.sh", 5.0), ("train.py", 60.0)):
        pids = training_processes()[script]
        survivors = kill(pids, grace) if pids else []
        log(f"  killed {script} {pids or '(none running)'}" + (f"; STILL ALIVE: {survivors}" if survivors else ""))


class Run:
    def __init__(self, path, phase):
        self.path = path
        self.phase = phase  # 1, 2, ...
        self.events = EventAccumulator(path, size_guidance={"scalars": 0})  # 0 keeps every point
        self.checked = {}  # loss tag -> points already checked for NaN
        self.previous = None  # (step, wall time) of the last point logged

    def report(self):
        """Read the new events, log a line; returns (timestep, std or None, NaN loss message or None)."""
        self.events.Reload()
        tags = self.events.Tags()["scalars"]
        nan = None
        for tag in sorted(tag for tag in tags if tag.startswith(LOSS_PREFIX)):
            points = self.events.Scalars(tag)
            for point in points[self.checked.get(tag, 0) :]:
                if nan is None and math.isnan(point.value):
                    nan = f"{tag} is NaN at timestep {point.step} of phase {self.phase} ({self.path})"
            self.checked[tag] = len(points)
        if POSITION_ERROR_TAG not in tags:
            log(f"phase {self.phase}  no TensorBoard points yet")
            return 0, None, nan
        points = self.events.Scalars(POSITION_ERROR_TAG)
        last = points[-1]
        start = self.previous or (points[0].step, points[0].wall_time)
        rate = (last.step - start[0]) / (last.wall_time - start[1]) if last.wall_time > start[1] else None
        self.previous = (last.step, last.wall_time)
        std = self.events.Scalars(STD_TAG)[-1].value if STD_TAG in tags else None
        log(
            f"phase {self.phase}  timestep {last.step:>7}  std {'-' if std is None else f'{std:.3f}'}"
            f"  position error {last.value:.3f} m  steps/s {'-' if rate is None else f'{rate:.2f}'}"
        )
        return last.step, std, nan


def current_run():
    """(phase, directory) of the newest run of the latest phase started since --since, or None."""
    try:
        names = os.listdir(args.root)
    except FileNotFoundError:
        return None
    latest = None
    for phase, experiment in enumerate(args.phases, 1):
        runs = sorted(
            name
            for name in names
            if name.endswith("_" + experiment) and name[:19] >= args.since and os.path.isdir(os.path.join(args.root, name))
        )
        if runs:
            latest = (phase, os.path.join(args.root, runs[-1]))
    return latest


def main():
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
    log(
        f"watch {' then '.join(args.phases)} in {args.root}, runs from {args.since}; stop if std > {args.std_max} at"
        f" the first point at or after timestep {args.std_check_timestep} of phase 1, or if a loss is NaN"
    )
    started = time.time()
    run = None
    std_checked = False
    seen_training = False
    while True:
        processes = training_processes()
        running = any(processes.values())
        if running and not seen_training:
            log(f"training processes: {processes}")
        seen_training |= running
        found = current_run()
        if found and (run is None or found[1] != run.path):
            if run is not None:  # the rest of the previous run before moving on
                _, _, nan = run.report()
                if nan:
                    stop_training(nan)
                    return 1
            run = Run(found[1], found[0])
            log(f"phase {run.phase} run: {run.path}")
        if run is not None:
            timestep, std, nan = run.report()
            if nan:
                stop_training(nan)
                return 1
            if run.phase == 1 and not std_checked and timestep >= args.std_check_timestep:
                if std is None:
                    log(f"WARNING: no {STD_TAG!r} points at timestep {timestep}; std check at the next log point")
                elif std > args.std_max:
                    stop_training(f"policy std {std:.3f} > {args.std_max} at timestep {timestep} of phase 1 ({run.path})")
                    return 1
                else:
                    std_checked = True
                    log(f"std check passed: {std:.3f} <= {args.std_max} at timestep {timestep}")
        if seen_training and not running:
            log("no training process left; the watcher stops")
            return 0
        if not seen_training and time.time() - started > args.startup_timeout:
            log(f"no training process started within {args.startup_timeout:.0f} s; the watcher stops")
            return 1
        time.sleep(args.interval)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("watcher interrupted")
