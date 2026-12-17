"""Experiment bookkeeping for Assignment 1 (run from this folder, no setup needed).

  python exp.py start "one-line hypothesis" [--parent exp-001]
      next ID -> writes it into the notebook's config cell -> commits the notebook -> tags the commit.
  (run the notebook in Colab; its last cell writes experiments/<ID>/run.json on Drive)
  python exp.py finish exp-002 "<path to run.json>" --verdict kept|rejected|revisit
      adds the run to experiments/experiments.csv and commits it ON MAIN, whatever branch you are on.
  python exp.py list
  python exp.py rerun exp-002     (checks out the exact code of that experiment, detached)
"""
import argparse, csv, json, re, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB = HERE / "Assignment1.ipynb"
LOG = HERE / "experiments" / "experiments.csv"
COLS = ["exp_id", "date", "branch", "commit", "parent_exp", "verdict", "hypothesis", "train_rows", "extra_rows",
        "lr_modernbert", "epochs_modernbert", "lr_ultrabert", "epochs_ultrabert", "seed",
        "bal_acc_modernbert", "bal_acc_ultrabert", "bal_acc_ensemble", "macro_f1_ensemble", "hf_modernbert", "hf_ultrabert"]
MARK = "# --- experiment metadata (written by exp.py, do not edit by hand) ---"


def git(*a):
    return subprocess.run(["git", *a], cwd=HERE, check=True, capture_output=True, text=True).stdout.strip()


def rows():
    try:  # the log lives on main; read it from there whatever branch is checked out
        text = git("show", "main:experiments/experiments.csv")
    except subprocess.CalledProcessError:
        return []
    return list(csv.DictReader(text.splitlines()))


def next_id():
    used = [int(m.group(1)) for t in git("tag", "--list", "exp-*").split() if (m := re.fullmatch(r"exp-(\d+)", t))]
    used += [int(r["exp_id"][4:]) for r in rows()]
    return f"exp-{max(used, default=0) + 1:03d}"


def set_config(exp_id, parent, hypothesis, branch):
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and MARK in "".join(c["source"]))
    lines = [MARK, f"EXP_ID = {exp_id!r}", f"PARENT_EXP = {parent!r}", f"BRANCH = {branch!r}", f"HYPOTHESIS = {hypothesis!r}"]
    cell["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def start(a):
    exp_id, branch = next_id(), git("branch", "--show-current")
    set_config(exp_id, a.parent, a.hypothesis, branch)
    git("add", "--", "Assignment1.ipynb")
    git("commit", "-m", f"{exp_id}: {a.hypothesis}", "--", "Assignment1.ipynb")
    git("tag", exp_id)
    print(f"{exp_id} committed and tagged on {branch}. Open the notebook in Colab and run it top to bottom.")


def finish(a):
    """Log goes to `main`, whatever branch is checked out (via a temporary worktree if needed)."""
    run = json.loads(Path(a.run_json).read_text(encoding="utf-8"))
    assert run["exp_id"] == a.exp_id, f"run.json belongs to {run['exp_id']}, not {a.exp_id}"
    try:
        commit = git("rev-parse", "--short", f"{a.exp_id}^{{commit}}")
    except subprocess.CalledProcessError:
        commit = "untagged"  # e.g. a baseline whose code was never committed
    row = {c: run.get(c, "") for c in COLS}
    row.update(commit=commit, verdict=a.verdict)

    wt = None
    if git("branch", "--show-current") == "main":
        root = HERE
    else:
        wt = Path(tempfile.mkdtemp(prefix="exp_main_"))
        git("worktree", "add", "--force", str(wt), "main")
        root = wt
    try:
        log = root / "experiments" / "experiments.csv"
        (root / "experiments" / a.exp_id).mkdir(parents=True, exist_ok=True)
        shutil.copy(a.run_json, root / "experiments" / a.exp_id / "run.json")
        old = list(csv.DictReader(log.open(encoding="utf-8"))) if log.exists() else []
        with log.open("w", newline="", encoding="utf-8") as f:  # rewritten whole, so a changed column set migrates old rows
            w = csv.DictWriter(f, COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(old + [row])
        subprocess.run(["git", "add", "--", "experiments"], cwd=root, check=True)
        subprocess.run(["git", "commit", "-m", f"results {a.exp_id} ({a.verdict})", "--", "experiments"], cwd=root, check=True, capture_output=True)
    finally:
        if wt:
            git("worktree", "remove", "--force", str(wt))
    print(f"logged {a.exp_id} on main: ensemble balanced accuracy {row['bal_acc_ensemble']}, verdict {a.verdict}")


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    x = s.add_parser("start"); x.add_argument("hypothesis"); x.add_argument("--parent", default="")
    x = s.add_parser("finish"); x.add_argument("exp_id"); x.add_argument("run_json")
    x.add_argument("--verdict", required=True, choices=["kept", "rejected", "revisit"])
    s.add_parser("list")
    x = s.add_parser("rerun"); x.add_argument("exp_id")
    a = p.parse_args()
    if a.cmd == "start": start(a)
    elif a.cmd == "finish": finish(a)
    elif a.cmd == "rerun": git("checkout", a.exp_id); print(f"checked out {a.exp_id} (detached). Config: experiments/{a.exp_id}/run.json")
    else:
        for r in rows():
            print(f"{r['exp_id']}  {r['verdict']:9} ens {r['bal_acc_ensemble']:>6}  {r['branch']}  {r['hypothesis']}")


if __name__ == "__main__":
    sys.exit(main())
