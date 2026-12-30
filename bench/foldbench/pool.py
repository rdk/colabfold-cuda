#!/usr/bin/env python3
"""The accuracy rule for a named 8-bit or approximate mode: pooled over models, the paired change in the share of
acceptable interfaces (top-ranked sample, DockQ >= 0.23) must have its whole 95% interval above -2 points.

  python3 bench/foldbench/pool.py <default run>:<mode run> [<default run>:<mode run> ...]

One pair of scored run folders (score.py's) per model; a model run at several seeds, one folder a seed, is
<default>,<default>:<mode>,<mode>, its seeds' interfaces counted together and resampled with their target. The interval is a paired percentile bootstrap: 20,000 resamples
of the targets within each model, both runs of a pair on the same targets, the models then pooled over interfaces.

--subset=<file> (a list of targets, such as subset-smoke.txt) compares those targets alone, on both sides."""
import csv, json, math, os, sys
import numpy as np

if __package__:
    from .foldbench_eval import PENDING, integer_id, sample_id, top_samples
else:
    from foldbench_eval import PENDING, integer_id, sample_id, top_samples

TASK_FILES = (
    ("interface_protein_protein", "interface_protein_protein_ost.csv"),
    ("interface_antibody_antigen", "interface_antibody_antigen_ost.csv"),
    ("interface_protein_peptide", "interface_protein_peptide_ost.csv"),
    ("interface_protein_dna", "interface_protein_dna_dockqv2.csv"),
    ("interface_protein_rna", "interface_protein_rna_dockqv2.csv"),
)
DOCKQ_TASK_SET = {task for task, _ in TASK_FILES}
ALL_TASKS = tuple(task for task, _ in TASK_FILES) + (
    "interface_protein_ligand", "monomer_protein", "monomer_dna", "monomer_rna",
)
ALL_TASK_SET = frozenset(ALL_TASKS)
FILES = tuple(f for _, f in TASK_FILES)
RAW_HEADER = ("pdb_id", "interface_chain_id_1", "interface_chain_id_2", "seed", "sample", "dockq_score")
CUT, MARGIN, DRAWS = 0.23, -2.0, 20000


def same_lookup(runs):
    """Stop unless all runs were scored with the same interface lookup (foldbench_eval.py)"""
    found = {}
    for run in runs:
        path = os.path.join(run, "eval/lookup.txt")
        try:
            with open(path) as f:
                label = f.read().strip()
        except FileNotFoundError:
            label = None  # runs scored before lookup markers
        if label in ("", PENDING):
            sys.exit(f"{run}: scoring incomplete. Finish or rerun score.py before comparing.")
        found.setdefault(label, []).append(run)
    if len(found) > 1:
        groups = "\n".join(f"  {label or 'original lookup'}: {', '.join(runs)}" for label, runs in found.items())
        sys.exit("These runs used different interface lookups. Run score.py again on the older runs.\n" + groups)


def _parse_arguments(argv, allow_manifest=False):
    pairs, path, manifest, rest = [], None, None, iter(argv)
    for a in rest:
        if a == "--subset" or a.startswith("--subset="):
            if path is not None: sys.exit("--subset may be given only once")
            path = a[9:] if "=" in a else next(rest, "")
            if not path: sys.exit("--subset needs a file")
        elif allow_manifest and (a == "--manifest" or a.startswith("--manifest=")):
            if manifest is not None: sys.exit("--manifest may be given only once")
            manifest = a[11:] if "=" in a else next(rest, "")
            if not manifest: sys.exit("--manifest needs a file")
        elif a.startswith("-"): sys.exit(f"{a}: unknown option")
        else: pairs.append(a)
    if not pairs: sys.exit("no runs to compare")
    if path is None:
        wanted = None
    else:
        with open(path) as f: wanted = set(f.read().split())
        if not wanted: sys.exit(f"{path}: no targets in it")
    return (pairs, wanted, manifest) if allow_manifest else (pairs, wanted)


def arguments(argv):
    """(pairs, targets): the command line's pairs, and the set of targets --subset names (None: all)"""
    return _parse_arguments(argv, allow_manifest=False)


def same_targets(runs, wanted):
    """Stop unless the runs were asked for the same targets (run.py's run.json), or all for every target of --subset: a target
    one side was never asked to fold would count as one it failed. A target asked for and not scored still counts as failed."""
    asked = {}
    for run in dict.fromkeys(runs):
        path = os.path.join(run, "run.json")
        try:
            with open(path, encoding="utf-8") as f: meta = json.load(f)
        except FileNotFoundError:
            meta = None
        found = meta.get("targets") if isinstance(meta, dict) else None
        if not isinstance(found, list) or not found or not all(isinstance(t, str) and t.split() == [t] for t in found):
            sys.exit(f"{path}: need a nonempty targets list to distinguish unrequested targets from failures. For a run made before run.py "
                     "wrote it, add \"targets\": [...] with every target it was asked for, folded or not")
        asked[run] = set(found)
    if wanted is not None:
        for run, have in asked.items():
            if wanted - have: sys.exit(f"{run} was not asked for {len(wanted - have)} of the subset's {len(wanted)} targets: {sorted(wanted - have)[:4]}")
    elif len(set(map(frozenset, asked.values()))) > 1:
        sys.exit("These runs were asked for different targets. Name the list to compare with --subset=<file>.\n"
                 + "\n".join(f"  {len(have)} targets: {run}" for run, have in asked.items()))
    return wanted if wanted is not None else next(iter(asked.values()))


def selected(rows, wanted):
    # Filter before looking at ranks, seeds or scores, including in old tables with extra rows.
    return (r for r in rows if wanted is None or r["pdb_id"] in wanted)


def checked_pairs(pairs, wanted=None, manifest=None):
    """Check all models and seeds together before reading any of their scores."""
    parsed = []
    for spec in pairs:
        a, b = (side.split(",") for side in spec.split(":"))
        if len(a) != len(b):
            sys.exit(f"{spec}: as many reference runs as mode runs")
        parsed.append((spec, a, b))
    same_lookup(run for _, a, b in parsed for run in a + b)
    checked = [(spec, a, b, same_targets(a + b, wanted)) for spec, a, b in parsed]
    for _, a, b, targets in checked:
        check_requested_tables(a + b, requested_files(a + b, targets, manifest))
    return checked


def check_raw_header(path, fieldnames):
    if (not fieldnames or any(c is None for c in fieldnames)
            or len(fieldnames) != len(set(fieldnames))
            or any(c not in fieldnames for c in RAW_HEADER)):
        raise ValueError(f"{path}: invalid header {fieldnames!r} (expected columns {list(RAW_HEADER)})")


def load_manifest_tasks(path):
    with open(path, encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        fields = reader.fieldnames
        if (not fields or any(c is None for c in fields)
                or len(fields) != len(set(fields))
                or "pdb_id" not in fields or "tasks" not in fields):
            raise ValueError(f"{path}: expected unique pdb_id and tasks columns in manifest")
        tasks_by_target = {}
        for row_num, r in enumerate(reader, start=2):
            if None in r or r["pdb_id"] is None or r["tasks"] is None:
                raise ValueError(f"{path}:{row_num}: malformed manifest row")
            pid = r["pdb_id"].strip()
            tasks = set(r["tasks"].split())
            if not pid or not tasks:
                raise ValueError(f"{path}:{row_num}: manifest row needs nonblank pdb_id and tasks")
            if pid in tasks_by_target:
                raise ValueError(f"{path}:{row_num}: duplicate pdb_id {pid!r} in manifest")
            tasks_by_target[pid] = tasks
    return tasks_by_target


def _manifest_requested_tasks(path, selected_targets, *, require_overlap=False):
    task_map = load_manifest_tasks(path)
    if require_overlap and not (selected_targets & task_map.keys()):
        return None
    if missing := selected_targets - task_map.keys():
        sys.exit(f"{path}: selected targets absent from manifest: {sorted(missing)[:4]}")
    per_target = {}
    for pid in sorted(selected_targets):
        tasks = task_map[pid]
        if unknown := sorted(tasks - ALL_TASK_SET):
            sys.exit(f"{path}: unknown task(s) {unknown} for selected target {pid!r}")
        per_target[pid] = frozenset(tasks)
    return per_target


def _eval_targets_requested_tasks(tdir, selected_targets):
    per_target = {}
    for name in sorted(os.listdir(tdir)):
        if not name.endswith(".csv"):
            continue
        tp = os.path.join(tdir, name)
        if not os.path.isfile(tp):
            continue
        task = name[:-4]
        if task not in ALL_TASK_SET:
            sys.exit(f"{tp}: unknown task table {task!r} in eval/targets")
        with open(tp, encoding="utf-8", newline="") as fp:
            reader = csv.DictReader(fp)
            fields = reader.fieldnames
            if (not fields or any(c is None for c in fields)
                    or len(fields) != len(set(fields))
                    or "pdb_id" not in fields):
                sys.exit(f"{tp}: invalid target table header {fields!r}")
            for row_num, r in enumerate(reader, start=2):
                if None in r or r["pdb_id"] is None:
                    sys.exit(f"{tp}:{row_num}: malformed target table row")
                pid = r["pdb_id"]
                if pid in selected_targets:
                    per_target.setdefault(pid, set()).add(task)
    if missing := selected_targets - per_target.keys():
        sys.exit(f"{tdir}: selected targets absent from eval/targets tables: {sorted(missing)[:4]}")
    return {pid: frozenset(per_target[pid]) for pid in selected_targets}


def requested_files(runs, targets, manifest=None):
    """Derive the requested DockQ raw CSV filenames from the selected targets.

    Compares the requested task sets for the selected targets across all available metadata sources:
    --manifest (or every applicable auto-discovered manifest.csv) together with every run's
    eval/targets/ directory written by score.py. Refuses any disagreement with both paths named.
    When no task metadata is present (legacy raw-only runs or synthetic unit fixtures), falls back
    to requiring any raw task table present in one run to be present in every run of the pair."""
    selected_targets = set(targets)
    sources = []

    if manifest is not None:
        sources.append((manifest, _manifest_requested_tasks(manifest, selected_targets, require_overlap=False)))
    else:
        candidates = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.csv")]
        for run in dict.fromkeys(runs):
            parent = os.path.dirname(os.path.abspath(run))
            grandparent = os.path.dirname(parent)
            candidates.extend((
                os.path.join(parent, "manifest.csv"),
                os.path.join(grandparent, "manifest.csv"),
                os.path.join(parent, "data", "manifest.csv"),
                os.path.join(grandparent, "data", "manifest.csv"),
            ))
        seen_manifests = set()
        for cand in candidates:
            if not os.path.isfile(cand):
                continue
            real = os.path.realpath(cand)
            if real in seen_manifests:
                continue
            seen_manifests.add(real)
            mtasks = _manifest_requested_tasks(cand, selected_targets, require_overlap=True)
            if mtasks is not None:
                sources.append((cand, mtasks))

    seen_tdirs = set()
    for run in dict.fromkeys(runs):
        tdir = os.path.join(run, "eval/targets")
        if not os.path.isdir(tdir):
            continue
        real = os.path.realpath(tdir)
        if real in seen_tdirs:
            continue
        seen_tdirs.add(real)
        sources.append((tdir, _eval_targets_requested_tasks(tdir, selected_targets)))

    if sources:
        first_path, first_map = sources[0]
        for other_path, other_map in sources[1:]:
            if other_map != first_map:
                diffs = sorted(t for t in selected_targets if first_map[t] != other_map[t])
                sample = diffs[0]
                sys.exit(
                    f"requested task mismatch between {first_path} and {other_path} "
                    f"for {len(diffs)} target(s), e.g. {sample!r}: "
                    f"{sorted(first_map[sample])} vs {sorted(other_map[sample])}"
                )
        dockq_tasks = {task for tasks in first_map.values() for task in tasks if task in DOCKQ_TASK_SET}
        return [fname for task, fname in TASK_FILES if task in dockq_tasks]

    return [fname for fname in FILES if any(os.path.isfile(os.path.join(r, "eval/run/raw", fname)) for r in runs)]


def check_requested_tables(runs, required_files):
    """Verify every requested task CSV exists with a valid header in every seed directory on each arm."""
    for run in dict.fromkeys(runs):
        for fname in required_files:
            p = os.path.join(run, "eval/run/raw", fname)
            if not os.path.isfile(p):
                sys.exit(f"{p}: missing requested task table {fname}")
            with open(p, encoding="utf-8", newline="") as fp:
                reader = csv.DictReader(fp)
                try:
                    check_raw_header(p, reader.fieldnames)
                except ValueError as exc:
                    sys.exit(str(exc))


def top(run, listed=None, wanted=None):
    """(target, chain, chain) -> DockQ in the one sample the model ranks first of the target (ties: the lowest seed, then
    sample); an interface that sample has no score for is reported, never taken from another sample, and so is every
    interface of a target none of whose samples has a finite ranking score. Every interface the run lists is added to `listed`"""
    out, seen = {}, set()
    with open(os.path.join(run, "eval/run/prediction_reference.csv"), newline="") as fp:
        best, unranked = top_samples(selected(csv.DictReader(fp), wanted))
    if unranked: print(f"  {os.path.basename(os.path.normpath(run))}: {len(unranked)} targets without a finite ranking score, counted as unscored: {unranked[:4]}")
    for f in FILES:
        p = os.path.join(run, "eval/run/raw", f)
        if not os.path.exists(p): continue
        with open(p, encoding="utf-8", newline="") as fp:
            reader = csv.DictReader(fp)
            check_raw_header(p, reader.fieldnames)
            for r in selected(reader, wanted):
                k = (r["pdb_id"], r["interface_chain_id_1"], r["interface_chain_id_2"])
                seen.add(k)
                if k[0] not in best or sample_id(r) != best[k[0]]: continue
                raw = (r["dockq_score"] or "").strip()
                if raw:
                    try:
                        v = float(raw)
                    except ValueError as exc:
                        raise ValueError(f"invalid dockq_score {r['dockq_score']!r} for {k} in top sample {best[k[0]]}") from exc
                    if not (math.isfinite(v) and 0 <= v <= 1):
                        raise ValueError(f"invalid dockq_score {r['dockq_score']!r} for {k} in top sample {best[k[0]]}")
                    if k in out and out[k] != v:
                        raise ValueError(f"conflicting DockQ for {k} in top sample {best[k[0]]}")
                    out[k] = v
    if listed is not None: listed |= seen
    if seen - out.keys(): print(f"  {os.path.basename(os.path.normpath(run))}: no DockQ in the top sample for {len(seen - out.keys())} interfaces: {sorted(seen - out.keys())[:4]}")
    return out


def seed_ids(run, wanted):
    with open(os.path.join(run, "eval/run/prediction_reference.csv")) as fp:
        found = {integer_id(r, "seed") for r in selected(csv.DictReader(fp), wanted)}
    try:
        with open(os.path.join(run, "run.json"), encoding="utf-8") as fp:
            declared = json.load(fp, parse_float=str).get("seeds")
    except FileNotFoundError:
        return found
    if declared in (None, "", "the input's"):
        return found
    # A seed can lose every selected prediction. It still belongs to the run.
    ids = declared if isinstance(declared, list) else str(declared).split(",")
    requested = {integer_id({"pdb_id": run, "seed": str(s)}, "seed") for s in ids}
    if unexpected := found - requested:
        sys.exit(f"{run}: prediction seeds {sorted(unexpected)} absent from run.json seeds {sorted(requested)}")
    return requested


def paired_by_seed(a, b, wanted=None):
    """two lists of runs, the second in the order that puts each seed beside the same seed: a missing score's place in the
    union of interfaces depends on which runs are paired. Runs of other seeds stay as listed, and are named."""
    def seeds(run):
        return tuple(sorted(seed_ids(run, wanted)))
    sa, sb = [seeds(r) for r in a], [seeds(r) for r in b]
    for runs, side in ((a, sa), (b, sb)):      # (its interfaces would count twice)
        if len(set().union(*side)) != sum(map(len, side)): sys.exit(f"a seed twice among {', '.join(runs)}")
    if sa == sb: return b
    if sorted(sa) == sorted(sb) and len(set(sb)) == len(sb): return [b[sb.index(s)] for s in sa]
    print(f"  {os.path.basename(os.path.normpath(b[0]))}: seeds {sa} against {sb}, paired as listed")
    return b


def main(pairs, wanted=None, manifest=None):
    rng, models = np.random.default_rng(0), []
    parsed = checked_pairs(pairs, wanted, manifest)
    # Pairs are resampled independently. A run may stand on both sides of one pair.
    seen = set()
    for _, a, b, _ in parsed:
        runs = {os.path.realpath(r) for r in a + b}
        if overlap := seen & runs:
            sys.exit(f"{min(overlap)}: run appears in more than one pooled pair")
        seen.update(runs)
    for p, a, b, targets in parsed:
        b = paired_by_seed(a, b, targets)
        listed = [set() for _ in a]      # (each seed's interfaces, in either run)
        A, B = ({k + (i,): v for i, r in enumerate(rs) for k, v in top(r, listed[i], targets).items()} for rs in (a, b))
        b = os.path.normpath(b[0])
        keys = sorted(A.keys() | B.keys())
        if not A.keys() & B.keys(): sys.exit(f"{p}: no interface scored in both")
        if len(keys) != len(A.keys() & B.keys()):         # (an unscored one is no acceptable one: dropping it would hide a loss)
            print(f"  {os.path.basename(b)}: {len(keys) - len(A.keys() & B.keys())} interfaces scored in one run only, counted as not acceptable in the other")
        neither = {k + (i,) for i, ks in enumerate(listed) for k in ks} - set(keys)
        if neither: print(f"  {os.path.basename(b)}: {len(neither)} interfaces scored in neither run, left out: {sorted(neither)[:4]}")
        targets = sorted({k[0] for k in keys}); at = {t: i for i, t in enumerate(targets)}
        x = np.zeros((len(targets), 3))                       # interfaces, acceptable by default, acceptable in the mode
        for k in keys: x[at[k[0]]] += (1, A.get(k, 0) >= CUT, B.get(k, 0) >= CUT)
        s = np.stack([x[rng.integers(len(x), size=(1000, len(x)))].sum(1) for _ in range(DRAWS // 1000)]).reshape(-1, 3)
        models.append((os.path.basename(b), x.sum(0), s))
    def line(name, t, s):
        d = 100 * (s[:, 2] - s[:, 1]) / s[:, 0]; lo, hi = np.percentile(d, (2.5, 97.5))
        print(f"{name:32s} {int(t[0]):5d} interfaces  {100*t[1]/t[0]:5.1f}% -> {100*t[2]/t[0]:5.1f}%  {100*(t[2]-t[1])/t[0]:+5.2f} points  [{lo:+.2f}, {hi:+.2f}]")
        return lo
    for m in models: line(*m)
    lo = line("pooled", sum(m[1] for m in models), sum(m[2] for m in models))
    print("PASS" if lo > MARGIN else "FAIL", f"(the interval's low end must be above {MARGIN:g} points)")
    return 0 if lo > MARGIN else 1


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    try:
        sys.exit(main(*_parse_arguments(sys.argv[1:], allow_manifest=True)))
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
