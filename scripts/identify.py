"""Identify the shown character instead of generating an image (encoding model + one-to-one assignment).

Method after mufasasimon's public Kaggle notebooks "SiClink | Identify, don't generate" and
"SiClink | Gain-invariant likelihood + richer glyph features" (Kaggle notebooks, Apache 2.0 by
default). This is our own implementation of the same method; credit for the idea and for the
finding that Task 1 uses the 340 training-table characters missing from the training pictures
belongs to that author. Character table: table-of-general-standard-chinese-characters (MIT);
glyph font: Noto Sans CJK SC (SIL OFL 1.1), via `data/task1_candidates.npz`
(see `scripts/extract_task1_candidates.py`).

Why: OCF rewards a crisp copy of the right glyph (about 93 to 100), while a crisp wrong glyph
scores about 11 to 12 and a blurry average scores about 1. So we pick a whole glyph per sample:
  - encoder: kernel ridge regression from glyph features (blurred ink, oriented contour energy)
    to the mean spike count of every unit in 6 time windows (40 to 250 ms);
  - score: Poisson log-likelihood with a free overall gain, each unit/window weighted by how
    predictable it is (held-out correlation ** power);
  - decode: Hungarian one-to-one assignment per block. Task 3 (per session) and Task 2
    (session 5) blocks show every training character once; Task 1 shows the same 340
    candidate characters in each session.

Modes (run from the repo root):
  validate  mimic the three tasks on the training data and print identification rates
            (and official OCF with --package). Authors' reported rates for the same method,
            mice1 / mice2 (their splits, not exactly ours): Task 3 single trial ~5% / 2%;
            Task 2 (session held out) ~13% / 8%; Task 1 with 4 trials ~51% / 28% per session
            and ~95% / 78% with 16 trials pooled.
  predict   write submission.zip (PNGs per task) for `convert_to_kaggle.py`.

    uv run python scripts/identify.py validate --data "$DATA" --package "$PKG"
    uv run python scripts/identify.py predict  --data "$DATA" --out data/submissions/v4_identify
"""

import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

MICE = ("mice1", "mice2")
SESSIONS = (1, 2, 3, 4)
N_GLYPH = 2748
N_BINS = 25  # 10 ms bins over 250 ms
WINDOWS = [(4, 6), (6, 8), (8, 10), (10, 13), (13, 17), (17, 25)]  # bins; 40-60 ... 170-250 ms
W_EMP_T2 = 0.25  # share of the empirical 16-trial templates in the cross-day (Task 2) model
BETA_T1 = 0.2  # weight of other sessions' assigned responses in Task 1 joint refinement
SHIFTS = (0,)  # window shifts in 10 ms bins, features of all shifts are stacked; set by --shifts
POWER_SESSION = 0.5  # reliability power for Tasks 1 and 3 weights; set by --power-session
POWER_T2 = 0.75  # reliability power for the Task 2 weights; set by --power-t2
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- data

def load_block(path, n_units):
    """Spike counts per trial in 6 windows -> X (n_trials, n_units * 6), plus the sample structure."""
    with np.load(path, allow_pickle=False) as d:
        tp = d["trial_ptr"]
        n_trials = len(tp) - 1
        trial = np.repeat(np.arange(n_trials), np.diff(tp))
        tbin = np.minimum(d["spike_samples"].astype(np.int64) // 300, N_BINS - 1)  # 30 kHz, 10 ms bins
        idx = (trial * n_units + d["unit_index"].astype(np.int64)) * N_BINS + tbin
        x = np.bincount(idx, minlength=n_trials * n_units * N_BINS).reshape(n_trials, n_units, N_BINS)
        x = np.concatenate([  # one block of features per window shift (SHIFTS = (0,) is v4_identify)
            np.stack([x[:, :, max(a + d, 0):min(b + d, N_BINS)].sum(2) for a, b in WINDOWS], 2)
            .reshape(n_trials, -1) for d in SHIFTS], 1).astype(np.float32)
        return dict(X=x, gp=d["group_ptr"], ids=d["sample_ids"].astype(str),
                    y=d["target"].astype(np.int64) if "target" in d.files else None)


def load_all(root):
    cat = json.loads((Path(root) / "catalog.json").read_text(encoding="utf-8"))
    out = {}
    for e in cat["blocks"]:
        kind = "train" if e["split"] == "train" else e["task"]
        out[(kind, e["mouse"], int(str(e["session"]).replace("session", "")))] = load_block(
            Path(root) / e["path"], e["n_units"])
    return out


def sample_sums(block):
    """Summed counts of the trials of each sample."""
    return np.add.reduceat(block["X"], block["gp"][:-1], axis=0)


# ---------------------------------------------------------------- glyph features and encoder

def glyph_features(img):
    fs = [gaussian_filter(img, (0, sg, sg))[:, st // 2::st, st // 2::st].reshape(len(img), -1)
          for sg, st in ((2, 4), (4, 8))]
    for s in (1, 2, 4):
        gxx = gaussian_filter(img, (0, s, s), order=(0, 0, 2))
        gyy = gaussian_filter(img, (0, s, s), order=(0, 2, 0))
        gxy = gaussian_filter(img, (0, s, s), order=(0, 1, 1))
        for th in np.arange(4) * np.pi / 4:
            d = np.cos(th) ** 2 * gxx + np.sin(th) ** 2 * gyy + 2 * np.sin(th) * np.cos(th) * gxy
            p = max(3, 1.5 * s)
            fs.append(gaussian_filter(d ** 2, (0, p, p))[:, 4::8, 4::8].reshape(len(img), -1))
    return np.concatenate(fs, 1)


def sqdist(a, b):
    return (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T


class Encoder:
    """Kernel ridge regression from (normalised) glyph features to mean spike counts."""

    def __init__(self, f_fit, gamma, lam=1.0, seed=1):
        self.f_fit, self.gamma = f_fit, gamma
        self.K = np.exp(-gamma * sqdist(f_fit, f_fit))
        self.K_inv = np.linalg.inv(self.K + lam * np.eye(len(f_fit)))
        perm = np.random.default_rng(seed).permutation(len(f_fit))
        half = len(perm) // 2
        self.ha, self.hb = perm[:half], perm[half:]
        self.K_half_inv = np.linalg.inv(self.K[np.ix_(self.ha, self.ha)] + lam * np.eye(half))

    def predict(self, y_fit, f_query=None):
        """Predicted mean counts at the fit glyphs (or at f_query), floored at 0.01."""
        m = y_fit.mean(0)
        a = self.K_inv @ (y_fit - m)
        k = self.K if f_query is None else np.exp(-self.gamma * sqdist(f_query, self.f_fit))
        return np.maximum(k @ a + m, 0.01)

    def reliability(self, y_mean, single, power):
        """Per unit/window weight: held-out correlation between predictions and single trials."""
        ha, hb = self.ha, self.hb
        m = y_mean[ha].mean(0)
        p = self.K[np.ix_(hb, ha)] @ (self.K_half_inv @ (y_mean[ha] - m)) + m
        o = single[hb]
        pc, oc = p - p.mean(0), o - o.mean(0)
        r = (pc * oc).sum(0) / np.sqrt((pc ** 2).sum(0) * (oc ** 2).sum(0) + 1e-12)
        r = np.maximum(np.nan_to_num(r), 0) ** power
        return r / max(r.mean(), 1e-12)


# ---------------------------------------------------------------- scoring and decoding

def gain_ll(counts, rate, w):
    """Weighted Poisson log-likelihood with the overall gain maximised out (closed form)."""
    rate = np.maximum(rate, 0.01)
    cw = counts * w
    return cw @ np.log(rate).T - cw.sum(1, keepdims=True) * np.log((rate * w).sum(1))[None]


class Backward:
    """Second model family: ridge regression from single-trial counts to a PCA code of the glyph.

    Scores a candidate by minus the squared distance between the predicted code and the candidate's code.
    """

    def __init__(self, f_glyph, k=64, lam=1.0):
        self.mu = f_glyph.mean(0)
        _, _, vt = np.linalg.svd(f_glyph - self.mu, full_matrices=False)
        self.V = vt[:k].T
        self.code = (f_glyph - self.mu) @ self.V  # (N_GLYPH, k)
        self.lam = lam

    def prep(self, x, w):
        x = x / np.maximum(x.sum(1, keepdims=True), 1.0) * 100.0  # remove the trial's overall gain
        return (np.sqrt(x) * w).astype(np.float32)

    def fit(self, x, y, w):
        xp = self.prep(x, w)
        self.xm = xp.mean(0)
        xc = xp - self.xm
        t = self.code[y]
        self.tm = t.mean(0)
        a = (xc.T @ xc).astype(np.float64)
        a[np.diag_indices_from(a)] += self.lam * np.trace(a) / len(a)
        self.W = np.linalg.solve(a, (xc.T @ (t - self.tm)).astype(np.float64)).astype(np.float32)
        return self

    def scores(self, x, w, f_cand):
        p = (self.prep(x, w) - self.xm) @ self.W + self.tm
        return -sqdist(p, (f_cand - self.mu) @ self.V)


def mbr_test(score, device, gt, ll, truth, taus, top, n=300, seed=0):
    """Per-sample minimum-Bayes-risk choice among the top glyphs by likelihood, on the same n samples as ocf_mean.

    Posterior over the top glyphs: softmax of the row's log-likelihood, divided by tau times the row's
    standard deviation. Utility: official OCF of predicting glyph k when glyph j was shown (computed for
    the needed pairs only). Returns {name: mean OCF} for per-sample argmax and for MBR at each tau.
    """
    def sc(p, r):
        p, r = p.astype(np.float32), r.astype(np.float32)
        return score(p, r, device=device, batch_size=64) if device != "cpu" else score(p, r)

    sel = np.random.default_rng(seed).choice(len(truth), min(n, len(truth)), replace=False)
    tops = np.argsort(-ll[sel], axis=1)[:, :top]  # (n, top)
    pairs = np.unique(np.concatenate([(k * N_GLYPH + j) for k, j in
                                      ((np.repeat(t, top), np.tile(t, top)) for t in tops)]))
    pairs = pairs[pairs // N_GLYPH != pairs % N_GLYPH]
    util = {}
    for i in range(0, len(pairs), 4096):
        pk = pairs[i:i + 4096]
        s = sc(gt[pk // N_GLYPH], gt[pk % N_GLYPH])
        util.update(zip(pk.tolist(), np.asarray(s).tolist()))
    out = {"argmax": float(np.mean(sc(gt[tops[:, 0]], gt[truth[sel]])))}
    for tau in taus:
        picks = []
        for row, t in zip(ll[sel], tops):
            z = row[t]
            p = np.exp((z - z.max()) / (tau * row.std() + 1e-9))
            p /= p.sum()
            u = np.array([[100.0 if k == j else util[int(k) * N_GLYPH + int(j)] for k in t] for j in t])
            picks.append(t[np.argmax(p @ u)])
        out[f"mbr_tau{tau:g}"] = float(np.mean(sc(gt[np.array(picks)], gt[truth[sel]])))
    return out


def zrow(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)


def assign(ll):
    r, c = linear_sum_assignment(-ll)
    a = np.empty(len(ll), dtype=np.int64)
    a[r] = c
    return a


def session_stats(block, keep=None):
    """Per-glyph mean counts and one single trial per glyph, over the kept trials of one session."""
    keep = np.ones(len(block["y"]), bool) if keep is None else keep
    x, y = block["X"][keep], block["y"][keep]
    order = np.argsort(y, kind="stable")
    ys = y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ys)) + 1]
    n = np.diff(np.r_[starts, len(ys)])
    emp = np.zeros((N_GLYPH, x.shape[1]), np.float32)
    emp[ys[starts]] = np.add.reduceat(x[order], starts, axis=0) / n[:, None]
    first = np.zeros_like(emp)
    u, idx = np.unique(y, return_index=True)
    first[u] = x[idx]
    return emp, first


def session_templates(enc, emp, first, f_query=None, power=None):
    """Per session: blend of the session's own fit and a gain-normalised pooled fit, plus weights.

    emp, first: lists over sessions of (n_fit_glyphs, n_features). Returns a list of
    (template at fit glyphs, template at query glyphs or None, weights).
    """
    g = np.stack([e.mean(0) for e in emp])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp, g)], 0)
    pool_fit = enc.predict(pool)
    pool_q = None if f_query is None else enc.predict(pool, f_query)
    power = POWER_SESSION if power is None else power
    out = []
    for si, e in enumerate(emp):
        own_fit = enc.predict(e)
        t_fit = 0.5 * own_fit + 0.5 * pool_fit * g[si]
        t_q = None
        if f_query is not None:
            t_q = 0.5 * enc.predict(e, f_query) + 0.5 * pool_q * g[si]
        out.append((t_fit, t_q, enc.reliability(e, first[si], power)))
    return out


def decode_task2(enc, cnt, n_trials, emp, first):
    """New-day block: every glyph once; templates from all training sessions, drift-corrected."""
    empm = np.mean(emp, 0)
    base = (1 - W_EMP_T2) * enc.predict(empm) + W_EMP_T2 * empm
    w = enc.reliability(empm, np.mean(first, 0), POWER_T2)
    gain = np.clip((cnt.mean(0) / n_trials + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
    return assign(gain_ll(cnt, base * gain, w))


def decode_task1(cnts, n_trials, templates, sweeps=20, name=""):
    """The same candidates appear in every session; assign per session, then refine jointly.

    cnts: per-session summed counts (n_cand, F); templates: per-session (template at candidates, weights).
    Returns (assignments without refinement, assignments after refinement).
    """
    ns = len(cnts)
    a0 = [assign(gain_ll(cnts[si], templates[si][0], templates[si][1])) for si in range(ns)]
    a = [x.copy() for x in a0]
    for sweep in range(sweeps):
        changed = 0
        for si in range(ns):
            e = np.zeros_like(templates[si][0])
            for sj in range(ns):
                if sj == si:
                    continue
                tmp = np.zeros_like(e)
                tmp[a[sj]] = cnts[sj] / n_trials
                e += tmp * (cnts[si].mean(0) + 1e-3) / (cnts[sj].mean(0) + 1e-3)
            t = (1 - BETA_T1) * templates[si][0] + BETA_T1 * e / (ns - 1)
            new = assign(gain_ll(cnts[si], t, templates[si][1]))
            changed += int((new != a[si]).sum())
            a[si] = new
        log(f"{name} task1 sweep {sweep}: {changed} assignments changed")
        if changed == 0:
            break
    return a0, a


# ---------------------------------------------------------------- shared setup

def setup(data_root, candidates):
    with np.load(Path(data_root) / "train" / "pictures.npz", allow_pickle=False) as z:
        gt = (z["images"] >= 128).astype(np.float32)
    with np.load(candidates, allow_pickle=False) as z:
        cg = z["images_bin"].astype(np.float32)
    f_tr, f_c = glyph_features(gt), glyph_features(cg)
    mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-6
    f_tr, f_c = (f_tr - mu) / sd, (f_c - mu) / sd
    gamma = 1 / (2 * np.median(sqdist(f_tr, f_tr)))
    return gt, cg, f_tr, f_c, gamma


# ---------------------------------------------------------------- validate

def ocf_mean(score, pred_imgs, ref_imgs, device, n=300, seed=0):
    sel = np.random.default_rng(seed).choice(len(pred_imgs), min(n, len(pred_imgs)), replace=False)
    s = score(pred_imgs[sel].astype(np.float32), ref_imgs[sel].astype(np.float32),
              device=device, batch_size=64) if device != "cpu" else score(
        pred_imgs[sel].astype(np.float32), ref_imgs[sel].astype(np.float32))
    return float(np.mean(s))


def validate(args):
    gt, cg, f_tr, f_c, gamma = setup(args.data, args.candidates)
    D = load_all(args.data)
    log("data loaded")
    score = device = None
    if args.package:
        sys.path.insert(0, str(args.package.resolve()))
        from src.ocf.score import score as score_fn
        try:
            import torch
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
        score = score_fn
    enc_all = Encoder(f_tr, gamma)
    results = {}
    rng = np.random.default_rng(args.seed)
    held1 = np.sort(rng.choice(N_GLYPH, len(cg), replace=False))  # Task 1 style: unseen glyphs
    fit1 = np.setdiff1d(np.arange(N_GLYPH), held1)
    enc_sub = Encoder(f_tr[fit1], gamma)
    log("encoders ready")

    for mouse in MICE:
        blocks = [D[("train", mouse, s)] for s in SESSIONS]

        # Task 3 style: hold out the last trial of every glyph in one session
        for ev in args.eval_sessions:
            held = np.zeros(len(blocks[ev - 1]["y"]), bool)
            _, idx = np.unique(blocks[ev - 1]["y"][::-1], return_index=True)
            held[len(held) - 1 - idx] = True
            stats = [session_stats(b, ~held if si == ev - 1 else None) for si, b in enumerate(blocks)]
            tmpl = session_templates(enc_all, [s[0] for s in stats], [s[1] for s in stats])
            xq, truth = blocks[ev - 1]["X"][held], blocks[ev - 1]["y"][held]
            ll = gain_ll(xq, tmpl[ev - 1][0], tmpl[ev - 1][2])
            a = assign(ll)
            acc = float((a == truth).mean())
            r = dict(top1=acc)
            if score:
                r["ocf"] = ocf_mean(score, gt[a], gt[truth], device)
            if args.mbr_tau and score:
                r["mbr"] = mbr_test(score, device, gt, ll, truth, args.mbr_tau, args.mbr_top)
                log(f"{mouse} session {ev} MBR: {r['mbr']}")
            if any(al > 0 for al in args.blend):  # second family, fitted without the held-out trials
                w = tmpl[ev - 1][2]
                bw = Backward(f_tr, args.back_k, args.back_lam).fit(
                    blocks[ev - 1]["X"][~held], blocks[ev - 1]["y"][~held], w)
                bs = bw.scores(xq, w, f_tr)
                for al in sorted(set(args.blend) | {1.0}):
                    if al == 0:
                        continue
                    ab = assign((1 - al) * zrow(ll) + al * zrow(bs))
                    rb = dict(top1=float((ab == truth).mean()))
                    if score:
                        rb["ocf"] = ocf_mean(score, gt[ab], gt[truth], device)
                    r[f"blend{al:g}"] = rb
            results[f"task3_{mouse}_s{ev}"] = r
            log(f"{mouse} Task-3 style (single held-out trial, session {ev}): {r}")

        # Task 2 style: hold out the last session entirely, 4-trial sums
        ev = SESSIONS[-1]
        stats = [session_stats(b) for b in blocks]
        cnt = stats[ev - 1][0] * 4
        a = decode_task2(enc_all, cnt, 4, [s[0] for s in stats[:-1]], [s[1] for s in stats[:-1]])
        truth = np.arange(N_GLYPH)
        r = dict(top1=float((a == truth).mean()))
        if score:
            r["ocf"] = ocf_mean(score, gt[a], gt[truth], device)
        results[f"task2_{mouse}_s{ev}"] = r
        log(f"{mouse} Task-2 style (sessions 1-3 -> session {ev}, 4 trials): {r}")

        # Task 1 style: 340 glyphs never used to fit the encoder; candidates are those glyphs
        emp = [s[0] for s in stats]
        first = [s[1] for s in stats]
        tmpl = session_templates(enc_sub, [e[fit1] for e in emp], [f[fit1] for f in first], f_tr[held1])
        cnts = [e[held1] * 4 for e in emp]  # 4 trials per session
        truth = np.arange(len(held1))
        a0, a1 = decode_task1(cnts, 4, [(t[1], t[2]) for t in tmpl], name=mouse)
        r = dict(per_session_top1=[float((x == truth).mean()) for x in a0],
                 refined_top1=[float((x == truth).mean()) for x in a1])
        if score:
            r["ocf_refined"] = float(np.mean([ocf_mean(score, gt[held1[x]], gt[held1[truth]], device, n=340)
                                              for x in a1]))
        results[f"task1_{mouse}"] = r
        log(f"{mouse} Task-1 style (340 unseen glyphs, 4 trials per session): {r}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    log(f"wrote {args.out}")


# ---------------------------------------------------------------- predict

def predict(args):
    gt, cg, f_tr, f_c, gamma = setup(args.data, args.candidates)
    D = load_all(args.data)
    enc = Encoder(f_tr, gamma)
    log("data and encoder ready")
    pred = {}
    for mouse in MICE:
        blocks = [D[("train", mouse, s)] for s in SESSIONS]
        stats = [session_stats(b) for b in blocks]
        emp, first = [s[0] for s in stats], [s[1] for s in stats]
        tmpl = session_templates(enc, emp, first, f_c)

        for si in range(4):  # Task 3: single trial, each glyph once per session
            b = D[("task3", mouse, si + 1)]
            a = assign(gain_ll(b["X"], tmpl[si][0], tmpl[si][2]))
            pred.update({sid: gt[c] for sid, c in zip(b["ids"], a)})
        log(f"{mouse} task 3 done")

        b = D[("task2", mouse, 5)]  # Task 2: new day, 4 trials
        a = decode_task2(enc, sample_sums(b), 4, emp, first)
        pred.update({sid: gt[c] for sid, c in zip(b["ids"], a)})
        log(f"{mouse} task 2 done")

        tb = [D[("task1", mouse, s)] for s in SESSIONS]  # Task 1: 20 trials, 340 candidates
        cnts = [sample_sums(b) for b in tb]
        _, a1 = decode_task1(cnts, 20, [(t[1], t[2]) for t in tmpl], name=mouse)
        for b, a in zip(tb, a1):
            pred.update({sid: cg[c] for sid, c in zip(b["ids"], a)})
        log(f"{mouse} task 1 done")

    expected = {"task1": 2720, "task2": 5496, "task3": 21984}
    for t, n in expected.items():
        got = sum(1 for k in pred if k.startswith(f"test_{t}_"))
        if got != n:
            raise SystemExit(f"{t}: {got} predictions, expected {n}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    zip_path = args.out.with_suffix(".zip")
    if zip_path.exists():
        raise SystemExit(f"{zip_path} exists; refusing to overwrite")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for sid, img in sorted(pred.items()):
            task = sid.split("_")[1]
            bio = io.BytesIO()
            Image.fromarray((img * 255).astype(np.uint8)).save(bio, format="PNG")  # uint8 2-D -> mode L
            z.writestr(f"{task}/{sid}.png", bio.getvalue())
    log(f"wrote {zip_path} with {len(pred)} PNGs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("validate", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--data", type=Path, required=True, help="folder that holds catalog.json")
        p.add_argument("--candidates", type=Path, default=Path("data/task1_candidates.npz"))
        p.add_argument("--shifts", type=int, nargs="+", default=[0],
                       help="window shifts in 10 ms bins (0 is what v4_identify used; e.g. -1 0 1)")
    for p in sub.choices.values():
        p.add_argument("--power-session", type=float, default=0.5,
                       help="reliability power for Tasks 1 and 3 (0.5 is what v4/v5 used)")
        p.add_argument("--power-t2", type=float, default=0.75,
                       help="reliability power for Task 2 (0.75 is what v4/v5 used)")
    v = sub.choices["validate"]
    v.add_argument("--package", type=Path, help="folder containing the package's src/ (adds official OCF)")
    v.add_argument("--eval-sessions", type=int, nargs="+", default=[1, 2])
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--blend", type=float, nargs="+", default=[0.0],
                   help="Task 3 only: weights of the backward model in the blend (0 = off; 1 is always added when any is > 0)")
    v.add_argument("--mbr-tau", type=float, nargs="+", default=[],
                   help="Task 3 only, needs --package: test per-sample MBR with these posterior temperatures")
    v.add_argument("--mbr-top", type=int, default=20, help="number of top glyphs per sample that MBR considers")
    v.add_argument("--back-k", type=int, default=64, help="PCA code size of the backward model")
    v.add_argument("--back-lam", type=float, default=1.0, help="ridge strength of the backward model, relative to trace/F")
    v.add_argument("--out", type=Path, default=Path("scratch/identify_validate.json"))
    sub.choices["predict"].add_argument("--out", type=Path, required=True,
                                        help="output path stem; writes <out>.zip of PNGs")
    args = ap.parse_args()
    global SHIFTS, POWER_SESSION, POWER_T2
    SHIFTS = tuple(args.shifts)
    POWER_SESSION, POWER_T2 = args.power_session, args.power_t2
    validate(args) if args.mode == "validate" else predict(args)


if __name__ == "__main__":
    main()
