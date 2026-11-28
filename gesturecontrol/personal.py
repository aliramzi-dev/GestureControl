"""Personal gesture model: learned from the user's own hand in the wizard.

Static shapes: standardized features (features.shape) -> kNN or a small MLP,
whichever wins leave-one-repetition-out (LORO) validation. A shape is rejected
("none") when it is further from that class than the user's own samples ever
were, with separate limits for a near and a far hand.

Moving gestures: their recorded repetitions are replayed through the real
state machine to pick the user's own speed / distance / timing thresholds.

Only numbers are stored (%APPDATA%\\GestureControl\\profile\\): landmarks,
features, weights. No image is ever saved.
"""
import copy
import json
import logging
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import features as F
from .classifier import FIST, OPEN, OTHER, PEN, POINT, THUMB_UP, VICTORY, classify, point_dir

log = logging.getLogger("gc.personal")

PROFILE_ROOT = Path(os.environ.get("APPDATA", Path.home())) / "GestureControl" / "profile"
PROFILE_DIR = PROFILE_ROOT        # the active camera's folder (use_camera); the webcam keeps the root
NONE = "none"
STATIC = ["open", "fist", "thumb_up", "pen", "point_up", "point_right", "point_left", "victory"]
DYNAMIC = ["flick", "grab_down", "grab_up", "swipe_right", "swipe_left", "scroll_up", "scroll_down"]
# what a correct repetition of each moving gesture fires (replayed in ppt_edit, where all are active)
EXPECT = {"flick": "toggle_fullscreen", "grab_down": "minimize", "grab_up": "restore_min",
          "swipe_right": "next", "swipe_left": "prev", "scroll_up": "wheel_up", "scroll_down": "wheel_down"}
DECISIVE = set(EXPECT.values()) | {"point_next", "point_prev", "black", "laser_on", "mouse_on"}
SKIP_S = 0.3              # first part of a static repetition = the hand still changing shape
TUNE = {                  # threshold -> values tried on the user's repetitions
    "swipe_speed": [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0],
    "flick_max_s": [0.35, 0.45, 0.6, 0.8, 1.0],
    "grab_dist": [0.4, 0.6, 0.8, 1.0, 1.3, 1.6],
    "scroll_deadzone": [0.25, 0.35, 0.5, 0.7],
}


def to_pose(label):
    """Model label -> (pose, point direction)."""
    if label.startswith("point_"):
        return POINT, label[6:]
    if label == NONE:
        return OTHER, None
    return label, None


def rule_label(lm):
    """The generic rule classifier, in model labels (the 'before training' baseline)."""
    p = classify(lm)
    if p == POINT:
        d = point_dir(lm)
        return "point_" + d if d != "down" else NONE
    return p if p in (OPEN, FIST, THUMB_UP, PEN, VICTORY) else NONE


def canon(lm, hand):
    """Mirror a left hand so it looks like a right one: one model for both."""
    return [(-x, y) for x, y in lm] if hand == "left" else lm


# ---- models -----------------------------------------------------------------
def _knn(X, y, n_cls, Z, k=7):
    d = np.sqrt(((Z[:, None, :] - X[None, :, :]) ** 2).sum(-1))       # (m, n)
    idx = np.argsort(d, axis=1)[:, :k]
    rows = np.arange(len(Z))
    votes = np.zeros((len(Z), n_cls))
    for j in range(idx.shape[1]):
        np.add.at(votes, (rows, y[idx[:, j]]), 1.0 / (d[rows, idx[:, j]] + 0.05))
    return votes / votes.sum(1, keepdims=True), d


def _softmax(a):
    e = np.exp(a - a.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _mlp_train(X, y, n_cls, hidden=48, epochs=400, seed=0):
    rng = np.random.default_rng(seed)
    params = [rng.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], hidden)), np.zeros(hidden),
              rng.normal(0, 1 / np.sqrt(hidden), (hidden, n_cls)), np.zeros(n_cls)]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    Y = np.eye(n_cls)[y]
    w = 1.0 / np.bincount(y, minlength=n_cls)[y]                       # balance the classes
    w = w / w.sum()
    for step in range(1, epochs + 1):
        W1, b1, W2, b2 = params
        H = np.tanh(X @ W1 + b1)
        G = (_softmax(H @ W2 + b2) - Y) * w[:, None]
        GH = (G @ W2.T) * (1 - H ** 2)
        grads = (X.T @ GH + 1e-4 * W1, GH.sum(0), H.T @ G + 1e-4 * W2, G.sum(0))
        for i, g in enumerate(grads):                                   # Adam
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            params[i] = params[i] - 0.01 * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
    return params


def _mlp_prob(params, Z):
    W1, b1, W2, b2 = params
    return _softmax(np.tanh(Z @ W1 + b1) @ W2 + b2)


class Model:
    """Trained personal shape model."""

    def __init__(self, d):
        self.d = d
        self.classes = d["classes"]
        self.mu, self.sd = np.array(d["mu"]), np.array(d["sd"])
        self.X, self.y = np.array(d["X"]), np.array(d["y"], int)
        self.kind = d["kind"]
        self.mlp = [np.array(p) for p in d["mlp"]] if d.get("mlp") else None
        self.reject = d["reject"]                                       # class -> [near, far]
        self.split_px = d["split_px"]
        self.min_conf = d.get("min_conf", 0.55)
        self.thresholds = d.get("thresholds", {})
        self.directions = d.get("directions", {})          # learned swipe_mirror / scroll_invert

    def predict_many(self, feats, sizes, rules=None):
        """rules: the generic rule label of each frame (optional). A frame the
        personal model would reject is kept when the rules name the same shape:
        two independent classifiers agreeing (a motion-blurred fist in a swipe)."""
        Z = (np.asarray(feats) - self.mu) / self.sd
        P, dist = _knn(self.X, self.y, len(self.classes), Z)
        if self.kind == "mlp":
            P = _mlp_prob(self.mlp, Z)
        out = []
        for i, size in enumerate(sizes):
            c = int(np.argmax(P[i]))
            label, conf = self.classes[c], float(P[i, c])
            if label != NONE:
                far = size is not None and size < self.split_px
                if (dist[i, self.y == c].min() > self.reject[label][1 if far else 0]
                        and not (rules is not None and rules[i] == label)):
                    label = NONE                                        # unlike any of the user's samples
            if rules is not None and rules[i] in (OPEN, FIST) and label != rules[i]:
                # all four fingers straight + thumb out, or all four curled + thumb tucked: the
                # generic rules are exact there (no other shape looks like that), while the model
                # can miss a hand held at a new distance / angle (live: open hand -> "none")
                label, conf = rules[i], max(conf, 0.6)
            out.append((label, conf))
        return out

    def predict(self, lm, size_px):
        return self.predict_many([F.shape(lm)], [size_px], [rule_label(lm)])[0]


# ---- temporal filter ------------------------------------------------------------
def apply_filter(flt, t, o):
    """Run the N-frame filter on shape AND pointing direction together, so a
    point whose direction flickers (or a frame where only the filter still says
    "point") never restarts the side-point hold. Changes o in place."""
    if o is None:
        flt(t, None)
        return None
    key = flt(t, f"{o.pose}:{o.dir}" if o.pose == POINT else o.pose, o.conf)
    o.pose, o.dir = (key.split(":")[0], key.split(":")[1]) if key and key.startswith(POINT + ":") else (key, None)
    if o.dir == "None":
        o.dir = None
    return o


class PoseFilter:
    """A shape counts only after n frames in a row with enough confidence.

    Lost frames (no hand) do not reset the count for up to `coast` seconds,
    so one dropped frame never cuts a hold."""

    def __init__(self, n=2, min_conf=0.55, coast=0.3):
        self.n, self.min_conf, self.coast = n, min_conf, coast
        self.reset()

    def reset(self):
        self.stable, self.cand, self.count, self.last = None, None, 0, -1e9

    def __call__(self, t, pose, conf=1.0):
        if pose is None:
            if t - self.last > self.coast:
                self.stable, self.cand, self.count = None, None, 0
            return None
        self.last = t
        if conf < self.min_conf:
            pose = OTHER
        if pose == self.cand:
            self.count += 1
        else:
            self.cand, self.count = pose, 1
        if self.count >= self.n:
            self.stable = pose
        return self.stable if self.stable is not None else OTHER


# ---- dataset ----------------------------------------------------------------------
def load_dataset(path=None):
    path = Path(path or PROFILE_DIR / "recordings.json")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "reps": []}


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def import_recording(path, chunks=5):
    """tools/record.py output (tests/data/user_recording.jsonl) -> static reps.
    Each label's frames are cut into `chunks` pseudo-repetitions for LORO."""
    labels = {"open_right": ("open", "near"), "open_right_far": ("open", "far"), "fist_right": ("fist", "near"),
              "thumb_right": ("thumb_up", "near"), "pen_right": ("pen", "near"), "back_right": (NONE, "near")}
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    reps = []
    for label, (g, rnd) in labels.items():
        fr = [[r["t"], r["lm"]] for r in rows if r["label"] == label and r["lm"]]
        for k, part in enumerate(np.array_split(np.arange(len(fr)), chunks)):
            reps.append({"g": g, "round": rnd, "rep": k, "src": "import", "static_all": True,
                         "frames": [fr[i] for i in part]})
    return reps


def _static_frames(rep):
    fr = [f for f in rep["frames"] if f[1]]
    if not fr or rep.get("static_all") or rep["g"] == NONE:
        return fr
    t0 = rep["frames"][0][0]
    return [f for f in fr if f[0] - t0 >= SKIP_S]


def _size(lm):
    p = np.asarray(lm, float)
    return float(np.hypot(*(p[9] - p[0])))


# ---- training ---------------------------------------------------------------------
def _fit(X, y, rep, size, classes, kind):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    d = {"classes": classes, "mu": mu.tolist(), "sd": sd.tolist(), "X": Z.tolist(), "y": y.tolist(),
         "kind": kind, "mlp": [p.tolist() for p in _mlp_train(Z, y, len(classes))] if kind == "mlp" else None}
    # near / far split: a hand clearly smaller than the user's typical one
    d["split_px"] = split = float(np.median(size)) * 0.7 if len(size) else 0.0
    # rejection radius per class and distance: the user's own spread, measured as
    # the distance to the nearest sample of ANOTHER repetition of the same class
    reject = {}
    for ci, c in enumerate(classes):
        if c == NONE:
            continue
        idx = np.where(y == ci)[0]
        nn, far = [], []
        for i in idx:
            other = idx[rep[idx] != rep[i]]
            if len(other):
                nn.append(float(np.sqrt(((Z[other] - Z[i]) ** 2).sum(1)).min()))
                far.append(size[i] < split)
        nn, far = np.array(nn), np.array(far, bool)
        base = float(np.quantile(nn, 0.98)) * 1.1 if len(nn) else 6.0
        # floor: half the class's typical distance to the nearest OTHER class. A pose
        # recorded very still (the user's fist: radius 1.2) otherwise rejects every
        # natural fist made in motion; only what is clearly out of the class goes.
        others = np.where(y != ci)[0]
        floor = 0.5 * float(np.median(np.sqrt(((Z[idx][:, None, :] - Z[others][None, :, :]) ** 2).sum(-1)).min(1))) \
            if len(others) else 1.0
        reject[c] = [max(float(np.quantile(nn[sel], 0.98)) * 1.1 if sel.sum() >= 10 else base, floor, 1.0)
                     for sel in (~far, far)]
    d["reject"] = reject
    return d


def static_data(reps):
    X, rep, size, labels, lms = [], [], [], [], []
    for r in reps:
        if r["g"] not in STATIC and r["g"] != NONE and r.get("src") != "custom":
            continue                                   # custom: the user's own shapes (tools/teach.py shape)
        for f in _static_frames(r):
            X.append(F.shape(canon(f[1], r.get("hand", "right"))))
            labels.append(r["g"])
            rep.append(r["rep"])
            size.append(_size(f[1]))
            lms.append(f[1])
    classes = sorted(set(labels))
    y = np.array([classes.index(l) for l in labels], int)
    return np.array(X), y, np.array(rep), np.array(size), classes, labels, lms


def confusion(truth, pred, names):
    """{truth: {pred: count}}."""
    m = {}
    for a, b in zip(truth, pred):
        row = m.setdefault(a, {n: 0 for n in names})
        row[b] = row.get(b, 0) + 1
    return m


def per_class_acc(truth, pred):
    tot, ok = Counter(truth), Counter(a for a, b in zip(truth, pred) if a == b)
    return {c: round(100 * ok[c] / tot[c], 1) for c in tot}


def loro_static(X, y, rep, size, classes, kind):
    """Leave-one-repetition-out prediction for every frame (None: fold skipped)."""
    pred = [None] * len(y)
    for k in sorted(set(rep.tolist())):
        test = rep == k
        if test.all() or len(set(y[~test].tolist())) < len(classes):
            continue
        m = Model(_fit(X[~test], y[~test], rep[~test], size[~test], classes, kind))
        for i, (lab, _) in zip(np.where(test)[0], m.predict_many(X[test], size[test])):
            pred[i] = lab
    return pred


def train(dataset, cfg, extra_reps=(), progress=lambda msg: None):
    """dataset: load_dataset() dict. Returns (model dict, report dict)."""
    reps = list(dataset.get("reps", [])) + list(extra_reps)
    progress("shapes")
    X, y, rep, size, classes, labels, lms = static_data(reps)
    if len(set(labels) - {NONE}) < 2:
        raise ValueError("not enough recorded shapes")
    scores, preds = {}, {}
    for kind in ("knn", "mlp"):
        progress(kind)
        p = loro_static(X, y, rep, size, classes, kind)
        keep = [i for i, v in enumerate(p) if v is not None]
        acc = per_class_acc([labels[i] for i in keep], [p[i] for i in keep])
        scores[kind] = float(np.mean(list(acc.values()))) if acc else 0.0
        preds[kind] = (keep, p, acc)
    kind = max(scores, key=scores.get)
    keep, p, after = preds[kind]
    names = classes if NONE in classes else classes + [NONE]
    model = _fit(X, y, rep, size, classes, kind)
    model["min_conf"] = 0.55

    progress("moves")
    dyn = dynamic_part(reps, Model(model), cfg, progress)
    model["thresholds"] = dyn.pop("thresholds")
    model["directions"] = dyn.pop("directions", {})
    report = {
        "model": kind, "model_scores": {k: round(v, 1) for k, v in scores.items()},
        "static": {"after": after,
                   "before": per_class_acc(labels, [rule_label(lm) for lm in lms]),   # the generic rules
                   "confusion": confusion([labels[i] for i in keep], [p[i] for i in keep], names),
                   "frames": dict(Counter(labels))},
        "dynamic": dyn,
    }
    report["weak"] = weak_list(report)
    report["similar"] = similar_pairs(report)
    return model, report


# ---- moving gestures -----------------------------------------------------------------
def observations(frames, model, hand="right", w=1280, h=720):
    """Recorded frames -> [(t, Obs | None)], built the way the engine builds them."""
    from .classifier import observe
    return [(f[0], observe(f[1], hand, w, h, model) if f[1] else None) for f in frames]


def replay(seq, cfg, ctx="ppt_edit", rearm=False):
    """Run the state machine (armed) over [(t, Obs)]; returns the decisive intents."""
    from .state_machine import ARMED, READY, GestureMachine
    m = GestureMachine(cfg)
    flt = PoseFilter(n=cfg["thresholds"].get("confirm_frames", 2))
    fired = []
    for i, (t, o) in enumerate(seq):
        if i == 0 or rearm and m.mode == READY:
            m.mode = ARMED
            m.extend(t)
        o = apply_filter(flt, t, copy.copy(o) if o is not None else None)
        for e in m.update(t, o, ctx):
            if e[0] == "wheel":
                fired.append("wheel_up" if e[1] > 0 else "wheel_down")
            elif e[0] in DECISIVE:
                fired.append(e[0])
    return fired


def _first(fired):
    w = [f for f in fired if f.startswith("wheel")]
    if len(w) >= 2:                            # scroll: at least two notches; the FIRST direction is
        return w[0]                            # the intent (the hand drifting back comes after)
    return next((f for f in fired if not f.startswith("wheel")), NONE)


def _evaluate(dyn, neg, cfg):
    res = [(g, _first(replay(seq, cfg))) for g, _, seq in dyn]
    fp = 0                                     # false actions while armed on purpose the whole time
    for seq in neg:
        fired = replay(seq, cfg, rearm=True)
        fp += sum(not f.startswith("wheel") for f in fired) + (sum(f.startswith("wheel") for f in fired) >= 2)
    return res, fp


def _score(res, fp):
    ok = sum(EXPECT[g] == r for g, r in res)
    wrong = sum(r != NONE and EXPECT[g] != r for g, r in res)
    return ok - 2 * wrong - fp


def _tune(dyn, neg, cfg):
    """Coordinate search: each threshold in turn, the value with the best score
    on the user's repetitions (ties: the one nearest the default)."""
    cfg = copy.deepcopy(cfg)
    for key, values in TUNE.items():
        default, best = cfg["thresholds"][key], None
        for v in values:
            cfg["thresholds"][key] = v
            rank = (_score(*_evaluate(dyn, neg, cfg)), -abs(v - default))
            if best is None or rank > best[0]:
                best = (rank, v)
        cfg["thresholds"][key] = best[1]
    return {k: cfg["thresholds"][k] for k in TUNE}


def _first_move(seq, axis, min_hs=1.0):
    """Sign of the first clear movement (more than min_hs hand sizes from the
    start) along x (axis 0) or y (axis 1, up = +); 0 when the hand never moved."""
    pts = [(o.x, o.y, o.size) for _, o in seq if o is not None]
    if len(pts) < 3:
        return 0
    x0, y0, _ = pts[0]
    for x, y, size in pts:
        d = (x - x0) / size if axis == 0 else (y0 - y) * 9 / 16 / size
        if abs(d) >= min_hs:
            return 1 if d > 0 else -1
    return 0


def learn_directions(dyn):
    """Which way the user moves for "next slide" and for "scroll up". Many people
    move like dragging a page on a touch screen (next = hand to the left,
    scroll down = hand up); majority vote over the repetitions."""
    def vote(pos, neg, axis):
        s = sum(_first_move(q, axis) for g, _, q in dyn if g == pos) -             sum(_first_move(q, axis) for g, _, q in dyn if g == neg)
        return s < 0
    return {"swipe_mirror": vote("swipe_right", "swipe_left", 0),
            "scroll_invert": vote("scroll_up", "scroll_down", 1)}


def _named(r):
    back = {v: k for k, v in EXPECT.items()}
    return back.get(r, NONE if r == NONE else "other")


def dynamic_part(reps, model, cfg, progress=lambda m: None):
    def seq(r, m):
        return observations(r["frames"], m, r.get("hand", "right"))
    dyn = [(r["g"], r["rep"], seq(r, model)) for r in reps if r["g"] in DYNAMIC]
    neg = [seq(r, model) for r in reps if r["g"] == NONE and r.get("src") != "import"]
    if not dyn:
        return {"thresholds": {}, "after": {}, "before": {}, "confusion": {}, "fp_per_min": None}
    rule_dyn = [(r["g"], r["rep"], seq(r, None)) for r in reps if r["g"] in DYNAMIC]
    before = _evaluate(rule_dyn, [], cfg)[0]             # generic rules, default thresholds
    directions = learn_directions(dyn)
    cfg = copy.deepcopy(cfg)
    cfg.update(directions)
    truth, pred = [], []
    for k in sorted({rp for _, rp, _ in dyn}):            # LORO: tune without repetition k
        progress(f"moves {k}")
        c = copy.deepcopy(cfg)
        c["thresholds"].update(_tune([d for d in dyn if d[1] != k], neg, cfg))
        for g, r in _evaluate([d for d in dyn if d[1] == k], [], c)[0]:
            truth.append(g)
            pred.append(_named(r))
    final = _tune(dyn, neg, cfg)
    c = copy.deepcopy(cfg)
    c["thresholds"].update(final)
    neg_s = sum(seq[-1][0] - seq[0][0] for seq in neg if seq)
    fp = _evaluate([], neg, c)[1] if neg else 0
    return {
        "thresholds": final, "directions": directions,
        "after": per_class_acc(truth, pred),
        "before": per_class_acc([g for g, _ in before], [_named(r) for _, r in before]),
        "confusion": confusion(truth, pred, DYNAMIC + ["other", NONE]),
        "fp_per_min": round(fp / (neg_s / 60), 2) if neg_s > 1 else None,
        "fp_count": fp, "negative_s": round(neg_s, 1),
    }


# ---- report helpers -------------------------------------------------------------------
def weak_list(report, limit=90.0):
    return [(g, acc) for part in ("static", "dynamic") for g, acc in report[part]["after"].items()
            if g != NONE and acc < limit]


def similar_pairs(report, share=0.15):
    """Pairs the model mixes up in more than `share` of the first one's samples."""
    out = []
    for part in ("static", "dynamic"):
        for a, row in report[part]["confusion"].items():
            tot = sum(row.values())
            for b, n in row.items():
                if a != b and a != NONE and b not in (NONE, "other") and tot and n / tot > share:
                    out.append((a, b, round(100 * n / tot)))
    return out


# ---- persistence ----------------------------------------------------------------------
def camera_dir(cam_id):
    """Each camera has its own model, recordings, user, orientation and calibration.
    The laptop webcam keeps the original folder, so v2 profiles stay where they were."""
    if cam_id == "webcam":
        return PROFILE_ROOT
    return PROFILE_ROOT / "cameras" / re.sub(r"[^\w.-]", "_", cam_id)


def use_camera(cam_id):
    global PROFILE_DIR
    PROFILE_DIR = camera_dir(cam_id)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    return PROFILE_DIR


def load_camera(folder=None):
    """camera.json: rotation / mirror fix, zone, 9-point homography (numbers only)."""
    try:
        return json.loads((Path(folder or PROFILE_DIR) / "camera.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_camera(d, folder=None):
    save_json(d, Path(folder or PROFILE_DIR) / "camera.json")


def save_model(model, report, folder=None):
    folder = Path(folder or PROFILE_DIR)
    save_json(model, folder / "model.json")
    save_json(report, folder / "report.json")


def load_model(folder=None):
    try:
        return Model(json.loads((Path(folder or PROFILE_DIR) / "model.json").read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError) as e:
        log.warning("personal model unreadable (%s): using the generic rules", e)
        return None
