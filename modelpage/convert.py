"""Describe a fitted scikit-learn model as plain data that engine.js can run.

Every converter returns a small dict: {"op": name, ...}. Models also carry "out":
  "proba"  one probability per class
  "score"  one score per class, the highest wins (no probabilities available)
  "num"    a single number
"""
import re

import numpy as np


class NotSupported(ValueError):
    """The model uses something this version cannot turn into a page."""


def convert(est, want=None):
    """Return the description of a fitted estimator. want="decision" asks for raw scores."""
    for cls in type(est).__mro__:
        make = CONVERTERS.get(cls.__name__)
        if make:
            node = make(est)
            break
    else:
        if hasattr(est, "fit_resample") and not hasattr(est, "transform"):
            return {"op": "pipe", "steps": []}  # SMOTE and friends only act while training
        if hasattr(est, "transform") and not hasattr(est, "predict"):
            node = _affine_by_probing(est)
        else:
            raise NotSupported(
                f"{type(est).__name__} is not supported yet. Supported: " + ", ".join(sorted(CONVERTERS)))
    if want == "decision" and "link" in node:
        n = len(getattr(est, "classes_", []))
        node = {**node, "link": "sign" if n == 2 else "id", "out": "score"}
    return node


def _list(a):
    """Numbers as plain lists. JSON has no infinity, so use the largest float instead."""
    return np.nan_to_num(np.asarray(a, dtype=float), nan=np.nan, posinf=1.7976931348623157e308,
                         neginf=-1.7976931348623157e308).tolist()


def _plain(v):
    """A category as a JSON value. Missing values become None."""
    if hasattr(v, "item"):
        v = v.item()
    if v is None or v != v or type(v).__name__ in ("NAType", "NaTType"):
        return None
    if isinstance(v, (bool, int, float, str)):
        return v
    raise NotSupported(f"Cannot use {v!r} ({type(v).__name__}) as a choice. Turn it into text first.")


# --- Preparing the inputs -------------------------------------------------------------------

def _pipeline(p):
    steps = [convert(s) for _, s in p.steps if s is not None and s != "passthrough"]
    out = {"out": steps[-1]["out"]} if steps and "out" in steps[-1] else {}
    return {"op": "pipe", "steps": [s for s in steps if s != {"op": "pipe", "steps": []}], **out}


def _column_indices(cols, names, n):
    if isinstance(cols, slice):
        if isinstance(cols.start, str) or isinstance(cols.stop, str):
            a = names.index(cols.start) if cols.start is not None else 0
            b = names.index(cols.stop) + 1 if cols.stop is not None else n
            return list(range(a, b))
        return list(range(n))[cols]
    if np.ndim(cols) == 0:
        cols = [cols]
    cols = [c.item() if hasattr(c, "item") else c for c in cols]
    if cols and all(isinstance(c, bool) for c in cols):
        return [i for i, c in enumerate(cols) if c]
    return [names.index(c) if isinstance(c, str) else c % n for c in cols]


def _column_transformer(ct):
    names = [str(c) for c in getattr(ct, "feature_names_in_", [])]
    parts = []
    for name, tr, cols in ct.transformers_:
        idx = _column_indices(cols, names, ct.n_features_in_)
        if isinstance(tr, str) and tr == "drop" or not idx:
            continue
        do = None if isinstance(tr, str) else convert(tr)
        weight = (ct.transformer_weights or {}).get(name, 1)
        parts.append({"cols": idx, "do": do, "w": weight})
    return {"op": "columns", "parts": parts}


def _union(u):
    weights = u.transformer_weights or {}
    parts = [{"do": convert(t), "w": weights.get(name, 1)} for name, t in u.transformer_list if t != "drop"]
    return {"op": "columns", "parts": parts}


def _standard(s):
    n = s.n_features_in_
    return {"op": "scale", "c": _list(s.mean_ if s.with_mean else np.zeros(n)),
            "s": _list(s.scale_ if s.with_std else np.ones(n))}


def _robust(s):
    n = s.n_features_in_
    return {"op": "scale", "c": _list(s.center_ if s.with_centering else np.zeros(n)),
            "s": _list(s.scale_ if s.with_scaling else np.ones(n))}


def _minmax(s):
    lo, hi = s.feature_range if s.clip else (None, None)
    return {"op": "diag", "a": _list(s.scale_), "b": _list(s.min_), "lo": lo, "hi": hi}


def _maxabs(s):
    return {"op": "scale", "c": [0] * s.n_features_in_, "s": _list(s.scale_)}


def _affine_by_probing(t):
    """PCA, feature selection and any other step that is just out = A x + b."""
    n = t.n_features_in_
    f = lambda a: np.asarray(t.transform(a).todense() if hasattr(t.transform(a), "todense") else t.transform(a), float)
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = f(np.zeros((1, n)))[0]
            A = np.vstack([f(np.eye(n)[i:i + 500]) for i in range(0, n, 500)]) - b
            r = np.random.default_rng(0).normal(size=(20, n))
            ok = np.allclose(f(r), r @ A + b, rtol=1e-9, atol=1e-9)
    except NotSupported:
        raise
    except Exception:
        ok = False
    if not ok:
        raise NotSupported(f"The step {type(t).__name__} is not supported yet.")
    rows = [[[int(j), float(A[j, i])] for j in np.flatnonzero(A[:, i])] for i in range(A.shape[1])]
    return {"op": "affine", "b": _list(b), "rows": rows}


def _selector(t):
    return {"op": "take", "i": [int(i) for i in np.flatnonzero(t.get_support())]}


def _imputer(s):
    kept = [i for i, v in enumerate(s.statistics_) if s.keep_empty_features or _plain(v) is not None]
    flags = [int(i) for i in s.indicator_.features_] if s.add_indicator else []
    return {"op": "impute", "keep": kept, "fill": [_plain(s.statistics_[i]) for i in kept],
            "miss": _plain(s.missing_values), "flags": flags}


def _category_table(enc):
    """One-hot, ordinal and target encoders: ask the fitted encoder what each choice turns into."""
    cats = [list(c) for c in enc.categories_]
    kinds = {np.asarray(c).dtype.kind for c in enc.categories_}
    grid = lambda rows: np.array(rows, dtype=object) if kinds & set("OUST") else np.array(rows, dtype=float)

    def run(rows):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = enc.transform(grid(rows))
        return np.asarray(t.todense() if hasattr(t, "todense") else t, dtype=float)

    first = [c[0] for c in cats]
    base = run([first])[0]
    cols = []
    for j, choices in enumerate(cats):
        rows = [first[:j] + [c] + first[j + 1:] for c in choices]
        other = None
        if getattr(enc, "handle_unknown", "mean") != "error":  # TargetEncoder has no such setting and uses the mean
            text = np.asarray(enc.categories_[j]).dtype.kind in "OUST"
            numbers = [c for c in choices if not isinstance(c, str) and c == c and c is not None]
            rows.append(first[:j] + ["\x00new" if text else max(numbers, default=0) + 1] + first[j + 1:])
        out = run(rows)
        delta = [[[int(i), float(r[i] - base[i])] if r[i] == r[i] else [int(i), None]
                  for i in np.flatnonzero((r != base) & ~((r != r) & (base != base)))] for r in out]
        if len(out) > len(choices):
            other = delta.pop()
        cols.append({"keys": [_plain(c) for c in choices], "add": delta, "other": other})
    return {"op": "table", "base": _list(base), "cols": cols}


UFUNCS = {"log", "log1p", "log2", "log10", "exp", "expm1", "sqrt", "square", "absolute", "cbrt",
          "sin", "cos", "tan", "tanh", "negative", "reciprocal"}


def _function(f):
    if f is None:
        return {"op": "pipe", "steps": []}
    name = getattr(f, "__name__", "")
    if isinstance(f, np.ufunc) and name in UFUNCS:
        return {"op": "map", "f": name}
    raise NotSupported(f"Cannot read the function {name or f!r}. Use a NumPy function such as np.log1p instead.")


def _poly(p):
    return {"op": "poly", "terms": [[[int(j), int(k)] for j, k in enumerate(row) if k] for row in p.powers_]}


def _power(p):
    node = {"op": "power", "box": p.method == "box-cox", "l": _list(p.lambdas_)}
    return {"op": "pipe", "steps": [node, _standard(p._scaler)]} if p.standardize else node


def _bins(b):
    if b.encode not in ("onehot", "onehot-dense", "ordinal"):
        raise NotSupported(f"KBinsDiscretizer(encode={b.encode!r}) is not supported.")
    return {"op": "bins", "edges": [_list(e) for e in b.bin_edges_], "hot": b.encode != "ordinal"}


def _text(v, tfidf=None):
    from sklearn.feature_extraction.text import CountVectorizer
    if v.tokenizer or v.preprocessor or callable(v.analyzer):
        raise NotSupported("Text models with a custom tokenizer, preprocessor or analyzer are not supported.")
    if v.token_pattern != CountVectorizer().token_pattern and v.analyzer == "word":
        raise NotSupported("Text models with a custom token_pattern are not supported.")
    words = [w for w, _ in sorted(v.vocabulary_.items(), key=lambda kv: kv[1])]
    stop = sorted(v.get_stop_words() or []) if v.analyzer == "word" else []
    t = tfidf or getattr(v, "_tfidf", None)
    node = {"op": "text", "words": words, "stop": stop, "lower": bool(v.lowercase), "accents": v.strip_accents,
            "by": v.analyzer, "n": list(v.ngram_range), "binary": bool(v.binary)}
    if t is not None:
        node.update(idf=_list(t.idf_) if t.use_idf else None, norm=t.norm, sub=bool(t.sublinear_tf))
    return node


def _tfidf_step(t):
    return {"op": "tfidf", "idf": _list(t.idf_) if t.use_idf else None, "norm": t.norm, "sub": bool(t.sublinear_tf)}


# --- Models -------------------------------------------------------------------------------

def _linear(W, b, link, out):
    W = np.atleast_2d(W)
    return {"op": "linear", "W": _list(W), "b": _list(np.broadcast_to(np.ravel(b), (W.shape[0],))),
            "link": link, "out": out}


def _linear_regressor(m):
    if np.ndim(m.coef_) == 2 and np.shape(m.coef_)[0] != 1:
        raise NotSupported("Models that predict several numbers at once are not supported.")
    link = "id"
    base = getattr(m, "_base_loss", None)
    if base is not None and type(base.link).__name__ == "LogLink":
        link = "exp"
    return _linear(m.coef_, m.intercept_, link, "num")


def _logistic(m):
    k = len(m.classes_)
    ovr = k > 2 and (getattr(m, "multi_class", "") == "ovr" or m.solver == "liblinear")
    return _linear(m.coef_, m.intercept_, "sigmoid" if k == 2 else "ovr" if ovr else "softmax", "proba")


def _linear_classifier(m):
    k = len(m.classes_)
    if getattr(m, "loss", None) == "log_loss":
        return _linear(m.coef_, m.intercept_, "sigmoid" if k == 2 else "ovr", "proba")
    return _linear(m.coef_, m.intercept_, "sign" if k == 2 else "id", "score")


def _lda(m):
    return _linear(m.coef_, m.intercept_, "sigmoid" if len(m.classes_) == 2 else "softmax", "proba")


def _multinomial_nb(m):
    return _linear(m.feature_log_prob_, m.class_log_prior_, "softmax", "proba")


def _complement_nb(m):
    b = m.class_log_prior_ if len(m.classes_) == 1 else np.zeros(len(m.classes_))
    return _linear(m.feature_log_prob_, b, "softmax", "proba")


def _bernoulli_nb(m):
    neg = np.log(1 - np.exp(m.feature_log_prob_))
    node = _linear(m.feature_log_prob_ - neg, m.class_log_prior_ + neg.sum(axis=1), "softmax", "proba")
    if m.binarize is None:
        return node
    return {"op": "pipe", "steps": [{"op": "above", "t": float(m.binarize)}, node], "out": "proba"}


def _quad(centers, scales, const, link, out):
    """score[k] = const[k] - half the squared length of scales[k] * (x - centers[k])"""
    return {"op": "quad", "m": _list(centers), "a": [_list(s) for s in scales], "c": _list(const), "link": link,
            "out": out}


def _gaussian_nb(m):
    const = np.log(m.class_prior_) - 0.5 * np.log(2 * np.pi * m.var_).sum(axis=1)
    return _quad(m.theta_, 1 / np.sqrt(m.var_), const, "softmax", "proba")


def _kmeans(m):
    k = len(m.cluster_centers_)
    return _quad(m.cluster_centers_, np.ones_like(m.cluster_centers_), np.zeros(k), "id", "score")


def _tree(left, right, feature, threshold, value, missing=None):
    """Nodes as parallel arrays. A leaf has feature -1 and points into the list of leaf values."""
    f, t, leaves = [], [], []
    for i in range(len(left)):
        if left[i] == right[i] or left[i] < 0:
            f.append(-1)
            t.append(len(leaves))
            leaves.append(np.ravel(value[i]).tolist() if np.size(value[i]) > 1 else float(np.ravel(value[i])[0]))
        else:
            f.append(int(feature[i]))
            t.append(_list(threshold[i]))
    tree = {"f": f, "t": t, "l": np.maximum(left, 0).tolist(), "r": np.maximum(right, 0).tolist(), "v": leaves}
    if missing is not None and np.any(missing):
        tree["m"] = np.asarray(missing, dtype=int).tolist()
    return tree


def _sk_tree(est, proba=False):
    t = est.tree_
    if t.n_outputs != 1:
        raise NotSupported("Models that predict several things at once are not supported.")
    v = t.value[:, 0, :]
    if proba:
        v = v / v.sum(axis=1, keepdims=True)
    return _tree(t.children_left, t.children_right, t.feature, t.threshold, v,
                 getattr(t, "missing_go_to_left", None))


def _trees(trees, out, **extra):
    return {"op": "trees", "trees": trees, "out": out, **extra}


def _decision_tree(m):
    c = hasattr(m, "classes_")
    return _trees([_sk_tree(m, c)], "proba" if c else "num", how="mean", f32=1)


def _forest(m):
    c = hasattr(m, "classes_")
    return _trees([_sk_tree(e, c) for e in m.estimators_], "proba" if c else "num", how="mean", f32=1)


def _gradient_boosting(m):
    init = np.ravel(m._raw_predict_init(np.zeros((1, m.n_features_in_), dtype=np.float32)))
    if m.init is not None and m.init != "zero":
        raise NotSupported("GradientBoosting with a custom init model is not supported.")
    trees = [_sk_tree(e) for stage in m.estimators_ for e in stage]
    k = m.estimators_.shape[1]
    c = hasattr(m, "classes_")
    link = "id" if not c else "softmax" if k > 1 else "sigmoid2" if m.loss == "exponential" else "sigmoid"
    return _trees(trees, "proba" if c else "num", how="sum", f32=1, k=k, init=_list(init),
                  rate=m.learning_rate, link=link)


def _hist_gradient_boosting(m):
    if getattr(m, "_preprocessor", None) is not None or m.is_categorical_ is not None and np.any(m.is_categorical_):
        raise NotSupported("HistGradientBoosting with categorical_features is not supported. "
                           "Use OneHotEncoder or OrdinalEncoder in a pipeline instead.")
    trees = []
    for stage in m._predictors:
        for p in stage:
            n = p.nodes
            leaf = n["is_leaf"].astype(bool)
            left, right = n["left"].astype(int), n["right"].astype(int)
            left[leaf] = right[leaf] = -1
            trees.append(_tree(left, right, n["feature_idx"], n["num_threshold"], n["value"], n["missing_go_to_left"]))
    k = len(m._predictors[0])
    c = hasattr(m, "classes_")
    name = type(m._loss.link).__name__
    link = {"IdentityLink": "id", "LogLink": "exp"}.get(name, "softmax" if k > 1 else "sigmoid")
    return _trees(trees, "proba" if c else "num", how="sum", k=k, init=_list(np.ravel(m._baseline_prediction)),
                  rate=1, link=link)


def _xgboost(m):
    import json
    b = m.get_booster()
    learner = json.loads(bytes(b.save_raw("json")))["learner"]
    gb = learner["gradient_booster"]
    if gb.get("name") != "gbtree":
        raise NotSupported(f"XGBoost with booster={gb.get('name')!r} is not supported.")
    trees = []
    for t in gb["model"]["trees"]:
        if any(t.get("split_type", [])) or t.get("categories"):
            raise NotSupported("XGBoost with enable_categorical is not supported. Use OneHotEncoder in a pipeline.")
        cut = np.asarray(t["split_conditions"], dtype=np.float32)  # XGBoost compares in 32 bits
        trees.append(_tree(np.array(t["left_children"]), np.array(t["right_children"]), t["split_indices"],
                           cut, cut, t["default_left"]))
    group = gb["model"]["tree_info"]
    c = hasattr(m, "classes_")
    k = max(group) + 1 if c and len(m.classes_) > 2 else 1
    try:
        rounds = (b.best_iteration + 1) * k * max(1, m.get_params().get("num_parallel_tree") or 1)
        trees, group = trees[:rounds], group[:rounds]
    except AttributeError:
        pass
    base = np.array([float(v) for v in re.findall(r"[-+0-9.eE]+", learner["learner_model_param"]["base_score"])])
    goal = learner["objective"]["name"]
    link = {"binary:logistic": "sigmoid", "multi:softprob": "softmax", "multi:softmax": "softmax",
            "reg:squarederror": "id", "reg:absoluteerror": "id", "reg:pseudohubererror": "id",
            "reg:logistic": "logistic", "count:poisson": "exp", "reg:gamma": "exp", "reg:tweedie": "exp"}.get(goal)
    if link is None:
        raise NotSupported(f"XGBoost with objective={goal!r} is not supported.")
    if link in ("sigmoid", "logistic"):
        base = np.log(base / (1 - base))
    if link == "exp":
        base = np.log(base)
    return _trees(trees, "proba" if c else "num", how="sum", f32=1, lt=1, k=k, group=group,
                  init=_list(np.broadcast_to(base, (k,))), rate=1, link=link)


def _lightgbm(m):
    dump = m.booster_.dump_model()
    trees = []
    for info in dump["tree_info"]:
        left, right, feat, thr, val, miss, zero = [], [], [], [], [], [], []

        def walk(n):
            i = len(left)
            for a in (left, right, feat, thr, val, miss, zero):
                a.append(-1)
            if "split_index" not in n:
                val[i] = n["leaf_value"]
                miss[i] = 0
                return i
            if n["decision_type"] != "<=":
                raise NotSupported("LightGBM with categorical columns is not supported. Use OneHotEncoder instead.")
            if n["missing_type"] == "Zero":
                raise NotSupported("LightGBM with zero_as_missing is not supported.")
            feat[i], thr[i] = n["split_feature"], n["threshold"]
            # Without missing values in training, LightGBM reads a missing value as zero.
            miss[i] = int(n["default_left"] if n["missing_type"] == "NaN" else 0 <= n["threshold"])
            left[i] = walk(n["left_child"])
            right[i] = walk(n["right_child"])
            return i

        walk(info["tree_structure"])
        trees.append(_tree(np.array(left), np.array(right), feat, thr, val, miss))
    c = hasattr(m, "classes_")
    k = dump["num_tree_per_iteration"]
    goal = dump.get("objective", "regression").split()[0]
    link = {"binary": "sigmoid", "multiclass": "softmax", "multiclassova": "ovr", "poisson": "exp", "gamma": "exp",
            "tweedie": "exp"}.get(goal, "id")
    rate = 1 / (len(trees) / k) if dump.get("average_output") else 1
    return _trees(trees, "proba" if c else "num", how="sum", k=k, init=[0] * k, rate=rate, link=link)


def _svm(m):
    if not isinstance(m.kernel, str) or m.kernel == "precomputed":
        raise NotSupported("Support vector machines with a custom kernel are not supported.")
    sv = m.support_vectors_
    sv = sv.toarray() if hasattr(sv, "toarray") else sv
    dual = m._dual_coef_
    dual = dual.toarray() if hasattr(dual, "toarray") else dual
    node = {"op": "svm", "kernel": m.kernel, "g": float(m._gamma), "c0": float(m.coef0), "d": int(m.degree),
            "sv": _list(sv), "dual": _list(dual), "b": _list(m._intercept_)}
    if hasattr(m, "classes_"):
        return {**node, "n": [int(i) for i in m.n_support_], "out": "score"}
    return {**node, "out": "num"}


def _knn(m):
    metric = m.effective_metric_
    p = {"euclidean": 2, "manhattan": 1, "chebyshev": 0, "minkowski": m.effective_metric_params_.get("p", 2)}.get(metric)
    if p is None or m.weights not in ("uniform", "distance"):
        raise NotSupported(f"Nearest neighbours with metric={metric!r}, weights={m.weights!r} is not supported.")
    X = m._fit_X.toarray() if hasattr(m._fit_X, "toarray") else m._fit_X
    c = hasattr(m, "classes_")
    return {"op": "knn", "X": _list(X), "y": _list(np.ravel(m._y)), "k": m.n_neighbors, "p": p,
            "far": m.weights == "distance", "classes": len(m.classes_) if c else 0, "out": "proba" if c else "num"}


def _mlp(m):
    if m.n_outputs_ > 1 and m.out_activation_ != "softmax":
        raise NotSupported("Models that predict several things at once are not supported.")
    link = {"logistic": "sigmoid", "softmax": "softmax", "identity": "id"}[m.out_activation_]
    return {"op": "mlp", "W": [_list(w.T) for w in m.coefs_], "b": [_list(b) for b in m.intercepts_],
            "act": m.activation, "link": link, "out": "proba" if hasattr(m, "classes_") else "num"}


def _dummy(m):
    if getattr(m, "strategy", "") in ("stratified", "uniform"):
        raise NotSupported("DummyClassifier that answers at random is not supported.")
    row = np.zeros((1, 1))
    c = hasattr(m, "classes_")
    return {"op": "const", "v": _list(np.ravel(m.predict_proba(row) if c else m.predict(row))),
            "out": "proba" if c else "num"}


def _average(nodes, weights=None, cols=None):
    kinds = {n["out"] for n in nodes}
    if len(kinds) != 1:
        raise NotSupported("This mix of models cannot be averaged.")
    return {"op": "average", "parts": nodes, "w": _list(np.ones(len(nodes)) if weights is None else weights),
            "cols": cols, "out": kinds.pop()}


def _bagging(m):
    nodes = [convert(e) for e in m.estimators_]
    cols = [[int(i) for i in f] for f in m.estimators_features_]
    if hasattr(m, "classes_"):
        if any(len(getattr(e, "classes_", m.classes_)) != len(m.classes_) for e in m.estimators_):
            raise NotSupported("A bagged model never saw some of the classes. Train on more data per model.")
        if nodes[0]["out"] == "score":
            return {**_average(nodes, cols=cols), "op": "vote", "out": "proba"}
    return _average(nodes, cols=cols)


def _voting(m):
    nodes = [convert(e) for e in m.estimators_]
    weights = m._weights_not_none
    if getattr(m, "voting", "soft") == "hard":
        return {"op": "vote", "parts": nodes, "w": _list(np.ones(len(nodes)) if weights is None else weights),
                "cols": None, "out": "score"}
    if any(n["out"] == "score" for n in nodes):
        raise NotSupported("Soft voting needs models that give probabilities.")
    return _average(nodes, weights)


def _stacking(m):
    parts = []
    c = hasattr(m, "classes_")
    fitted = [e for e in m.estimators_]
    for e, how in zip(fitted, m.stack_method_):
        node = convert(e, "decision" if how == "decision_function" else None)
        if how == "decision_function" and node["op"] == "svm" and len(m.classes_) > 2:
            raise NotSupported("Stacking a multi-class SVC is not supported.")
        take = "best" if c and how == "predict" else "last" if c and len(m.classes_) == 2 else "all"
        parts.append({"do": node, "take": take})
    final = convert(m.final_estimator_)
    return {"op": "stack", "parts": parts, "pass": bool(m.passthrough), "final": final, "out": final["out"]}


def _adaboost(m):
    nodes = [convert(e) for e in m.estimators_]
    n = len(nodes)
    c = hasattr(m, "classes_")
    if c and any(len(e.classes_) != len(m.classes_) for e in m.estimators_):
        raise NotSupported("One of the boosted models never saw some of the classes.")
    return {"op": "ada", "parts": nodes, "w": _list(m.estimator_weights_[:n]),
            "classes": len(m.classes_) if c else 0, "out": "proba" if c else "num"}


def _one_vs_rest(m):
    if m.multilabel_:
        raise NotSupported("Models that give several labels at once are not supported.")
    nodes = [convert(e) for e in m.estimators_]
    return {"op": "ovr", "parts": nodes, "out": nodes[0]["out"]}


def _calibrated(m):
    from sklearn import calibration as lib
    order = getattr(lib, "_CLASSIFIER_RESPONSE_METHODS", ("decision_function", "predict_proba"))
    parts = []
    for c in m.calibrated_classifiers_:
        how = next(h for h in order if hasattr(c.estimator, h))
        node = convert(c.estimator, "decision" if how == "decision_function" else None)
        if node["op"] == "svm" and len(m.classes_) > 2:
            raise NotSupported("Calibrating a multi-class SVC is not supported.")
        curves = []
        for k in c.calibrators:
            if hasattr(k, "a_"):
                logit = how == "predict_proba" and hasattr(lib, "_ensure_logits")
                curves.append({"a": float(k.a_), "b": float(k.b_), "logit": logit})
            elif hasattr(k, "X_thresholds_"):
                curves.append({"x": _list(k.X_thresholds_), "y": _list(k.y_thresholds_)})
            else:
                raise NotSupported("Calibrating with method='temperature' is not supported.")
        parts.append({"do": node, "curves": curves})
    return {"op": "calibrated", "parts": parts, "out": "proba"}


def _target_transform(m):
    node = convert(m.regressor_)
    t = m.transformer_
    if type(t).__name__ == "FunctionTransformer":
        back = _function(t.inverse_func)
    else:
        f = lambda v: float(np.ravel(t.inverse_transform(np.array([[float(v)]])))[0])
        b, a = f(0), f(1) - f(0)
        if not np.isclose(f(7.3), a * 7.3 + b, rtol=1e-9):
            raise NotSupported(f"Turning the answer back with {type(t).__name__} is not supported.")
        back = {"op": "diag", "a": [a], "b": [b], "lo": None, "hi": None}
    return {"op": "pipe", "steps": [node, back], "out": "num"}


CONVERTERS = {
    "Pipeline": _pipeline, "ColumnTransformer": _column_transformer, "FeatureUnion": _union,
    "GridSearchCV": lambda m: convert(m.best_estimator_), "RandomizedSearchCV": lambda m: convert(m.best_estimator_),
    "HalvingGridSearchCV": lambda m: convert(m.best_estimator_),
    "HalvingRandomSearchCV": lambda m: convert(m.best_estimator_),
    "StandardScaler": _standard, "RobustScaler": _robust, "MinMaxScaler": _minmax, "MaxAbsScaler": _maxabs,
    "Normalizer": lambda t: {"op": "norm", "p": t.norm}, "Binarizer": lambda t: {"op": "above", "t": float(t.threshold)},
    "SimpleImputer": _imputer, "OneHotEncoder": _category_table, "OrdinalEncoder": _category_table,
    "TargetEncoder": _category_table, "FunctionTransformer": lambda t: _function(t.func),
    "PolynomialFeatures": _poly, "PowerTransformer": _power, "KBinsDiscretizer": _bins,
    "SelectorMixin": _selector, "CountVectorizer": _text, "TfidfVectorizer": _text, "TfidfTransformer": _tfidf_step,
    "PCA": _affine_by_probing, "TruncatedSVD": _affine_by_probing,
    "LinearRegression": _linear_regressor, "Ridge": _linear_regressor, "RidgeCV": _linear_regressor,
    "ElasticNet": _linear_regressor, "ElasticNetCV": _linear_regressor, "LassoCV": _linear_regressor,
    "Lars": _linear_regressor, "BayesianRidge": _linear_regressor, "ARDRegression": _linear_regressor,
    "HuberRegressor": _linear_regressor, "SGDRegressor": _linear_regressor, "LinearSVR": _linear_regressor,
    "TheilSenRegressor": _linear_regressor, "QuantileRegressor": _linear_regressor,
    "PoissonRegressor": _linear_regressor, "GammaRegressor": _linear_regressor, "TweedieRegressor": _linear_regressor,
    "LogisticRegression": _logistic, "SGDClassifier": _linear_classifier, "RidgeClassifier": _linear_classifier,
    "RidgeClassifierCV": _linear_classifier, "Perceptron": _linear_classifier, "LinearSVC": _linear_classifier,
    "PassiveAggressiveClassifier": _linear_classifier, "LinearDiscriminantAnalysis": _lda,
    "MultinomialNB": _multinomial_nb, "ComplementNB": _complement_nb, "BernoulliNB": _bernoulli_nb,
    "GaussianNB": _gaussian_nb, "KMeans": _kmeans, "MiniBatchKMeans": _kmeans,
    "BaseDecisionTree": _decision_tree, "BaseForest": _forest, "BaseGradientBoosting": _gradient_boosting,
    "BaseHistGradientBoosting": _hist_gradient_boosting, "XGBModel": _xgboost, "LGBMModel": _lightgbm,
    "BaseLibSVM": _svm, "KNeighborsClassifier": _knn, "KNeighborsRegressor": _knn, "BaseMultilayerPerceptron": _mlp,
    "DummyClassifier": _dummy, "DummyRegressor": _dummy, "BaseBagging": _bagging, "_BaseVoting": _voting,
    "_BaseStacking": _stacking, "AdaBoostClassifier": _adaboost, "AdaBoostRegressor": _adaboost,
    "OneVsRestClassifier": _one_vs_rest, "CalibratedClassifierCV": _calibrated,
    "TransformedTargetRegressor": _target_transform,
}
