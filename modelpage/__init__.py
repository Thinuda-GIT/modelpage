"""Turn a trained scikit-learn model into one web page that anyone can open and use, even offline."""
import base64
import collections
import datetime
import gzip
import hashlib
import html
import json
import pathlib
import re
import warnings

import numpy as np

from .convert import NotSupported, _plain, convert

__version__ = "1.0.0"
__all__ = ["make_page", "NotSupported"]

HERE = pathlib.Path(__file__).parent
NAMES = {"LogisticRegression": "Logistic regression", "SVC": "Support vector machine", "SVR": "Support vector machine",
         "LinearSVC": "Linear support vector machine", "KNeighborsClassifier": "Nearest neighbours",
         "KNeighborsRegressor": "Nearest neighbours", "MLPClassifier": "Neural network", "MLPRegressor": "Neural network",
         "GaussianNB": "Naive Bayes", "MultinomialNB": "Naive Bayes", "BernoulliNB": "Naive Bayes",
         "ComplementNB": "Naive Bayes", "XGBClassifier": "XGBoost", "XGBRegressor": "XGBoost",
         "LGBMClassifier": "LightGBM", "LGBMRegressor": "LightGBM", "KMeans": "K-means groups",
         "SGDClassifier": "Linear model", "SGDRegressor": "Linear model"}


def make_page(model, X, path="model.html", *, title=None, about="", target=None, labels=None, options=None, help=None,
              answers=None, unit="{}", test=None, color="#0f766e"):
    """Write a web page that gives the same answers as `model`.

    model    a fitted scikit-learn model or pipeline (XGBoost and LightGBM work too)
    X        the training inputs, as a DataFrame, an array or a list of texts. Only the range and the typical value
             of each column go into the page, never the rows. Nearest-neighbour models and support vector machines
             are the exception: they are made of training rows, and you get a warning.
    path     where to write the page
    title    the heading, for example "What is my flat worth?"
    about    one or two sentences under the heading
    target   what the model predicts, for example "price"
    labels   nicer names for columns, {"sqm": "Floor area in m²"}
    options  nicer names for choices, {"port": {"S": "Southampton"}}
    help     a short hint under a field, {"bmi": "Weight in kg divided by height in metres, squared"}
    answers  nicer names for the classes, {0: "Safe", 1: "Fraud"}
    unit     how to write a number, "€{}" or "{} kg"
    test     (X_test, y_test), rows the model has not seen. The page then says how often it is right.
    """
    node = convert(model)
    table = _Table(model, X, node)
    kind = {"proba": "class", "score": "class", "num": "number"}[node["out"]]
    classes = [_plain(c) for c in getattr(model, "classes_", [])]
    if kind == "class" and not classes:  # k-means and other groupings
        classes = [f"Group {i + 1}" for i in range(len(convert(model)["c"] if node["op"] == "quad" else _last(node)["c"]))]
    names = {str(k): v for k, v in (answers or {}).items()}
    plain = {"0": "no", "1": "yes", "False": "no", "True": "yes"} if {str(c) for c in classes} in (
        {"0", "1"}, {"False", "True"}) else {}
    shown = [str(names.get(str(c), plain.get(str(c), c))) for c in classes]

    inputs = [table.describe(j, labels or {}, options or {}, help or {}) for j in range(len(table.names))]
    probes = table.probes(24)
    expect = _answers(model, node, table.frame(probes))
    spread = np.ptp([e[0] for e in expect]) if kind == "number" else 1
    page = {
        "title": title or f"Predict {target or 'the answer'}", "target": target or "the answer", "kind": kind,
        "sure": node["out"] == "proba", "classes": shown, "unit": unit if "{}" in unit else "{} " + unit,
        "decimals": int(2 - np.floor(np.log10(spread))) if spread > 0 else 2,  # three useful digits
        "inputs": inputs, "model": node, "probes": probes, "expect": expect,
        "close": 1e-4 if '"lt": 1' in json.dumps(node) else 1e-6,
        "facts": [f"{_algorithm(model)}, trained on {len(table):,} rows."]
        + ([_test_sentence(model, node, *test, classes, shown, unit)] if test is not None else []),
        "made": f"{datetime.date.today():%d %B %Y}".lstrip("0"),
    }
    if '"op": "knn"' in json.dumps(node) or '"op": "svm"' in json.dumps(node):
        warnings.warn("This kind of model is made of training rows, so the page contains them. "
                      "Do not share it if the rows are private.", stacklevel=2)
    path = pathlib.Path(path)
    path.write_text(_render(page, about, color), encoding="utf-8", newline="\n")
    size = path.stat().st_size / 1e6
    if size > 8:
        warnings.warn(f"The page is {size:.0f} MB. Fewer or smaller trees would make it open faster.", stacklevel=2)
    return path


def _last(node):
    return _last(node["steps"][-1]) if node["op"] == "pipe" else node


def _algorithm(model):
    while hasattr(model, "best_estimator_") or hasattr(model, "steps") or hasattr(model, "regressor_"):
        model = getattr(model, "best_estimator_", None) or getattr(model, "regressor_", None) or model.steps[-1][1]
    name = type(model).__name__
    words = re.sub(r"(Classifier|Regressor)$", "", name)
    return NAMES.get(name) or re.sub(r"(?<=[a-z])(?=[A-Z])", " ", words).capitalize()


def _answers(model, node, frame):
    """What the original model says, for the page to check itself against."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if node["out"] == "proba" and hasattr(model, "predict_proba"):
            return np.asarray(model.predict_proba(frame), dtype=float).tolist()
        got = np.ravel(model.predict(frame))
    if node["out"] == "num":
        return [[float(v)] for v in got]
    order = list(getattr(model, "classes_", range(int(max(got)) + 1)))
    return [[order.index(v)] for v in got]


def _test_sentence(model, node, X, y, classes, shown, unit):
    y = np.ravel(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = np.ravel(model.predict(X))
    n = len(y)
    if node["out"] == "num":
        off, lazy = np.abs(got - y).mean(), np.abs(np.median(y) - y).mean()
        show = lambda v: (unit if "{}" in unit else "{} " + unit).format(f"{v:,.{0 if v >= 10 else 2}f}")
        return (f"On {n:,} rows it had never seen, it was off by {show(off)} on average. "
                f"Giving the middle value every time would be off by {show(lazy)}.")
    values, counts = np.unique(y, return_counts=True)
    right, lazy = int((got == y).sum()), int(counts.max())
    top = shown[classes.index(_plain(values[counts.argmax()]))]
    return (f"On {n:,} rows it had never seen, it was right {right:,} times ({right / n:.0%}). "
            f"Always answering “{top}” would be right {lazy:,} times ({lazy / n:.0%}).")


class _Table:
    """What the page needs to know about the columns of X, and rows made up from it."""

    def __init__(self, model, X, node):
        self.pandas = hasattr(X, "columns")
        if self.pandas:
            want = getattr(model, "feature_names_in_", None)
            if want is not None:
                gone = [c for c in want if c not in X.columns]
                if gone:
                    raise ValueError(f"X has no column {', '.join(map(repr, gone))}, which the model needs.")
                X = X[list(want)]
            self.names = [str(c) for c in X.columns]
            self.cols = [X.iloc[:, j] for j in range(X.shape[1])]
        else:
            if not (isinstance(X, np.ndarray) and X.dtype.kind in "fiub"):
                X = np.asarray(X.tolist() if hasattr(X, "tolist") else X, dtype=object)
            if X.ndim == 1:
                if not len(X) or not isinstance(X[0], str):
                    raise ValueError("X must be a table (rows and columns) or a list of texts.")
                self.names, self.cols = ["text"], [X]
            else:
                self.names = [f"Input {j + 1}" for j in range(X.shape[1])]
                self.cols = [_column(X[:, j]) for j in range(X.shape[1])]
        self.X, self.model, self.flat = X, model, not self.pandas and np.ndim(X) == 1
        self.fills_gaps = '"op": "impute"' in json.dumps(node)
        texts, keys, used = {}, {}, set()
        _trace(node, list(range(len(self.names))), texts, keys, used)
        self.texts, self.kinds, self.keys = texts, [], keys
        for j, c in enumerate(self.cols):
            kind = str(getattr(c, "dtype", ""))
            if j not in used:
                self.kinds.append("unused")
                continue
            if "datetime" in kind or "timedelta" in kind:
                raise NotSupported(f"Column {self.names[j]!r} holds dates. Turn it into numbers first, such as days.")
            yes_no = kind in ("bool", "boolean")
            self.kinds.append("text" if j in texts else "choice" if j in keys or yes_no else "number")
        self.values, self.typical, self.gaps = zip(*(self._read(j) for j in range(len(self.names))))
        # how this table writes a missing value: older pandas tables use NaN between words, some people use None
        self.marks = [next((v for v in self.cols[j] if _plain(v) is None), np.nan) if self.gaps[j] and k == "choice" else np.nan
                      for j, k in enumerate(self.kinds)]
        self.blank = [self._may_be_blank(j) for j in range(len(self.names))]

    def __len__(self):
        return len(self.X)

    def _read(self, j):
        """Everything the page needs from one column: (its values, the typical one, whether some are missing)."""
        if self.kinds[j] in ("text", "unused"):
            return [], "" if self.kinds[j] == "text" else None, False
        if self.kinds[j] == "number":
            c = self.cols[j]
            try:
                v = c.to_numpy(dtype=float, na_value=np.nan) if self.pandas else np.asarray(c, dtype=float)
            except (TypeError, ValueError):
                raise ValueError(f"Column {self.names[j]!r} is not numbers, but the model uses it as numbers.") from None
            known = v[~np.isnan(v)]
            if not len(known):
                raise ValueError(f"Column {self.names[j]!r} is empty.")
            return known, float(np.round(np.median(known), _decimals(known))), len(known) < len(v)
        count = collections.Counter(self.cols[j].tolist())
        seen, missing = collections.Counter(), False
        for v, n in count.items():
            v = _plain(v)
            missing |= v is None
            if v is not None and (j not in self.keys or v in self.keys[j]):
                seen[v] += n
        return sorted(seen, key=lambda v: (isinstance(v, str), v)), seen.most_common(1)[0][0], missing

    def _may_be_blank(self, j):
        """Allow an empty field only where the model learned from gaps or has a step that fills them."""
        if self.kinds[j] in ("text", "unused") or not (self.gaps[j] or self.fills_gaps):
            return False
        row = list(self.typical)
        row[j] = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got = self.model.predict(self.frame([row]))
            return not (np.asarray(got).dtype.kind == "f" and np.isnan(got).any())
        except Exception:
            return False

    def frame(self, rows):
        if self.flat:
            return [r[0] for r in rows]
        if not self.pandas:
            numbers = all(k == "number" for k in self.kinds)
            return np.array([[self.marks[j] if v is None else v for j, v in enumerate(r)] for r in rows],
                            dtype=float if numbers else object)
        import pandas as pd
        out = {}
        for j, c in enumerate(self.X.columns):
            values = [r[j] for r in rows]
            if self.kinds[j] == "unused":
                s = pd.Series([self.X[c].iloc[0]] * len(rows), dtype=self.X[c].dtype)
            elif self.kinds[j] == "number":
                s = pd.Series(values, dtype="float64")
            elif None in values and self.X[c].dtype in (object, bool):  # as bool, an unknown value would quietly become False
                s = pd.Series([self.marks[j] if v is None else v for v in values], dtype=object)
            else:
                s = pd.Series(values, dtype=self.X[c].dtype)
            out[c] = s
        return pd.DataFrame(out)

    def probes(self, n):
        """Made-up rows. Numbers fall anywhere in the range, so no real row can be recognised."""
        r = np.random.default_rng(0)
        rows = [list(self.typical)]
        for _ in range(n):
            row = []
            for j, kind in enumerate(self.kinds):
                if kind == "text":
                    words = self.texts[j]
                    row.append(" ".join(words[i] for i in r.integers(0, len(words), 8)) + " zq")
                elif kind == "unused" or self.blank[j] and r.random() < 0.08:
                    row.append(None)
                elif kind == "choice":
                    row.append(self.values[j][r.integers(len(self.values[j]))])
                else:
                    row.append(float(r.uniform(self.values[j].min(), self.values[j].max())))
            rows.append(row)
        return rows

    def describe(self, j, labels, options, help):
        name, kind = self.names[j], self.kinds[j]
        d = {"label": labels.get(name) or name.replace("_", " ").strip().capitalize(), "kind": kind,
             "typical": self.typical[j], "blank": self.blank[j], "help": help.get(name, "")}
        if kind == "choice":
            nice = {str(k): v for k, v in options.get(name, {}).items()}
            yes = {"True": "yes", "False": "no"}
            d["choices"] = [[c, str(nice.get(str(c), yes.get(str(c), c)))] for c in self.values[j]]
        elif kind == "number":
            v = self.values[j]
            d.update(min=float(v.min()), max=float(v.max()), decimals=_decimals(v))
        return d


def _column(c):
    """Numbers as numbers. Words stay as they are, because a gap between them would become the word "nan"."""
    plain = c if c.dtype != object else np.asarray(c.tolist())
    return c if plain.dtype.kind in "OUS" else plain


def _decimals(v):
    return next((d for d in range(7) if np.allclose(v, np.round(v, d), rtol=0, atol=10.0 ** -(d + 4))), 6)


def _trace(node, cols, texts, keys, used):
    """Follow each column through the first steps: which are used, which hold text, which hold choices."""
    op = node["op"]
    again = lambda n, c: _trace(n, c, texts, keys, used)
    if op == "columns":
        for p in node["parts"]:
            sub = [cols[i] for i in p["cols"]] if "cols" in p else cols
            if p["do"]:
                again(p["do"], sub)
            else:
                used.update(sub)
    elif op == "pipe" and node["steps"]:
        for s in node["steps"]:
            again(s, cols)
            if s["op"] != "impute":
                break
            cols = [cols[i] for i in s["keep"]] + [None] * len(s["flags"])
    elif op in ("stack", "average", "vote", "ada", "ovr", "calibrated") and not node.get("cols"):
        for p in node["parts"]:
            again(p.get("do", p), cols)
        if node.get("pass"):
            used.update(cols)
    else:
        used.update(cols)
        if op == "table":
            keys.update({j: c["keys"] for c, j in zip(node["cols"], cols) if j is not None})
        elif op == "text":
            texts[cols[0]] = node["words"]


def _render(page, about, color):
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise ValueError("color must look like #0f766e")
    read = lambda f: (HERE / f).read_text(encoding="utf-8")
    css = read("page.css").replace("#0f766e", color.lower())
    js = read("engine.js") + read("page.js")
    sha = lambda s: "'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() + "'"
    data = base64.b64encode(gzip.compress(json.dumps(page, allow_nan=False, ensure_ascii=False).encode(), mtime=0)).decode()
    parts = {
        "csp": f"default-src 'none'; img-src data:; style-src {sha(css)}; script-src {sha(js)}; base-uri 'none'; form-action 'none'",
        "title": html.escape(page["title"]), "about": html.escape(about), "color": color.lower().replace("#", "%23"),
        "css": css, "js": js, "data": data}
    return re.sub(r"\{\{(\w+)\}\}", lambda m: parts[m[1]], read("page.html"))
