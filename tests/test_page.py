"""The page itself: what goes in, what stays out, and clear errors."""
import base64
import gzip
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelpage import NotSupported, make_page

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_same_answers import ENGINE, cases, iris  # noqa: E402


def data_in(path):
    text = pathlib.Path(path).read_text(encoding="utf-8")
    return text, json.loads(gzip.decompress(base64.b64decode(re.search(r'id="data">([^<]+)<', text)[1])))


class Page(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")
        self.dir = tempfile.TemporaryDirectory()
        self.out = pathlib.Path(self.dir.name, "page.html")

    def tearDown(self):
        self.dir.cleanup()

    def test_every_page_passes_its_own_check(self):
        """What a visitor's browser does first: run the made-up rows and compare with the original model."""
        pages = self.check((name, m, pd.Series(X) if isinstance(X, list) else X) for name, m, X in cases())
        print(f"{len(pages)} pages passed their own check")

    def test_gaps_between_words(self):
        """A missing word is NaN in most tables and None in some. The page must treat both like the model does."""
        r = np.random.default_rng(4)
        heating = r.choice(["gas", "electric", ""], 300)
        for gap in (np.nan, None):
            X = pd.DataFrame({"area": r.normal(80, 20, 300), "heating": pd.Series([w or gap for w in heating], dtype=object)})
            y = ((X.area > 80) | X.heating.isna()).astype(int)
            encoder = lambda: make_column_transformer((OneHotEncoder(handle_unknown="ignore"), ["heating"]), remainder="passthrough")
            fill = make_column_transformer((make_pipeline(SimpleImputer(missing_values=gap, strategy="most_frequent"), OneHotEncoder()), ["heating"]), remainder="passthrough")
            pages = self.check([(f"{gap} category", make_pipeline(encoder(), LogisticRegression(max_iter=5000)).fit(X, y), X),
                                (f"{gap} filled", make_pipeline(fill, LogisticRegression(max_iter=5000)).fit(X, y), X),
                                (f"{gap} array", make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression()).fit(X[["heating"]].to_numpy(), y), X[["heating"]].to_numpy())])
            for p in pages:
                self.assertTrue(any(row[-1] is None for row in p["probes"]), p["name"])

    def check(self, models):
        pages = []
        for name, m, X in models:
            make_page(m, X, self.out)
            d = data_in(self.out)[1]
            pages.append({k: d[k] for k in ("model", "probes", "expect", "close", "kind", "sure")} | {"name": name})
        box = pathlib.Path(self.dir.name, "pages.json")
        box.write_text(json.dumps(pages), encoding="utf-8")
        script = """
const E = require(process.argv[1]), bad = [];
for (const P of JSON.parse(require('fs').readFileSync(process.argv[2]))) {
  const near = (a, b) => Math.abs(a - b) <= P.close * Math.max(1, Math.abs(b));
  const ok = P.probes.every((x, i) => { const y = E.run(P.model, x), w = P.expect[i]; return P.kind === 'class' && !P.sure ? E.best(y) === w[0] : w.every((v, k) => near(y[k], v)); });
  if (!ok) bad.push(P.name);
}
console.log(JSON.stringify(bad));"""
        got = subprocess.run(["node", "-e", script, str(ENGINE), str(box)], capture_output=True, text=True)
        self.assertEqual(got.returncode, 0, got.stderr[:700])
        self.assertEqual(json.loads(got.stdout), [])
        return pages

    def test_keeps_the_rows_out(self):
        r = np.random.default_rng(1)
        X = pd.DataFrame({"salary": r.uniform(1e4, 9e4, 300).round(2), "age": r.integers(18, 90, 300)})
        make_page(RandomForestClassifier(5, random_state=0).fit(X, X.age > 40), X, self.out)
        page = data_in(self.out)[1]
        edges = {X.salary.min(), X.salary.max(), page["inputs"][0]["typical"]}
        self.assertEqual({p[0] for p in page["probes"]} & set(X.salary) - edges, set())
        with self.assertWarnsRegex(UserWarning, "made of training rows"):
            warnings.simplefilter("always")
            make_page(KNeighborsClassifier().fit(*iris), iris[0], self.out)

    def test_text_cannot_break_the_page(self):
        X = pd.DataFrame({"</script><b>": [1.0, 2, 3, 4]})
        make_page(LinearRegression().fit(X, [1, 2, 3, 5]), X, self.out, title="</title><script>alert(1)</script>", about='"><img src=x>')
        text = data_in(self.out)[0]
        self.assertNotIn("<script>alert", text)
        self.assertNotIn("<img", text)
        self.assertEqual(text.count("</script>"), 2)

    def test_says_how_good_the_model_is(self):
        X, y = pd.DataFrame(iris[0][50:], columns=list("abcd")), iris[1][50:] == 2
        m = LogisticRegression().fit(X[::2], y[::2])
        make_page(m, X[::2], self.out, test=(X[1::2], y[1::2]), answers={True: "virginica", False: "versicolor"})
        facts = data_in(self.out)[1]["facts"]
        right = int((m.predict(X[1::2]) == y[1::2]).sum())
        self.assertIn(f"On 50 rows it had never seen, it was right {right} times", facts[1])
        self.assertIn("Always answering “versicolor” would be right 25 times (50%)", facts[1])

    def test_columns_the_model_ignores(self):
        """Like the Titanic table: names and tickets are in X, but the model never reads them."""
        X = pd.DataFrame({"name": [f"Passenger {i}" for i in range(40)], "fare": np.arange(40.0) * 3 + 7, "sex": ["male", "female"] * 20,
                          "boarded": pd.date_range("1912-04-10", periods=40)})
        steps = make_column_transformer((StandardScaler(), make_column_selector(dtype_include=float)), (OneHotEncoder(), ["sex"]))
        make_page(make_pipeline(steps, LogisticRegression()).fit(X, X.sex == "male"), X, self.out, options={"sex": {"male": "Man"}})
        text, page = data_in(self.out)
        self.assertEqual([i["kind"] for i in page["inputs"]], ["unused", "number", "choice", "unused"])
        self.assertEqual(page["inputs"][2]["choices"], [["female", "female"], ["male", "Man"]])
        self.assertNotIn("Passenger", json.dumps(page))

    def test_clear_errors(self):
        X = pd.DataFrame({"a": [1.0, 2, 3], "b": [3.0, 1, 2]})
        m = LinearRegression().fit(X, [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "no column 'b'"):
            make_page(m, X[["a"]], self.out)
        make_page(m, X.assign(extra=0)[["extra", "b", "a"]], self.out)  # order and extra columns do not matter
        self.assertEqual([i["label"] for i in data_in(self.out)[1]["inputs"]], ["A", "B"])
        with self.assertRaisesRegex(NotSupported, "holds dates"):
            days = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=3)})
            m.feature_names_in_ = np.array(["day"], dtype=object)
            make_page(m, days, self.out)

    def test_command_line(self):
        d = pathlib.Path(self.dir.name)
        table = pd.DataFrame(iris[0], columns=["sl", "sw", "pl", "pw"]).assign(kind=np.array(["x", "y", "z"])[iris[1]])
        table.iloc[::2].to_csv(d / "train.csv", index=False)
        table.iloc[1::2].to_csv(d / "test.csv", index=False)
        joblib.dump(LogisticRegression(max_iter=2000).fit(table.iloc[::2, :4], table.kind[::2]), d / "m.joblib")
        run = subprocess.run([sys.executable, "-m", "modelpage", d / "m.joblib", d / "train.csv", "--target", "kind", "--test",
                              d / "test.csv", "-o", self.out], capture_output=True, text=True, cwd=ENGINE.parents[1])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("Wrote", run.stdout)
        self.assertEqual(data_in(self.out)[1]["classes"], ["x", "y", "z"])


if __name__ == "__main__":
    unittest.main(warnings="ignore")
