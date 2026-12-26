"""Every supported model must give the same answers in JavaScript as it does in Python."""
import json
import math
import pathlib
import subprocess
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn import datasets
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor, ExtraTreesClassifier,
    ExtraTreesRegressor, GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor, StackingClassifier,
    StackingRegressor, VotingClassifier, VotingRegressor)
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    BayesianRidge, ElasticNet, GammaRegressor, HuberRegressor, Lasso, LinearRegression, LogisticRegression, Perceptron,
    PoissonRegressor, Ridge, RidgeClassifier, SGDClassifier, SGDRegressor)
from sklearn.model_selection import GridSearchCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import (
    Binarizer, FunctionTransformer, KBinsDiscretizer, MaxAbsScaler, MinMaxScaler, Normalizer, OneHotEncoder,
    OrdinalEncoder, PolynomialFeatures, PowerTransformer, RobustScaler, StandardScaler, TargetEncoder)
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from modelpage.convert import NotSupported, convert

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    from xgboost import XGBClassifier, XGBRegressor
    boosters = True
except ImportError:
    boosters = False

ENGINE = pathlib.Path(__file__).parents[1] / "modelpage" / "engine.js"
RNG = np.random.default_rng(7)

iris = datasets.load_iris(return_X_y=True)
wine = datasets.load_wine(return_X_y=True)
cancer = datasets.load_breast_cancer(return_X_y=True)
sugar = datasets.load_diabetes(return_X_y=True, scaled=False)
SETS = {"iris (3 classes)": iris, "wine (3 classes)": wine, "cancer (2 classes)": cancer}


def made_up_flats(n=600):
    """Mixed columns, missing values and categories, like most real spreadsheets."""
    r = np.random.default_rng(3)
    X = pd.DataFrame({
        "area": r.normal(80, 25, n).round(1).clip(20), "rooms": r.integers(1, 7, n),
        "town": r.choice(["Galle", "Kandy", "Oslo", "São Paulo"], n), "lift": r.random(n) < 0.4,
        "heating": r.choice(["gas", "electric", None], n), "age": r.integers(0, 90, n).astype(float)})
    X.loc[r.random(n) < 0.1, "age"] = np.nan
    if tuple(map(int, sklearn.__version__.split(".")[:2])) < (1, 8):  # does not know the text columns of pandas 3
        X = X.astype({"town": object, "heating": object})
    y = 900 * X.area + 7000 * X.rooms + X.town.map({"Galle": 0, "Kandy": 9000, "Oslo": 90000, "São Paulo": 30000}) \
        + 8000 * X.lift - 200 * X.age.fillna(40) + r.normal(0, 8000, n) + 20000
    return X, y


FLATS, PRICE = made_up_flats()
DEAR = np.where(PRICE > PRICE.median(), "dear", "cheap")
NUM, CAT = ["area", "rooms", "age"], ["town", "lift", "heating"]
TEXTS = ["Free prize!! Claim your £100 now", "are we still on for lunch at 12", "URGENT call this number to win",
         "ok see you at the station", "winner winner claim the cash prize", "Can you send me the lecture notes",
         "free entry, text WIN to 80086", "I'll be home by 7, don't wait", "Größe prüfen: ein Café in Zürich",
         "ආයුබෝවන් mokada karanne", "cash cash cash call now", "running late, start without me"] * 4
SPAM = np.array([1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0] * 4)
NEW_TEXTS = TEXTS[:12] + ["", "a I", "FREE free fReE lunch notes", "claim_it x2 100 €", "ÉCOLE école", "win\n\ncash  now"]


def prep(cat=None, num=None):
    return ColumnTransformer([
        ("n", num or make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
        ("c", cat or make_pipeline(SimpleImputer(strategy="constant", fill_value="?"),
                                   OneHotEncoder(handle_unknown="ignore")), CAT)])


def cases():
    many = {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression()),
        "sgd log": lambda: make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=0)),
        "sgd hinge": lambda: make_pipeline(StandardScaler(), SGDClassifier(random_state=0)),
        "ridge class": lambda: RidgeClassifier(), "perceptron": lambda: Perceptron(random_state=0),
        "linear svc": lambda: make_pipeline(MinMaxScaler(), LinearSVC()),
        "lda": lambda: LinearDiscriminantAnalysis(), "gaussian nb": lambda: GaussianNB(),
        "multinomial nb": lambda: MultinomialNB(), "complement nb": lambda: ComplementNB(),
        "bernoulli nb": lambda: BernoulliNB(binarize=2.5),
        "tree": lambda: DecisionTreeClassifier(random_state=0),
        "forest": lambda: RandomForestClassifier(30, random_state=0),
        "extra trees": lambda: ExtraTreesClassifier(20, max_leaf_nodes=9, random_state=0),
        "gradient boosting": lambda: GradientBoostingClassifier(n_estimators=20, random_state=0),
        "hist boosting": lambda: HistGradientBoostingClassifier(max_iter=20, random_state=0),
        "adaboost": lambda: AdaBoostClassifier(n_estimators=12, random_state=0),
        "bagging": lambda: BaggingClassifier(n_estimators=8, max_features=0.6, random_state=0),
        "bagged svc": lambda: BaggingClassifier(LinearSVC(), n_estimators=5, random_state=0),
        "voting soft": lambda: VotingClassifier([("a", GaussianNB()), ("b", DecisionTreeClassifier(max_depth=3))],
                                                voting="soft", weights=[2, 1]),
        "voting hard": lambda: VotingClassifier([("a", GaussianNB()), ("b", DecisionTreeClassifier(max_depth=3)),
                                                 ("c", RidgeClassifier())]),
        "stacking": lambda: StackingClassifier([("a", GaussianNB()), ("b", RidgeClassifier())], passthrough=True,
                                               final_estimator=LogisticRegression(max_iter=3000)),
        "svc rbf": lambda: make_pipeline(StandardScaler(), SVC()), "svc poly": lambda: SVC(kernel="poly", degree=2),
        "svc linear": lambda: make_pipeline(StandardScaler(), SVC(kernel="linear")),
        "svc sigmoid": lambda: make_pipeline(StandardScaler(), SVC(kernel="sigmoid")),
        "knn": lambda: KNeighborsClassifier(), "knn far": lambda: KNeighborsClassifier(7, weights="distance", p=1),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(8, 5), max_iter=200, random_state=0)),
        "mlp tanh": lambda: make_pipeline(RobustScaler(), MLPClassifier(hidden_layer_sizes=(6,), activation="tanh", max_iter=200, random_state=0)),
        "one vs rest": lambda: OneVsRestClassifier(LogisticRegression(max_iter=3000)),
        "calibrated tree": lambda: CalibratedClassifierCV(DecisionTreeClassifier(max_depth=3, random_state=0)),
        "calibrated isotonic": lambda: CalibratedClassifierCV(GradientBoostingClassifier(n_estimators=8, random_state=0), method="isotonic"),
        "calibrated linear": lambda: CalibratedClassifierCV(make_pipeline(StandardScaler(), LinearSVC())),
        "pca": lambda: make_pipeline(StandardScaler(), PCA(3), LogisticRegression()),
        "svd": lambda: make_pipeline(MaxAbsScaler(), TruncatedSVD(3), LogisticRegression()),
        "select": lambda: make_pipeline(VarianceThreshold(0.01), SelectKBest(k=3), GaussianNB()),
        "polynomial": lambda: make_pipeline(MinMaxScaler(), PolynomialFeatures(2), LogisticRegression()),
        "union": lambda: make_pipeline(FeatureUnion([("p", PCA(2)), ("s", StandardScaler())]), LogisticRegression(max_iter=3000)),
        "normalizer": lambda: make_pipeline(Normalizer(), SVC()),
        "power": lambda: make_pipeline(PowerTransformer(), LogisticRegression()),
        "bins": lambda: make_pipeline(KBinsDiscretizer(4, encode="onehot-dense", quantile_method="averaged_inverted_cdf"), LogisticRegression()),
        "binarizer": lambda: make_pipeline(Binarizer(threshold=2), LogisticRegression()),
        "log step": lambda: make_pipeline(FunctionTransformer(np.log1p), LogisticRegression(max_iter=3000)),
        "grid search": lambda: GridSearchCV(DecisionTreeClassifier(random_state=0), {"max_depth": [2, 4]}, cv=3),
        "dummy": lambda: DummyClassifier(),
    }
    if boosters:
        many["xgboost"] = lambda: XGBClassifier(n_estimators=15, max_depth=3)
        many["lightgbm"] = lambda: LGBMClassifier(n_estimators=15, verbose=-1)
    for data, (X, y) in SETS.items():
        for name, make in many.items():
            yield f"{name}, {data}", make().fit(X, y), X
    X, y = sugar
    numbers = {
        "linear": LinearRegression(), "ridge": Ridge(), "lasso": Lasso(), "elastic": ElasticNet(), "bayes": BayesianRidge(),
        "huber": HuberRegressor(max_iter=1000), "sgd": make_pipeline(StandardScaler(), SGDRegressor(random_state=0)),
        "linear svr": make_pipeline(StandardScaler(), LinearSVR()), "poisson": make_pipeline(StandardScaler(), PoissonRegressor()),
        "gamma": make_pipeline(StandardScaler(), GammaRegressor()), "tree": DecisionTreeRegressor(random_state=0),
        "forest": RandomForestRegressor(20, random_state=0), "extra": ExtraTreesRegressor(20, random_state=0),
        "boosting": GradientBoostingRegressor(n_estimators=20, random_state=0),
        "boosting huber": GradientBoostingRegressor(loss="huber", n_estimators=20, random_state=0),
        "hist": HistGradientBoostingRegressor(max_iter=20), "hist poisson": HistGradientBoostingRegressor(loss="poisson", max_iter=20),
        "ada": AdaBoostRegressor(n_estimators=10, random_state=0), "bagging": BaggingRegressor(n_estimators=6, random_state=0),
        "voting": VotingRegressor([("a", Ridge()), ("b", DecisionTreeRegressor(max_depth=3))]),
        "stacking": StackingRegressor([("a", Ridge()), ("b", DecisionTreeRegressor(max_depth=3))]),
        "svr": make_pipeline(StandardScaler(), SVR(C=50)), "knn": KNeighborsRegressor(),
        "knn far": KNeighborsRegressor(9, weights="distance"),
        "mlp": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(10,), activation="logistic", max_iter=300, random_state=0)),
        "dummy": DummyRegressor(strategy="median"),
        "log target": TransformedTargetRegressor(Ridge(), func=np.log1p, inverse_func=np.expm1),
        "scaled target": TransformedTargetRegressor(Ridge(), transformer=StandardScaler()),
    }
    if boosters:
        numbers |= {
            "xgboost": XGBRegressor(n_estimators=15, max_depth=3),
            "xgboost poisson": XGBRegressor(n_estimators=15, objective="count:poisson"),
            "lightgbm": LGBMRegressor(n_estimators=15, verbose=-1),
            "lightgbm gamma": LGBMRegressor(n_estimators=15, objective="gamma", verbose=-1)}
    for name, m in numbers.items():
        yield f"{name}, number", m.fit(X, y), X
    yield "k-means, groups", KMeans(4, n_init=3, random_state=0).fit(iris[0]), iris[0]
    tables = {
        "one-hot": prep(), "one-hot drop": prep(make_pipeline(SimpleImputer(strategy="constant", fill_value="?"), OneHotEncoder(drop="first"))),
        "one-hot rare": prep(OneHotEncoder(min_frequency=0.3, handle_unknown="infrequent_if_exist")),
        "one-hot missing": prep(OneHotEncoder(handle_unknown="ignore")),
        "ordinal": prep(OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)),
        "imputer flags": prep(num=SimpleImputer(add_indicator=True)),
    }
    for name, t in tables.items():
        yield f"{name}, mixed", make_pipeline(t, LogisticRegression(max_iter=5000)).fit(FLATS, DEAR), FLATS
        yield f"{name}, mixed number", make_pipeline(t, GradientBoostingRegressor(n_estimators=25, random_state=0)).fit(FLATS, PRICE), FLATS
    yield "target encoder", make_pipeline(prep(TargetEncoder(random_state=0)), Ridge()).fit(FLATS, PRICE), FLATS
    holes = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT)], remainder="passthrough")
    yield "hist with holes", make_pipeline(holes, HistGradientBoostingRegressor(max_iter=30)).fit(FLATS, PRICE), FLATS
    yield "forest with holes", make_pipeline(holes, RandomForestRegressor(12, random_state=0)).fit(FLATS, PRICE), FLATS
    if boosters:
        yield "xgboost with holes", make_pipeline(holes, XGBRegressor(n_estimators=20)).fit(FLATS, PRICE), FLATS
        yield "lightgbm with holes", make_pipeline(holes, LGBMClassifier(n_estimators=20, verbose=-1)).fit(FLATS, DEAR), FLATS
    words = {
        "tf-idf": TfidfVectorizer(), "counts": CountVectorizer(ngram_range=(1, 2), binary=True), "stop words": TfidfVectorizer(stop_words="english"),
        "letters": TfidfVectorizer(analyzer="char", ngram_range=(1, 3)), "letters in words": TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
        "accents": TfidfVectorizer(strip_accents="unicode", norm="l1"), "two steps": make_pipeline(CountVectorizer(), TfidfTransformer()),
    }
    for name, v in words.items():
        yield f"text {name}", make_pipeline(v, LogisticRegression()).fit(TEXTS, SPAM), NEW_TEXTS
    yield "text naive bayes", make_pipeline(CountVectorizer(), MultinomialNB()).fit(TEXTS, SPAM), NEW_TEXTS
    mixed = pd.DataFrame({"note": TEXTS, "size": np.arange(len(TEXTS)) % 7})
    t = ColumnTransformer([("w", TfidfVectorizer(), "note"), ("n", StandardScaler(), ["size"])])
    yield "text and number", make_pipeline(t, LogisticRegression()).fit(mixed, SPAM), mixed


def plain(rows):
    if isinstance(rows, list):
        return [[t] for t in rows]
    rows = rows.astype(object).values.tolist() if hasattr(rows, "astype") and hasattr(rows, "columns") else rows.tolist()
    return [[None if v is None or v != v else v for v in r] for r in rows]


def stretched(X):
    """The rows themselves, and new rows a little outside what the model saw."""
    if not isinstance(X, np.ndarray):
        return X
    extra = np.abs(X[RNG.integers(0, len(X), 150)] * RNG.normal(1, 0.25, (150, X.shape[1])))
    return np.vstack([X[:: max(1, len(X) // 150)], extra])


class SameAnswers(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore")

    def test_every_model(self):
        jobs, truth = [], []
        for name, m, X in cases():
            rows = stretched(X)
            jobs.append({"node": convert(m), "rows": plain(rows)})
            out = jobs[-1]["node"]["out"]
            truth.append((name, m, rows, out))
        script = ("const E=require(process.argv[1]),fs=require('fs');const j=JSON.parse(fs.readFileSync(process.argv[2]));"
                  "fs.writeFileSync(process.argv[3],JSON.stringify(j.map(c=>c.rows.map(r=>E.run(c.node,r)))))")
        with tempfile.TemporaryDirectory() as d:
            a, b = pathlib.Path(d, "in.json"), pathlib.Path(d, "out.json")
            a.write_text(json.dumps(jobs, allow_nan=False), encoding="utf-8")
            subprocess.run(["node", "-e", script, str(ENGINE), str(a), str(b)], check=True)
            results = json.loads(b.read_text(encoding="utf-8"))
        checked = 0
        for (name, m, rows, out), got in zip(truth, results):
            with self.subTest(model=name):
                got = np.array(got, dtype=float)
                if name.startswith("knn"):  # when two rows are equally near, either one is a right answer
                    last = m.kneighbors(rows, m.n_neighbors + 1)[0][:, -2:]
                    keep = ~np.isclose(last[:, 0], last[:, 1])
                    rows, got = rows[keep], got[keep]
                self.assertFalse(np.isnan(got).any(), "gave no answer")
                loose = "xgboost" in name
                if out == "num":
                    want = np.ravel(m.predict(rows))
                    np.testing.assert_allclose(got[:, 0], want, rtol=2e-5 if loose else 1e-8)
                else:
                    if out == "proba":
                        want = m.predict_proba(rows) if hasattr(m, "predict_proba") else None
                        if want is not None:
                            np.testing.assert_allclose(got, want, atol=1e-5 if loose else 1e-8)
                    labels = getattr(m, "classes_", np.arange(got.shape[1]))[got.argmax(axis=1)]
                    self.assertEqual((labels != m.predict(rows)).sum(), 0, "different class")
                checked += len(got)
        print(f"{len(truth)} models, {checked} predictions compared")

    def test_refuses_what_it_cannot_do(self):
        X, y = iris
        for m in [SVC(kernel=lambda a, b: a @ b.T), DummyClassifier(strategy="uniform"),
                  make_pipeline(FunctionTransformer(lambda a: a + 1), LogisticRegression())]:
            with self.assertRaises(NotSupported):
                convert(m.fit(X, y))
        with self.assertRaises(NotSupported):
            convert(make_pipeline(TfidfVectorizer(tokenizer=str.split), LogisticRegression()).fit(TEXTS, SPAM))


if __name__ == "__main__":
    unittest.main(warnings="ignore")
