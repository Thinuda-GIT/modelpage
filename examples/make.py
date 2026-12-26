"""Make the example pages: python examples/make.py

The flats and the messages are made up. The wine data is real and comes with scikit-learn.
"""
import pathlib

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_wine
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from modelpage import make_page

HERE = pathlib.Path(__file__).parent
r = np.random.default_rng(4)

# 1. Prices: a table with numbers, choices and gaps
n = 1500
flats = pd.DataFrame({
    "area_m2": r.normal(78, 24, n).clip(18).round(), "rooms": r.integers(1, 6, n), "floor": r.integers(0, 12, n),
    "place": r.choice(["Old town", "Centre", "Harbour", "Suburb"], n, p=[0.15, 0.3, 0.15, 0.4]),
    "lift": r.random(n) < 0.5, "built": r.integers(1900, 2026, n).astype(float)})
price = (1900 * flats.area_m2 + 9000 * flats.rooms + flats.place.map(
    {"Old town": 85000, "Centre": 60000, "Harbour": 95000, "Suburb": 0})
    + np.where(flats.lift, 1500, -4000) * flats.floor + 260 * (flats.built - 1900) + 40000) * r.normal(1, 0.06, n)
flats.loc[r.random(n) < 0.12, "built"] = np.nan
X, X_test, y, y_test = train_test_split(flats, price, random_state=0)
steps = ColumnTransformer([("numbers", SimpleImputer(strategy="median"), ["area_m2", "rooms", "floor", "built"]),
                           ("choices", OneHotEncoder(), ["place", "lift"])])
model = make_pipeline(steps, GradientBoostingRegressor(random_state=0)).fit(X, y)
make_page(model, X, HERE / "flat.html", title="What is this flat worth?",
          about="An example with made-up flats. Change a value and watch the price move.", target="the price", unit="€{}",
          labels={"area_m2": "Floor area in m²", "built": "Year built"}, test=(X_test, y_test), color="#9a3412")

# 2. Classes: which of three wines is it?
wine = load_wine(as_frame=True)
X, X_test, y, y_test = train_test_split(wine.data[["alcohol", "malic_acid", "flavanoids", "color_intensity", "hue", "proline"]],
                                        wine.target, random_state=2, stratify=wine.target)
make_page(RandomForestClassifier(100, random_state=0).fit(X, y), X, HERE / "wine.html", title="Which wine is in the glass?",
          about="An example with real lab tests of 178 Italian wines.", answers={0: "Barolo", 1: "Grignolino", 2: "Barbera"},
          test=(X_test, y_test), color="#86198f")

# 3. Text: spam or not
who = ["mum", "Sam", "the team", "Priya", "Dr Lee", "the landlord", "Ana", "coach"]
when = ["at 6", "tomorrow", "on Friday", "after lunch", "tonight", "next week", "before class", "around noon"]
what = ["the notes", "your keys", "the report", "tickets", "dinner", "the bus", "a call", "the charger", "homework"]
fine = ["Can you send me {b} {c}?", "Running late, see you {c}", "{a} asked about {b}, can you reply?", "Don't forget {b} {c}",
        "Meeting with {a} moved, now {c}", "Thanks for {b}, that helped a lot", "Are you free {c}? {a} is coming",
        "I left {b} at home, sorry", "Is {b} ready? I need it {c}", "Call me {c}, it is about {b}"]
prize = ["€500 cash", "a free phone", "a gift card", "a holiday", "£1000", "free credit", "a new laptop", "bitcoin"]
spam = ["WINNER! You won {p}. Claim now", "Congratulations, {p} is waiting, click the link", "Urgent: your account is locked, verify now",
        "Get {p} today, limited offer!!", "FREE entry: text WIN to claim {p}", "Final notice: claim {p} before midnight",
        "You have been selected for {p}, reply YES", "Earn {p} from home, no experience needed", "Your parcel is held, pay the fee at this link",
        "Claim your {p} now, offer ends tonight"]
texts, labels = [], []
for _ in range(900):
    bad = r.random() < 0.45
    line = r.choice(spam if bad else fine)
    texts.append(line.format(a=r.choice(who), b=r.choice(what), c=r.choice(when), p=r.choice(prize)))
    labels.append("spam" if bad else "fine")
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression()).fit(texts, labels)
make_page(model, texts, HERE / "message.html", title="Is this message spam?", labels={"text": "Paste a message"},
          about="An example trained on made-up messages. It shows which words gave the message away.", target="this message", color="#1d4ed8")
