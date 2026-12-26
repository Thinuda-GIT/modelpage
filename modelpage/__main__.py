"""python -m modelpage model.joblib data.csv --target price"""
import argparse
import pathlib


def main():
    p = argparse.ArgumentParser(prog="python -m modelpage", description="Turn a saved scikit-learn model into one web page.")
    p.add_argument("model", help="a model saved with joblib or pickle. Only open files you trust")
    p.add_argument("data", help="a CSV file with the training inputs")
    p.add_argument("-o", "--out", default="model.html", help="the page to write (default: model.html)")
    p.add_argument("--target", help="the column the model predicts, if it is in the CSV file")
    p.add_argument("--test", help="a CSV file with rows the model has not seen, to say how often it is right")
    p.add_argument("--title")
    p.add_argument("--about", default="")
    p.add_argument("--unit", default="{}", help='how to write a number, for example "€{}"')
    a = p.parse_args()

    import joblib
    import pandas as pd

    from . import make_page
    test = None
    if a.test:
        if not a.target:
            p.error("--test needs --target, the column that holds the right answers")
        rows = pd.read_csv(a.test)
        test = rows.drop(columns=a.target), rows[a.target]
    X = pd.read_csv(a.data).drop(columns=[a.target] if a.target else [], errors="ignore")
    out = make_page(joblib.load(a.model), X, a.out, title=a.title, about=a.about, target=a.target, unit=a.unit, test=test)
    print(f"Wrote {out} ({pathlib.Path(out).stat().st_size / 1000:,.0f} KB). Open it in a browser.")


if __name__ == "__main__":
    main()
