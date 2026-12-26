# modelpage

Turn a trained scikit-learn model into one web page that anyone can open and use, even offline.

**[Try it](https://thinuda-git.github.io/modelpage/)**

![The code on the left, and the page it makes on the right](screenshot.png)

Most models never leave the notebook, because putting one online means writing a server, a form and paying for hosting. modelpage writes a single HTML file instead. Email it, put it on a USB stick or host it for free on GitHub Pages.

## Use it

```
pip install git+https://github.com/Thinuda-GIT/modelpage
```

```python
from modelpage import make_page

make_page(model, X, "model.html")
```

`model` is your trained model or pipeline. `X` is the table you trained it on.

The page has a form made from your columns. People change the values and see:

- the answer, and how sure the model is
- **why**: which values moved the answer, and by how much
- **what if**: a slider that shows where the answer changes
- a warning when a value is outside what the model has seen

## Make it nicer

```python
make_page(
    model, X, "loan.html",
    title="Will this loan be paid back?",
    about="A class project. Not for real decisions.",
    answers={0: "Paid back", 1: "Not paid back"},
    labels={"amt": "Loan amount in €"},
    options={"job": {"S": "Self-employed", "E": "Employee"}},
    help={"amt": "Without interest"},
    test=(X_test, y_test),
)
```

| Setting | What it does |
|---|---|
| `title`, `about` | The heading and the lines under it |
| `target` | What a number means, such as `"the price"` |
| `unit` | How to write a number, such as `"€{}"` or `"{} kg"` |
| `answers` | Nicer names for the classes |
| `labels`, `options`, `help` | Nicer names for columns and choices, and hints |
| `test` | Rows the model has not seen. The page then says how often it is right, and how often a lazy guess would be |
| `color` | The main color, such as `"#0f766e"` |

Saved your model already? Use the command line:

```
python -m modelpage model.joblib data.csv --target price --unit "€{}"
```

Only open model files you trust. Loading one can run code.

## What works

**Models:** linear and logistic regression, ridge, lasso, SGD, decision trees, random forests, extra trees, gradient boosting, histogram gradient boosting, AdaBoost, SVC and SVR, nearest neighbours, naive Bayes, LDA, MLP, k-means, voting, stacking, bagging, one-vs-rest, calibrated models, grid search, XGBoost and LightGBM.

**Steps before the model:** `Pipeline`, `ColumnTransformer`, `FeatureUnion`, scalers, `SimpleImputer`, `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`, PCA, feature selection, `PolynomialFeatures`, `PowerTransformer`, `KBinsDiscretizer`, `CountVectorizer`, `TfidfVectorizer`, and `FunctionTransformer` with NumPy functions.

**Not yet:** PyTorch, Keras, images, your own Python functions, and models that predict several things at once. You get a clear message instead of a page.

It is tested with scikit-learn 1.7 and 1.10.

## The same answers as Python

The tests train 203 models, run 68,859 predictions in both Python and JavaScript, and compare them. No class may differ. Probabilities and numbers may differ only by rounding, less than one part in ten million (XGBoost works in 32 bits, so it gets a little more room).

Each page also checks itself. It carries 25 made-up rows with the answers your model gave in Python. If a browser ever gets a different result, the page says so and refuses to answer.

## What is in the file

- The model, and the range, typical value and choices of each column.
- **No training rows.** Nearest-neighbour models and support vector machines are the exception, because they are made of training rows. You get a warning, so think before you share those.
- Nothing that can connect to the internet. What people type stays on their device.

A page is a guess by a model. It does not make a weak model good, and nobody should use it alone for health, money or legal decisions.

## Work on it

You need Python and Node.js.

```
pip install . pandas lightgbm xgboost
python -m unittest discover tests
python examples/make.py
```

`convert.py` describes a model as plain data, `engine.js` runs it, and `page.js` draws the page.

## License

[MIT](LICENSE)
