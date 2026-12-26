'use strict';
// Swap the code and the page it makes.
const CODE = {
  flat: `model = make_pipeline(
    steps, GradientBoostingRegressor())
model.fit(X, y)

make_page(model, X, "flat.html",
          title="What is this flat worth?",
          target="the price", unit="€{}",
          test=(X_test, y_test))`,
  wine: `model = RandomForestClassifier().fit(X, y)

make_page(model, X, "wine.html",
          title="Which wine is in the glass?",
          answers={0: "Barolo", 1: "Grignolino",
                   2: "Barbera"},
          test=(X_test, y_test))`,
  message: `model = make_pipeline(TfidfVectorizer(),
                      LogisticRegression())
model.fit(texts, labels)

make_page(model, texts, "message.html",
          title="Is this message spam?")`,
};
const $ = id => document.getElementById(id);
function show(kind) {
  $('code').replaceChildren(...CODE[kind].split(/("[^"]*"|make_page)/).map(s => {
    if (!/^("|make_page$)/.test(s)) return s;
    return Object.assign(document.createElement(s[0] === '"' ? 'i' : 'b'), { textContent: s });
  }));
  $('open').href = `examples/${kind}.html`;
  if (!$('page').src.endsWith(`${kind}.html`)) $('page').src = `examples/${kind}.html`;
}
$('kinds').addEventListener('change', e => show(e.target.value));
show(document.querySelector('#kinds input:checked').value);
