# Part D - GUI

Streamlit app that loads the saved models from Parts A and C and makes predictions.

## Install

```bash
pip install -r gui/requirements.txt
```

## Run

From the repository root:

```bash
streamlit run gui/app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

## Tabs

| Tab | Part | Input | Output |
|---|---|---|---|
| Numerical | A | age, sex, bmi, children, smoker, region | predicted annual charge from Linear Regression and KNN (k=5) |
| Images | B | a flower photo (5 classes) | daisy / dandelion / rose / sunflower / tulip from Logistic Regression, KNN and the ensemble, plus the K-Means cluster mapping |
| Text | C | an SMS message | ham / spam from Logistic Regression and Linear SVM |

## Notes

- The app only loads models; it never trains, tunes or fits anything.
- Part A: `sex` female=0 male=1, `smoker` no=0 yes=1, `region` one-hot into four
  columns, numeric columns scaled with `part_a_scaler.pkl` (transform only).
- Part C: input text is cleaned with the same steps used before training
  (lowercase, strip HTML, tokenize, keep alphabetic non-stopwords, Porter stem),
  because the models were trained on cleaned text.
- Linear SVM outputs a decision score, not a probability; positive means spam.
- Part B: images are resized to 224x224 and normalised to [0, 1], then turned into
  418 features (HSV-region histograms + LBP grid) exactly as in
  `part_b_image/feature_extraction.py`. K-Means uses the 1030-dimensional
  "All Features" vector and maps its cluster to a flower label.

## Acceptance values (for checking the app)

| Input | Expected |
|---|---|
| age 35, male, bmi 28.5, 2 children, smoker, southeast | Linear $29,506.50 / KNN $26,484.87 |
| "Congratulations! You won a free iPhone, click here to claim your prize now" | spam / spam |
| "hey are we still meeting for lunch tomorrow" | ham / ham |
| sunflower photo (`1008566138_6927679c8a.jpg`) | sunflower / sunflower / sunflower (ensemble 77.9%) |
