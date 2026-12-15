from pathlib import Path
import re
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
PART_A_DIR = REPO_ROOT / "part_a_numerical" / "models"
PART_C_DIR = REPO_ROOT / "part_c_text"
PART_B_DIR = REPO_ROOT / "part_b_image"

PART_A_FILES = {
    "linear": PART_A_DIR / "part_a_linear.pkl",
    "knn": PART_A_DIR / "part_a_knn.pkl",
    "scaler": PART_A_DIR / "part_a_scaler.pkl",
    "columns": PART_A_DIR / "part_a_columns.pkl",
    "num_cols": PART_A_DIR / "part_a_num_cols.pkl",
}
PART_C_FILES = {
    "logistic": PART_C_DIR / "logistic_regression_model.pkl",
    "svm": PART_C_DIR / "linear_svm_model.pkl",
}
PART_B_FILES = {
    "logistic": PART_B_DIR / "models" / "logistic_regression.pkl",
    "knn": PART_B_DIR / "models" / "knn.pkl",
    "ensemble": PART_B_DIR / "models" / "ensemble.pkl",
    # HOG PCA is part of the final 468-feature vector, so it is required.
    "hog_pca": PART_B_DIR / "models" / "hog_pca.pkl",
}
PART_B_KMEANS_FILES = {
    "kmeans": PART_B_DIR / "models" / "kmeans.pkl",
    "kmeans_scaler": PART_B_DIR / "models" / "kmeans_scaler.pkl",
    "cluster_to_label": PART_B_DIR / "models" / "cluster_to_label.pkl",
    "raw_pca": PART_B_DIR / "models" / "raw_pca.pkl",
    "hog_pca": PART_B_DIR / "models" / "hog_pca.pkl",
}

IMAGE_SIZE = (224, 224)
if str(PART_B_DIR) not in sys.path:
    sys.path.insert(0, str(PART_B_DIR))
try:
    import feature_extraction as fe
except Exception:
    fe = None

LABELS = {0: "ham (not spam)", 1: "spam"}
REGIONS = ["northeast", "northwest", "southeast", "southwest"]

st.set_page_config(page_title="ML Project GUI", page_icon="🤖", layout="wide")


@st.cache_resource(show_spinner=False)
def load_models(paths: tuple) -> dict:
    return {name: joblib.load(path) for name, path in paths}


def missing_files(paths: dict) -> list:
    return [p.name for p in paths.values() if not p.exists()]


def load_part_a() -> dict:
    models = load_models(tuple(PART_A_FILES.items()))
    return {
        "linear": models["linear"],
        "knn": models["knn"],
        "scaler": models["scaler"],
        "columns": models["columns"],
        "num_cols": models["num_cols"],
    }


def load_part_c() -> dict:
    return load_models(tuple(PART_C_FILES.items()))


def load_part_b() -> dict:
    return load_models(tuple(PART_B_FILES.items()))


def load_part_b_kmeans() -> dict:
    return load_models(tuple(PART_B_KMEANS_FILES.items()))


@st.cache_resource(show_spinner=False)
def download_nltk_data() -> bool:
    import nltk

    for package in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.download(package, quiet=True)
        except Exception:
            pass
    return True


def clean_text(text: str) -> str:
    """Lowercase, strip HTML, tokenize, keep alphabetic non-stopwords, stem."""
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem.porter import PorterStemmer

    download_nltk_data()
    stemmer = PorterStemmer()
    stop_words = set(stopwords.words("english"))

    text = re.sub(r"<.*?>", "", str(text).lower())
    tokens = [
        stemmer.stem(word)
        for word in nltk.word_tokenize(text)
        if word.isalpha() and word not in stop_words
    ]
    return " ".join(tokens)


def render_part_a() -> None:
    st.header("Part A - Medical insurance cost (regression)")
    st.caption(
        "Two models trained on the insurance dataset. Enter the details and press "
        "**Predict cost** to compare their estimates."
    )

    missing = missing_files(PART_A_FILES)
    if missing:
        st.error("Missing model files in `part_a_numerical/models/`: " + ", ".join(missing))
        return

    models = load_part_a()
    columns = models["columns"]
    num_cols = models["num_cols"]
    scaler = models["scaler"]

    with st.form("form_part_a"):
        col1, col2, col3 = st.columns(3)
        age = col1.number_input("Age (years)", min_value=18, max_value=100, value=30, step=1)
        sex = col2.selectbox("Sex", ["female", "male"])
        bmi = col3.number_input(
            "BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1, format="%.1f"
        )
        children = col1.number_input("Children", min_value=0, max_value=10, value=0, step=1)
        smoker = col2.selectbox("Smoker", ["no", "yes"])
        region = col3.selectbox("Region", REGIONS)

        submitted = st.form_submit_button("Predict cost", type="primary")

    if not submitted:
        st.info("Fill in the form and press **Predict cost**.")
        return

    row = {
        "age": age,
        "sex": 0 if sex == "female" else 1,
        "bmi": bmi,
        "children": children,
        "smoker": 0 if smoker == "no" else 1,
        "region_northeast": 0,
        "region_northwest": 0,
        "region_southeast": 0,
        "region_southwest": 0,
    }
    row[f"region_{region}"] = 1

    features = pd.DataFrame([row])[columns]
    features[num_cols] = scaler.transform(features[num_cols])

    linear_pred = float(models["linear"].predict(features)[0])
    knn_pred = float(models["knn"].predict(features)[0])

    st.subheader("Predicted annual charge")
    left, right = st.columns(2)
    left.metric("Linear Regression", f"${linear_pred:,.2f}")
    right.metric(f"KNN (k={models['knn'].n_neighbors})", f"${knn_pred:,.2f}")

    st.caption(
        "The two models usually disagree. Linear Regression assumes a straight-line "
        "relationship, while KNN averages the nearest training cases, so it reacts "
        "strongly to the smoker flag and BMI."
    )

    with st.expander("Show the input row given to the models"):
        st.dataframe(features, width="stretch")


def decode_image(raw: bytes):
    """Bytes -> RGB float32 image in [0, 1], resized like the Part B notebook."""
    import cv2

    array = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return image.astype(np.float32) / 255.0


def image_features(image: np.ndarray, hog_pca) -> np.ndarray:
    """468 features = HOG PCA (50) + joint HSV histogram (256) + 3x3 LBP grid (162).

    The order must match the Part B notebook:
    ["HOG PCA", "HSV Joint", "LBP Grid"].
    """
    return np.hstack(
        [
            hog_pca.transform(fe.extract_hog_features([image])),
            fe.hsv_joint([image]),
            fe.lbp_grid([image]),
        ]
    )


def kmeans_features(image: np.ndarray, models: dict) -> np.ndarray:
    """The 1030-dimensional 'All Features' vector used to train K-Means."""
    raw = image.reshape(1, -1).astype(np.float32)
    blocks = [
        models["raw_pca"].transform(raw),
        models["hog_pca"].transform(fe.extract_hog_features([image])),
        fe.extract_hsv_features([image]),
        fe.extract_lbp_features([image]),
        fe.hsv_joint([image]),
        fe.hsv_regions([image]),
        fe.lbp_grid([image]),
    ]
    return models["kmeans_scaler"].transform(np.hstack(blocks))


def render_part_b() -> None:
    st.header("Part B - Flower image classification")
    st.caption(
        "Five flower classes: daisy, dandelion, rose, sunflower, tulip. The upload is "
        "resized to 224x224, converted to HOG shape features (reduced with PCA), a joint "
        "HSV colour histogram and an LBP texture grid (468 features), then classified."
    )

    missing = missing_files(PART_B_FILES)
    if missing:
        st.error("Missing Part B model files in `part_b_image/models/`: " + ", ".join(missing))
        return
    if fe is None:
        st.error(
            "Part B needs `opencv-python` and `scikit-image`. Install them with "
            "`pip install -r gui/requirements.txt`."
        )
        return

    models = load_part_b()

    uploaded = st.file_uploader("Image file", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is None:
        st.info("Upload a flower photo to get a prediction.")
        return

    image = decode_image(uploaded.getvalue())
    if image is None:
        st.error("That file could not be read as an image. Try a JPG or PNG.")
        return

    left, right = st.columns([1, 2])
    with left:
        st.image(image, caption="Resized input (224x224)", width=260)
    with right:
        st.write("**Models compared**")
        st.write("- Logistic Regression (C=10)")
        st.write("- KNN (k=17, distance-weighted)")
        st.write("- Ensemble (soft voting, weights 2:1)")
        st.write("- K-Means (unsupervised)")

    if not st.button("Classify image", type="primary"):
        st.info("Press **Classify image** to run the models.")
        return

    with st.spinner("Extracting features and classifying... (the first run also loads the PCA models)"):
        features = image_features(image, models["hog_pca"])
        predictions = {
            "Logistic Regression": str(models["logistic"].predict(features)[0]),
            "KNN (k=17)": str(models["knn"].predict(features)[0]),
            "Ensemble": str(models["ensemble"].predict(features)[0]),
        }
        probabilities = models["ensemble"].predict_proba(features)[0]

        kmeans_result = None
        if not missing_files(PART_B_KMEANS_FILES):
            kmeans_models = load_part_b_kmeans()
            cluster = int(kmeans_models["kmeans"].predict(kmeans_features(image, kmeans_models))[0])
            mapped = str(kmeans_models["cluster_to_label"].get(cluster, "unknown"))
            kmeans_result = (cluster, mapped)

    st.subheader("Predictions")
    for column, (name, label) in zip(st.columns(3), predictions.items()):
        with column:
            st.metric(name, label.capitalize())

    best = int(np.argmax(probabilities))
    st.caption(
        f"Ensemble confidence for **{str(models['ensemble'].classes_[best]).capitalize()}**: "
        f"{probabilities[best]:.1%}. Soft voting averages both base models' probabilities."
    )

    with st.expander("Details"):
        st.write(
            f"Feature vector: **{features.shape[1]}** values = "
            "50 HOG-PCA + 256 HSV-joint + 162 LBP-grid"
        )
        if kmeans_result is not None:
            cluster, mapped = kmeans_result
            st.write(f"K-Means cluster: **{cluster}** -> mapped label: **{mapped.capitalize()}**")
            st.caption(
                "K-Means never sees the labels: it groups images by similarity, then each "
                "cluster is mapped to the most frequent training label inside it. That is why "
                "its accuracy is lower and two clusters can map to the same flower."
            )


def render_part_c() -> None:
    st.header("Part C - SMS spam detection (classification)")
    st.caption(
        "Two models trained on the SMS Spam Collection. Type a message and press "
        "**Classify** to see both predictions."
    )

    missing = missing_files(PART_C_FILES)
    if missing:
        st.error("Missing model files in `part_c_text/`: " + ", ".join(missing))
        return

    models = load_part_c()
    logistic = models["logistic"]
    svm = models["svm"]

    message = st.text_area(
        "Message",
        height=140,
        placeholder="Type an SMS message, for example: Congratulations, you won a free prize!",
    )

    if st.button("Classify", type="primary"):
        if not message.strip():
            st.warning("Please type a message first.")
            return

        with st.spinner("Classifying..."):
            cleaned = clean_text(message)
            lr_label = int(logistic.predict([cleaned])[0])
            svm_label = int(svm.predict([cleaned])[0])
            spam_probability = float(logistic.predict_proba([cleaned])[0][1])
            svm_score = float(svm.decision_function([cleaned])[0])

        st.subheader("Results")
        left, right = st.columns(2)

        with left:
            st.markdown("**Logistic Regression**")
            if lr_label == 1:
                st.error(f"🚫 {LABELS[lr_label].upper()}")
            else:
                st.success(f"✅ {LABELS[lr_label].upper()}")
            st.write(f"Spam probability: **{spam_probability:.2%}**")

        with right:
            st.markdown("**Linear SVM**")
            if svm_label == 1:
                st.error(f"🚫 {LABELS[svm_label].upper()}")
            else:
                st.success(f"✅ {LABELS[svm_label].upper()}")
            st.write(f"Decision score: **{svm_score:+.3f}**")
            st.caption("Positive = spam. Linear SVM gives a score, not a probability.")

        with st.expander("Show the cleaned text the models received"):
            st.code(cleaned or "(empty after cleaning)", language=None)


def main() -> None:
    st.title("Machine Learning Project")
    st.caption(
        "Part A: insurance cost regression · Part B: image classification · "
        "Part C: SMS spam classification"
    )

    tab_a, tab_b, tab_c = st.tabs(
        ["Numerical (Part A)", "Images (Part B)", "Text (Part C)"]
    )
    with tab_a:
        render_part_a()
    with tab_b:
        render_part_b()
    with tab_c:
        render_part_c()

    st.sidebar.header("About")
    st.sidebar.write(
        "This GUI loads the saved models only - it never trains or tunes them. "
        "See the README for setup instructions."
    )
    st.sidebar.caption(f"Models loaded from: `{REPO_ROOT.name}`")


if __name__ == "__main__":
    main()