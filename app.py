import streamlit as st
import numpy as np
import pandas as pd

# ---------- Loader (pickle then joblib fallback) ----------
def load_model(path: str):
    try:
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e_pickle:
        try:
            import joblib
            return joblib.load(path)
        except Exception as e_joblib:
            st.error(
                "Failed to load the model. Tried pickle, then joblib.\n\n"
                f"pickle error: {e_pickle}\njoblib error: {e_joblib}"
            )
            st.stop()

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction")
st.caption("Predict with a pickled scikit-learn model. City handled via a selectbox → one-hot row.")

# ---------- Sidebar: model path & feature setup ----------
model_path = st.sidebar.text_input("Model file (pkl)", value="model.pkl")
if st.sidebar.button("Reload model"):
    st.experimental_rerun()

model = load_model(model_path)

# Detect feature names if available; else ask user
detected_names = getattr(model, "feature_names_in_", None)
detected_n = getattr(model, "n_features_in_", None)

if isinstance(detected_names, np.ndarray):
    default_names = [str(x) for x in detected_names.tolist()]
elif detected_n is not None:
    default_names = [f"feature_{i+1}" for i in range(int(detected_n))]
else:
    # Put your columns here if detection fails
    default_names = ["surface", "rooms", "distance", "city_Marrakech", "city_Safi", "city_Tanger"]

st.sidebar.subheader("Feature configuration")
names_text = st.sidebar.text_input(
    "All feature names (comma-separated, in exact model order)",
    value=",".join(default_names),
)
feature_names = [n.strip() for n in names_text.split(",") if n.strip()]

# ---------- Identify city one-hot columns ----------
city_cols = [c for c in feature_names if c.lower().startswith("city_")]
non_city_cols = [c for c in feature_names if c not in city_cols]

# Build a nice list of cities from one-hot columns (display names only)
def pretty_city(cname: str) -> str:
    # cname like "city_Sidi Abdallah Ghiat" or "city_Tétouan"
    raw = cname[len("city_"):]
    return raw.replace("_", " ")  # if underscores were used

cities_display = [pretty_city(c) for c in city_cols] if city_cols else []

# ---------- UI: choose a single city via selectbox ----------
if city_cols:
    st.sidebar.markdown("### City")
    default_city_index = 0
    city_choice = st.sidebar.selectbox("Select the city", options=cities_display, index=default_city_index)
else:
    city_choice = None  # no city one-hot in features

# ---------- Form for non-city features ----------
st.header("Enter the inputs")
with st.form("prediction_form", clear_on_submit=False):
    inputs_dict = {}

    # Create numeric inputs for all non-city columns
    cols = st.columns(min(3, len(non_city_cols)) or 1)
    for i, name in enumerate(non_city_cols):
        c = cols[i % len(cols)]
        # simple heuristic: allow ints for 'rooms' else float
        if name.lower() in {"rooms", "bedrooms", "bathrooms"}:
            val = c.number_input(name, value=0, step=1, format="%d", key=f"num_{name}")
        else:
            val = c.number_input(name, value=0.0, step=1.0, format="%.4f", key=f"num_{name}")
        inputs_dict[name] = val

    # Show city choice (read-only preview)
    if city_cols:
        st.write("**City:**", city_choice)

    submitted = st.form_submit_button("Predict")

# ---------- Build the row exactly as the model expects ----------
if submitted:
    row = {}

    # Start with non-city numeric features
    for k, v in inputs_dict.items():
        row[k] = v

    # Then add city one-hot zeros, set the selected one to 1
    if city_cols:
        # init all city columns to 0
        for c in city_cols:
            row[c] = 0.0

        # find the matching column for the chosen city
        # Map pretty name back to column name
        try:
            chosen_idx = cities_display.index(city_choice)
            chosen_col = city_cols[chosen_idx]
            row[chosen_col] = 1.0
        except ValueError:
            st.error("Selected city not found in model columns. Check feature names.")
            st.stop()

    # Make sure the DataFrame respects the exact feature order
    X_df = pd.DataFrame([[row.get(col, 0) for col in feature_names]], columns=feature_names)

    # Predict (first try DataFrame; fallback to ndarray for plain estimators)
    try:
        y_pred = model.predict(X_df)
    except Exception:
        y_pred = model.predict(X_df.to_numpy())

    pred_value = y_pred[0] if hasattr(y_pred, "__len__") else float(y_pred)
    st.success(f"🧮 Prediction: **{pred_value:,.4f}**")

    with st.expander("Show input row"):
        st.write(X_df)
