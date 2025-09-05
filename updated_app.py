import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

st.set_page_config(page_title="Mobile Price Classification", layout="wide")

st.title("📱 Mobile Price Classification ")
st.write("This app trains a model to classify mobile phones into **3 classes** (Low / Medium / High).")
st.markdown("**3-class mapping used:** 0 & 1 → Low, 2 → Medium, 3 → High. "
            "(This mapping combines the original 4 Kaggle classes into 3 for easier user understanding.)")

# ----------------- Data Loading -----------------
@st.cache_data
def load_csv_from_urls(train_url=None, test_url=None):
    try:
        if train_url and test_url:
            train = pd.read_csv(train_url)
            test = pd.read_csv(test_url)
            return train, test
    except Exception as e:
        st.warning(f"Could not load from URLs: {e}")
    return None, None

# Sidebar - upload
st.sidebar.header("Data source & options")
train_file = st.sidebar.file_uploader("Upload train.csv", type=["csv"])
test_file = st.sidebar.file_uploader("Upload test.csv (optional)", type=["csv"])

train_df = pd.read_csv(train_file) if train_file else None
test_df = pd.read_csv(test_file) if test_file else None

if train_df is None:
    st.info("Please upload the Kaggle 'train.csv' file to continue.")
else:
    st.success("Train dataset loaded.")

if train_df is not None:
    st.subheader("Train data preview")
    st.dataframe(train_df.head())

# ----------------- Preprocessing -----------------
def prepare_data(df):
    df = df.copy()
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    if 'price_range' in df.columns:
        df['price_range_3'] = df['price_range'].map({0:0, 1:0, 2:1, 3:2})
    return df

# ----------------- Training -----------------
st.subheader("Model training & evaluation")
use_default_split = True
random_state = 42
do_random_search = True
n_iter = 20

model, scaler, feature_cols = None, None, None

if train_df is not None:
    df = prepare_data(train_df)
    if 'price_range_3' not in df.columns:
        st.error("Train data missing 'price_range'. Wrong dataset?")
    else:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c not in ['price_range', 'price_range_3']]

        # Default features (short subset)
        default_features = ['battery_power','ram','int_memory','pc','fc','mobile_wt']
        selected = st.multiselect("Select features", options=numeric_cols, default=default_features)

        if selected:
            X = df[selected]
            y = df['price_range_3']

            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, random_state=random_state, stratify=y
            )

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)

            rf = RandomForestClassifier(random_state=random_state)
            if do_random_search:
                param_dist = {
                    'n_estimators': [100,200,300,400],
                    'max_depth': [None, 10,20,30,40],
                    'min_samples_split': [2,4,6,8],
                    'min_samples_leaf': [1,2,4]
                }
                rnd = RandomizedSearchCV(
                    rf, param_dist, n_iter=n_iter, cv=3, n_jobs=-1,
                    random_state=random_state, verbose=0
                )
                rnd.fit(X_train_scaled, y_train)
                model = rnd.best_estimator_
            else:
                model = rf.fit(X_train_scaled, y_train)

            # ----------------- Evaluation -----------------
            y_pred = model.predict(X_val_scaled)
            acc = accuracy_score(y_val, y_pred)
            cm = confusion_matrix(y_val, y_pred)
            cls_report = classification_report(y_val, y_pred, output_dict=True)
            f1_macro = f1_score(y_val, y_pred, average='macro')

            st.write(f"**Validation accuracy:** {acc:.4f}")
            st.write(f"**Validation F1 (macro):** {f1_macro:.4f}")

            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots(figsize=(5,4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=['Low','Medium','High'],
                        yticklabels=['Low','Medium','High'])
            st.pyplot(fig)

            st.subheader("Classification Report")
            st.table(pd.DataFrame(cls_report).transpose().round(3))

            # Save model
            joblib.dump(model, 'rf_model.joblib')
            joblib.dump(scaler, 'scaler.joblib')
            feature_cols = selected

# ----------------- Prediction -----------------
# ----------------- Prediction -----------------
st.subheader("Make a prediction (single mobile)")

if feature_cols and model and scaler:
    inputs = {}

    st.markdown("ℹ️ Enter values in **real-world units** (mAh, GB, MP, grams). "
                "The app will convert them automatically to the dataset scale.")

    # Battery Power
    inputs['battery_power'] = st.number_input("Battery Power (mAh)", min_value=500, max_value=8000, value=3000, step=100)

    # RAM - Dropdown in GB, convert to MB
    ram_gb = st.selectbox("RAM (GB)", [1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128, 256], index=3)
    inputs['ram'] = ram_gb * 1024  # convert GB -> MB (dataset uses MB)

    # Internal Storage - Dropdown in GB
    storage_gb = st.selectbox("Internal Storage (GB)", [4, 8, 16, 32, 64, 128, 256, 512, 1024], index=4)
    inputs['int_memory'] = storage_gb

    # Primary Camera MP
    pc_mp = st.selectbox("Primary Camera (MP)", [2, 5, 8, 12, 16, 32, 48, 64, 108, 200], index=3)
    inputs['pc'] = pc_mp

    # Front Camera MP
    fc_mp = st.selectbox("Front Camera (MP)", [2, 5, 8, 12, 16, 32, 48], index=2)
    inputs['fc'] = fc_mp

    # Mobile Weight (grams)
    inputs['mobile_wt'] = st.number_input("Mobile Weight (grams)", min_value=80, max_value=350, value=180, step=5)

    # Extra features if user selected them
    for f in feature_cols:
        if f not in inputs:
            inputs[f] = st.number_input(f"{f} (numeric)", value=0.0)

    if st.button("Predict price class"):
        input_df = pd.DataFrame([inputs])
        input_df = input_df.reindex(columns=feature_cols, fill_value=0)
        input_scaled = scaler.transform(input_df)
        pred = model.predict(input_scaled)[0]
        label_map = {0:'Low',1:'Medium',2:'High'}
        st.success(f"Predicted class: {label_map[pred]}")
