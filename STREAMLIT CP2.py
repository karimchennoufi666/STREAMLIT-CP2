import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
import joblib
data = pd.read_csv("C:/Users/karim/Downloads/Financial_inclusion_dataset.csv")
def basic_info(df):
    print('Rows, cols:', df.shape)
    print('\nDtypes:\n', df.dtypes)
    print('\nMissing values per column:\n', df.isna().sum().sort_values(ascending=False).head(30))
    print('\nDuplicate rows:', df.duplicated().sum())

def handle_outliers_iqr(df, numeric_cols):
    # simple IQR filtering to remove extreme outliers (keeps NaNs)
    for c in numeric_cols:
        if c not in df.columns:
            continue
        try:
            q1 = df[c].quantile(0.25)
            q3 = df[c].quantile(0.75)
            iqr = q3 - q1
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            df = df[(df[c].isna()) | ((df[c] >= low) & (df[c] <= high))]
        except Exception:
            # if column non-numeric or all-nan, skip
            continue
    return df

def main(args):
    data_path = Path(args.data_path)
    assert data_path.exists(), f"Data file not found: {data_path}"
    df = pd.read_csv(data_path)
    print('Loaded dataset:', data_path)
    basic_info(df)

    # Guess target column names commonly used in this dataset. Edit if needed.
    possible_targets = ['has_bank_account', 'has_account', 'bank_account', 'account', 'financial_account']
    target = None
    for t in possible_targets:
        if t in df.columns:
            target = t
            break
    if target is None:
        # fallback to last column (user must verify)
        target = df.columns[-1]
    print('Using target column:', target)

    # Drop exact duplicates
    before = df.shape[0]
    df = df.drop_duplicates()
    print(f'Dropped {before - df.shape[0]} duplicate rows.')

    # Identify numeric and categorical (exclude target)
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target]
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c != target]

    # Handle outliers using IQR filter
    df = handle_outliers_iqr(df, numeric_cols)
    print('After outlier filtering, shape:', df.shape)

    # Imputers
    num_imputer = SimpleImputer(strategy='median')
    cat_imputer = SimpleImputer(strategy='most_frequent')

    # Decide which categorical columns to one-hot (low cardinality)
    low_card_cols = [c for c in categorical_cols if df[c].nunique() <= 20]
    high_card_cols = [c for c in categorical_cols if df[c].nunique() > 20]
    if high_card_cols:
        print('High-cardinality categorical columns (dropped from simple pipeline):', high_card_cols)

    # Pipelines
    numeric_pipeline = Pipeline([
        ('imputer', num_imputer),
        ('scaler', StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ('imputer', cat_imputer),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_pipeline, numeric_cols),
            ('cat', categorical_pipeline, low_card_cols),
        ],
        remainder='drop'
    )

    # Prepare X, y
    X = df.drop(columns=[target])
    y = df[target].copy()

    # Convert common textual targets to binary 0/1 when necessary
    if y.dtype == 'object' or y.dtype.name == 'category':
        y = y.map(lambda v: 1 if str(v).strip().lower() in ['yes','y','true','1','yes '] else 0).fillna(0).astype(int)

    # Basic train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    print('Train size:', X_train.shape, 'Test size:', X_test.shape)

    # Two quick models for comparison
    clf_rf = Pipeline([
        ('pre', preprocessor),
        ('model', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
    ])
    clf_lr = Pipeline([
        ('pre', preprocessor),
        ('model', LogisticRegression(max_iter=1000))
    ])

    print('\nTraining RandomForest...')
    clf_rf.fit(X_train, y_train)
    preds = clf_rf.predict(X_test)
    try:
        probs = clf_rf.predict_proba(X_test)[:,1]
    except Exception:
        probs = None
    print('RandomForest classification report:\n', classification_report(y_test, preds))
    if probs is not None:
        try:
            print('RandomForest ROC AUC:', roc_auc_score(y_test, probs))
        except Exception:
            pass

    print('\nTraining LogisticRegression...')
    clf_lr.fit(X_train, y_train)
    preds2 = clf_lr.predict(X_test)
    try:
        probs2 = clf_lr.predict_proba(X_test)[:,1]
    except Exception:
        probs2 = None
    print('Logistic classification report:\n', classification_report(y_test, preds2))
    if probs2 is not None:
        try:
            print('Logistic ROC AUC:', roc_auc_score(y_test, probs2))
        except Exception:
            pass

    # Save the RandomForest pipeline by default
    out_path = Path(args.model_out or 'model.joblib')
    joblib.dump(clf_rf, out_path)
    print('Saved model to', out_path)

if __name__ == "__main__":
    class Args:
        data_path = "C:/Users/karim/Downloads/Financial_inclusion_dataset.csv"
        model_out = "model.joblib"
    args = Args()
    main(args)
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title='Financial Inclusion Predictor', layout='centered')
st.title('Financial Inclusion — Bank Account Predictor')
st.write('Fill the form with the individual features and press Predict. I trained a model for you. Try not to break it.')

model_path = Path('model.joblib')
if not model_path.exists():
    st.warning('Model file not found. Run train_model.py and place model.joblib in this folder.')
else:
    model = joblib.load(model_path)

    # NOTE: Update these fields to match the actual features used when you trained the model.
    with st.form('input_form'):
        st.subheader('Individual features (edit to match your dataset columns)')
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input('age', min_value=0, max_value=120, value=30)
            gender = st.selectbox('gender', options=['Male', 'Female', 'Other'])
            education = st.selectbox('education_level', options=['No formal education','Primary','Secondary','Tertiary'])
        with col2:
            region = st.text_input('region', value='Urban')
            household_size = st.number_input('household_size', min_value=1, max_value=20, value=3)
            estimated_income = st.number_input('estimated_income', min_value=0.0, value=500.0)

        submitted = st.form_submit_button('Predict')
        if submitted:
            X = pd.DataFrame([{
                'age': age,
                'gender': gender,
                'education_level': education,
                'region': region,
                'household_size': household_size,
                'estimated_income': estimated_income
            }])
            try:
                proba = model.predict_proba(X)[:,1][0]
                pred = model.predict(X)[0]
                st.metric('Probability of having/using a bank account', f"{proba:.3f}")
                st.write('Prediction (1 = likely to have/use an account):', int(pred))
            except Exception as e:
                st.error('Model prediction failed. Likely mismatch between the app inputs and the training features. Error:\n' + str(e))