import pandas as pd
from xgboost import XGBClassifier
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# 1. Load data
data = pd.read_csv('ml_data_for_xgboost.csv')
X = data.drop('target', axis=1)
y = data['target']

# 2. Split data (into train/test to check performance)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Compute class weight (normal-group count / disease-group count)
# The smaller the disease group (1), the larger the weight (ratio), making the
# model weight patient data more heavily during training.
counts = y_train.value_counts()
ratio = counts[0] / counts[1]
print(f"✅ Computed weight (scale_pos_weight): {ratio:.2f}")

# 4. Define and train the weighted XGBoost model
# Hyperparameters keep the optimal settings already validated.
weighted_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    scale_pos_weight=ratio,  # the key option
    eval_metric='logloss'
)

print("🚀 Starting weighted XGBoost training...")
weighted_model.fit(X_train, y_train)

# 5. Quick performance check (optional)
y_pred = weighted_model.predict(X_test)
y_prob = weighted_model.predict_proba(X_test)[:, 1]

print("\n[Final Model Evaluation Report]")
print(classification_report(y_test, y_pred))
print(f"AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

# 6. Save the model (used by app.py)
joblib.dump(weighted_model, 'xgboost_sleep_model.pkl')
print("\n✅ Step 2 complete: 'xgboost_sleep_model.pkl' saved successfully!")