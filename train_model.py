import pandas as pd
from xgboost import XGBClassifier
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# 1. 데이터 로드
data = pd.read_csv('ml_data_for_xgboost.csv')
X = data.drop('target', axis=1)
y = data['target']

# 2. 데이터 분할 (학습용과 검증용으로 나누어 성능 확인)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. 가중치 계산 (정상군 수 / 질환군 수)
# 질환군(1)이 적을수록 가중치(ratio)는 커지며, 모델이 환자 데이터를 더 비중 있게 학습합니다.
counts = y_train.value_counts()
ratio = counts[0] / counts[1]
print(f"✅ 계산된 가중치(scale_pos_weight): {ratio:.2f}")

# 4. 가중치 적용 XGBoost 모델 정의 및 학습
# 하이퍼파라미터는 사용자님이 검증하신 최적의 설정을 유지합니다.
weighted_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    scale_pos_weight=ratio,  # 핵심 옵션
    eval_metric='logloss'
)

print("🚀 가중치 적용 XGBoost 학습 시작...")
weighted_model.fit(X_train, y_train)

# 5. 간단한 성능 검증 (선택 사항)
y_pred = weighted_model.predict(X_test)
y_prob = weighted_model.predict_proba(X_test)[:, 1]

print("\n[최종 모델 평가 리포트]")
print(classification_report(y_test, y_pred))
print(f"AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

# 6. 모델 저장 (이 파일이 app.py에서 사용됩니다)
joblib.dump(weighted_model, 'xgboost_sleep_model.pkl')
print("\n✅ 2단계 완료: 'xgboost_sleep_model.pkl' 저장 성공!")