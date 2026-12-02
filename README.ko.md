# 🦙 Alpa-Ca — 수면장애와 신경퇴행성 질환 연관성 분석

[English README](README.md)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-006400?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

**국민건강보험공단 진료내역 데이터**를 분석해 **수면장애(G47)와 신경퇴행성 질환(파킨슨·알츠하이머)의 연관성**을 규명하고, 그 결과로 학습한 머신러닝 모델을 활용해 사용자의 수면 증상으로 뇌 건강 위험도를 예측하는 프로젝트입니다.

배포된 데모: https://alpaca-sleep-brain-analysis.streamlit.app/ (오래 비활성 상태였다면 깨어나는 데 시간이 좀 걸릴 수 있습니다)

> **데이터 분석이 메인인 프로젝트**입니다. EDA → 통계 검정 → 머신러닝 모델링까지의 분석 파이프라인이 핵심이며, Streamlit 웹앱은 분석 결과를 서비스 형태로 시연하는 부분입니다.

---

## 📌 프로젝트 개요

수면장애가 단순한 생활 불편을 넘어 **뇌질환의 조기 신호**일 수 있다는 가설에서 출발했습니다.
공공 의료 빅데이터에서 수면장애 진단 이력과 파킨슨/알츠하이머 진단 여부의 관계를 통계적으로 검증하고, 이를 예측 모델로 만들어 누구나 자가 점검할 수 있는 서비스로 구현했습니다.

- **사용 데이터**: 국민건강보험공단 진료내역정보 (2023)
- **분석 대상 질환**: 수면장애 7종 (G470~G479), 파킨슨병(G20), 알츠하이머병(G30)
- **목표**: 수면 증상 패턴으로 신경퇴행성 질환 위험군을 선별

---

## 🗂️ 파일 구성

| 파일 및 폴더 | 설명 |
|------|------|
| `data_analysis.py` | **데이터 분석 메인 코드** — EDA, 통계 검정, 머신러닝 모델링 전 과정 |
| `train_model.py` | 웹앱이 쓰는 최종 XGBoost 모델(`xgboost_sleep_model.pkl`)을 학습·저장 |
| `app.py` | Streamlit 웹앱 — 학습된 모델로 위험도를 예측·시각화하는 서비스 |
| `make_data.py` | 분석 결과로부터 `risk_table.csv`/`overall_table.csv` 사전 계산 테이블 생성 |
| [docs/project_proposal.pdf](docs/project_proposal.pdf) | 프로젝트 기획안 및 수행 계획서 |
| [docs/세미프로젝트1_발표문서_1팀_알파카.pdf](<docs/세미프로젝트1_발표문서_1팀_알파카.pdf>), [.pptx](<docs/세미프로젝트1_발표문서_1팀_알파카.pptx>) | 최종 분석/예측 모델 개발 보고서 및 발표 자료 |

> ⚠️ 원본 데이터(`국민건강보험공단_진료내역정보_2023.CSV`)는 개인정보 및 용량 문제로 저장소에 포함하지 않았습니다(아래 "실행 방법" 참고). 학습된 모델 파일(`xgboost_sleep_model.pkl`), 통계 테이블(`risk_table.csv`, `overall_table.csv`), 로고 이미지는 집계된 통계/학습 산출물일 뿐 식별 가능한 환자 단위 기록이 아니므로 저장소에 포함돼 있습니다.

---

## 🔬 1. 데이터 분석 (`data_analysis.py`) — 메인

### 데이터 전처리
- **코드 ➔ 레이블 매핑**: 성별·연령대·시도·서식·진료과목 코드를 사람이 읽을 수 있는 값으로 변환
- 결측치 처리 (건강보험 데이터 매뉴얼 기준 `ZZ`, `-` 결측 코드 식별)
- 수면장애(G47 하위 코드)와 타겟 질환(파킨슨·알츠하이머) 진단 여부 파생 변수 생성

### 탐색적 데이터 분석 (EDA)
- 범주형 변수 분포 분석 (성별, 연령대, 시도별, 진료과목별)
- 수치형 변수 기술통계 — 변동계수(CV), 왜도, 첨도 포함
- `TableOne`을 활용한 그룹 간 기술통계 요약표 작성
- `matplotlib` / `seaborn` 기반 시각화 (막대그래프, 파이차트, 히트맵 등)

### 통계 검정
- **카이제곱 검정**(`chi2_contingency`) — 범주형 변수 간 독립성 검정
- **Mann-Whitney U / Kruskal-Wallis** — 비모수 집단 간 차이 검정
- 정규성 검정 (`shapiro`, `normaltest`)

### 머신러닝 모델링
- **모델**: Random Forest, XGBoost, LightGBM, EasyEnsemble
- **클래스 불균형 처리** (환자군이 전체의 약 0.7%로 극심한 불균형):
  - `SMOTE` 오버샘플링
  - `class_weight` / `scale_pos_weight` 가중치 조정
  - `EasyEnsemble` (다수 클래스를 분할해 여러 모델로 앙상블)
- **검증**: 5-Fold Stratified K-Fold 교차검증
- **임계값 최적화**: 유덴 지수(Youden's Index)로 최적 분류 임계값 도출
- **평가지표**: Accuracy, Precision, **Recall**, F1-Score, **AUC** (의료 데이터 특성상 Recall·AUC 중심 해석)
- 혼동 행렬, ROC Curve, 특성 중요도(Feature Importance) 시각화

---

## 🖥️ 2. Streamlit 웹앱 (`app.py`)

분석 결과로 학습한 모델을 누구나 사용할 수 있는 자가 진단 서비스로 구현했습니다.

- **3개 페이지 라우팅**: 홈 / 예측 / 통계 (세션 상태 기반)
- **예측 플로우 (4단계)**: 사용자 정보 입력 ➔ 수면 증상 체크 ➔ 분석 로딩 ➔ 결과 리포트
- 학습된 모델(`.pkl`)을 `joblib`으로 로드해 실시간 위험도 예측
- **위험 등급 산출**: 정상 / 주의 / 경고 / 위험 (모델의 최적 임계값 반영)
- `Plotly` 게이지 차트·막대그래프로 위험도 시각화
- 수면장애 유형별 **맞춤형 행동 가이드** (즉시 조치 / 장기 관리)
  - AASM, ICSD-3, 대한수면학회 등 공인 임상 지침 기반
- 통계 페이지: 수면장애 유형별 신경질환 연관 위험도 비교

---

## 🛠️ 사용 기술

| 분류 | 라이브러리 |
|------|-----------|
| 데이터 처리 | `pandas`, `numpy` |
| 시각화 | `matplotlib`, `seaborn`, `plotly` |
| 통계 분석 | `scipy`, `statsmodels`, `tableone` |
| 머신러닝 | `scikit-learn`, `xgboost`, `lightgbm`, `imbalanced-learn` |
| 웹 서비스 | `streamlit`, `joblib` |

---

## ▶️ 실행 방법

### 1. 라이브러리 설치
```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels tableone \
            scikit-learn xgboost lightgbm imbalanced-learn streamlit plotly joblib
```

### 2. 데이터 분석 실행
1. 국민건강보험공단 진료내역 CSV 파일을 내려받아 프로젝트 폴더 내 `data/` 경로에 저장합니다.
2. `data_analysis.py`를 실행합니다.
```bash
python data_analysis.py
```
> 데이터는 [공공데이터포털](https://www.data.go.kr) 또는 국민건강보험공단에서 받을 수 있습니다.

### 3. 웹앱 실행
Streamlit 앱 실행을 위해서는 같은 폴더에 아래의 파일들이 존재해야 하는데, 이 저장소에 이미 포함돼 있어 그냥 clone만 하면 됩니다:
- 학습된 모델 파일: `xgboost_sleep_model.pkl`
- 통계 테이블: `risk_table.csv`, `overall_table.csv`
- 웹 앱 로고 이미지: `alpacalogo.png`, `ggamlogo.png`

```bash
streamlit run app.py
```

---

## ⚠️ 유의사항

- 본 프로젝트는 학습 목적의 분석이며, **의학적 진단을 대체하지 않습니다.**
- 환자 수가 적은 일부 수면장애 유형은 위험도 수치 변동이 클 수 있어, 환자 수와 함께 해석해야 합니다.
- 분석 결과는 공공 데이터 기반의 통계적 경향성이며, 증상이 지속될 경우 전문의 상담이 필요합니다.
