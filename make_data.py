import pandas as pd
import numpy as np

# 1. 데이터 로드 (경로는 사용자님의 환경에 맞게 수정하세요)
path = r'C:\Users\user\Desktop\ori_streamlit\국민건강보험공단_진료내역정보_2023.CSV'
df = pd.read_csv(path, encoding='cp949')

# 2. 필요한 컬럼 추출
df = df[['가입자일련번호', '성별코드', '연령대코드', '주상병코드', '부상병코드']]

# 3. 질환별 플래그 생성
df['is_pd'] = (df['주상병코드'].str.contains('G20', na=False) | df['부상병코드'].str.contains('G20', na=False))
df['is_ad'] = (df['주상병코드'].str.contains('G30', na=False) | df['부상병코드'].str.contains('G30', na=False))

# 4. 수면장애 세부 유형 함수
def get_sleep_type(code):
    if pd.isna(code): return None
    if 'G470' in code: return 'insomnia'
    if 'G471' in code: return 'hypersomnia'
    if 'G472' in code: return 'rhythm'
    if 'G473' in code: return 'apnea'
    if 'G474' in code: return 'narcolepsy'
    if 'G478' in code: return 'behavior'
    if 'G479' in code: return 'unspecified'
    return None

df['sleep_type'] = df['주상병코드'].apply(get_sleep_type)

# 5. 환자 단위 그룹화
ml_df = df.groupby('가입자일련번호').agg({
    '성별코드': 'first',
    '연령대코드': 'first',
    'is_pd': 'max',
    'is_ad': 'max'
}).reset_index()

# 6. 수면유형 피벗 (One-Hot Encoding)
sleep_pivot = df.dropna(subset=['sleep_type']).pivot_table(
    index='가입자일련번호', columns='sleep_type', aggfunc='size', fill_value=0
).applymap(lambda x: 1 if x > 0 else 0)

# 7. 최종 결합 및 저장
final_data = pd.merge(ml_df, sleep_pivot, on='가입자일련번호', how='left').fillna(0)
final_data['target'] = ((final_data['is_pd'] == 1) | (final_data['is_ad'] == 1)).astype(int)
final_data = final_data.drop(['가입자일련번호', 'is_pd', 'is_ad'], axis=1)

# 컬럼 순서 고정 (매우 중요: 나중에 예측할 때 이 순서대로 넣어야 함)
cols = ['성별코드', '연령대코드', 'insomnia', 'hypersomnia', 'rhythm', 'apnea', 'narcolepsy', 'behavior', 'unspecified', 'target']
final_data = final_data.reindex(columns=cols, fill_value=0)

final_data.to_csv('ml_data_for_xgboost.csv', index=False)
print("1단계 완료: ml_data_for_xgboost.csv 생성됨")