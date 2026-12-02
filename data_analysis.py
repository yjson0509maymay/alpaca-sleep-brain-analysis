#%%
# -*- coding: utf-8 -*-
"""
==============================================================
  National Health Insurance Service Treatment History Data - Full EDA
==============================================================
"""
# 0. Environment setup

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, mannwhitneyu, kruskal, shapiro, normaltest
import warnings
warnings.filterwarnings('ignore')
import statsmodels.api as sm

# Auto-select a Korean font appropriate to the environment
import platform
if platform.system() == 'Windows':
    plt.rc('font', family='Malgun Gothic')  # Windows (VS Code)
elif platform.system() == 'Darwin':
    plt.rc('font', family='AppleGothic')     # macOS
else:
    plt.rc('font', family='NanumBarunGothic') # Linux (Colab)
plt.rcParams['axes.unicode_minus'] = False

# Descriptive statistics (TableOne)
try:
    from tableone import TableOne, load_dataset
except (ModuleNotFoundError, ImportError):
    # Uncomment below if installation is needed in a Colab environment
    # !pip install tableone
    from tableone import TableOne, load_dataset

# Prevent the minus sign from rendering incorrectly
plt.rcParams['axes.unicode_minus'] = False

print(f"Currently applied font: {plt.rcParams['font.family']}")

# Print numbers in plain notation instead of scientific / 4 decimal places
np.set_printoptions(precision=4, suppress=True)

# Make sure minus signs are rendered
plt.rc('axes', unicode_minus=False)

# Display options
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.2f}'.format)

print("Package loading complete")

# %%
# 1. Load data

# data_path = "data/국민건강보험공단_진료내역정보_2023.CSV"
# Adjust this to wherever you saved the data (defaults to the relative 'data/' folder)
import os
data_path = "data/국민건강보험공단_진료내역정보_2023.CSV"
if not os.path.exists(data_path):
    alternative_paths = [
        r"D:\project_semi1\국민건강보험공단_진료내역정보_2023.CSV",
        r"C:\Users\asia\Downloads\국민건강보험공단_진료내역정보_2023.CSV"
    ]
    for path in alternative_paths:
        if os.path.exists(path):
            data_path = path
            break

raw_df = pd.read_csv(data_path, encoding="CP949")
raw_df
#%%
df = raw_df.copy()
print(f"Data load complete: {df.shape[0]:,} rows x {df.shape[1]} columns")


# %%
# 2. Code -> label mapping
age_map = {
    1: '00-04', 2: '05-09', 3: '10-14', 4: '15-19', 5: '20-24',
    6: '25-29', 7: '30-34', 8: '35-39', 9: '40-44', 10: '45-49',
    11: '50-54', 12: '55-59', 13: '60-64', 14: '65-69', 15: '70-74',
    16: '75-79', 17: '80-84', 18: '85+'
}
gender_map = {1: 'Male', 2: 'Female'}
city_map = {
    11: 'Seoul', 26: 'Busan', 27: 'Daegu', 28: 'Incheon', 29: 'Gwangju',
    30: 'Daejeon', 31: 'Ulsan', 36: 'Sejong', 41: 'Gyeonggi', 42: 'Gangwon',
    43: 'Chungbuk', 44: 'Chungnam', 45: 'Jeonbuk', 46: 'Jeonnam', 47: 'Gyeongbuk',
    48: 'Gyeongnam', 49: 'Jeju'
}
form_map = {
    2: 'Medical inpatient', 3: 'Medical outpatient', 6: 'Midwifery inpatient', 7: 'Public health center inpatient',
    8: 'Public health center outpatient', 9: 'Psychiatric day ward', 10: 'Psychiatric inpatient', 11: 'Psychiatric outpatient'
}
dept_map = {
    0: 'General practice', 1: 'Internal medicine', 2: 'Neurology', 3: 'Psychiatry', 4: 'Surgery',
    5: 'Orthopedics', 6: 'Neurosurgery', 7: 'Thoracic surgery', 8: 'Plastic surgery',
    9: 'Anesthesiology/pain medicine', 10: 'Obstetrics & gynecology', 11: 'Pediatrics', 12: 'Ophthalmology',
    13: 'Otolaryngology', 14: 'Dermatology', 15: 'Urology', 16: 'Radiology',
    17: 'Radiation oncology', 18: 'Pathology', 19: 'Laboratory medicine', 20: 'Tuberculosis',
    21: 'Rehabilitation medicine', 22: 'Nuclear medicine', 23: 'Family medicine', 24: 'Emergency medicine',
    80: 'Korean (traditional) internal medicine', 81: 'Korean gynecology', 82: 'Korean pediatrics', 85: 'Acupuncture & moxibustion',
    86: 'Korean rehabilitation', 87: 'Sasang constitutional medicine'
}

df['성별']    = df['성별코드'].map(gender_map)
df['연령대']  = df['연령대코드'].map(age_map)
df['시도']    = df['시도코드'].map(city_map)
df['서식']    = df['서식코드'].map(form_map)
df['진료과목'] = df['진료과목코드'].map(dept_map)
df['요양개시일자'] = pd.to_datetime(df['요양개시일자'], errors='coerce')
# df['월']      = df['요양개시일자'].dt.month
# df['분기']    = df['요양개시일자'].dt.quarter

print("Label mapping complete")
print(df[['성별', '연령대', '시도', '서식', '진료과목']].head(3))


#%%

"""# ↓ Warning: if you uncomment the EDA below, the ML won't run (variables have changed)"""


# ═══════════════════════════════════════════════════════════════
# # ■ SECTION 1. Basic Data Structure
# # ═══════════════════════════════════════════════════════════════

# # ─────────────────────────────────────────────────────────────
# # 1-1. Basic info summary
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("1-1. Basic Info Summary")
# print("="*60)
# print(f"Total records      : {len(df):,}")
# print(f"Unique patients     : {df['가입자일련번호'].nunique():,}")
# print(f"Number of columns   : {df.shape[1]}")
# print(f"Reference year      : {df['기준년도'].unique()}")
# print(f"Treatment period    : {df['요양개시일자'].min().date()} ~ {df['요양개시일자'].max().date()}")
# df.info()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 1-2. Missing-value analysis
# # ─────────────────────────────────────────────────────────────

# # Check null values
# print(df.isnull().sum())

# # Per the National Health Information Data manual:
# # missing values in the secondary diagnosis code are marked 'ZZ' or '-'
# print(len(df.loc[df["부상병코드"].str.match(r"ZZ")]))
# print(len(df.loc[df["부상병코드"].str.match(r"-")]))
# # %%
# # %%
# # ─────────────────────────────────────────────────────────────
# # Descriptive statistics summary (all numeric variables)
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("Descriptive Statistics of Numeric Variables")
# print("="*60)

# num_cols = ['요양일수', '입내원일수', '심결가산율',
#             '심결요양급여비용총액', '심결본인부담금', '심결보험자부담금', '총처방일수']
# num_cols = [c for c in num_cols if c in df.columns]

# desc = df[num_cols].describe().T
# desc['CV(%)'] = (desc['std'] / desc['mean'] * 100).round(1)   # coefficient of variation
# desc['Skewness']  = df[num_cols].skew().round(3)
# desc['Kurtosis']  = df[num_cols].kurt().round(3)

# # Display options
# pd.set_option('display.max_columns', None)  # show all columns
# pd.set_option('display.width', 2000)        # make the print width wide enough
# pd.set_option('display.unicode.east_asian_width', True) # align Korean characters (important!)

# # Run the existing code...
# print(desc[['count','mean','std','min','25%','50%','75%','max','CV(%)','Skewness','Kurtosis']])


# # %%
# # ═══════════════════════════════════════════════════════════════
# # ■ SECTION 2. Categorical Variable Distribution Analysis
# # ═══════════════════════════════════════════════════════════════

# cat_vars = [
#     ('성별',    'Sex distribution'),
#     ('연령대',  'Age group distribution'),
#     ('시도',    'Distribution by region'),
#     ('서식',    'Form (inpatient/outpatient) distribution'),
#     ('진료과목', 'Department distribution'),
# ]

# # %%
# # ─────────────────────────────────────────────────────────────
# # 2-1. Sex distribution
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("Sex Distribution")
# print("="*60)
# gender_vc = df['성별'].value_counts()
# print(gender_vc)
# print(f"\nRatio: {(gender_vc / len(df) * 100).round(1).to_dict()}")

# fig, axes = plt.subplots(1, 2, figsize=(11, 5))

# # Bar chart
# axes[0].bar(gender_vc.index, gender_vc.values,
#             color=['#5B9BD5', '#ED7D31'], edgecolor='white', width=0.5)
# axes[0].set_title('Records by Sex', fontsize=13, fontweight='bold')
# axes[0].set_ylabel('Number of Records')
# for i, v in enumerate(gender_vc.values):
#     axes[0].text(i, v + 0.3, f'{v:,}\n({v/len(df)*100:.1f}%)',
#                  ha='center', fontsize=10)

# # Pie chart
# axes[1].pie(gender_vc.values, labels=gender_vc.index, autopct='%1.1f%%',
#             colors=['#5B9BD5', '#ED7D31'], startangle=90,
#             explode=(0.05, 0), textprops={'fontsize': 11})
# axes[1].set_title('Sex Ratio', fontsize=13, fontweight='bold')

# plt.suptitle(f'Sex Distribution  (total {len(df):,})', fontsize=14, y=1.01)
# plt.tight_layout()
# plt.show()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 2-2. Age group distribution
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("2-2. Age Group Distribution")
# print("="*60)

# age_order = [age_map[k] for k in sorted(age_map.keys()) if age_map[k] in df['연령대'].unique()]
# age_vc    = df['연령대'].value_counts().reindex(age_order).dropna()
# print(age_vc)

# fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# palette = sns.color_palette('mako_r', n_colors=len(age_vc))

# # Bar
# bars = axes[0].bar(range(len(age_vc)), age_vc.values, color=palette, edgecolor='white')
# axes[0].set_xticks(range(len(age_vc)))
# axes[0].set_xticklabels(age_vc.index, rotation=45, ha='right')
# axes[0].set_title('Records by Age Group', fontsize=13, fontweight='bold')
# axes[0].set_ylabel('Number of Records')

# # Cumulative percentage line
# ax2 = axes[0].twinx()
# cum_pct = age_vc.cumsum() / age_vc.sum() * 100
# ax2.plot(range(len(age_vc)), cum_pct.values, 'r--o', markersize=4, label='Cumulative %')
# ax2.set_ylabel('Cumulative % (%)', color='red')
# ax2.tick_params(axis='y', labelcolor='red')
# ax2.set_ylim(0, 110)

# # Horizontal bar
# axes[1].barh(age_vc.index[::-1], age_vc.values[::-1], color=palette[::-1], edgecolor='white')
# axes[1].set_title('Records by Age Group (horizontal)', fontsize=13, fontweight='bold')
# axes[1].set_xlabel('Number of Records')
# for i, v in enumerate(age_vc.values[::-1]):
#     axes[1].text(v + 0.1, i, f'{v:,}', va='center', fontsize=9)

# plt.suptitle('Age Group Distribution', fontsize=14, y=1.01)
# plt.tight_layout()
# plt.show()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 2-3. Distribution by region
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("2-3. Distribution by Region")
# print("="*60)

# city_vc = df['시도'].value_counts()
# print(city_vc)

# fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# # Bar
# colors = sns.color_palette('Set2', n_colors=len(city_vc))
# axes[0].bar(city_vc.index, city_vc.values, color=colors, edgecolor='white')
# axes[0].set_title('Records by Region', fontsize=13, fontweight='bold')
# axes[0].set_ylabel('Number of Records')
# axes[0].tick_params(axis='x', rotation=45)

# # Pie
# axes[1].pie(city_vc.values, labels=city_vc.index, autopct='%1.1f%%',
#             colors=colors, startangle=140, textprops={'fontsize': 9})
# axes[1].set_title('Ratio by Region', fontsize=13, fontweight='bold')

# plt.suptitle('Distribution by Region', fontsize=14, y=1.01)
# plt.tight_layout()
# plt.show()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 2-4. Form (inpatient/outpatient) distribution
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("2-4. Form (Inpatient/Outpatient) Distribution")
# print("="*60)
# form_vc = df['서식'].value_counts()
# print(form_vc)

# fig, axes = plt.subplots(1, 2, figsize=(11, 4))
# colors_f = sns.color_palette('pastel', n_colors=len(form_vc))
# axes[0].bar(form_vc.index, form_vc.values, color=colors_f, edgecolor='white')
# axes[0].set_title('Records by Form', fontsize=13, fontweight='bold')
# axes[0].set_ylabel('Number of Records')
# axes[0].tick_params(axis='x', rotation=30)

# axes[1].pie(form_vc.values, labels=form_vc.index, autopct='%1.1f%%',
#             colors=colors_f, startangle=90, textprops={'fontsize': 10})
# axes[1].set_title('Ratio by Form', fontsize=13, fontweight='bold')
# plt.tight_layout()
# plt.show()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 2-5. Department distribution
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("2-5. Department Distribution")
# print("="*60)
# dept_vc = df['진료과목'].value_counts()
# print(dept_vc)

# fig, ax = plt.subplots(figsize=(12, 5))
# colors_d = sns.color_palette('tab20', n_colors=len(dept_vc))
# bars = ax.bar(dept_vc.index, dept_vc.values, color=colors_d, edgecolor='white')
# ax.set_title('Records by Department', fontsize=13, fontweight='bold')
# ax.set_ylabel('Number of Records')
# ax.tick_params(axis='x', rotation=45)
# for p in bars:
#     ax.text(p.get_x() + p.get_width()/2, p.get_height() + 0.1,
#             f'{int(p.get_height()):,}', ha='center', fontsize=8)
# plt.tight_layout()
# plt.show()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 2-6. Primary/secondary diagnosis code distribution (top 20)
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("2-6. Diagnosis Code Distribution")
# print("="*60)

# fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# for ax, col, title in zip(axes,
#                            ['주상병코드', '부상병코드'],
#                            ['Primary Diagnosis Code Top 20', 'Secondary Diagnosis Code Top 20']):
#     top = df[col].value_counts().head(20)
#     ax.barh(top.index[::-1], top.values[::-1],
#             color=sns.color_palette('Blues_r', n_colors=20), edgecolor='white')
#     ax.set_title(title, fontsize=13, fontweight='bold')
#     ax.set_xlabel('Number of Records')
#     for i, v in enumerate(top.values[::-1]):
#         ax.text(v + 0.1, i, f'{v:,}', va='center', fontsize=8)

# plt.tight_layout()
# plt.show()

# # Aggregate by the diagnosis code's first 3 characters (major category)
# df['주상병_대분류'] = df['주상병코드'].str[:3]
# print("\nTop 10 primary diagnosis major categories:")
# print(df['주상병_대분류'].value_counts().head(10))


# # %%
# # ═══════════════════════════════════════════════════════════════
# # ■ SECTION 3. Numeric Variable Distribution Analysis
# # ═══════════════════════════════════════════════════════════════

# # ─────────────────────────────────────────────────────────────
# # 3-1. Boxplots (all numeric variables)
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("3-2. Numeric Variable Boxplots")
# print("="*60)

# fig, axes = plt.subplots(2, 4, figsize=(18, 9))
# axes = axes.flatten()
# colors_box = sns.color_palette('Set3', n_colors=len(num_cols))

# for i, col in enumerate(num_cols):
#     ax = axes[i]
#     data = df[col].dropna()
#     bp = ax.boxplot(data, patch_artist=True, notch=False,
#                     boxprops=dict(facecolor=colors_box[i], alpha=0.7),
#                     medianprops=dict(color='crimson', linewidth=2),
#                     whiskerprops=dict(linewidth=1.5),
#                     flierprops=dict(marker='o', markersize=4, alpha=0.5))
#     ax.set_title(col, fontsize=11, fontweight='bold')

#     Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
#     IQR = Q3 - Q1
#     outlier_n = ((data < Q1 - 1.5*IQR) | (data > Q3 + 1.5*IQR)).sum()
#     ax.set_xlabel(f'Outliers: {outlier_n}', fontsize=9)

# for j in range(len(num_cols), len(axes)):
#     axes[j].set_visible(False)

# plt.suptitle('Numeric Variable Boxplots (including outliers)', fontsize=14, fontweight='bold', y=1.01)
# plt.tight_layout()
# plt.show()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 3-2. Detailed outlier analysis (IQR-based)
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("3-3. Outlier Analysis (IQR Method)")
# print("="*60)

# outlier_summary = []
# for col in num_cols:
#     data = df[col].dropna()
#     Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
#     IQR    = Q3 - Q1
#     lower  = Q1 - 1.5 * IQR
#     upper  = Q3 + 1.5 * IQR
#     n_out  = ((data < lower) | (data > upper)).sum()
#     outlier_summary.append({
#         'Variable': col, 'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
#         'Lower bound': lower, 'Upper bound': upper,
#         'Outlier count': n_out, 'Outlier ratio(%)': round(n_out/len(data)*100, 2)
#     })

# out_df = pd.DataFrame(outlier_summary)
# print(out_df.to_string(index=False))

# # Visualize outlier ratio
# fig, ax = plt.subplots(figsize=(10, 4))
# ax.bar(out_df['Variable'], out_df['Outlier ratio(%)'], color='tomato', edgecolor='white')
# ax.set_title('Outlier Ratio by Variable (IQR-based)', fontsize=13, fontweight='bold')
# ax.set_ylabel('Outlier Ratio (%)')
# ax.tick_params(axis='x', rotation=30)
# for i, v in enumerate(out_df['Outlier ratio(%)']):
#     ax.text(i, v + 0.1, f'{v:.1f}%', ha='center', fontsize=9)
# plt.tight_layout()
# plt.show()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 3-3. Normality testing (Shapiro-Wilk / D'Agostino)
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("3-4. Normality Testing")
# print("="*60)

# normality_results = []
# for col in num_cols:
#     data = df[col].dropna()
#     # Shapiro-Wilk for samples <= 5000, D'Agostino above that
#     if len(data) <= 5000:
#         stat, p = shapiro(data)
#         test_name = "Shapiro-Wilk"
#     else:
#         stat, p = normaltest(data)
#         test_name = "D'Agostino"
#     normality_results.append({
#         'Variable': col, 'Test': test_name,
#         'Statistic': round(stat, 4), 'p-value': round(p, 4),
#         'Normal?': 'Normal ✅' if p > 0.05 else 'Non-normal ❌'
#     })

# print(pd.DataFrame(normality_results).to_string(index=False))
# #%%
# # ─────────────────────────────────────────────────────────────
# # 3-4. Total prescription-days bucketing (prescription intensity)
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("3-6. Total Prescription-Days Bucketing")
# print("="*60)

# bins   = [-1, 3, 14, 9999]
# labels = ['Short (0-3 days)', 'Medium (4-14 days)', 'Long (15+ days)']
# df['처방강도'] = pd.cut(df['총처방일수'], bins=bins, labels=labels)
# presc_vc = df['처방강도'].value_counts().sort_index()
# print(presc_vc)

# fig, axes = plt.subplots(1, 2, figsize=(11, 4))
# axes[0].bar(presc_vc.index, presc_vc.values,
#             color=['#A8D8EA', '#AA96DA', '#FCBAD3'], edgecolor='white')
# axes[0].set_title('Distribution by Prescription Intensity', fontsize=13, fontweight='bold')
# axes[0].set_ylabel('Number of Records')
# for i, v in enumerate(presc_vc.values):
#     axes[0].text(i, v + 0.1, f'{v:,}\n({v/len(df)*100:.1f}%)', ha='center', fontsize=10)

# axes[1].pie(presc_vc.values, labels=presc_vc.index, autopct='%1.1f%%',
#             colors=['#A8D8EA', '#AA96DA', '#FCBAD3'], startangle=90)
# axes[1].set_title('Prescription Intensity Ratio', fontsize=13, fontweight='bold')
# plt.tight_layout()
# plt.show()


# # %%
# # ═══════════════════════════════════════════════════════════════
# # ■ SECTION 4. Time Series Analysis
# # ═══════════════════════════════════════════════════════════════

# # ─────────────────────────────────────────────────────────────
# # 4-1. Monthly record-count trend
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("4-1. Monthly Record-Count Trend")
# print("="*60)

# monthly = df.groupby('월').size().reset_index(name='진료건수')
# print(monthly)

# fig, axes = plt.subplots(1, 2, figsize=(13, 4))
# axes[0].plot(monthly['월'], monthly['진료건수'], 'o-', color='steelblue',
#              linewidth=2, markersize=8)
# axes[0].fill_between(monthly['월'], monthly['진료건수'], alpha=0.15, color='steelblue')
# axes[0].set_title('Monthly Record-Count Trend', fontsize=13, fontweight='bold')
# axes[0].set_xlabel('Month')
# axes[0].set_ylabel('Number of Records')
# axes[0].set_xticks(monthly['월'])
# for _, row in monthly.iterrows():
#     axes[0].annotate(f'{int(row["진료건수"]):,}',
#                      (row['월'], row['진료건수']), textcoords='offset points',
#                      xytext=(0, 8), ha='center', fontsize=10)

# axes[1].bar(monthly['월'], monthly['진료건수'], color='steelblue', edgecolor='white')
# axes[1].set_title('Monthly Record Count (bar)', fontsize=13, fontweight='bold')
# axes[1].set_xlabel('Month')
# axes[1].set_ylabel('Number of Records')

# plt.tight_layout()
# plt.show()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 4-2. Record count by day of week
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("4-2. Record Count by Day of Week")
# print("="*60)

# dow_map  = {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri', 5: 'Sat', 6: 'Sun'}
# df['요일'] = df['요양개시일자'].dt.dayofweek.map(dow_map)
# dow_order  = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
# dow_vc     = df['요일'].value_counts().reindex(dow_order).fillna(0)
# print(dow_vc)

# fig, ax = plt.subplots(figsize=(9, 4))
# colors_dow = ['#5B9BD5'] * 5 + ['#ED7D31', '#ED7D31']
# ax.bar(dow_vc.index, dow_vc.values, color=colors_dow, edgecolor='white')
# ax.set_title('Record Count by Day of Week', fontsize=13, fontweight='bold')
# ax.set_ylabel('Number of Records')
# for i, v in enumerate(dow_vc.values):
#     ax.text(i, v + 0.1, f'{int(v):,}', ha='center', fontsize=10)
# plt.tight_layout()
# plt.show()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 4-3. Record count and average prescription days by quarter
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("4-3. Aggregation by Quarter")
# print("="*60)

# quarterly = df.groupby('분기').agg(
#     진료건수=('진료내역일련번호', 'count'),
#     평균처방일수=('총처방일수', 'mean'),
#     평균진료비=('심결요양급여비용총액', 'mean')
# ).reset_index()
# print(quarterly)

# fig, axes = plt.subplots(1, 3, figsize=(15, 4))
# for ax, col, title, color in zip(axes,
#                                   ['진료건수', '평균처방일수', '평균진료비'],
#                                   ['Records by Quarter', 'Avg. Prescription Days by Quarter', 'Avg. Treatment Cost by Quarter'],
#                                   ['steelblue', 'darkorange', 'seagreen']):
#     ax.bar(quarterly['분기'].astype(str) + 'Q', quarterly[col],
#            color=color, edgecolor='white', alpha=0.85)
#     ax.set_title(title, fontsize=12, fontweight='bold')
#     ax.set_ylabel(col)

# plt.suptitle('Quarterly Overview', fontsize=14, fontweight='bold', y=1.02)
# plt.tight_layout()
# plt.show()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 4-4. Daily record-count trend (time series)
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("4-4. Daily Record-Count Trend")
# print("="*60)

# daily = df.groupby('요양개시일자').size().reset_index(name='건수')
# print(f"Average daily record count: {daily['건수'].mean():.1f}")

# fig, ax = plt.subplots(figsize=(14, 4))
# ax.plot(daily['요양개시일자'], daily['건수'], color='steelblue', linewidth=1, alpha=0.8)
# ax.fill_between(daily['요양개시일자'], daily['건수'], alpha=0.1, color='steelblue')

# # 7-day moving average
# daily['MA7'] = daily['건수'].rolling(7, min_periods=1).mean()
# ax.plot(daily['요양개시일자'], daily['MA7'], color='crimson', linewidth=2, label='7-day moving average')
# ax.set_title('Daily Record-Count Trend', fontsize=13, fontweight='bold')
# ax.set_xlabel('Date')
# ax.set_ylabel('Number of Records')
# ax.legend()
# plt.tight_layout()
# plt.show()


# # %%
# # ═══════════════════════════════════════════════════════════════
# # ■ SECTION 5. Cross Analysis (categorical x categorical)
# # ═══════════════════════════════════════════════════════════════
# # ─────────────────────────────────────────────────────────────
# # 5-1. Sex x age-group cross table
# # ─────────────────────────────────────────────────────────────

# # 1. Map and apply age group
# age_map = {
#     1: '00-04', 2: '05-09', 3: '10-14', 4: '15-19', 5: '20-24',
#     6: '25-29', 7: '30-34', 8: '35-39', 9: '40-44', 10: '45-49',
#     11: '50-54', 12: '55-59', 13: '60-64', 14: '65-69', 15: '70-74',
#     16: '75-79', 17: '80-84', 18: '85+'
# }
# df['연령대'] = df['연령대코드'].map(age_map)

# # 2. Prepare and sort the data
# age_order = sorted(df['연령대'].unique())
# ct_plot = pd.crosstab(df['연령대'], df['성별']).reindex(age_order)

# # 3. Draw the chart (removing the empty space on the right)
# if not ct_plot.empty:
#     # Setting figsize to around (10, 6) is a good size for a single chart.
#     fig, ax = plt.subplots(figsize=(12, 6))

#     ct_plot.plot(kind='bar', ax=ax, color=['#5B9BD5', '#ED7D31'],
#                  edgecolor='white', width=0.7)

#     ax.set_title('Sex Distribution by Age Group (count)', fontsize=14, fontweight='bold', pad=20)
#     ax.set_xlabel('Age Group')
#     ax.set_ylabel('Count')
#     ax.legend(title='Sex')
#     plt.xticks(rotation=45) # tilt the age-group labels

#     plt.tight_layout()
#     plt.show()
# else:
#     print("No data to plot.")

# # 4. Print the chi-square test
# ct_chi = pd.crosstab(df['연령대'], df['성별'])
# if ct_chi.shape[0] > 1 and ct_chi.shape[1] > 1:
#     chi2, p, dof, expected = chi2_contingency(ct_chi)
#     print("\n" + "="*50)
#     print(f"Chi-Square Test Result")
#     print("-"*50)
#     print(f"χ² (statistic): {chi2:.4f}")
#     print(f"p-value: {p:.4f}")
#     print(f"Conclusion: {'Significant relationship between sex and age group ✅' if p < 0.05 else 'No significant relationship between sex and age group ❌'}")
#     print("="*50)

# # %%
# # ─────────────────────────────────────────────────────────────
# # 5-2. Sex x region cross analysis
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("5-2. Sex x Region Cross Analysis")
# print("="*60)

# ct_city_gender = pd.crosstab(df['시도'], df['성별'])
# print(ct_city_gender)

# fig, ax = plt.subplots(figsize=(12, 5))
# ct_city_gender.plot(kind='bar', ax=ax, color=['#5B9BD5', '#ED7D31'],
#                     edgecolor='white', width=0.7)
# ax.set_title('Records by Region and Sex', fontsize=13, fontweight='bold')
# ax.set_xlabel('')
# ax.tick_params(axis='x', rotation=45)
# ax.legend(title='Sex')
# plt.tight_layout()
# plt.show()

# # Chi-square
# if ct_city_gender.shape[0] > 1:
#     chi2, p, dof, _ = chi2_contingency(ct_city_gender)
#     print(f"Chi-square test: χ²={chi2:.4f}, p={p:.4f}")


# # %%
# # ─────────────────────────────────────────────────────────────
# # 5-3. Department x sex cross (heatmap)
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("5-3. Department x Sex Heatmap")
# print("="*60)

# ct_dept_gender = pd.crosstab(df['진료과목'], df['성별'])
# ct_dept_pct    = ct_dept_gender.div(ct_dept_gender.sum(axis=1), axis=0) * 100

# fig, axes = plt.subplots(1, 2, figsize=(14, max(5, len(ct_dept_gender)*0.5)))
# sns.heatmap(ct_dept_gender, annot=True, fmt='d', cmap='Blues',
#             ax=axes[0], linewidths=0.5)
# axes[0].set_title('Department x Sex (count)', fontsize=12, fontweight='bold')

# sns.heatmap(ct_dept_pct.round(1), annot=True, fmt='.1f', cmap='RdYlGn',
#             ax=axes[1], linewidths=0.5, vmin=0, vmax=100)
# axes[1].set_title('Department x Sex (ratio %)', fontsize=12, fontweight='bold')
# plt.tight_layout()
# plt.show()


# # %%
# # ═══════════════════════════════════════════════════════════════
# # ■ SECTION 6. Numeric x Categorical Group Comparison
# # ═══════════════════════════════════════════════════════════════
# # ─────────────────────────────────────────────────────────────
# # 6-1. Total prescription-days comparison by region (boxplot + Kruskal-Wallis)
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("6-2. Total Prescription-Days Comparison by Region")
# print("="*60)

# city_order = df.groupby('시도')['총처방일수'].median().sort_values(ascending=False).index

# fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# sns.boxplot(x='시도', y='총처방일수', data=df, order=city_order,
#             palette='viridis', ax=axes[0])
# axes[0].set_title('Total Prescription-Days Distribution by Region', fontsize=12, fontweight='bold')
# axes[0].tick_params(axis='x', rotation=45)

# city_mean = df.groupby('시도')['총처방일수'].mean().reindex(city_order)
# axes[1].bar(range(len(city_mean)), city_mean.values,
#             color=sns.color_palette('viridis', n_colors=len(city_mean)), edgecolor='white')
# axes[1].set_xticks(range(len(city_mean)))
# axes[1].set_xticklabels(city_mean.index, rotation=45)
# axes[1].set_title('Avg. Total Prescription-Days by Region', fontsize=12, fontweight='bold')
# axes[1].set_ylabel('Avg. Prescription Days')

# plt.tight_layout()
# plt.show()

# # Kruskal-Wallis test
# city_groups = [df[df['시도'] == c]['총처방일수'].dropna() for c in df['시도'].unique()]
# city_groups = [g for g in city_groups if len(g) > 0]
# if len(city_groups) >= 2:
#     stat, p = kruskal(*city_groups)
#     print(f"Kruskal-Wallis test: H={stat:.4f}, p={p:.4f}")
#     print("-> Difference in prescription days across regions is", "significant ✅" if p < 0.05 else "not significant ❌")

# # %%
# # ═══════════════════════════════════════════════════════════════
# # ■ SECTION 7. Treatment Cost Analysis
# # ═══════════════════════════════════════════════════════════════

# # ─────────────────────────────────────────────────────────────
# # 7-1. Treatment-cost composition analysis
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("8-1. Treatment-Cost Composition Analysis")
# print("="*60)

# cost_cols = ['심결본인부담금', '심결보험자부담금']
# cost_cols  = [c for c in cost_cols if c in df.columns]

# if cost_cols:
#     total_cost = df[cost_cols].sum()
#     print(total_cost)
#     print(f"\nOut-of-pocket ratio: {total_cost['심결본인부담금'] / total_cost.sum() * 100:.1f}%" if '심결본인부담금' in total_cost else "")

#     fig, axes = plt.subplots(1, 2, figsize=(12, 5))

#     # Overall pie
#     axes[0].pie(total_cost.values, labels=['Out-of-pocket', 'Insurer-paid'],
#                 autopct='%1.1f%%', colors=['#FF9999', '#66B3FF'],
#                 startangle=90, explode=(0.05, 0))
#     axes[0].set_title('Overall Treatment-Cost Composition', fontsize=13, fontweight='bold')

#     # Stacked bar of average treatment cost by sex
#     cost_gender = df.groupby('성별')[cost_cols].mean()
#     cost_gender.plot(kind='bar', stacked=True, ax=axes[1],
#                      color=['#FF9999', '#66B3FF'], edgecolor='white')
#     axes[1].set_title('Avg. Treatment-Cost Composition by Sex', fontsize=13, fontweight='bold')
#     axes[1].set_ylabel('Average Cost (KRW)')
#     axes[1].tick_params(axis='x', rotation=0)
#     axes[1].legend(['Out-of-pocket', 'Insurer-paid'])

#     plt.suptitle('Treatment-Cost Composition Analysis', fontsize=14, fontweight='bold', y=1.02)
#     plt.tight_layout()
#     plt.show()


# # %%
# # ─────────────────────────────────────────────────────────────
# # 7-2. Average treatment cost by age group
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("8-2. Average Treatment Cost by Age Group")
# print("="*60)

# # Re-index using age_map.values() as the actual age-group label list.
# # If age_map is a list, use it as-is; if it's a dict, use .values().
# age_order = list(age_map.values())

# age_cost = df.groupby('연령대')['심결요양급여비용총액'].agg(['mean', 'median', 'std'])\
#              .reindex(age_order).dropna()

# print(age_cost.round(0))

# # Check there's data before plotting
# if not age_cost.empty:
#     fig, ax = plt.subplots(figsize=(12, 5))
#     x = range(len(age_cost))
#     w = 0.35

#     ax.bar([i - w/2 for i in x], age_cost['mean'], width=w,
#            label='Mean', color='steelblue', edgecolor='white', alpha=0.85)
#     ax.bar([i + w/2 for i in x], age_cost['median'], width=w,
#            label='Median', color='darkorange', edgecolor='white', alpha=0.85)

#     ax.set_xticks(x)
#     ax.set_xticklabels(age_cost.index, rotation=45)
#     ax.set_title('Mean vs. Median Treatment Cost by Age Group', fontsize=13, fontweight='bold')
#     ax.set_ylabel('Treatment Cost (KRW)')
#     ax.legend()

#     plt.tight_layout()
#     plt.show()
# else:
#     print("No data to display. Check that the '연령대' column's values match age_map's values.")

# %%

# # %%
# # ═══════════════════════════════════════════════════════════════
# # ■ SECTION 8. Combined Dashboard (summary visualization)
# # ═══════════════════════════════════════════════════════════════
# print("\n" + "="*60)
# print("10. Combined EDA Summary Dashboard")
# print("="*60)

# fig = plt.figure(figsize=(20, 22))
# fig.suptitle('NHIS Treatment History EDA - Combined Dashboard', fontsize=18, fontweight='bold', y=0.98)

# # [1] Sex pie
# ax1 = fig.add_subplot(4, 4, 1)
# gender_vc2 = df['성별'].value_counts()
# ax1.pie(gender_vc2.values, labels=gender_vc2.index, autopct='%1.0f%%',
#         colors=['#5B9BD5', '#ED7D31'], startangle=90)
# ax1.set_title('① Sex Ratio', fontweight='bold')

# # [2] Age group distribution
# ax2 = fig.add_subplot(4, 4, 2)
# age_vc2 = df['연령대'].value_counts().reindex(age_map)
# ax2.bar(range(len(age_vc2)), age_vc2.values,
#         color=sns.color_palette('mako_r', n_colors=len(age_vc2)), edgecolor='white')
# ax2.set_xticks(range(len(age_vc2)))
# ax2.set_xticklabels(age_vc2.index, rotation=90, fontsize=7)
# ax2.set_title('② Age Group Distribution', fontweight='bold')

# # [3] Region distribution
# ax3 = fig.add_subplot(4, 4, 3)
# city_vc2 = df['시도'].value_counts()
# ax3.barh(city_vc2.index[::-1], city_vc2.values[::-1],
#          color=sns.color_palette('Set2', n_colors=len(city_vc2))[::-1])
# ax3.set_title('③ Distribution by Region', fontweight='bold')

# # [4] Monthly trend
# ax4 = fig.add_subplot(4, 4, 4)
# monthly2 = df.groupby('월').size()
# ax4.plot(monthly2.index, monthly2.values, 'o-', color='steelblue', linewidth=2)
# ax4.fill_between(monthly2.index, monthly2.values, alpha=0.15, color='steelblue')
# ax4.set_title('④ Monthly Record Count', fontweight='bold')
# ax4.set_xlabel('Month')

# # [5] Total prescription-days histogram
# ax5 = fig.add_subplot(4, 4, 5)
# ax5.hist(df['총처방일수'].dropna(), bins=20, color='darkorange', edgecolor='white', alpha=0.8)
# ax5.axvline(df['총처방일수'].mean(), color='red', linestyle='--', label=f'Mean {df["총처방일수"].mean():.1f} days')
# ax5.set_title('⑤ Total Prescription-Days Distribution', fontweight='bold')
# ax5.legend(fontsize=8)

# # [6] Treatment-cost histogram
# ax6 = fig.add_subplot(4, 4, 6)
# ax6.hist(df['심결요양급여비용총액'].dropna(), bins=20, color='seagreen', edgecolor='white', alpha=0.8)
# ax6.axvline(df['심결요양급여비용총액'].mean(), color='red', linestyle='--', label=f'Mean {df["심결요양급여비용총액"].mean():,.0f} KRW')
# ax6.set_title('⑥ Treatment-Cost Distribution', fontweight='bold')
# ax6.legend(fontsize=7)

# # [7] Prescription-intensity pie
# ax7 = fig.add_subplot(4, 4, 7)
# presc_vc2 = df['처방강도'].value_counts().sort_index()
# ax7.pie(presc_vc2.values, labels=presc_vc2.index, autopct='%1.0f%%',
#         colors=['#A8D8EA', '#AA96DA', '#FCBAD3'])
# ax7.set_title('⑦ Prescription Intensity Ratio', fontweight='bold')

# # [8] Day-of-week distribution
# ax8 = fig.add_subplot(4, 4, 8)
# dow_vc2 = df['요일'].value_counts().reindex(dow_order).fillna(0)
# colors_d = ['#5B9BD5'] * 5 + ['#ED7D31', '#ED7D31']
# ax8.bar(dow_vc2.index, dow_vc2.values, color=colors_d, edgecolor='white')
# ax8.set_title('⑧ Distribution by Day of Week', fontweight='bold')

# # [9] Sex x prescription-intensity stacked bar
# ax9 = fig.add_subplot(4, 4, 9)
# ct9 = pd.crosstab(df['성별'], df['처방강도'], normalize='index') * 100
# ct9.plot(kind='bar', stacked=True, ax=ax9,
#          color=['#A8D8EA', '#AA96DA', '#FCBAD3'], edgecolor='white')
# ax9.set_title('⑨ Prescription Intensity Ratio by Sex', fontweight='bold')
# ax9.tick_params(axis='x', rotation=0)
# ax9.set_ylabel('%')

# # [10] Average prescription days by region
# ax10 = fig.add_subplot(4, 4, 10)
# city_presc2 = df.groupby('시도')['총처방일수'].mean().sort_values()
# ax10.barh(city_presc2.index, city_presc2.values,
#           color=sns.color_palette('viridis', n_colors=len(city_presc2)), edgecolor='white')
# ax10.set_title('⑩ Avg. Prescription Days by Region', fontweight='bold')

# # [11] Correlation heatmap (brief)
# ax11 = fig.add_subplot(4, 4, 11)
# mini_corr = df[['총처방일수', '요양일수', '심결요양급여비용총액', '심결본인부담금',
#                 '심결보험자부담금', '성별코드', '연령대코드']].corr()
# sns.heatmap(mini_corr, annot=True, fmt='.1f', cmap='RdYlBu_r', center=0,
#             square=True, linewidths=0.5, ax=ax11, annot_kws={'size': 7},
#             cbar=False)
# ax11.set_title('⑪ Correlation Heatmap', fontweight='bold')
# ax11.tick_params(axis='x', rotation=45, labelsize=7)
# ax11.tick_params(axis='y', labelsize=7)

# # [12] Daily trend + moving average
# ax13 = fig.add_subplot(4, 1, 4)
# daily2 = df.groupby('요양개시일자').size().reset_index(name='건수')
# daily2['MA7'] = daily2['건수'].rolling(7, min_periods=1).mean()
# ax13.plot(daily2['요양개시일자'], daily2['건수'],
#           color='steelblue', linewidth=1, alpha=0.5, label='Daily')
# ax13.plot(daily2['요양개시일자'], daily2['MA7'],
#           color='crimson', linewidth=2, label='7-day moving average')
# ax13.fill_between(daily2['요양개시일자'], daily2['건수'], alpha=0.08, color='steelblue')
# ax13.set_title('⑬ Daily Record-Count Trend', fontweight='bold')
# ax13.set_xlabel('Date')
# ax13.set_ylabel('Number of Records')
# ax13.legend()

# plt.tight_layout(rect=[0, 0, 1, 0.97])
# plt.savefig('data/EDA_dashboard.png', dpi=150, bbox_inches='tight')
# plt.show()
# print("Dashboard saved: EDA_dashboard.png")


# # %%
# # ─────────────────────────────────────────────────────────────
# # Print the final EDA summary report
# # ─────────────────────────────────────────────────────────────
# print("\n" + "="*60)
# print("  EDA Final Summary Report")
# print("="*60)

# print(f"""
# ■ Data Overview
#   - Total records        : {len(df):,}
#   - Unique patients       : {df['가입자일련번호'].nunique():,}
#   - Avg. records per patient : {df.groupby('가입자일련번호').size().mean():.2f}
#   - Treatment period      : {df['요양개시일자'].min().date()} ~ {df['요양개시일자'].max().date()}

# ■ Demographic Characteristics
#   - Sex ratio   : {(df['성별'].value_counts(normalize=True)*100).round(1).to_dict()}
#   - Most common age group: {df['연령대'].value_counts().index[0] if df['연령대'].nunique() > 0 else 'N/A'}
#   - Most common region  : {df['시도'].value_counts().index[0]}

# ■ Treatment Characteristics
#   - Avg. total prescription days: {df['총처방일수'].mean():.1f} days (median {df['총처방일수'].median():.1f} days)
#   - Long-prescription (15+ days) ratio: {(df['처방강도'] == 'Long (15+ days)').mean()*100:.1f}%
#   - Most common form  : {df['서식'].value_counts().index[0] if df['서식'].nunique() > 0 else 'N/A'}
#   - Most common department  : {df['진료과목'].value_counts().index[0] if df['진료과목'].nunique() > 0 else 'N/A'}

# ■ Treatment Cost
#   - Avg. total treatment cost : {df['심결요양급여비용총액'].mean():,.0f} KRW
#   - Median total treatment cost: {df['심결요양급여비용총액'].median():,.0f} KRW
#   - Avg. out-of-pocket cost: {df['심결본인부담금'].mean():,.0f} KRW ({df['심결본인부담금'].mean()/df['심결요양급여비용총액'].mean()*100:.1f}%)

# ■ Outliers
#   - Total prescription-days outliers: {((df['총처방일수'] > df['총처방일수'].quantile(0.75) + 1.5*(df['총처방일수'].quantile(0.75)-df['총처방일수'].quantile(0.25)))).sum()}
#   - Treatment-cost outliers   : {((df['심결요양급여비용총액'] > df['심결요양급여비용총액'].quantile(0.75) + 1.5*(df['심결요양급여비용총액'].quantile(0.75)-df['심결요양급여비용총액'].quantile(0.25)))).sum()}
# """)


# %%


#%%
"""
==============================================================
 PART 2. Load Data & Make a Working Copy
==============================================================
 2-1. Load data
 2-2. Make a copy
==============================================================
"""

# data_path = "data/국민건강보험공단_진료내역정보_2023.CSV"
# # Adjust this to wherever you saved the data

# raw_df = pd.read_csv(data_path, encoding="CP949")
# raw_df
# #%%
# # Make a copy
# df=raw_df.copy()
# print("Copy created successfully")
# print(f"Number of data rows: {len(df):,}")
# #%%
# print("\n" + "="*60)
# print("1-1. Basic Info Summary")
# print("="*60)
# print(f"Total records      : {len(df):,}")
# print(f"Unique patients     : {df['가입자일련번호'].nunique():,}")
# print(f"Number of columns   : {df.shape[1]}")
# print(f"Reference year      : {df['기준년도'].unique()}")
# print(f"Treatment period    : {df['요양개시일자'].min().date()} ~ {df['요양개시일자'].max().date()}")
# df.info()


"""# ↑ Warning: if you uncomment the EDA above, the ML won't run (variables have changed)"""




#%%
# Per the National Health Information Data manual:
# missing values in the secondary diagnosis code are marked 'ZZ' or '-'
print(len(df.loc[df["부상병코드"].str.match(r"ZZ")]))
print(len(df.loc[df["부상병코드"].str.match(r"-")]))

# %%
"""
==============================================================
 PART 4 Preprocessing
==============================================================
 4-1. Descriptive statistics (TableOne)
 4-2. Distribution visualization
      - Sleep disorder by sex / age group
      - Parkinson's by sex / age group
      - Alzheimer's by sex / age group
      - Parkinson's/Alzheimer's incidence rate by sleep disorder subtype
      - Correlation heatmap
      - Age distribution by sleep disorder subtype (heatmap / boxplot)
==============================================================
"""
# %%
raw_df = pd.read_csv(data_path, encoding="CP949")
raw_df

df = raw_df.copy()
print(f"Data load complete: {df.shape[0]:,} rows x {df.shape[1]} columns")
#%%

# """# 2. Data preprocessing"""
# #-------------------------------------------------------------------------------------
# """## Extract age 50+"""

# ---------------------------------------------------------
# [Added] Filter to the age-50+ target population (analysis preprocessing step)
# ---------------------------------------------------------

# df_filtered = df[df['연령대코드'] >= 11].copy()

# print(f"Count before filtering: {len(df)}")
# print(f"Count age 50+: {len(df_filtered)}")
# print(f"Count excluded: {len(df) - len(df_filtered)}")

# # Subsequent analysis uses df filtered to age 50+
# df = df_filtered
# ---------------------------------------------------------
#%%
"""## 2-1. Process code-encoded variables"""
#-------------------------------------------------------------------------------------
#%%
df.info()
#%%
# Age-group code mapping (1: age 0-4, ..., 18: age 85+)
# Need to convert the code numbers to actual age-group names for readability of results
age_map = {
    1: '00-04세', 2: '05-09세', 3: '10-14세', 4: '15-19세', 5: '20-24세',
    6: '25-29세', 7: '30-34세', 8: '35-39세', 9: '40-44세', 10: '45-49세',
    11: '50-54세', 12: '55-59세', 13: '60-64세', 14: '65-69세', 15: '70-74세',
    16: '75-79세', 17: '80-84세', 18: '85세이상'
}
df['연령대'] = df['연령대코드'].map(age_map)

df['연령대'].value_counts().sort_index()
#%%
# Process the sex code
df['성별'] = df['성별코드'].map({1: '남자', 2: '여자'})

df['성별'].value_counts()
#%%
# Process the region code
city_map = {
    11: '서울특별시', 26: '부산광역시', 27: '대구광역시', 28: '인천광역시', 29: '광주광역시', 30: '대전광역시', 31: '울산광역시', 36: '세종특별자치시', 41: '경기도', 42: '강원도', 43: '충청북도', 44: '충청남도', 45: '전라북도', 46: '전라남도', 47: '경상북도', 48: '경상남도', 49: '제주특별자치도'
}
df['시도'] = df['시도코드'].map(city_map)

df['시도'].value_counts().sort_index()
#%%
# Process the form code
# Form code: a classification code distinguishing inpatient from outpatient
form_map = {
    2: '의과 입원', 3: '의과 외래', 6: '조산원 입원', 7: '보건기관 입원', 8: '보건기관 외래', 9: '정신과 낮병동', 10: '정신과 입원', 11: '정신과 외래', 'ZZ': '결측', '-': '해당사항 없음'
}
df['서식'] = df['서식코드'].map(form_map)

df['서식'].value_counts().sort_index()
#%%
# Process the department code
dept_map = {
    0: '일반의', 1: '내과', 2: '신경과', 3: '정신과', 4: '외과',
    5: '정형외과', 6: '신경외과', 7: '흉부외과', 8: '성형외과',
    9: '마취통증의학과', 10: '산부인과', 11: '소아청소년과', 12: '안과',
    13: '이비인후과', 14: '피부과', 15: '비뇨기과', 16: '영상의학과', 17: '방사선 종양학과', 18: '병리과', 19: '진단검사의학과', 20: '결핵과',
    21: '재활의학과', 22: '핵의학과', 23: '가정의학과', 24: '응급의학과', 25: '산업의학과', 26: '예방의학과', 50: '구강악안면외과', 51: '치과보철과', 52: '치과교정과', 53: '소아치과', 54: '치주과', 55: '치과보존과', 56: '구강내과', 57: '구강악안면방사선과', 58: '구강병리과', 59: '예방치과', 80: '한방내과', 81: '한방부인과', 82: '한방소아과', 83: '한방안과, 이비인', 84: '한방신경정신과', 85: '침구과', 86: '한방재활의학과', 87: '사상체질과', 88: '한방응급', 'ZZ': '결측', '-': '해당사항없음'
}

df['진료과목'] = df['진료과목코드'].map(dept_map)

df['진료과목'].value_counts()
#%%
"""## 2-2. Convert the date"""
#-------------------------------------------------------------------------------------

# Required for sorting and selecting the earliest diagnosis date
df['요양개시일자'] = pd.to_datetime(df['요양개시일자'], errors='coerce')

df.info()


#%%
"""(Added) 2-3. Build patient_df """
#-------------------------------------------------------------------------------------

# 1. Function to check disease presence from diagnosis codes
def check_disease(df, disease_codes):
    is_main = df['주상병코드'].str.startswith(disease_codes, na=False)
    is_sub = df['부상병코드'].str.startswith(disease_codes, na=False)
    return is_main | is_sub

# 2. Create diagnosis flag columns
df['알츠하이머_진단'] = check_disease(df, ('G30')).astype(int)
df['파킨슨_진단']    = check_disease(df, ('G20')).astype(int)
df['Par_Alz_진단']   = ((df['알츠하이머_진단'] == 1) | (df['파킨슨_진단'] == 1)).astype(int)
df['수면장애_진단']  = check_disease(df, ('G47')).astype(int)
df['고혈압_진단']    = check_disease(df, ('I10','I11','I12','I13','I14','I15')).astype(int)
df['지질대사_진단']  = check_disease(df, ('E78')).astype(int)
df['당뇨병_진단']    = check_disease(df, ('E11')).astype(int)
df['기관지염_진단']  = check_disease(df, ('J20')).astype(int)
df['무릎관절증_진단']= check_disease(df, ('M17')).astype(int)
df['등통증_진단']    = check_disease(df, ('M54')).astype(int)
df['성별_남성여부']  = df['성별코드'].apply(lambda x: 1 if x == 1 else 0)
df['총처방일수']     = pd.to_numeric(df['총처방일수'], errors='coerce').fillna(0)

# 3. Summarize at the patient level -> build patient_df
patient_df = df.groupby('가입자일련번호').agg({
    '성별_남성여부': 'max',
    '연령대코드':   'max',
    '총처방일수':   'sum',
    '고혈압_진단':  'max',
    '지질대사_진단':'max',
    '당뇨병_진단':  'max',
    '기관지염_진단':'max',
    '무릎관절증_진단':'max',
    '등통증_진단':  'max',
    '수면장애_진단':'max',
    '알츠하이머_진단':'max',
    '파킨슨_진단':  'max',
    'Par_Alz_진단': 'max'
}).reset_index()
patient_df.rename(columns={'연령대코드': '연령'}, inplace=True)

print(f"patient_df created successfully: {len(patient_df)} patients")

#%%
"""## (Revised) 3-2. Effect of Sleep
Sleep's influence on Alzheimer's and Parkinson's disease is greater than that of other variables (sex, age, other chronic diseases, etc.)

* Odds Ratio
* Multiple logistic regression
* Forest Plot graph
"""
#-------------------------------------------------------------------------------------

def run_regression_analysis(df, target_col):
    feature_cols = [
        '성별_남성여부', '연령', '총처방일수',
        '고혈압_진단', '지질대사_진단', '당뇨병_진단',
        '기관지염_진단', '무릎관절증_진단', '등통증_진단', '수면장애_진단'
    ]
    X = sm.add_constant(df[feature_cols].astype(float))
    y = df[target_col].astype(float)

    try:
        model = sm.Logit(y, X).fit(disp=0)
        odds_df = np.exp(model.conf_int())
        odds_df['Odds Ratio'] = np.exp(model.params)
        odds_df.columns = ['2.5%', '97.5%', 'Odds Ratio']
        return odds_df.drop('const'), model.summary()
    except Exception as e:
        return None, f"Analysis failed: {e}"
#%%
#[Analysis 1] Logistic regression (factors affecting neurodegenerative disease onset) ---

# 1. Set the analysis target
target_title = 'Factors Affecting Neurodegenerative Disease Onset'
target_col = 'Par_Alz_진단'

# 2. Run the regression
odds_res, summary = run_regression_analysis(patient_df, target_col)

# 3. Visualize (produce a single chart)
plt.figure(figsize=(8, 7))

if odds_res is not None:
    # Sort by odds ratio
    odds_res = odds_res.sort_values(by='Odds Ratio', ascending=True)

    # Compute confidence-interval error bars
    errors = [
        odds_res['Odds Ratio'] - odds_res['2.5%'],
        odds_res['97.5%'] - odds_res['Odds Ratio']
    ]

    # Draw the error-bar plot
    plt.errorbar(
        odds_res['Odds Ratio'], odds_res.index,
        xerr=errors, fmt='o', color='crimson',
        capsize=5, markersize=8
    )

    # Set the reference line (OR=1)
    plt.axvline(1, color='black', linestyle='--')

    # Set the title and labels
    plt.title(f'Factors Affecting {target_title}\n(Odds Ratio)', fontsize=14, fontweight='bold')
    plt.xlabel('Odds Ratio (Risk)', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.5)

else:
    # Print a message if analysis isn't possible
    plt.text(0.5, 0.5, f'Analysis failed\n{summary}', ha='center', va='center')
    plt.title(target_title)

plt.tight_layout()
plt.show()

# 4. Print a summary of the numeric results
print(f"\n{'='*40}")
print(f"[{target_title}] Logistic Regression Result Summary")
print('='*40)
print(summary)
#%%
#%%
# Multicollinearity check: all VIF values are below 5, so no multicollinearity issue
# VIF (Variance Inflation Factor): how well one independent variable can be predicted by the others
from statsmodels.stats.outliers_influence import variance_inflation_factor

feature_cols = [
    '성별_남성여부', '연령', '총처방일수',
    '고혈압_진단', '지질대사_진단', '당뇨병_진단',
    '기관지염_진단', '무릎관절증_진단', '등통증_진단', '수면장애_진단'
]

X_vif = patient_df[feature_cols].astype(float)
vif_df = pd.DataFrame({
    'Variable': feature_cols,
    'VIF': [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
})
print(vif_df.sort_values('VIF', ascending=False))
#%%
"""## 3-3. Extract all sleep records"""
#-------------------------------------------------------------------------------------

# ---------------------------------------------------------
# [Group 1] Unique patients with sleep disorder (G47) as either the primary or secondary diagnosis
# ---------------------------------------------------------
# Extract all rows matching the condition from the original df
cond_sleep_any = (df['주상병코드'].str.contains('G47')) | \
                 (df['부상병코드'].str.contains('G47'))
sleep_any_df = df[cond_sleep_any].copy()

# Deduplicate: sort by patient, keep only the first (earliest) treatment record
sleep_any_unique = sleep_any_df.sort_values(by=['가입자일련번호', '요양개시일자'])\
                               .drop_duplicates(subset=['가입자일련번호'], keep='first')

# sleep_any_df

sleep_any_unique
#%%
"""## 3-4. Extract all Parkinson's records"""
#------------------------------------------------------------------------------------

# ---------------------------------------------------------
# [Group 2] Unique patients with Parkinson's disease (G20) as either the primary or secondary diagnosis
# ---------------------------------------------------------
# Extract all rows matching the condition from the original df
cond_parkinson_any = (df['주상병코드'].str.contains('G20')) | \
                 (df['부상병코드'].str.contains('G20'))
parkinson_any_df = df[cond_parkinson_any].copy()

#%%
parkinson_any_df

#%%

# Deduplicate: sort by patient, keep only the first (earliest) treatment record
parkinson_any_unique = parkinson_any_df.sort_values(by=['가입자일련번호', '요양개시일자'])\
                               .drop_duplicates(subset=['가입자일련번호'], keep='first')
# Check the result
print(f"Unique Parkinson's disease (G20) patients: {len(parkinson_any_unique)}")

parkinson_any_unique[['가입자일련번호','성별','연령대', '주상병코드','부상병코드','총처방일수']]
#%%

"""## 3-5. Extract all Alzheimer's records"""
#-------------------------------------------------------------------------------------

# ---------------------------------------------------------
# [Group 3] Unique patients with Alzheimer's disease (G30) as either the primary or secondary diagnosis
# ---------------------------------------------------------
# Extract all rows matching the condition from the original df
cond_alzheimer_any = (df['주상병코드'].str.contains('G30')) | \
                 (df['부상병코드'].str.contains('G30'))
alzheimer_any_df = df[cond_alzheimer_any].copy()

# Deduplicate: sort by patient, keep only the first (earliest) treatment record
alzheimer_any_unique = alzheimer_any_df.sort_values(by=['가입자일련번호', '요양개시일자'])\
                               .drop_duplicates(subset=['가입자일련번호'], keep='first')

alzheimer_any_unique
#%%
"""## 3-6. Extract sleep & (Parkinson's | Alzheimer's)"""
#------------------------------------------------------------------------------------

# 0. Data preprocessing: reliably convert the date and diagnosis-code types
df['요양개시일자'] = pd.to_datetime(df['요양개시일자'], errors='coerce')
df['주상병코드'] = df['주상병코드'].astype(str)
df['부상병코드'] = df['부상병코드'].astype(str)

# 1. Extract per-disease patient ID lists
# Get the unique IDs of sleep-disorder (G47), Parkinson's (G20), Alzheimer's (G30) patients
sleep_ids = df[df['주상병코드'].str.contains('G47', na=False) |
               df['부상병코드'].str.contains('G47', na=False)]['가입자일련번호'].unique()

### The "_family" suffix is meant to mean "patients belonging to the broad category (family) of G20 (Parkinson's) or G30 (Alzheimer's)"
parkinson_family_ids = df[df['주상병코드'].str.contains('G20', na=False) |
                         df['부상병코드'].str.contains('G20', na=False)]['가입자일련번호'].unique()

alzheimer_family_ids = df[df['주상병코드'].str.contains('G30', na=False) |
                          df['부상병코드'].str.contains('G30', na=False)]['가입자일련번호'].unique()

# 2. Find the intersection (ID-based matching)
sleep_and_pd = set(sleep_ids) & set(parkinson_family_ids)
sleep_and_ad = set(sleep_ids) & set(alzheimer_family_ids)

# 3. Build the data for detailed-code analysis
sleep_history = df[df['가입자일련번호'].isin(sleep_ids)].copy()

def get_sleep_code(row):
    # Find a code starting with G47 among the primary/secondary diagnoses and return its first 4 characters
    for c in [row['주상병코드'], row['부상병코드']]:
        if 'G47' in c:
            code_4 = c[:4]
            # If it's exactly the 3-character 'G47' -> treat as a data typo, correct to G470 (insomnia)
            if code_4 == 'G47':
                return 'G470'
            return code_4
    return None

sleep_history['수면세부코드'] = sleep_history.apply(get_sleep_code, axis=1)

# [Key] Keep only one representative sleep code per patient (based on the earliest diagnosis date)
patient_sleep_map = sleep_history.dropna(subset=['수면세부코드'])\
                    .sort_values('요양개시일자')\
                    .drop_duplicates('가입자일련번호')[['가입자일련번호', '수면세부코드']]

#%%
# 4. Aggregate the final results and flag disease onset
patient_sleep_map['is_parkinson_family'] = patient_sleep_map['가입자일련번호'].isin(sleep_and_pd)
patient_sleep_map['is_alzheimer_family'] = patient_sleep_map['가입자일련번호'].isin(sleep_and_ad)

final_result = patient_sleep_map.groupby('수면세부코드').agg({
    'is_parkinson_family': 'sum',
    'is_alzheimer_family': 'sum',
    '가입자일련번호': 'count'
}).rename(columns={'가입자일련번호': '전체수면환자수'})

# 5. Compute the incidence rate (%)
final_result['파킨슨_발병률(%)'] = (final_result['is_parkinson_family'] / final_result['전체수면환자수'] * 100).round(2)
final_result['알츠하이머_발병률(%)'] = (final_result['is_alzheimer_family'] / final_result['전체수면환자수'] * 100).round(2)

print("\n[Analysis of progression to G20/G30-family disease by sleep-disorder subtype]")
print(final_result.sort_values('파킨슨_발병률(%)', ascending=False))
#%%
final_result
#%%
#%%
# 4-1. Descriptive statistics (TableOne)

# [Key] Keep only one representative sleep code per patient (based on the earliest diagnosis date)
sleep_any_unique_map = sleep_history.dropna(subset=['수면세부코드'])\
                    .sort_values('요양개시일자')\
                    .drop_duplicates('가입자일련번호')

# 1 if sleep disorder and Parkinson's, 0 if sleep disorder only
sleep_any_unique_map['is_parkinson'] = sleep_any_unique_map['가입자일련번호'].isin(sleep_and_pd).astype(int)

# 1 if sleep disorder and Alzheimer's, 0 if sleep disorder only
sleep_any_unique_map['is_alzheimer'] = sleep_any_unique_map['가입자일련번호'].isin(sleep_and_ad).astype(int)

# 1 if sleep disorder and (Parkinson's or Alzheimer's), 0 if sleep disorder only
sleep_any_unique_map['is_par_alz'] = (
    sleep_any_unique_map['가입자일련번호'].isin(sleep_and_pd) |
    sleep_any_unique_map['가입자일련번호'].isin(sleep_and_ad)
).astype(int)

# %%
# Select the variables to use in the analysis
selected_cols = ['성별', '연령대', '시도', '서식', '진료과목', '수면세부코드',
                 '요양일수', '입내원일수', '심결가산율', '심결요양급여비용총액',
                 '심결본인부담금', '심결보험자부담금', '총처방일수',
                 'is_parkinson', 'is_alzheimer', 'is_par_alz']

df_table1 = sleep_any_unique_map[selected_cols]

# Categorical variables
categorical = ['성별', '연령대', '시도', '서식', '진료과목', '수면세부코드',
               'is_parkinson', 'is_alzheimer', 'is_par_alz']

# Non-normally-distributed variables (shown as median/IQR)
nonnormal = ['요양일수', '입내원일수', '심결요양급여비용총액',
             '심결본인부담금', '심결보험자부담금', '총처방일수']

# %%
# Example 1: simple summary table


table1 = TableOne(df_table1, columns=selected_cols, categorical=categorical,
                  nonnormal=nonnormal, dip_test=True, normal_test=True,
                  tukey_test=True, show_histograms=True, pval=False)

print(table1.tabulate(tablefmt="github"))

# Uncomment below to save to Excel
# table1.to_excel('table1_stratified_by_disease.xlsx')

# %%
# Example 2: table stratified by disease status (is_par_alz)
selected_cols2 = ['성별', '연령대', '시도', '서식', '진료과목', '수면세부코드',
                  '요양일수', '입내원일수', '심결가산율', '심결요양급여비용총액',
                  '심결본인부담금', '심결보험자부담금', '총처방일수', 'is_par_alz']
categorical2    = ['성별', '연령대', '시도', '서식', '진료과목', '수면세부코드']
nonnormal2      = ['요양일수', '입내원일수', '심결요양급여비용총액',
                   '심결본인부담금', '심결보험자부담금', '총처방일수']

table2 = TableOne(df_table1, columns=selected_cols2, categorical=categorical2,
                  nonnormal=nonnormal2, groupby='is_par_alz',
                  pval=True, htest_name=True)

print(table2.tabulate(tablefmt="github"))

# Uncomment below to save to Excel
# table2.to_excel('table2_stratified_by_disease_over50.xlsx')


# %%
# 3-3. Distribution visualization
# ── [1] Sleep disorder x sex ──────────────────────────────────────
gender_counts = sleep_any_unique['성별'].value_counts()
total_count   = len(sleep_any_unique)

plt.figure(figsize=(7, 7))
plt.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%',
        startangle=90, colors=['#ff9999', '#66b3ff'], explode=(0.05, 0))
plt.text(0, -1.2, f'Total patients = {total_count:,}',
         ha='center', va='center', fontsize=13, fontweight='bold',
         bbox=dict(facecolor='white', alpha=0.5, edgecolor='gray', boxstyle='round,pad=0.5'))
plt.title('Sex Ratio for Sleep Disorders', fontsize=15)
plt.show()

# %%
# ── [2] Sleep disorder x age group ─────────────────────────────────────
total_n   = len(sleep_any_unique)
age_order = sorted(sleep_any_unique['연령대'].unique())
mako_colors = sns.color_palette('mako_r', n_colors=18)

plt.figure(figsize=(12, 6))
ax = sns.countplot(data=sleep_any_unique, x='연령대', order=age_order,
                   palette=mako_colors, hue='연령대', hue_order=age_order, legend=False)
plt.text(0.25, 0.95, f'Total patients = {total_n:,}',
         transform=ax.transAxes, ha='right', va='top', fontsize=13, fontweight='bold',
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.5'))
plt.title('Sleep Disorder Distribution by Age Group', fontsize=15, pad=20)
plt.xlabel('Age Group', fontsize=12)
plt.ylabel('Number of Patients', fontsize=12)
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# %%
# ── [3] Parkinson's x sex ────────────────────────────────────────
gender_counts = parkinson_any_unique['성별'].value_counts()
total_count   = len(parkinson_any_unique)

plt.figure(figsize=(7, 7))
plt.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%',
        startangle=90, colors=['#ff9999', '#66b3ff'], explode=(0.05, 0))
plt.text(0, -1.2, f'Total patients = {total_count:,}',
         ha='center', va='center', fontsize=13, fontweight='bold',
         bbox=dict(facecolor='white', alpha=0.5, edgecolor='gray', boxstyle='round,pad=0.5'))
plt.title("Sex Ratio for Parkinson's Disease", fontsize=15)
plt.show()

# %%
# ── [4] Parkinson's x age group ───────────────────────────────────────
total_n   = len(parkinson_any_unique)
age_order = sorted(parkinson_any_unique['연령대'].unique())

plt.figure(figsize=(12, 6))
ax = sns.countplot(data=parkinson_any_unique, x='연령대', order=age_order,
                   palette='mako', hue='연령대', legend=False)
plt.text(0.25, 0.95, f'Total patients = {total_n:,}',
         transform=ax.transAxes, ha='right', va='top', fontsize=13, fontweight='bold',
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.5'))
plt.title("Parkinson's Disease Distribution by Age Group", fontsize=15, pad=20)
plt.xlabel('Age Group', fontsize=12)
plt.ylabel('Number of Patients', fontsize=12)
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# %%
# ── [5] Alzheimer's x sex ────────────────────────────────────
gender_counts = alzheimer_any_unique['성별'].value_counts()
total_count   = len(alzheimer_any_unique)

plt.figure(figsize=(7, 7))
plt.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%',
        startangle=90, colors=['#ff9999', '#66b3ff'], explode=(0.05, 0))
plt.text(0, -1.2, f'Total patients = {total_count:,}',
         ha='center', va='center', fontsize=13, fontweight='bold',
         bbox=dict(facecolor='white', alpha=0.5, edgecolor='gray', boxstyle='round,pad=0.5'))
plt.title("Sex Ratio for Alzheimer's Disease", fontsize=15)
plt.show()

#%%
# Definitions
# Age-group code mapping (1: age 0-4, ..., 18: age 85+)
# Need to convert the code numbers to actual age-group names for readability of results
age_map = {
    1: '00-04세', 2: '05-09세', 3: '10-14세', 4: '15-19세', 5: '20-24세',
    6: '25-29세', 7: '30-34세', 8: '35-39세', 9: '40-44세', 10: '45-49세',
    11: '50-54세', 12: '55-59세', 13: '60-64세', 14: '65-69세', 15: '70-74세',
    16: '75-79세', 17: '80-84세', 18: '85세이상'
}
df['연령대'] = df['연령대코드'].map(age_map)

df['연령대'].value_counts().sort_index()
#%%
# %%
# ── [6] Alzheimer's x age group ──────────────────────────────────
total_n   = len(alzheimer_any_unique)
age_order = sorted(alzheimer_any_unique['연령대'].unique())

plt.figure(figsize=(12, 6))
ax = sns.countplot(data=alzheimer_any_unique, x='연령대', order=age_order,
                   palette='mako', hue='연령대', legend=False)
plt.text(0.25, 0.95, f'Total patients = {total_n:,}',
         transform=ax.transAxes, ha='right', va='top', fontsize=13, fontweight='bold',
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.5'))
plt.title("Alzheimer's Disease Distribution by Age Group", fontsize=15, pad=20)
plt.xlabel('Age Group', fontsize=12)
plt.ylabel('Number of Patients', fontsize=12)
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# %%
# ── [7] Parkinson's/Alzheimer's incidence rate by sleep-disorder type ─────────────

# 1. Set up the sleep-disorder code -> name mapping
sleep_map = {
    'G470': 'G470 Insomnia',
    'G471': 'G471 Hypersomnia',
    'G472': 'G472 Circadian Rhythm Sleep-Wake Disorder',
    'G473': 'G473 Sleep Apnea',
    'G474': 'G474 Narcolepsy',
    'G478': 'G478 Other Sleep Disorders',
    'G479': 'G479 Unspecified Sleep Disorder'
}

# 2. Flag combined Parkinson's-or-Alzheimer's onset (OR operation)
patient_sleep_map['is_neuro_degenerative'] = (
    patient_sleep_map['가입자일련번호'].isin(sleep_and_pd) |
    patient_sleep_map['가입자일련번호'].isin(sleep_and_ad)
).astype(int)

# 3. Aggregate the final results by sleep-disorder subtype
final_result_sum = patient_sleep_map.groupby('수면세부코드').agg({
    'is_neuro_degenerative': 'sum',  # sum of combined patient count
    '가입자일련번호': 'count'          # total patient count
}).rename(columns={
    'is_neuro_degenerative': '퇴행성뇌질환_합계(명)',
    '가입자일련번호': '전체수면환자수'
})

# 4. Compute the combined incidence rate (%)
final_result_sum['통합_발병률(%)'] = (
    final_result_sum['퇴행성뇌질환_합계(명)'] / final_result_sum['전체수면환자수'] * 100
).round(2)

# 5. Prepare the data for visualization (sort ascending by code)
plot_data = final_result_sum.reset_index()
plot_data['수면장애유형'] = plot_data['수면세부코드'].map(sleep_map)
# Sort ascending by '수면세부코드'
plot_data = plot_data.sort_values('수면세부코드', ascending=True)

# 6. Visualization settings
plt.figure(figsize=(14, 8))

# Create the bar chart (ordered ascending by sleep-disorder subtype)
ax = sns.barplot(
    data=plot_data,
    x='수면장애유형',
    y='통합_발병률(%)',
    palette='mako'
)

# Set the chart title and labels
plt.title('Combined Neurodegenerative-Disease (Parkinson\'s/Alzheimer\'s) Incidence Rate by Sleep Disorder Type', fontsize=18, pad=25)
plt.xlabel('Sleep Disorder Type', fontsize=13)
plt.ylabel('Combined Incidence Rate (%)', fontsize=13)

# Fine-tune the design
plt.xticks(rotation=15)
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.ylim(0, plot_data['통합_발병률(%)'].max() * 1.2)

plt.tight_layout()
plt.show()

# Final check of the dataframe
# final_result_sum.sort_index()
# %%
# ── [8] Correlation heatmap of analysis variables ─────────────────────────────


corr_df = sleep_any_unique_map.copy()

# Categorical -> numeric
corr_df['성별_numeric']  = corr_df['성별'].map({'남자': 0, '여자': 1})
corr_df['연령대_numeric'] = corr_df['연령대코드']

# Create sleep-subtype dummy variables
sleep_codes = ['G470', 'G471', 'G472', 'G473', 'G474', 'G478', 'G479']
for code in sleep_codes:
    corr_df[code] = (corr_df['수면세부코드'] == code).astype(int)

rename_map = {
    '성별_numeric': 'Sex (M0,F1)', '연령대_numeric': 'Age-group Code',
    'G470': 'G470 Insomnia',          'G471': 'G471 Hypersomnia',
    'G472': 'G472 Circadian Rhythm Sleep-Wake Disorder', 'G473': 'G473 Sleep Apnea',
    'G474': 'G474 Narcolepsy',          'G478': 'G478 Other Sleep Disorders',
    'G479': 'G479 Unspecified Sleep Disorder'
}
analysis_data = corr_df[list(rename_map.keys())].rename(columns=rename_map)
corr_matrix   = analysis_data.corr()

plt.figure(figsize=(10, 10))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='RdYlBu_r',
            center=0, square=True, linewidths=0.5,
            cbar_kws={"shrink": .75}, annot_kws={"size": 10})
plt.title('Correlation Analysis of Analysis Variables', fontsize=15, pad=20)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

#%%
# ── [9] Age-group distribution heatmap by sleep-disorder subtype ────────────────
# (for the top-n codes by incidence rate)

# --- Section to add ---
# e.g. extract the top 10 sleep-disorder codes with the highest Parkinson's incidence rate
top_n = 10
top_sleep_codes = final_result.sort_values('파킨슨_발병률(%)', ascending=False).head(top_n).index.tolist()

age_dist_df = pd.merge(patient_sleep_map,
                       df[['가입자일련번호', '연령대']].drop_duplicates(),
                       on='가입자일련번호', how='left')
age_distribution = age_dist_df.pivot_table(
    index='수면세부코드', columns='연령대',
    values='가입자일련번호', aggfunc='count', fill_value=0
)
age_dist_pct = (age_distribution.div(age_distribution.sum(axis=1), axis=0) * 100).round(1)
top_5_dist   = age_dist_pct.loc[top_sleep_codes].sort_index()
yticklabels  = [sleep_map.get(c, c) for c in top_5_dist.index]

plt.figure(figsize=(12, 6))
sns.heatmap(top_5_dist, annot=True, fmt=".1f", cmap="coolwarm", yticklabels=yticklabels)
plt.title("Age Distribution by Sleep Disorder Code (%)")
plt.xlabel("Age Group")
plt.ylabel("Sleep Code")
plt.show()
#%%
top_5_dist

# %%
# ── [10] Boxplot of age at first diagnosis by sleep-disorder subtype ──────────────

# 1. Numeric mapping for the age group used in the calculation (uses each bucket's midpoint) (converts string to numeric)
age_numeric_map = {
    1: 2.5,  2: 7.5,  3: 12.5, 4: 17.5, 5: 22.5,
    6: 27.5, 7: 32.5, 8: 37.5, 9: 42.5, 10: 47.5,
    11: 52.5, 12: 57.5, 13: 62.5, 14: 67.5, 15: 72.5,
    16: 77.5, 17: 82.5, 18: 87.5
}

# 2. Prepare the data for the age analysis
# Map '연령대코드' to a number, creating a '연령숫자' column
first_visit_age = df.sort_values('요양개시일자').drop_duplicates('가입자일련번호')[['가입자일련번호', '연령대코드']]
age_analysis_df = pd.merge(patient_sleep_map, first_visit_age, on='가입자일련번호', how='left')

# Create a '연령숫자' column to get a computable numeric column
age_analysis_df['연령숫자'] = age_analysis_df['연령대코드'].map(age_numeric_map)


# 3. Compute the average diagnosis-age statistics by sleep code
age_summary = age_analysis_df[age_analysis_df['수면세부코드'].isin(top_sleep_codes)].groupby('수면세부코드').agg({
    '연령숫자': 'mean'
}).reset_index().rename(columns={'연령숫자': '평균진단연령'})

plot_df = age_analysis_df[age_analysis_df['수면세부코드'].isin(top_sleep_codes)].copy()
plot_df['수면장애명'] = plot_df['수면세부코드'].map(sleep_map)

sorted_codes  = sorted(plot_df['수면세부코드'].unique())
sorted_korean = [sleep_map[c] for c in sorted_codes]

plt.figure(figsize=(14, 6))
sns.boxplot(x='수면장애명', y='연령숫자', data=plot_df, order=sorted_korean, palette='mako')

ax = plt.gca()
ax.set_xticklabels([
    f'{kor}\n({code})'
    for kor, code in zip(sorted_korean, sorted_codes)
], fontsize=10)

plt.title('Age at First Diagnosis by Major Sleep Disorder', fontsize=14, pad=15)
plt.xlabel('Sleep Disorder Type', fontsize=12)
plt.ylabel('Age (estimated)', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()


#%%
# """# 4. EDA

# ## 4-1. Descriptive statistics
# """
#%%
"""# 5. Statistical Analysis

## 5-1. Age-at-first-diagnosis analysis code by sleep-disorder subtype
"""
#-------------------------------------------------------------------------------------

# #%%


#1. Analysis code for age-group distribution by sleep code
# This code computes, for each sleep code, the ratio of how patients are distributed across 10-year (or existing code) buckets

# 1. Merge the data for analysis (sleep code + age-group name)
age_dist_df = pd.merge(patient_sleep_map, df[['가입자일련번호', '연령대']].drop_duplicates(), on='가입자일련번호', how='left')

# 2. Build the distribution table using a pivot table
# Rows: sleep-disorder subtype, columns: age group, values: patient count
age_distribution = age_dist_df.pivot_table(
    index='수면세부코드',
    columns='연령대',
    values='가입자일련번호',
    aggfunc='count',
    fill_value=0
)

# 3. Convert the frequencies to a ratio (%) (divide by each row's sum)
age_dist_pct = age_distribution.div(age_distribution.sum(axis=1), axis=0) * 100
age_dist_pct = age_dist_pct.round(1)

# 4. Filter to only the top 5 sleep codes and print
top_5_dist = age_dist_pct.loc[top_sleep_codes]

print("[Age-group distribution by top sleep-disorder subtype (unit: %)]")
display(top_5_dist)



#%%
# Visualization (heatmap)
# Age distribution by sleep code

# 1. Map to display names
sleep_map = {     'G470': 'G470 Insomnia',     'G471': 'G471 Hypersomnia',     'G472': 'G472 Circadian Rhythm Sleep-Wake Disorder',     'G473': 'G473 Sleep Apnea',     'G474': 'G474 Narcolepsy',     'G478': 'G478 Other Sleep Disorders',     'G479': 'G479 Unspecified Sleep Disorder' }

# 2. Sort ascending by sleep code (y-axis)
top_5_dist = top_5_dist.sort_index()


yticklabels = [sleep_map.get(code, code) for code in top_5_dist.index]


# Visualize the heatmap
plt.figure(figsize=(12, 6))
sns.heatmap(top_5_dist, annot=True, fmt=".1f", cmap="coolwarm",yticklabels=yticklabels)
plt.title("Age Distribution by Sleep Disorder Code (%)")
plt.xlabel("Age Group")
plt.ylabel("Sleep Code")
plt.show()
#%%
"""#### Heatmap interpretation

"""
#%% Sleep-disorder correlation heatmap 

# 1. Copy the data for analysis (use patient-level summary data)
# Build the analysis df from sleep_any_unique_map
corr_df = sleep_any_unique_map.copy()

# 2. Numericize categorical variables (label encoding or dummy variables)
# Sex: male(0), female(1) - check and apply if not already processed
corr_df['성별_numeric'] = corr_df['성별'].map({'남자': 0, '여자': 1})

# Age group: use '연령대코드' (already numeric, 1-18)
corr_df['연령대_numeric'] = corr_df['연령대코드']

# 3. Create dummy variables for the 7 requested sleep-disorder subtypes
sleep_codes = ['G470', 'G471', 'G472', 'G473', 'G474', 'G478', 'G479']
for code in sleep_codes:
    corr_df[code] = (corr_df['수면세부코드'] == code).astype(int)

# 4. Define the final column list for the heatmap and rename
# Dict mapping for readable display labels
rename_map = {
    '성별_numeric': 'Sex (M0,F1)',
    '연령대_numeric': 'Age-group Code',
    'G470': 'G470 Insomnia',
    'G471': 'G471 Hypersomnia',
    'G472': 'G472 Circadian Rhythm Sleep-Wake Disorder',
    'G473': 'G473 Sleep Apnea',
    'G474': 'G474 Narcolepsy',
    'G478': 'G478 Other Sleep Disorders',
    'G479': 'G479 Unspecified Sleep Disorder'
}

final_corr_cols = list(rename_map.keys())
analysis_data = corr_df[final_corr_cols].rename(columns=rename_map)


# 5. Prepare the data for analysis (use analysis_data created in the previous step)
corr_matrix = analysis_data.corr()

# 6. Visualization settings
plt.figure(figsize=(10, 10)) # make width and height equal

# 7. Draw the heatmap
sns.heatmap(corr_matrix,
            annot=True,           # show numbers
            fmt=".2f",            # to 2 decimal places
            cmap='RdYlBu_r',
            center=0,             # center the color scale on 0
            square=True,          # fix each cell as a square (key to the image-like look)
            linewidths=0.5,       # spacing between cells
            cbar_kws={"shrink": .75}, # adjust colorbar size
            annot_kws={"size": 10})    # adjust font size

plt.title('Correlation Analysis of Analysis Variables', fontsize=15, pad=20)
plt.xticks(rotation=45, ha='right') # adjust x-axis label angle
plt.yticks(rotation=0)              # keep y-axis labels horizontal
plt.tight_layout()
plt.show()

#%%
# Visualization: box plot
# Age distribution by sleep code

plt.figure(figsize=(12, 6))
sns.boxplot(x='수면세부코드', y='연령숫자', data=age_analysis_df[age_analysis_df['수면세부코드'].isin(top_sleep_codes)])
plt.title('Age at First Diagnosis by Major Sleep Disorder')
plt.ylabel('Age (estimated)')
plt.show()


# Visualization: box plot
# Age distribution by sleep code

# Sleep-code display-name mapping
sleep_map = {     'G470': 'G470 Insomnia',     'G471': 'G471 Hypersomnia',     'G472': 'G472 Circadian Rhythm Sleep-Wake Disorder',     'G473': 'G473 Sleep Apnea',     'G474': 'G474 Narcolepsy',     'G478': 'G478 Other Sleep Disorders',     'G479': 'G479 Unspecified Sleep Disorder' }

# Filter the analysis data and add the display-name column
plot_df = age_analysis_df[age_analysis_df['수면세부코드'].isin(top_sleep_codes)].copy()
plot_df['수면장애명'] = plot_df['수면세부코드'].map(sleep_map)

# Sort ascending (by code)
sorted_codes = sorted(plot_df['수면세부코드'].unique())
sorted_korean = [sleep_map[c] for c in sorted_codes]

plt.figure(figsize=(14, 6))
sns.boxplot(
    x='수면장애명',
    y='연령숫자',
    data=plot_df,
    order=sorted_korean,   # display-name order matching ascending code order
    palette='mako'
)

# Also show the code name below the x-axis
ax = plt.gca()
ax.set_xticklabels([
    f'{kor}\n({code})'
    for kor, code in zip(sorted_korean, sorted_codes)
], fontsize=10)

plt.title('Age at First Diagnosis by Major Sleep Disorder', fontsize=14, pad=15)
plt.xlabel('Sleep Disorder Type', fontsize=12)
plt.ylabel('Age (estimated)', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

#%%
# Defines a function that computes the Odds Ratio and p-value
# from scipy.stats import fisher_exact

def calculate_odds_ratio_fixed(df, sleep_code, target_disease_col):
    """
    df: the analysis dataframe (patient_sleep_map)
    sleep_code: the sleep-disorder code to analyze (e.g. 'G470')
    target_disease_col: the target-disease column name (e.g. 'is_parkinson_family')
    """
    # Build the 2x2 table
    # [ [disease yes & sleep yes, disease yes & sleep no], [disease no & sleep yes, disease no & sleep no] ]

    a = len(df[(df['수면세부코드'] == sleep_code) & (df[target_disease_col] == 1)])
    b = len(df[(df['수면세부코드'] != sleep_code) & (df[target_disease_col] == 1)])
    c = len(df[(df['수면세부코드'] == sleep_code) & (df[target_disease_col] == 0)])
    d = len(df[(df['수면세부코드'] != sleep_code) & (df[target_disease_col] == 0)])

    # Compute the Odds Ratio and p-value via Fisher's Exact Test
    odds_ratio, p_value = fisher_exact([[a, b], [c, d]])

    return odds_ratio, p_value
#%%
patient_sleep_map

#%%

# --- Section to add ---
# e.g. extract the top 10 sleep-disorder codes with the highest Parkinson's incidence rate
top_n = 10
top_sleep_codes = final_result.sort_values('파킨슨_발병률(%)', ascending=False).head(top_n).index.tolist()
# -----------------------


# 1. Numeric mapping for the age group used in the calculation (uses each bucket's midpoint) (converts string to numeric)
age_numeric_map = {
    1: 2.5,  2: 7.5,  3: 12.5, 4: 17.5, 5: 22.5,
    6: 27.5, 7: 32.5, 8: 37.5, 9: 42.5, 10: 47.5,
    11: 52.5, 12: 57.5, 13: 62.5, 14: 67.5, 15: 72.5,
    16: 77.5, 17: 82.5, 18: 87.5
}

# 2. Prepare the data for age analysis
# Map '연령대코드' to a number, creating a '연령숫자' column
first_visit_age = df.sort_values('요양개시일자').drop_duplicates('가입자일련번호')[['가입자일련번호', '연령대코드']]
age_analysis_df = pd.merge(patient_sleep_map, first_visit_age, on='가입자일련번호', how='left')

# Create a '연령숫자' column to get a computable numeric column
age_analysis_df['연령숫자'] = age_analysis_df['연령대코드'].map(age_numeric_map)


# 3. Compute the average diagnosis-age statistics by sleep code
age_summary = age_analysis_df[age_analysis_df['수면세부코드'].isin(top_sleep_codes)].groupby('수면세부코드').agg({
    '연령숫자': 'mean'
}).reset_index().rename(columns={'연령숫자': '평균진단연령'})

# 4. Combine the results (merge final_result's aggregate data with the age data)
# Pull in the needed patient-count columns from final_result
final_report = pd.merge(
    final_result.loc[top_sleep_codes].reset_index(),
    age_summary,
    on='수면세부코드'
)

# 5. Clean up column names and print
# Rename columns to something more intuitive for readability
final_report = final_report.rename(columns={
    'is_parkinson_family': '파킨슨_환자수',
    'is_alzheimer_family': '알츠하이머_환자수',
    '전체수면환자수': '수면장애_총환자수'
})

print("[Disease progression and diagnosis-age analysis for the top sleep disorders by incidence rate]")
# Print patient count, incidence rate, and average age together for each sleep-disorder subtype
display(final_report[[
    '수면세부코드',
    '수면장애_총환자수',
    '파킨슨_환자수', '파킨슨_발병률(%)',
    '알츠하이머_환자수', '알츠하이머_발병률(%)',
    '평균진단연령'
]])

#%%

#%%

# Build a report including both OR and p-value for the top-10 codes by incidence rate
# which sleep disorder is riskiest
report_list = []

for code in top_sleep_codes:
    or_pd, p_pd = calculate_odds_ratio_fixed(patient_sleep_map, code, 'is_parkinson_family')
    or_ad, p_ad = calculate_odds_ratio_fixed(patient_sleep_map, code, 'is_alzheimer_family')

    report_list.append({
        '수면세부코드': code,
        '파킨슨_OR': round(or_pd, 2),
        '파킨슨_P': round(p_pd, 4),
        '알츠하이머_OR': round(or_ad, 2),
        '알츠하이머_P': round(p_ad, 4)
    })

final_stat_report = pd.DataFrame(report_list)
# Merge with final_report to also combine in patient-count info
total_summary = pd.merge(final_report, final_stat_report, on='수면세부코드')

# display(total_summary)



#%%
# Before fixing the odds-ratio result table
from scipy.stats import fisher_exact

# 1. [Function definition] A safe function that computes odds ratio and p-value together
def get_statistical_metrics(df_map, sleep_code, target_col):
    # Filter by whether the sleep code is present and the target disease status
    has_sleep = (df_map['수면세부코드'] == sleep_code)
    has_disease = (df_map[target_col] == True)

    # Build the 2x2 cross table (a: exposed/disease, b: exposed/no disease, c: unexposed/disease, d: unexposed/no disease)
    a = len(df_map[has_sleep & has_disease])
    b = len(df_map[has_sleep & ~has_disease])
    c = len(df_map[~has_sleep & has_disease])
    d = len(df_map[~has_sleep & ~has_disease])

    # Fisher's Exact Test (safer than chi-square when counts may be small)
    try:
        odds_ratio, p_value = stats.fisher_exact([[a, b], [c, d]])
    except:
        odds_ratio, p_value = np.nan, np.nan

    return odds_ratio, p_value

# 2. [Gather data] Loop over the top-5 sleep codes and store the results
stats_results = []

for code in top_sleep_codes:
    # Parkinson's statistics
    or_pd, p_pd = get_statistical_metrics(patient_sleep_map, code, 'is_parkinson_family')
    # Alzheimer's statistics
    or_ad, p_ad = get_statistical_metrics(patient_sleep_map, code, 'is_alzheimer_family')

    stats_results.append({
        '수면세부코드': code,
        '파킨슨_OR': round(or_pd, 2),
        '파킨슨_p-value': round(p_pd, 4),
        '알츠하이머_OR': round(or_ad, 2),
        '알츠하이머_p-value': round(p_ad, 4)
    })

# 3. [Build the final table] Merge with final_report (which has patient count/incidence rate)
stats_df = pd.DataFrame(stats_results)
full_final_report = pd.merge(final_report, stats_df, on='수면세부코드')
#%%

# Fixing the odds-ratio result table

def get_priority(row):
    pd_or = row['파킨슨_OR']
    ad_or = row['알츠하이머_OR']
    pd_p  = row['파킨슨_p-value']
    ad_p  = row['알츠하이머_p-value']

    # Split out significant ORs (increased risk vs. protective effect)
    risk_ors    = []  # OR > 1 and p < 0.05 -> increased risk
    protect_ors = []  # OR < 1 and p < 0.05 -> protective effect

    if pd_p < 0.05:
        (risk_ors if pd_or >= 1 else protect_ors).append(pd_or)
    if ad_p < 0.05:
        (risk_ors if ad_or >= 1 else protect_ors).append(ad_or)

    # Increased-risk grade (OR > 1, p < 0.05)
    if risk_ors:
        max_or = max(risk_ors)
        if max_or >= 3.0:
            return "Grade A ★★★ (high risk / intensive management)"
        elif max_or >= 2.0:
            return "Grade B ★★ (moderate risk / close monitoring)"
        elif max_or >= 1.2:
            return "Grade C ★ (mild risk / routine management)"
        else:
            return "Grade C ★ (mild risk / routine management)"

    # Protective effect -> treat as relatively low risk
    if protect_ors:
        min_or = min(protect_ors)
        if min_or < 0.5:
            return "Grade L1 🔵 (relatively low risk - lower incidence rate vs. other sleep disorders)"
        else:
            return "Grade L2 🔵 (relatively low risk - mild level)"

    # If neither applies
    return "Grade D (not statistically significant)"

full_final_report['관리등급'] = full_final_report.apply(get_priority, axis=1)

# 5. Print the result
print("\n" + "="*50)
print("  [Combined analysis result: brain-disease progression risk and statistical testing by sleep disorder]")
print("="*50)
display(full_final_report[[
    '수면세부코드', '수면장애_총환자수',
    '파킨슨_발병률(%)', '파킨슨_OR', '파킨슨_p-value',
    '알츠하이머_발병률(%)', '알츠하이머_OR', '알츠하이머_p-value',
    '평균진단연령', '관리등급'
]].sort_values('파킨슨_OR', ascending=False))


#%%
# Code adding a column comparing relative risk by disease
# 1. Function comparing Parkinson's vs. Alzheimer's risk
def compare_risks(row):
    pd_or = row['파킨슨_OR']
    ad_or = row['알츠하이머_OR']

    # Check both OR values are valid (excluding NaN)
    if pd.isna(pd_or) or pd.isna(ad_or):
        return "Insufficient data"

    # Pick whichever odds ratio (OR) is higher
    if pd_or > ad_or:
        diff = pd_or - ad_or
        return f"Parkinson's relatively higher (+{diff:.2f})"
    elif ad_or > pd_or:
        diff = ad_or - pd_or
        return f"Alzheimer's relatively higher (+{diff:.2f})"
    else:
        return "Equal risk"

# 2. Apply the column
full_final_report['상대적_위험방향'] = full_final_report.apply(compare_risks, axis=1)

# 3. Print the result (sorted for readability)
print("\n" + "="*50)
print("  [Relative Parkinson's vs. Alzheimer's risk comparison by sleep disorder]")
print("="*50)

display(full_final_report[[
    '수면세부코드',
    '파킨슨_OR', '알츠하이머_OR',
    '상대적_위험방향', '관리등급'
]].sort_values('파킨슨_OR', ascending=False))



#%%
# Revision
def assign_management_grade(row):
    pd_or  = row['파킨슨_OR']
    ad_or  = row['알츠하이머_OR']
    pd_p   = row['파킨슨_p']     # needs a p-value column
    ad_p   = row['알츠하이머_p'] # needs a p-value column

    if pd.isna(pd_or) or pd.isna(ad_or):
        return "Insufficient data"

    # Keep only statistically significant ORs (p < 0.05)
    valid_ors = []
    if pd_p < 0.05:
        valid_ors.append(pd_or)
    if ad_p < 0.05:
        valid_ors.append(ad_or)

    # Hold off on a grade if there's no significant OR
    if not valid_ors:
        return "D (not statistically significant)"

    max_or = max(valid_ors)

    # Classify the grade based on the significant OR
    if max_or >= 3.0:
        return "A (high risk)"
    elif max_or >= 2.0:
        return "B (moderate risk)"
    elif max_or >= 1.5:
        return "C (low risk)"
    else:
        return "D (not statistically significant)"


#%%
"""### How many times does the odds of developing brain disease increase per additional day of prescription"""
#-------------------------------------------------------------------------------------
# 2. Create the target variable (Alzheimer's or Parkinson's status)
# 1 if the Alzheimer's (G30) or Parkinson's (G20) code is present, 0 otherwise
df['target'] = df['주상병코드'].apply(lambda x: 1 if x in ['G30', 'G20'] else 0)

# 3. Build the analysis model (logistic regression)
# Independent variable: total prescription days (adding control variables like sex, age group here would be more accurate)
X = df[['총처방일수']]
X = sm.add_constant(X) # add the constant term
y = df['target']

model = sm.Logit(y, X).fit()

# 4. Print the result
print(model.summary())

# 5. Compute the Odds Ratio for interpretation
# Represents how many times the disease probability increases per one additional day of prescription
odds_ratios = np.exp(model.params)
print("\n[Odds Ratio result]")
print(odds_ratios)
#%%
#-------------------------------------------------------------------------------------

#  Split the total-prescription-days group into high, medium, and low.

#  Check the total-prescription-days info first, so the split method matches it
#  1. Total-prescription-days info
df['총처방일수'].hist(bins=50)
plt.title('Prescription Days Distribution')
plt.xlabel('Days')
plt.ylabel('Count')
plt.show()
# -----------------------------------------------------------------------------------------------------------
# 2. Split the total-prescription-days group into high, medium, and low.
# 1. Split into groups (custom bucket boundaries)
bins = [-1, 3, 14, 960] # set the range (-1 is to include 0)
labels = ['Low (0-3 days)', 'Medium (4-14 days)', 'High (15+ days)']

df['처방그룹'] = pd.cut(df['총처방일수'], bins=bins, labels=labels)

# 2. Check the data count per group
print(df['처방그룹'].value_counts().sort_index())

# 3. Check the Alzheimer's/Parkinson's patient ratio (example)
# Where the primary diagnosis code includes G30 (Alzheimer's) or G20 (Parkinson's)
df['target'] = df['주상병코드'].str.startswith(('G30', 'G20'), na=False).astype(int)

# 4. Compare incidence rate by group
pivot = df.groupby('처방그룹')['target'].mean() * 100 # percentage (%)
print("\n[Alzheimer's/Parkinson's treatment ratio by group]")
print(pivot)
#%%
"""## 5-3. Logistic Regression Analysis"""
#-------------------------------------------------------------------------------------
# alpaca_analysis_master = pd.read_csv("/content/drive/MyDrive/MedicalDA05/data/alpaca_analysis_master.csv", encoding="CP949")

#%%
# Consolidate the age-group categories

# Entering '05-09세', '10-14세', etc. one by one made the result statistically insignificant
# Out of the current ~20,000 records, Parkinson's patients are very few, and the main cause is that
# the '연령대' variable is sliced too finely
# So, ages under 40 should be grouped together, and from there on grouped in 10-year buckets
# 연령대_통합: under 40 / 40s / 50s / 60s / 70s / 80+

def regroup_age(age_str):
    # Extract just the leading two digits from a format like '00-04세'
    try:
        age_num = int(age_str[:2])
    except:
        return 'Other'

    if age_num < 40:
        return 'Under 40'
    elif age_num < 50:
        return '40s'
    elif age_num < 60:
        return '50s'
    elif age_num < 70:
        return '60s'
    elif age_num < 80:
        return '70s'
    else:
        return '80+'

# Create the new age-group column
df_table1['연령대_통합'] = df_table1['연령대'].apply(regroup_age)

# Check that the grouping worked well (check the diagnosed-patient distribution)
print(df_table1.groupby('연령대_통합')['is_par_alz'].sum())
#%%
# """### Y(Parkinson's) ~ X1(sleep subtype) + X2(age group) + X3(sex)"""
# #-------------------------------------------------------------------------------------
# import statsmodels.api as sm

# # 1. Prepare the analysis data (use the version with only age group consolidated)
# cols = ['수면세부코드', '연령대_통합', '성별', 'is_parkinson']
# df_mod_pk = df_table1[cols].dropna()

# # 2. Encode (keep all sleep-disorder subtypes)
# X_pk = pd.get_dummies(df_mod_pk[['수면세부코드', '연령대_통합', '성별']], drop_first=True, dtype=float)
# X_pk = sm.add_constant(X_pk)
# y_pk = df_mod_pk['is_parkinson'].astype(float)

# # 3. Train the model (with L1 regularization)
# try:
#     # Try starting the alpha value at 1.0, and raise it to 2.0, 5.0, etc. if you still get an error.
#     # L1 regularization zeroes out the coefficients of unnecessary or non-computable variables, preventing errors.
#     model_pk = sm.Logit(y_pk, X_pk).fit_regularized(method='l1', alpha=2.0)
#     # fit_regularized: keeps the statistical model's values from exploding due to data noise or a "specific
#     # situation" (e.g. a cell with 0 patients)

#     print("\n[Final odds-ratio result]")
#     print(model_pk.summary())

#     # Compute the odds ratio
#     pk_or = np.exp(model_pk.params)
#     print("\n[Odds Ratio]")
#     display(pk_or.sort_values(ascending=False))

# except Exception as e:
#     print(f"Error occurred: {e}")


# #%%


# #%%
# """### Y(Alzheimer's) ~ X1(sleep subtype) + X2(age group) + X3(sex)
# """
# #------------------------------------------------------------------------------------

# import statsmodels.api as sm

# # 1. Prepare the analysis data (use the version with only age group consolidated)
# cols = ['수면세부코드', '연령대_통합', '성별', 'is_alzheimer']
# df_mod_pk = df_table1[cols].dropna()

# # 2. Encode (keep all sleep-disorder subtypes)
# X_pk = pd.get_dummies(df_mod_pk[['수면세부코드', '연령대_통합', '성별']], drop_first=True, dtype=float)
# X_pk = sm.add_constant(X_pk)
# y_pk = df_mod_pk['is_alzheimer'].astype(float)

# # 3. Train the model (with L1 regularization)
# try:
#     # Try starting the alpha value at 1.0, and raise it to 2.0, 5.0, etc. if you still get an error.
#     # L1 regularization zeroes out the coefficients of unnecessary or non-computable variables, preventing errors.
#     model_pk = sm.Logit(y_pk, X_pk).fit_regularized(method='l1', alpha=2.0)
#     # fit_regularized: keeps the statistical model's values from exploding due to data noise or a "specific
#     # situation" (e.g. a cell with 0 patients)

#     print("\n[Alzheimer's disease risk analysis result]")
#     print(model_pk.summary())

#     # Compute the odds ratio
#     pk_or = np.exp(model_pk.params)
#     print("\n[Final odds-ratio result]")
#     display(pk_or.sort_values(ascending=False))

# except Exception as e:
#     print(f"Error occurred: {e}")



# #%%
# """### Y(neurodegenerative brain disease) ~ X1(sleep subtype) + X2(age group) + X3(sex)
# """
# #-------------------------------------------------------------------------------------

# import pandas as pd
# import statsmodels.api as sm
# import numpy as np
# import matplotlib.pyplot as plt

# # 1. Prepare the analysis data
# # The consolidated age group and is_par_alz variable must already be created.
# cols = ['수면세부코드', '연령대_통합', '성별', 'is_par_alz']
# df_mod = df_table1[cols].dropna()

# # 2. Encode (keep all sleep-disorder subtypes)
# X = pd.get_dummies(df_mod[['수면세부코드', '연령대_통합', '성별']], drop_first=True, dtype=float)
# X = sm.add_constant(X)
# y = df_mod['is_par_alz'].astype(float)

# # 3. Train the regularized logistic regression model (L1 regularization)
# try:
#     # alpha=2.0 is the regularization strength. If values blow up, try raising it to 5.0.
#     model_combined = sm.Logit(y, X).fit_regularized(method='l1', alpha=2.0)

#     print("\n[Combined neurodegenerative-disease risk analysis result]")
#     print(model_combined.summary())

#     # 4. Organize the results (compute odds ratio)
#     params = model_combined.params
#     conf = model_combined.conf_int()

#     results = pd.DataFrame({
#         'Odds Ratio': np.exp(params),
#         'P-value': model_combined.pvalues,
#         'Lower CI': np.exp(conf[0]),
#         'Upper CI': np.exp(conf[1])
#     })

#     # 5. Show only the significant results (P < 0.05)
#     print("\n[List of statistically significant variables]")
#     display(results[results['P-value'] < 0.05].sort_values('Odds Ratio', ascending=False))

# except Exception as e:
#     print(f"Error occurred: {e}")



#%%
"""### Long-prescription logistic regression analysis
"""
#-------------------------------------------------------------------------------------
#  Analysis code checking how strongly the "15+ day long-prescription group" correlates with an Alzheimer's or Parkinson's diagnosis

# 1. Extract only the columns needed for the analysis (saves memory)
# Uses a df containing '주상병코드' and '총처방일수'.
analysis_df = df[['총처방일수', '주상병코드']].copy()

# 2. Create the target variable (Alzheimer's G30, Parkinson's G20 family)
# Define as 1 (disease group) if it starts with one of these codes, else 0 (control group)
analysis_df['is_disease'] = analysis_df['주상병코드'].str.startswith(('G30', 'G20', 'F00'), na=False).astype(int)

# 3. Group the prescription days (binary split at 15 days, or 3-group split)
# Here we directly check the effect of "15+ day long prescription" on the disease.
analysis_df['is_long_term'] = (analysis_df['총처방일수'] >= 15).astype(int)

# 4. Logistic regression analysis (statistical significance testing)
# Independent variable (X): whether prescribed 15+ days, dependent variable (y): disease status
X = sm.add_constant(analysis_df['is_long_term'])
y = analysis_df['is_disease']

model = sm.Logit(y, X).fit()

# 5. Extract data for interpreting the result
summary = model.summary2().tables[1]
p_value = summary.loc['is_long_term', 'P>|z|']
odds_ratio = np.exp(summary.loc['is_long_term', 'Coef.'])

# 6. Print the result
print("--- Analysis Result Report ---")
print(f"1. Ratio of the 15+ day prescription group: {(analysis_df['is_long_term'].mean()*100):.2f}%")
print(f"2. Disease-group ratio across all data: {(analysis_df['is_disease'].mean()*100):.4f}%")
print(f"3. Odds Ratio: {odds_ratio:.4f}")
print(f"   (Interpretation: being prescribed 15+ days makes the probability of a disease diagnosis {odds_ratio:.2f}x higher than otherwise)")
print(f"4. P-value: {p_value:.10f}")

if p_value < 0.05:
  print("Result: there is a statistically very significant correlation (p < 0.05)")
else:
  print("Result: no statistically significant difference was found")
#%%
"""### Filter to age 65+ only"""
#-------------------------------------------------------------------------------------
import statsmodels.api as sm

# 1. Data preprocessing (keep the existing filtering logic)
# Extract patients age 65+ & with a sleep disorder (G47)
is_elderly = (df['연령대코드'] >= 14)
has_insomnia = (df['주상병코드'].str.contains('G47', na=False) | df['부상병코드'].str.contains('G47', na=False))
df_analysis = df[is_elderly & has_insomnia].copy()

# Deduplicate (1 record per patient, preferring the record with more prescription days)
df_analysis = df_analysis.sort_values(by='총처방일수', ascending=False)
df_analysis = df_analysis.drop_duplicates(subset='가입자일련번호', keep='first')

# Create the target variable (disease status 0/1)
df_analysis['is_alzheimer'] = (df_analysis['주상병코드'].str.contains('G30', na=False) |
                               df_analysis['부상병코드'].str.contains('G30', na=False)).astype(int)
df_analysis['is_parkinson'] = (df_analysis['주상병코드'].str.contains('G20', na=False) |
                               df_analysis['부상병코드'].str.contains('G20', na=False)).astype(int)

print(f"✅ Number of patients analyzed: {len(df_analysis)}")

# ---------------------------------------------------------
# 2. Logistic regression analysis function (multivariable model)
# ---------------------------------------------------------
def run_logit_analysis(target_col, disease_name):
    print(f"\n{'='*20} {disease_name} Analysis Result {'='*20}")

    # Set the independent variables: total prescription days + age-group code (control variable)
    # Adding sex code here as well would make this more accurate, if available.
    X = df_analysis[['총처방일수', '연령대코드']]
    X = sm.add_constant(X) # add the constant term
    y = df_analysis[target_col]

    try:
        model = sm.Logit(y, X).fit(disp=0)
        print(model.summary())

        # Compute the Odds Ratio and 95% confidence interval
        params = model.params
        conf = model.conf_int()
        conf['OR'] = params
        conf.columns = ['2.5%', '97.5%', 'OR']
        odds_ratios = np.exp(conf)

        print(f"\n[{disease_name} Odds Ratio interpretation]")
        print(odds_ratios.loc[['총처방일수', '연령대코드']])
    except Exception as e:
        print(f"Error occurred during analysis: {e}")

#%%
# ---------------------------------------------------------
# 3. Run the analysis
# ---------------------------------------------------------
run_logit_analysis('is_alzheimer', "Alzheimer's (G30)")

#%%
run_logit_analysis('is_parkinson', "Parkinson's (G20)")

#%%
"""### Group by prescription days"""
#-------------------------------------------------------------------------------------
import pandas as pd
import numpy as np
from scipy.stats import fisher_exact

# 1. [Determine disease status] Check whether the primary/secondary diagnosis code includes G20 (Parkinson's), G30 (Alzheimer's)
# Use .str.contains to mark patients who have the code as True.
df['is_parkinson'] = df['주상병코드'].str.contains('G20', na=False) | df['부상병코드'].str.contains('G20', na=False)
df['is_alzheimer'] = df['주상병코드'].str.contains('G30', na=False) | df['부상병코드'].str.contains('G30', na=False)

# 2. [Grouping] Split '총처방일수' into tertiles (high/medium/low).
try:
    df['처방일수_그룹'] = pd.qcut(df['총처방일수'], q=3, labels=['Low (mild)', 'Medium (moderate)', 'High (severe)'])
except ValueError:
    # Handle the case of many duplicate values
    df['처방일수_그룹'] = pd.qcut(df['총처방일수'], q=3, labels=['Low (mild)', 'Medium (moderate)', 'High (severe)'], duplicates='drop')

def analyze_severity_risk(df, group_name, target_col):
    """
    Compute the odds ratio and p-value of a given group (medium/high) relative to the reference group (low)
    """
    is_target_group = (df['처방일수_그룹'] == group_name)
    is_reference_group = (df['처방일수_그룹'] == 'Low (mild)') # the reference point
    has_disease = (df[target_col] == True)

    # 2x2 table (a: target-group/disease, b: target-group/no-disease, c: reference-group/disease, d: reference-group/no-disease)
    a = len(df[is_target_group & has_disease])
    b = len(df[is_target_group & ~has_disease])
    c = len(df[is_reference_group & has_disease])
    d = len(df[is_reference_group & ~has_disease])

    # Fisher's Exact Test
    try:
        odds_ratio, p_value = fisher_exact([[a, b], [c, d]])
    except:
        odds_ratio, p_value = np.nan, np.nan

    return a, odds_ratio, p_value

# 3. [Statistics computation loop]
results = []
for g in ['Medium (moderate)', 'High (severe)']:
    # Parkinson's (G20) result
    cnt_pd, or_pd, p_pd = analyze_severity_risk(df, g, 'is_parkinson')
    # Alzheimer's (G30) result
    cnt_ad, or_ad, p_ad = analyze_severity_risk(df, g, 'is_alzheimer')

    results.append({
        '처방강도(그룹)': g,
        '파킨슨_환자수': cnt_pd,
        '파킨슨_OR': round(or_pd, 2),
        '파킨슨_p': round(p_pd, 4),
        '알츠하이머_환자수': cnt_ad,
        '알츠하이머_OR': round(or_ad, 2),
        '알츠하이머_p': round(p_ad, 4)
    })

# 4. Print the result
report_df = pd.DataFrame(results)
print("\n" + "="*65)
print(" [G20/G30 risk analysis by total-prescription-days severity (reference: low group)]")
print("="*65)
display(report_df)
#%%
"""
==============================================================
  Machine Learning
==============================================================
"""
#-------------------------------------------------------------------------------------
sleep_any_unique
#%%
"""## Regroup the age group"""

# 1. Create the mapping dictionary
# Regroup the age groups by mapping the existing codes 1-18 into new groups 1-6
age_mapping = {
    1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1,  # under 40
    9: 2, 10: 2,                                   # 40s
    11: 3, 12: 3,                                  # 50s
    13: 4, 14: 4,                                  # 60s
    15: 5, 16: 5,                                  # 70s
    17: 6, 18: 6                                   # 80+
}

# 2. Create the new column
sleep_any_unique['연령대_재그룹'] = sleep_any_unique['연령대코드'].map(age_mapping)

# 4. Check the result
print(sleep_any_unique[['연령대코드', '연령대_재그룹']].head(10))
print(sleep_any_unique['연령대_재그룹'].value_counts().sort_index())
#%%
"""## Clean up the sex code"""
#-------------------------------------------------------------------------------------

sleep_any_unique['성별_재그룹'] = sleep_any_unique['성별코드'].map({1: 0, 2: 1})

#%%
"""## Clean up the sleep-disorder subtype code"""
#-------------------------------------------------------------------------------------
# 1. Mapping for the sleep-disorder subtype classification
sleep_map = {     'G470': 'G470 Insomnia',     'G471': 'G471 Hypersomnia',     'G472': 'G472 Circadian Rhythm Sleep-Wake Disorder',     'G473': 'G473 Sleep Apnea',     'G474': 'G474 Narcolepsy',     'G478': 'G478 Other Sleep Disorders',     'G479': 'G479 Unspecified Sleep Disorder' }


def get_sleep_map(code):
    if pd.isna(code): return 'Not applicable'
    clean_code = str(code).replace('.', '')[:4]
    return sleep_map.get(clean_code, 'Other sleep disorder')

# 2. Extract the subtype name (primary diagnosis -> secondary diagnosis order)
sleep_any_unique['수면_세부명'] = sleep_any_unique['주상병코드'].apply(get_sleep_map)

# Only check the secondary diagnosis when the primary diagnosis isn't a sleep disorder
mask = (sleep_any_unique['수면_세부명'] == 'Other sleep disorder') & (sleep_any_unique['수면장애_진단'] == 1)
sleep_any_unique.loc[mask, '수면_세부명'] = sleep_any_unique.loc[mask, '부상병코드'].apply(get_sleep_map)

# 3. One-hot encoding for machine learning (create columns)
# Convert only the actual sleep-disorder subtypes into columns, excluding "other/not-sleep-disorder" and "not applicable"
sleep_dummies = pd.get_dummies(sleep_any_unique['수면_세부명'])

# Select only the sleep-disorder columns meaningful for the analysis and merge them into the existing data
# (extract only the actual disease names defined in the dict)
valid_sleep_cols = [col for col in sleep_dummies.columns if col in sleep_map.values()]
sleep_any_unique = pd.concat([sleep_any_unique, sleep_dummies[valid_sleep_cols].astype(int)], axis=1)

# Check the result
print("### Check the created sleep-subtype columns ###")
print(sleep_any_unique[valid_sleep_cols].head())
#%%
# Visualization settings
plt.figure(figsize=(12, 6))
sns.set_palette("viridis")

# Filter out "other/not-sleep-disorder" and "not applicable" to count only actual sleep-disorder patients
plot_data = sleep_any_unique[sleep_any_unique['수면_세부명'].isin(sleep_map.values())]
order = plot_data['수면_세부명'].value_counts().index

ax = sns.countplot(data=plot_data, y='수면_세부명', order=order)

# Chart details
plt.title('Patient Distribution by Sleep Disorder Subtype (count)', fontsize=15, pad=20)
plt.xlabel('Number of Patients (treatment records)')
plt.ylabel('Sleep Disorder Category')

# Numeric labeling
for p in ax.patches:
    ax.annotate(f'{int(p.get_width()):,}',
                (p.get_width(), p.get_y() + p.get_height()/2),
                ha='left', va='center', xytext=(5, 0), textcoords='offset points')

plt.tight_layout()
plt.show()
#%%
# """#Machine Learning=================================================================

# ##Machine learning model comparison
# * Random Forest
# * XGBoost
# * LightGBM
# """
# #--------------------------------------------------------------------------------------
# # Install the xgboost library in a terminal
# # conda install -c conda-forge xgboost

# # Install the lightgbm library in a terminal
# # conda install -c conda-forge lightgbm
# #------------------------------------------------------------------------------
# # Model comparison

# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
# from xgboost import XGBClassifier
# from lightgbm import LGBMClassifier
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# # --- [1] Recheck sex and required variables (to prevent errors) ---
# # If the sex code is 1, 2, convert it to 0, 1 and create a '성별_01' column
# if '성별코드' in sleep_any_unique.columns:
#     sleep_any_unique['성별_01'] = sleep_any_unique['성별코드'].apply(lambda x: 0 if x == 1 else 1)
# elif '성별_남성여부' in sleep_any_unique.columns:
#     # If '성별_남성여부' already exists, map it to use as-is
#     sleep_any_unique['성별_01'] = sleep_any_unique['성별_남성여부']

# # Handle missing total-prescription-days values and convert to numeric
# sleep_any_unique['총처방일수'] = pd.to_numeric(sleep_any_unique['총처방일수'], errors='coerce').fillna(0)

# # --- [2] Set the training features ---
# # The sleep-disorder subtype columns created via one-hot encoding
# sleep_map_cols = {'G470':'Insomnia', 'G471':'Hypersomnia', 'G472':'Circadian Rhythm Sleep-Wake Disorder', 'G473':'Sleep Apnea', 'G474':'Narcolepsy', 'G478':'Other Sleep Disorders', 'G479':'Unspecified Sleep Disorder'}
# existing_sleep_cols = [col for col in sleep_map_cols if col in sleep_any_unique.columns]

# # Select only the comorbidity/other variables that actually exist in the dataframe
# base_features = ['성별_01', '연령대_재그룹', '총처방일수', '고혈압_진단', '지질대사_진단',
#                  '당뇨병_진단', '기관지염_진단', '무릎관절증_진단', '등통증_진단']
# existing_base_features = [col for col in base_features if col in sleep_any_unique.columns]

# # Final independent-variable list
# final_features = existing_base_features + existing_sleep_cols

# # --- [3] Prepare and split the data ---
# X = sleep_any_unique[final_features].astype(float)
# y = sleep_any_unique['Par_Alz_진단'].astype(int)

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# # --- [4] Run the model comparison ---
# models = {
#     "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
#     "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, eval_metric='logloss'),
#     "LightGBM": LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
# }

# model_results = []

# for name, model in models.items():
#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)
#     y_prob = model.predict_proba(X_test)[:, 1]

#     model_results.append({
#         "Model": name,
#         "Accuracy": accuracy_score(y_test, y_pred),
#         "Precision": precision_score(y_test, y_pred),
#         "Recall": recall_score(y_test, y_pred),
#         "F1-Score": f1_score(y_test, y_pred),
#         "AUC": roc_auc_score(y_test, y_prob)
#     })

# # Print the result
# result_df = pd.DataFrame(model_results).set_index("Model")
# print("### Model performance comparison result ###")
# print(result_df)

# # Pick the best model
# best_model_name = result_df['AUC'].idxmax()
# print(f"\nBest model: {best_model_name}")

# # Visualize
# result_df.plot(kind='bar', figsize=(10, 6))
# plt.title('Model Performance Comparison')
# plt.legend(loc='lower right')
# plt.show()
# #%%
# """1. Why is XGBoost the best model? (by AUC)

# Looking at the result table, Random Forest has the highest Accuracy, but the best model is XGBoost, which has the highest AUC. Here's why...

# AUC (0.8702): a metric representing the model's overall "classification ability." The closer to 1, the better the model distinguishes patients (1) from the general population (0). Of the three models, XGBoost has the best potential for distinguishing disease status.

# Data imbalance (log info): the log shows Number of positive: 118, negative: 16730. Disease patients make up only **about 0.7%** of the total data - a very severe imbalance.

# In a case like this, even answering "normal" for everyone would give 99.3% accuracy. So Accuracy is meaningless here, and AUC is the metric that actually shows the model's skill.


# ---


# 2. Detailed interpretation of the performance metrics

# F1-Score (0.1212): this score is currently very low. This means the model does well at predicting "normal," but its precision and recall at finding actual "patients" are still low. This suggests either there wasn't enough information to train on just 118 patients, or further tuning (e.g. preventing overfitting) is needed.

# LightGBM warning (Found whitespace): means it replaced whitespace in column names with underscores (_). This doesn't affect performance, so no need to worry.

# BoostFromScore (pavg=0.007): a log showing that when the model started training, it recognized "ah, this data has only 0.7% patients" and started predicting from that probability.


# ---


# 3. Result summary and conclusion
# On the current data, XGBoost can be evaluated as having learned **"the logic for distinguishing patients from the general population most precisely, even if the absolute number of correctly identified patients is small"** compared to the other models.


# ---



# Suggestions to further improve model performance
# Ways to address the current low F1-Score and better identify actual patients:
# Handling the class imbalance (SMOTE, etc.): the F1-Score could improve significantly by artificially increasing the patient (118) data, or using the scale_pos_weight parameter to give patient data more weight during training.
# Checking feature importance: the next step is to check which variables (e.g. insomnia, age, etc.) the best model (XGBoost) considered most important.
# """
# #%%
# # 1. Extract the feature importances of the best model (XGBoost)
# # Uses the 'models["XGBoost"]' object trained in the previous step.
# xgb_model = models["XGBoost"]
# importances = xgb_model.feature_importances_
# feature_names = X.columns

# # 2. Sort by importance and build the dataframe
# feature_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
# feature_df = feature_df.sort_values(by='Importance', ascending=False)

# # 3. Visualize
# plt.figure(figsize=(12, 8))
# sns.barplot(x='Importance', y='Feature', data=feature_df, palette='magma')

# plt.title("XGBoost Feature Importance (contribution to Alzheimer's/Parkinson's prediction)", fontsize=15, pad=20)
# plt.xlabel('Importance (score)', fontsize=12)
# plt.ylabel('Analysis Variable', fontsize=12)
# plt.grid(axis='x', linestyle='--', alpha=0.6)

# # Numeric labeling (show the percentage at the end of each bar)
# for i, v in enumerate(feature_df['Importance']):
#     plt.text(v, i, f' {v:.3f}', va='center', fontsize=10)

# plt.tight_layout()
# plt.show()

# # 4. Print a summary of the key results
# print("### Top 5 key variables ###")
# print(feature_df.head(5))
# #%%
# """## Apply SMOTE

# ### XGBoost
# """
# #--------------------------------------------------------------------------------------
# # !pip install imbalanced-learn  # run this if it's not installed.
# from imblearn.over_sampling import SMOTE
# from collections import Counter

# # 1. Check the data distribution before applying SMOTE
# print(f"Target distribution before oversampling: {Counter(y_train)}")

# # 2. Configure and apply SMOTE
# # sampling_strategy='auto' generates minority-class samples until it reaches a 1:1 ratio with the majority class.
# smote = SMOTE(random_state=42)
# X_train_over, y_train_over = smote.fit_resample(X_train, y_train)

# print(f"Target distribution after oversampling: {Counter(y_train_over)}")

# # 3. Retrain XGBoost on the SMOTE-resampled data
# # scale_pos_weight no longer needs to be set separately since the patient data is now sufficient.
# xgb_smote = XGBClassifier(
#     n_estimators=100,
#     learning_rate=0.1,
#     random_state=42,
#     eval_metric='logloss'
# )

# xgb_smote.fit(X_train_over, y_train_over)

# # 4. Evaluate performance (must be evaluated on the original test data X_test)
# y_pred_smote = xgb_smote.predict(X_test)
# y_prob_smote = xgb_smote.predict_proba(X_test)[:, 1]

# print("\n" + "="*30)
# print(f"Accuracy after SMOTE: {accuracy_score(y_test, y_pred_smote):.4f}")
# print(f"F1-Score after SMOTE: {f1_score(y_test, y_pred_smote):.4f}")
# print(f"AUC after SMOTE: {roc_auc_score(y_test, y_prob_smote):.4f}")
# print("="*30)

# import matplotlib.pyplot as plt
# import seaborn as sns
# from collections import Counter

# # --- [1] Visualize the change in data distribution ---
# fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# # Distribution before SMOTE
# train_dist_before = Counter(y_train)
# sns.barplot(x=list(train_dist_before.keys()), y=list(train_dist_before.values()), ax=axes[0], palette='pastel')
# axes[0].set_title(f'Before SMOTE (patients: {train_dist_before[1]})', fontsize=13)
# axes[0].set_xticklabels(['Normal (0)', 'Patient (1)'])
# axes[0].set_ylabel('Count')

# # Distribution after SMOTE
# train_dist_after = Counter(y_train_over)
# sns.barplot(x=list(train_dist_after.keys()), y=list(train_dist_after.values()), ax=axes[1], palette='coolwarm')
# axes[1].set_title(f'After SMOTE (patients: {train_dist_after[1]})', fontsize=13)
# axes[1].set_xticklabels(['Normal (0)', 'Patient (1)'])

# plt.suptitle('Resolving Training-Data Class Imbalance (SMOTE)', fontsize=16)
# plt.tight_layout(rect=[0, 0.03, 1, 0.95])
# plt.show()

# # --- [2] Compare the model performance metric changes ---
# # Compare the original XGBoost result with the post-SMOTE XGBoost result
# performance_comparison = pd.DataFrame({
#     'Metric': ['Accuracy', 'F1-Score', 'AUC'],
#     'Before_SMOTE': [accuracy_score(y_test, models["XGBoost"].predict(X_test)),
#                      f1_score(y_test, models["XGBoost"].predict(X_test)),
#                      roc_auc_score(y_test, models["XGBoost"].predict_proba(X_test)[:, 1])],
#     'After_SMOTE': [accuracy_score(y_test, y_pred_smote),
#                     f1_score(y_test, y_pred_smote),
#                     roc_auc_score(y_test, y_prob_smote)]
# })

# # Reshape for plotting
# perf_melted = performance_comparison
# #%%
# import matplotlib.pyplot as plt
# import seaborn as sns
# import pandas as pd
# from collections import Counter

# # --- [1] Visualize the change in data distribution (warning-fixed version) ---
# fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# # Distribution before SMOTE
# train_dist_before = Counter(y_train)
# keys_b = list(train_dist_before.keys())
# vals_b = list(train_dist_before.values())
# sns.barplot(x=keys_b, y=vals_b, ax=axes[0], hue=keys_b, palette='pastel', legend=False)
# axes[0].set_title(f'Before SMOTE (patients: {train_dist_before[1]})', fontsize=13)
# axes[0].set_xticks([0, 1])  # fixes the FixedLocator-related warning
# axes[0].set_xticklabels(['Normal (0)', 'Patient (1)'])
# axes[0].set_ylabel('Count')

# # Distribution after SMOTE
# train_dist_after = Counter(y_train_over)
# keys_a = list(train_dist_after.keys())
# vals_a = list(train_dist_after.values())
# sns.barplot(x=keys_a, y=vals_a, ax=axes[1], hue=keys_a, palette='coolwarm', legend=False)
# axes[1].set_title(f'After SMOTE (patients: {train_dist_after[1]})', fontsize=13)
# axes[1].set_xticks([0, 1])  # fixes the FixedLocator-related warning
# axes[1].set_xticklabels(['Normal (0)', 'Patient (1)'])

# plt.suptitle('Resolving Training-Data Class Imbalance (SMOTE)', fontsize=16)
# plt.tight_layout(rect=[0, 0.03, 1, 0.95])
# plt.show()

# # --- [2] Compare the model performance metric changes ---
# # Compare the previous XGBoost (Before) with the SMOTE-applied XGBoost (After) result
# performance_comparison = pd.DataFrame({
#     'Metric': ['Accuracy', 'F1-Score', 'AUC'],
#     'Before_SMOTE': [
#         accuracy_score(y_test, models["XGBoost"].predict(X_test)),
#         f1_score(y_test, models["XGBoost"].predict(X_test)),
#         roc_auc_score(y_test, models["XGBoost"].predict_proba(X_test)[:, 1])
#     ],
#     'After_SMOTE': [
#         accuracy_score(y_test, y_pred_smote),
#         f1_score(y_test, y_pred_smote),
#         roc_auc_score(y_test, y_prob_smote)
#     ]
# })

# # Reshape the data for the chart
# perf_melted = performance_comparison.melt(id_vars='Metric', var_name='SMOTE_Status', value_name='Score')

# plt.figure(figsize=(10, 6))
# ax = sns.barplot(data=perf_melted, x='Metric', y='Score', hue='SMOTE_Status', palette='muted')

# # Show the value above each bar
# for p in ax.patches:
#     height = p.get_height()
#     if height > 0: # only show if greater than 0
#         ax.annotate(f'{height:.3f}',
#                     (p.get_x() + p.get_width() / 2., height),
#                     ha='center', va='center', xytext=(0, 9),
#                     textcoords='offset points', fontsize=10, fontweight='bold')

# plt.title('Model Performance Before and After SMOTE', fontsize=15)
# plt.ylim(0, 1.1)
# plt.legend(loc='upper right', title='Data Status')
# plt.grid(axis='y', linestyle='--', alpha=0.5)
# plt.show()
# #%%
# from sklearn.model_selection import train_test_split
# from xgboost import XGBClassifier
# from sklearn.metrics import classification_report, roc_auc_score

# # 1. Set the independent variable (X) and dependent variable (y)
# # (uses the feature list defined earlier as-is)
# X = sleep_any_unique[final_features].astype(float)
# y = sleep_any_unique['Par_Alz_진단'].astype(int)

# # 2. Split the data (80:20 ratio)
# # test_size=0.2: 20% for testing, the remaining 80% for training
# # random_state=42: fix the random seed for experiment reproducibility
# # stratify=y: keep the target (disease status) ratio identical across train/test sets (essential for imbalanced data!)
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# print(f"Total data count: {len(X)}")
# print(f"Training data (80%): {len(X_train)}")
# print(f"Test data (20%): {len(X_test)}")

# # 3. Define the model and train (fit) on the 80% data
# model = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
# model.fit(X_train, y_train)

# # 4. Test performance (predict) on the remaining 20% data
# y_pred = model.predict(X_test)
# y_prob = model.predict_proba(X_test)[:, 1]

# # 5. Print the result report
# print("\n[Final model evaluation report]")
# print(classification_report(y_test, y_pred))
# print(f"AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
# #%%
# """### Comparing the three models"""
# #--------------------------------------------------------------------------------------
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from imblearn.over_sampling import SMOTE
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
# from xgboost import XGBClassifier
# from lightgbm import LGBMClassifier
# from sklearn.metrics import (accuracy_score, f1_score, recall_score,
#                              precision_score, roc_auc_score, classification_report)

# # --- [1] Prepare and split the data (keep the existing variable setup) ---
# X = sleep_any_unique[final_features].astype(float)
# y = sleep_any_unique['Par_Alz_진단'].astype(int)

# # Keep the class ratio consistent across the split via stratified sampling
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# # --- [2] Apply SMOTE (applied only to the training set) ---
# smote = SMOTE(random_state=42)
# X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# print(f"Training data before SMOTE: {len(X_train)}")
# print(f"Training data after SMOTE: {len(X_train_res)}")

# # --- [3] Define the models ---
# models = {
#     "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
#     "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, eval_metric='logloss'),
#     "LightGBM": LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1)
# }

# model_results = []

# # --- [4] Train the models and measure performance ---
# for name, model in models.items():
#     model.fit(X_train_res, y_train_res)  # train on the oversampled data
#     y_pred = model.predict(X_test)
#     y_prob = model.predict_proba(X_test)[:, 1]

#     # Compute the metrics
#     model_results.append({
#         "Model": name,
#         "Accuracy": accuracy_score(y_test, y_pred),
#         "Recall": recall_score(y_test, y_pred),
#         "Precision": precision_score(y_test, y_pred),
#         "F1-Score": f1_score(y_test, y_pred),
#         "AUC": roc_auc_score(y_test, y_prob)
#     })

# # --- [5] Print the result table ---
# result_df = pd.DataFrame(model_results).set_index("Model")
# print("\n### SMOTE-applied model performance comparison table ###")
# display(result_df)

# # --- [6] Visualize the result (comparing Accuracy, F1-Score, AUC) ---
# # A multi-bar chart similar to the requested image
# plot_cols = ['Accuracy', 'F1-Score', 'AUC']
# ax = result_df[plot_cols].plot(kind='bar', figsize=(12, 7), width=0.8)

# plt.title('Model Performance Comparison (SMOTE Applied)', fontsize=15, pad=20)
# plt.ylabel('Score', fontsize=12)
# plt.xlabel('Machine Learning Models', fontsize=12)
# plt.xticks(rotation=0)
# plt.legend(title='Metrics', bbox_to_anchor=(1.05, 1), loc='upper left')
# plt.grid(axis='y', linestyle='--', alpha=0.6)
# plt.ylim(0, 1.1)  # leave some headroom

# # Show the value above each bar
# for p in ax.patches:
#     ax.annotate(f'{p.get_height():.3f}',
#                 (p.get_x() + p.get_width() / 2., p.get_height()),
#                 ha='center', va='center',
#                 xytext=(0, 9),
#                 textcoords='offset points',
#                 fontsize=9)

# plt.tight_layout()
# plt.show()
# #%%
# """## Apply the class-weight option

# ### XGBoost
# """
# #--------------------------------------------------------------------------------------
# from xgboost import XGBClassifier
# from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
# import seaborn as sns
# import matplotlib.pyplot as plt

# # 1. Compute the class weight (normal-group count / disease-group count)
# # Automatically computes and applies the counts of 0 and 1 in y_train.
# counts = y_train.value_counts()
# ratio = counts[0] / counts[1]
# print(f"Computed weight (scale_pos_weight): {ratio:.2f}")

# # 2. Define the model (adding the weight option)
# # scale_pos_weight=ratio gives more weight to the minority class.
# weighted_model = XGBClassifier(
#     n_estimators=100,
#     random_state=42,
#     scale_pos_weight=ratio,
#     eval_metric='logloss'
# )

# # 3. Train the model
# weighted_model.fit(X_train, y_train)

# # 4. Predict and compute the probability
# y_pred_w = weighted_model.predict(X_test)
# y_prob_w = weighted_model.predict_proba(X_test)[:, 1]

# # 5. Print the result report
# print("\n[Final model evaluation report after applying weights]")
# print(classification_report(y_test, y_pred_w))
# print(f"AUC Score: {roc_auc_score(y_test, y_prob_w):.4f}")

# # 6. Visualize the confusion matrix (visually check how many patients were correctly identified)
# plt.figure(figsize=(6, 4))
# cm = confusion_matrix(y_test, y_pred_w)
# sns.heatmap(cm, annot=True, fmt='d', cmap='Reds')
# plt.title('Confusion Matrix (Weighted XGBoost)')
# plt.xlabel('Predicted')
# plt.ylabel('Actual')
# plt.show()
# #%%
# """### Comparing the three models"""
# #--------------------------------------------------------------------------------------
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
# from xgboost import XGBClassifier
# from lightgbm import LGBMClassifier
# from sklearn.metrics import (accuracy_score, f1_score, recall_score,
#                              precision_score, roc_auc_score)

# # --- [1] Prepare and split the data ---
# X = sleep_any_unique[final_features].astype(float)
# y = sleep_any_unique['Par_Alz_진단'].astype(int)

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# # --- [2] Compute the weight ratio ---
# # Compute the ratio of the control group (0) to the experimental group (1) and set it as the weight (about 45x)
# # In the original data, the control group was about 45x the experimental group
# # But in the current training data (y_train), the control group is about 142x the experimental group, so the weight ends up more extreme
# ratio = float(y_train.value_counts()[0] / y_train.value_counts()[1])
# # ratio=45
# print(f"Configured weight ratio (Scale_pos_weight): {ratio:.2f}")

# # --- [3] Define the models (with the weight option applied) ---
# models = {
#     "Random Forest": RandomForestClassifier(
#         n_estimators=100,
#         class_weight='balanced', # RF uses the 'balanced' keyword
#         random_state=42
#     ),
#     "XGBoost": XGBClassifier(
#         n_estimators=100,
#         scale_pos_weight=ratio,  # XGBoost weight
#         learning_rate=0.1,
#         random_state=42,
#         eval_metric='logloss'
#     ),
#     "LightGBM": LGBMClassifier(
#         n_estimators=100,
#         scale_pos_weight=ratio,  # LightGBM weight
#         learning_rate=0.1,
#         random_state=42,
#         verbose=-1
#     )
# }

# model_results = []

# # --- [4] Train the models and measure performance ---
# for name, model in models.items():
#     model.fit(X_train, y_train)  # train on the original data as-is, since the weight option is used
#     y_pred = model.predict(X_test)
#     y_prob = model.predict_proba(X_test)[:, 1]

#     # Compute the metrics
#     model_results.append({
#         "Model": name,
#         "Accuracy": accuracy_score(y_test, y_pred),
#         "Recall": recall_score(y_test, y_pred),
#         "Precision": precision_score(y_test, y_pred),
#         "F1-Score": f1_score(y_test, y_pred),
#         "AUC": roc_auc_score(y_test, y_prob)
#     })

# # --- [5] Print the result table ---
# result_df = pd.DataFrame(model_results).set_index("Model")
# print("\n### Weighted-model performance comparison table ###")
# display(result_df)

# # --- [6] Visualize the result (comparing Accuracy, F1-Score, AUC) ---
# plot_cols = ['Accuracy', 'F1-Score', 'AUC']
# ax = result_df[plot_cols].plot(kind='bar', figsize=(12, 7), width=0.8)

# plt.title('Model Performance Comparison (Weighted Models)', fontsize=15, pad=20)
# plt.ylabel('Score', fontsize=12)
# plt.xlabel('Machine Learning Models', fontsize=12)
# plt.xticks(rotation=0)
# plt.legend(title='Metrics', bbox_to_anchor=(1.05, 1), loc='upper left')
# plt.grid(axis='y', linestyle='--', alpha=0.6)
# plt.ylim(0, 1.1)

# # Show the value above each bar
# for p in ax.patches:
#     ax.annotate(f'{p.get_height():.3f}',
#                 (p.get_x() + p.get_width() / 2., p.get_height()),
#                 ha='center', va='center',
#                 xytext=(0, 9),
#                 textcoords='offset points',
#                 fontsize=9)

# plt.tight_layout()
# plt.show()
# #%%
# """## Resolving data imbalance: undersampling + EasyEnsemble


# """
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
# from imblearn.ensemble import EasyEnsembleClassifier
# from xgboost import XGBClassifier

# # ============================================================
# # 1. Load and preprocess the data
# # ============================================================

# # Adjust this to wherever you saved the data
# file_path = r'data/국민건강보험공단_진료내역정보_2023.CSV'

# print("Loading data...")
# df = pd.read_csv(file_path, encoding='cp949', usecols=['가입자일련번호', '성별코드', '연령대코드', '주상병코드', '부상병코드'])

# # Handle NaNs and create sleep/brain-disease flags
# df[['주상병코드', '부상병코드']] = df[['주상병코드', '부상병코드']].fillna('')
# 주상, 부상 = df['주상병코드'].astype(str), df['부상병코드'].astype(str)

# df['has_G47'] = (주상.str.startswith('G47') | 부상.str.startswith('G47')).astype(int)
# df['has_brain'] = (주상.str.contains('G20|G30') | 부상.str.contains('G20|G30')).astype(int)

# # Sleep-disorder subtype mapping
# sleep_map = {     'G470': 'G470 Insomnia',     'G471': 'G471 Hypersomnia',     'G472': 'G472 Circadian Rhythm Sleep-Wake Disorder',     'G473': 'G473 Sleep Apnea',     'G474': 'G474 Narcolepsy',     'G478': 'G478 Other Sleep Disorders',     'G479': 'G479 Unspecified Sleep Disorder' }
# for code, col in sleep_map.items():
#     df[col] = (주상.str.startswith(code) | 부상.str.startswith(code)).astype(int)

# # ============================================================
# # 2. Aggregate at the patient level and define the target
# # ============================================================
# agg_dict = {'성별코드':'first', '연령대코드':'first', 'has_G47':'max', 'has_brain':'max'}
# agg_dict.update({col: 'max' for col in sleep_map.values()})

# patient_df = df.groupby('가입자일련번호', sort=False).agg(agg_dict).reset_index()

# # Extract only sleep-disorder patients (defines the disease group)
# patient_df = patient_df[patient_df['has_G47'] == 1].copy()
# patient_df['Par_Alz_진단'] = patient_df['has_brain'].astype(int)

# # Preprocess age group/sex
# age_mapping = {i: 1 if i <= 8 else (i-7)//2 + 1 for i in range(1, 19)} # simplified mapping logic
# patient_df['연령대_재그룹'] = patient_df['연령대코드'].map(age_mapping)
# patient_df['성별_01'] = patient_df['성별코드'].map({1: 0, 2: 1})
# patient_df = patient_df.dropna(subset=['연령대_재그룹', '성별_01'])

# # ============================================================
# # 3. Machine learning training (EasyEnsemble)
# # ============================================================
# features = ['성별_01', '연령대_재그룹'] + list(sleep_map.values())
# X = patient_df[features].astype(int)
# y = patient_df['Par_Alz_진단'].astype(int)

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# print(f"\n[Data overview] Total:{len(patient_df):,} | Disease group:{y.sum():,} | Normal group:{(y==0).sum():,}")

# ee_model = EasyEnsembleClassifier(
#     n_estimators=10,
#     estimator=XGBClassifier(n_estimators=50, learning_rate=0.1, eval_metric='logloss'),
#     random_state=42, n_jobs=-1
# ).fit(X_train, y_train)

# # ============================================================
# # 4. Print the result and optimize Youden's index
# # ============================================================
# y_prob = ee_model.predict_proba(X_test)[:, 1]
# y_pred_init = ee_model.predict(X_test)

# # Compute Youden's index
# fpr, tpr, thresholds = roc_curve(y_test, y_prob)
# j_scores = tpr + (1 - fpr) - 1
# best_idx = np.argmax(j_scores)
# best_threshold = thresholds[best_idx]

# # Print the result
# print("\n" + "="*60)
# print(f"### 1. Baseline analysis result (Threshold: 0.5) ###")
# print(f"AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
# print(classification_report(y_test, y_pred_init))

# print("\n" + "="*60)
# print(f"### 2. Youden's-index-optimized result (Threshold: {best_threshold:.4f}) ###")
# y_pred_youden = (y_prob >= best_threshold).astype(int)
# print(f"Max Youden's Index (J): {j_scores[best_idx]:.4f}")
# print(classification_report(y_test, y_pred_youden))
# print("="*60)

# # ============================================================
# # 5. Visualization (all at once)
# # ============================================================
# plt.rcParams['font.family'] = 'Malgun Gothic'
# plt.rcParams['axes.unicode_minus'] = False

# fig = plt.figure(figsize=(18, 5))

# # [1] Confusion matrix (after optimization)
# ax1 = fig.add_subplot(131)
# sns.heatmap(confusion_matrix(y_test, y_pred_youden), annot=True, fmt='d', cmap='Reds', ax=ax1)
# ax1.set_title('Confusion Matrix After Optimization')
# ax1.set_xlabel('Predicted'); ax1.set_ylabel('Actual')

# # [2] Feature importance
# ax2 = fig.add_subplot(132)
# importances = np.mean([est.named_steps['classifier'].feature_importances_ for est in ee_model.estimators_], axis=0)
# feat_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values('Importance')
# ax2.barh(feat_df['Feature'], feat_df['Importance'], color='#D85A30')
# ax2.set_title('Feature Importance')

# # [3] ROC curve and Youden's-index point
# ax3 = fig.add_subplot(133)
# ax3.plot(fpr, tpr, color='blue', label=f'AUC = {roc_auc_score(y_test, y_prob):.4f}')
# ax3.plot([0, 1], [0, 1], 'k--')
# ax3.scatter(fpr[best_idx], tpr[best_idx], color='red', s=100, label=f'Best Threshold ({best_threshold:.2f})')
# ax3.set_title('ROC Curve & Youden\'s Index')
# ax3.set_xlabel('False Positive Rate'); ax3.set_ylabel('True Positive Rate')
# ax3.legend()

# plt.tight_layout()
# plt.show()


# %%


#%%
# ============================================================
# Sleep-disorder-based brain-disease prediction model
# ============================================================
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
#%%

# 1. Prepare the variables
sleep_map = {'G470':'Insomnia', 'G471':'Hypersomnia', 'G472':'Circadian Rhythm Sleep-Wake Disorder', 'G473':'Sleep Apnea', 'G474':'Narcolepsy', 'G478':'Other Sleep Disorders', 'G479':'Unspecified Sleep Disorder'}
for code, name in sleep_map.items():
    sleep_any_unique[name] = (sleep_any_unique['주상병코드'].str.startswith(code, na=False) |
                              sleep_any_unique['부상병코드'].str.startswith(code, na=False)).astype(int)

final_features = ['성별_재그룹', '연령대_재그룹'] + list(sleep_map.values())
X = sleep_any_unique[final_features].values  # convert to a numpy array to avoid conflicts
y = sleep_any_unique['Par_Alz_진단'].values.astype(int)

# 2. Configure the models
ratio = (len(y) - sum(y)) / sum(y)
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42,
                             objective='binary:logistic', eval_metric='logloss', scale_pos_weight=ratio),
    "LightGBM": LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42, class_weight='balanced', verbose=-1)
}

# 3. Stratified K-Fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
final_results = []

for name, model in models.items():
    print(f"Analyzing {name}...")
    metrics = {'acc': [], 'pre': [], 'rec': [], 'f1': [], 'auc': []}

    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Train and predict
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] # extract the probability value directly here

        # Compute the metrics
        metrics['acc'].append(accuracy_score(y_test, y_pred))
        metrics['pre'].append(precision_score(y_test, y_pred, zero_division=0))
        metrics['rec'].append(recall_score(y_test, y_pred))
        metrics['f1'].append(f1_score(y_test, y_pred, zero_division=0))
        metrics['auc'].append(roc_auc_score(y_test, y_prob))

    final_results.append({
        "Model": name,
        "Accuracy": np.mean(metrics['acc']),
        "Precision": np.mean(metrics['pre']),
        "Recall": np.mean(metrics['rec']),
        "F1-Score": np.mean(metrics['f1']),
        "AUC": np.mean(metrics['auc'])
    })

# 4. Print the result
result_df = pd.DataFrame(final_results).set_index("Model")
print("\n" + "="*60)
print("### [Validation complete] Final model performance result ###")
print("="*60)
print(result_df.round(3))

# ============================================================
# 5. Visualization improvements (horizontal x-axis labels and design)
# ============================================================
plt.rcParams['font.family'] = 'Malgun Gothic' # prevent Korean text from rendering incorrectly
plt.rcParams['axes.unicode_minus'] = False

# Create the bar chart
ax = result_df[['Recall', 'AUC']].plot(
    kind='bar',
    figsize=(10, 6),
    width=0.7
)

# [Key] Keep the x-axis labels horizontal (rotation=0)
plt.xticks(rotation=0, fontsize=11)
plt.yticks(fontsize=10)

# Set the title and labels
plt.title('Final Model Performance Comparison (Recall vs AUC)', fontsize=15, pad=20)
plt.ylabel('Score (0.0 ~ 1.0)', fontsize=12)
plt.xlabel('Model Name', fontsize=12)

# Adjust the legend position
plt.legend(loc='lower right', shadow=True)

# Show the numeric value (to 2 decimal places above each bar)
for p in ax.patches:
    ax.annotate(f"{p.get_height():.2f}",
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha = 'center', va = 'center',
                xytext = (0, 7),
                textcoords = 'offset points',
                fontsize=10, fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()
#%%
"""# Resolving data imbalance: EasyEnsemble"""
# Confirm the required library is installed: pip install imbalanced-learn
from imblearn.ensemble import EasyEnsembleClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix

#%%
# ============================================================
# [Final version] EasyEnsemble + Youden's-index optimization + 3-panel visualization
# ============================================================
from imblearn.ensemble import EasyEnsembleClassifier
from sklearn.metrics import roc_curve, classification_report, confusion_matrix, roc_auc_score

# 1. Prepare the data (sleep-disorder subtype mapping and variable setup)
sleep_map = {'G470':'Insomnia', 'G471':'Hypersomnia', 'G472':'Circadian Rhythm Sleep-Wake Disorder',
             'G473':'Sleep Apnea', 'G474':'Narcolepsy', 'G478':'Other Sleep Disorders', 'G479':'Unspecified Sleep Disorder'}

for code, name in sleep_map.items():
    sleep_any_unique[name] = (sleep_any_unique['주상병코드'].str.startswith(code, na=False) |
                              sleep_any_unique['부상병코드'].str.startswith(code, na=False)).astype(int)

features = ['성별_재그룹', '연령대_재그룹'] + list(sleep_map.values())
X = sleep_any_unique[features].values
y = sleep_any_unique['Par_Alz_진단'].values.astype(int)

# 2. Define the EasyEnsemble model (using XGBoost as the internal classifier)
# n_estimators=10: splits the majority class into 10 parts and ensembles 10 models (to prevent information loss)
ee_model = EasyEnsembleClassifier(
    n_estimators=10,
    estimator=XGBClassifier(n_estimators=50, learning_rate=0.1, eval_metric='logloss', random_state=42),
    random_state=42,
    n_jobs=1 # avoid conflicts
)

# 3. Train via Stratified K-Fold and extract Youden's index
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Save the last fold's data for visualization
for train_idx, test_idx in skf.split(X, y):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    ee_model.fit(X_train, y_train)

# 4. Evaluate performance and optimize Youden's Index
y_prob = ee_model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

# Compute Youden's index: J = Sensitivity + Specificity - 1
j_scores = tpr + (1 - fpr) - 1
best_idx = np.argmax(j_scores)
best_threshold = thresholds[best_idx]

# Predict applying the optimal threshold
y_pred_youden = (y_prob >= best_threshold).astype(int)

print("\n" + "="*60)
print(f"### EasyEnsemble model analysis result (optimal threshold: {best_threshold:.4f}) ###")
print(f"AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
print(f"Max Youden's Index: {j_scores[best_idx]:.4f}")
print("-" * 60)
print(classification_report(y_test, y_pred_youden))
print("="*60)

# 5. Visualization (3-panel set)
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

fig = plt.figure(figsize=(18, 5))

# [1] Confusion matrix
ax1 = fig.add_subplot(131)
sns.heatmap(confusion_matrix(y_test, y_pred_youden), annot=True, fmt='d', cmap='Reds', ax=ax1)
ax1.set_title('Confusion Matrix After Optimization')
ax1.set_xlabel('Predicted'); ax1.set_ylabel('Actual')

# [2] Feature importance (average across the ensembled models)
ax2 = fig.add_subplot(132)
# Average the importances across each internal XGBoost model in EasyEnsemble
importances = np.mean([est.named_steps['classifier'].feature_importances_ for est in ee_model.estimators_], axis=0)
feat_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values('Importance')
ax2.barh(feat_df['Feature'], feat_df['Importance'], color='#D85A30')
ax2.set_title('Feature Importance')

# [3] ROC curve and the optimal point
ax3 = fig.add_subplot(133)
ax3.plot(fpr, tpr, color='blue', label=f'AUC = {roc_auc_score(y_test, y_prob):.4f}')
ax3.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax3.scatter(fpr[best_idx], tpr[best_idx], color='red', s=100, label=f'Optimal Threshold ({best_threshold:.2f})')
ax3.set_title('ROC Curve & Youden\'s Index')
ax3.set_xlabel('False Positive Rate'); ax3.set_ylabel('True Positive Rate')
ax3.legend()

plt.tight_layout()
plt.show()
# %%
"""#Model Performance Comparison"""
# ============================================================
# [Final] Combined performance comparison of 4 models (RF, XGB, LGBM, EasyEnsemble)
# ============================================================
from imblearn.ensemble import EasyEnsembleClassifier

# 1. Define the model list
ratio = (len(y) - sum(y)) / sum(y)

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42,
                             objective='binary:logistic', eval_metric='logloss', scale_pos_weight=ratio),
    "LightGBM": LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42,
                               class_weight='balanced', verbose=-1),
    "EasyEnsemble": EasyEnsembleClassifier(n_estimators=10,
                                           estimator=XGBClassifier(n_estimators=50, learning_rate=0.1, eval_metric='logloss'),
                                           random_state=42, n_jobs=1)
}

# 2. Run the combined performance evaluation (5-fold cross-validation)
all_model_results = []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"Analyzing the {name} model...")
    metrics = {'acc': [], 'pre': [], 'rec': [], 'f1': [], 'auc': []}

    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics['acc'].append(accuracy_score(y_test, y_pred))
        metrics['pre'].append(precision_score(y_test, y_pred, zero_division=0))
        metrics['rec'].append(recall_score(y_test, y_pred))
        metrics['f1'].append(f1_score(y_test, y_pred, zero_division=0))
        metrics['auc'].append(roc_auc_score(y_test, y_prob))

    all_model_results.append({
        "Model": name,
        "Accuracy": np.mean(metrics['acc']),
        "Precision": np.mean(metrics['pre']),
        "Recall": np.mean(metrics['rec']),
        "F1-Score": np.mean(metrics['f1']),
        "AUC": np.mean(metrics['auc'])
    })

# 3. Build and print the comparison dataframe
comparison_df = pd.DataFrame(all_model_results).set_index("Model")
print("\n" + "="*70)
print("### [Full Model Performance Comparison Report] ###")
print("="*70)
print(comparison_df.sort_values(by='AUC', ascending=False).round(3))

# 4. Combined comparison visualization
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# Choose the metrics to visualize (focused on Recall and AUC, the most important for medical data)
ax = comparison_df[['Recall', 'AUC']].sort_values(by='AUC').plot(
    kind='bar', figsize=(12, 7), width=0.8
)

# Display the values and set the formatting
plt.xticks(rotation=0, fontsize=11)
plt.title('Combined Performance Comparison of 4 Models (Recall & AUC)', fontsize=16, pad=20)
plt.ylabel('Score', fontsize=12)
plt.legend(loc='lower right', shadow=True)

# Add a value label above each bar
for p in ax.patches:
    ax.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width()/2., p.get_height()),
                ha='center', va='center', xytext=(0, 8), textcoords='offset points', fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()





#%%