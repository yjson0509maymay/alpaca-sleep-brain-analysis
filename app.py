import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import date
import time

# --- 0. Page config ---
st.set_page_config(page_title="Alpa-Ca", page_icon="🦙", layout="wide", initial_sidebar_state="expanded")

st.markdown("""

<style>
    /* 1. Base layout */
    .main { background-color: #ffffff; }

    /* 2. Checkbox container alignment and text */
    div[data-testid="stCheckbox"] label {
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 12px !important;
        min-height: 40px !important;
    }

    /* Checkbox text */
    div[data-testid="stCheckbox"] label p,
    div[data-testid="stCheckbox"] label span,
    div[data-testid="stCheckbox"] * {
        font-size: 24px !important;
        font-weight: 400 !important;
        color: #1e293b !important;
        line-height: 1.2 !important;
        margin: 0 !important;
        padding: 0 !important;
        font-family: 'Pretendard', sans-serif !important;
    }

    /* 3. Checkbox icon size */
    div[data-testid="stCheckbox"] [data-testid="stWidgetLabel"] div div {
        transform: scale(1.2) !important;
        margin: 0 !important;
        display: flex !important;
        align-items: center !important;
    }

    /* Vertical spacing between checkbox items */
    div[data-testid="stCheckbox"] {
        margin-bottom: 12px !important;
        padding: 5px 0 !important;
    }

    /* 4. Result-screen grade badge and guide boxes */
    .grade-badge {
        display: inline-block;
        padding: 10px 25px;
        border-radius: 30px;
        font-size: 1.5rem !important;
        font-weight: bold;
        margin: 10px 0;
    }
    .grade-safe    { background-color: #d4edda; color: #155724; }
    .grade-caution { background-color: #fff3cd; color: #856404; }
    .grade-warning { background-color: #ffe0b2; color: #e65100; }
    .grade-danger  { background-color: #f8d7da; color: #721c24; }

    .guide-box, .guide-box-urgent {
        padding: 20px 25px !important;
        border-radius: 12px !important;
        margin-bottom: 15px !important;
        font-size: 1.6rem !important;
    }
    .guide-box { background: #f0f7ff; border-left: 8px solid #2563eb; }
    .guide-box-urgent { background: #fff5f5; border-left: 8px solid #dc2626; }

    /* 5. Navigation buttons and home screen */
    [data-testid="stButton"] button[kind="primary"] {
        background-color: #2563eb;
        color: white;
        font-size: 1.3rem !important;
        font-weight: bold !important;
        border-radius: 50px !important;
    }

    .stButton > button[kind="secondary"] p {
        font-size: 1.1rem !important;
        font-weight: bold !important;
    }

    .hero-container h1 { font-size: 3.0rem !important; font-weight: 800; }
</style>

""", unsafe_allow_html=True)

# --- Session state init for page routing ---
if 'page' not in st.session_state:
    st.session_state.page = 'home'

def set_page(page_name):
    st.session_state.page = page_name

# --- 1. Load model and data ---
@st.cache_resource
def load_model():
    try:
        # Load the XGBoost model file and set the optimal threshold 0.4045 (40.45%)
        model = joblib.load('xgboost_sleep_model.pkl')
        best_thresh = 0.4045
        return model, best_thresh
    except Exception as e:
        # 🚨 On error, show a red error message on screen explaining the cause.
        st.error(f"Could not load the model file. Error: {e}")
        return None, None

@st.cache_data
def load_data():
    try:

        risk_table = pd.read_csv('risk_table.csv')
        overall = pd.read_csv('overall_table.csv', index_col=0)

        return {'risk_table': risk_table, 'overall': overall}

    except Exception as e:
        st.error(f"Error loading statistics data: {e}")
        return None

def get_age_code(birth_date):
    age = date.today().year - birth_date.year
    code = (age // 5) + 1
    return min(max(code, 1), 18), age


# --- 2. Compute sleep score / grade ---
def calc_sleep_score(matched_codes, data, age_code, gender_code):
    if data is None or not matched_codes:
        return 0.0

    risk_table = data['risk_table']
    prob_safe = 1.0  # probability that everything is safe (100%)

    for code in matched_codes:
        row = risk_table[
            (risk_table['연령대코드'] == age_code) &
            (risk_table['성별코드'] == gender_code) &
            (risk_table['수면세부코드'] == code)
        ]

        if row.empty or row['환자수'].values[0] < 5:
            row = risk_table[risk_table['수면세부코드'] == code]
            if row.empty:
                continue
            risk_percent = ((row['파킨슨'].sum() + row['알츠하이머'].sum()) / row['환자수'].sum() * 100)
        else:
            risk_percent = row['위험도'].values[0]

        prob_safe *= (1 - (risk_percent / 100.0))

    combined_risk = (1.0 - prob_safe) * 100
    return round(min(combined_risk, 100.0), 2)

# Derives the grade using the AI's computed optimal threshold
def get_grade(score, threshold_percent):
    if score == 0 or score < (threshold_percent * 0.5):
        return "Normal", "safe", "✅"
    elif score < threshold_percent:
        return "Caution", "caution", "🟡"
    elif score < (threshold_percent * 1.5):
        return "Warning", "warning", "🟠"
    else:
        return "Danger", "danger", "🔴"

# Step-by-step action guide data
GUIDES = {
    'G478': {
        'name': 'Other sleep disorders',
        'now': [
            "Remove sharp objects from the bedside (prevent falls/injury)",
            "Ask a partner or family member to observe your symptoms",
            "Schedule a neurology visit (essential to check for prodromal Parkinson's)",
        ],
        'long': [
            "Regular neurology follow-up every 6-12 months",
            "Protect brain and nerve health with regular aerobic exercise",
            "Confirm REM sleep behavior disorder with formal polysomnography (PSG)",
        ],
        'urgent': True
    },
    'G473': {
        'name': 'Sleep apnea',
        'now': [
            "Try sleeping on your side (sleeping on your back worsens airway blockage)",
            "Avoid alcohol and sleeping pills",
            "Consult an ENT or sleep medicine specialist",
        ],
        'long': [
            "Check apnea severity with polysomnography",
            "Discuss CPAP use with a specialist",
            "Weight management (obesity is a major cause of apnea)",
        ],
        'urgent': True
    },
    'G474': {
        'name': 'Narcolepsy and cataplexy',
        'now': [
            "Avoid risky activities such as driving or operating machinery",
            "Use short naps (10-20 minutes) strategically",
            "Discuss a cerebrospinal fluid test with a neurologist",
        ],
        'long': [
            "Maintain a regular sleep schedule",
            "Only small amounts of caffeine right before drowsiness",
            "Discuss whether prescription medication is needed with a specialist",
        ],
        'urgent': True
    },
    'G470': {
        'name': 'Insomnia',
        'now': [
            "Turn off your phone/TV 1 hour before bed",
            "Keep the bedroom at 18-20°C and fully dark",
            "Don't force yourself to lie down if you're not sleepy",
        ],
        'long': [
            "Wake up at the same time every day (including weekends)",
            "Get at least 30 minutes of daytime sunlight (restores melatonin rhythm)",
            "Consider a cognitive behavioral therapy for insomnia (CBT-I) program",
        ],
        'urgent': False
    },
    'G471': {
        'name': 'Hypersomnia',
        'now': [
            "Limit naps to before 3pm and under 20 minutes",
            "Open the curtains for sunlight as soon as you wake up",
            "Avoid a high-carb breakfast (prevents blood sugar spikes)",
        ],
        'long': [
            "Check for medical causes such as thyroid issues or anemia",
            "Strengthen the brain's arousal system with regular aerobic exercise",
            "Check sleep quality with polysomnography",
        ],
        'urgent': False
    },
    'G472': {
        'name': 'Circadian rhythm sleep-wake disorder',
        'now': [
            "Start shifting bed/wake times gradually in 30-minute steps from today",
            "Block bright light/blue light in the evening",
            "No late-night snacks (meal timing also affects the body clock)",
        ],
        'long': [
            "Consider using a light therapy device",
            "Try melatonin supplements only after consulting a specialist",
            "If you're a shift worker, request a schedule adjustment",
        ],
        'urgent': False
    },
    'G479': {
        'name': 'Unspecified sleep disorder',
        'now': [
            "Start keeping a sleep diary (time fell asleep, number of awakenings, morning condition)",
            "Stop caffeine intake after 2pm",
        ],
        'long': [
            "Visit a sleep medicine clinic if it persists over 2 weeks",
            "Also assess psychological stress and anxiety levels",
        ],
        'urgent': False
    },
}

# --- 3. Load ---
model, best_threshold = load_model()
final_df = load_data()


# =========================================================
# --- 4. Top navigation bar (GNB) ---
# =========================================================
st.markdown("<div style='padding-top: 15px;'></div>", unsafe_allow_html=True)

# --- 3. Sidebar ---
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #2563eb; font-family: Pretendard;'>🦙 Alpa-Ca</h2>", unsafe_allow_html=True)
    st.markdown("<h5 style='text-align: center; color: #4b5563;'>Team Kkamjolkkamkka (Sleep & Brain Care)</h5>", unsafe_allow_html=True)
    st.write("")

    col_logo1, col_logo2 = st.columns(2)
    with col_logo1:
        try:
            st.image("alpacalogo.png", use_container_width=True)
        except:
            pass
    with col_logo2:
        try:
            st.image("ggamlogo.png", use_container_width=True)
        except:
            pass

    st.divider()

    st.markdown("### 🧠 Project Overview")
    st.write("This service uses National Health Insurance Service treatment-history big data (a sample of 1,000,000 people) and an XGBoost machine learning model to predict the association between sleep-disorder symptoms and neurodegenerative diseases (Parkinson's disease, Alzheimer's disease), and provides a prevention guide.")

    st.divider()

    st.markdown("### 📊 Big Data Analysis Overview")
    st.markdown("- **Data analyzed**: National Health Insurance Service treatment history data (2023)")
    st.markdown("- **Total sample analyzed**: 1,000,000 people")
    st.markdown("- **Diseases predicted**: Parkinson's disease (G20), Alzheimer's disease (G30)")
    st.markdown("- **Sleep disorder types**: insomnia, hypersomnia, apnea, narcolepsy, behavior disorder, etc.")

    st.divider()

    st.markdown("### 🌙 5 Rules for Healthy Sleep Hygiene")
    st.markdown("1. ⏰ **Regular sleep**: go to bed and wake up at the same time every day.")
    st.markdown("2. ☀️ **Get daytime sunlight**: at least 30 minutes of sunlight during the day helps melatonin release.")
    st.markdown("3. 📵 **Keep your phone away**: avoid blue-light exposure for 1 hour before bed.")
    st.markdown("4. ☕ **Limit caffeine**: avoid coffee and other caffeinated drinks after 2pm.")
    st.markdown("5. 🌡️ **A comfortable environment**: keep the bedroom cool and dark at 18-20°C.")

# Logo on the left, tab buttons on the right
nav_cols = st.columns([0.8, 0.8, 3, 1, 1, 1])

with nav_cols[0]:
    # 💡 [Logo 1]
    try:
        st.image("alpacalogo.png", use_container_width=True)
    except:
        st.markdown("<h4 style='color: #2563eb;'>🦙 Alpa-Ca</h4>", unsafe_allow_html=True)

with nav_cols[1]:
    # 💡 [Logo 2]
    try:
        st.image("ggamlogo.png", use_container_width=True)
    except:
        st.markdown("<h4 style='color: #2563eb;'>Kkamjolkkamkka</h4>", unsafe_allow_html=True)

with nav_cols[2]:
   pass

def nav_button(label, target_page):
    is_active = (st.session_state.page == target_page)

    display_label = f"🔹 {label}" if is_active else label

    if st.button(display_label, key=f"btn_{label}", use_container_width=True, type="secondary"):
        set_page(target_page)
        st.rerun()

    if is_active:
        st.markdown("<div style='height: 3px; background-color: #2563eb; margin-top: -15px; border-radius: 2px;'></div>", unsafe_allow_html=True)

with nav_cols[3]: nav_button("Home", "home")
with nav_cols[4]: nav_button("Predict", "predict")
with nav_cols[5]: nav_button("Statistics", "stats")

st.divider()

# Inject CSS: change the font size of navigation bar button text
st.markdown("""
    <style>
    /* Text style inside the navigation bar buttons */
    div.stButton > button p {
        font-size: 20px !important; /* adjust to the size you want */
        font-weight: bold !important; /* add this to emphasize */
    }

    /* To also scale button height with the font size */
    div.stButton > button {
        height: 3em !important;
    }
    </style>
    """, unsafe_allow_html=True)

# =========================================================
# --- 5. Page rendering ---
# =========================================================

# ---------------------------------------------------------
# [Screen 1] Home
# ---------------------------------------------------------
if st.session_state.page == 'home':
    st.markdown("""
    <div class='hero-container' style='text-align: center;'>
        <h1 style='font-size: 3.0rem; font-weight: bold; margin-bottom: 10px;'>
            Your sleep is a signal of your brain health
        </h1>
        <h3 style='font-size: 1.6rem; font-weight: 500; color: #4B5563; margin-bottom: 35px;'>
            🌙 How has your night been?
        </h3>
        <p style='font-size: 1.2rem; color: gray; margin-bottom: 50px;'>
            Using public health big data and machine learning algorithms,<br>
            analyze the link between sleep disorders and neurodegenerative disease and check your personalized guide.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        if st.button("🌕 Start prediction", type="primary", use_container_width=True):
            set_page('predict')
            st.rerun()

# ---------------------------------------------------------
# [Screen 2] AI brain-health prediction (existing logic fully preserved)
# ---------------------------------------------------------
elif st.session_state.page == 'predict':
    st.header("🧠 Machine-Learning-Based Brain Disease Risk Prediction")
    st.write("We built an AI model based on public data to analyze the link between sleep disorders and neurodegenerative disease. Based on the sleep symptoms you enter, we objectively analyze your brain-health risk.")
    st.divider()

    # Initialize session_state that stores the current step
    if 'pred_step' not in st.session_state:
        st.session_state.pred_step = 1

    # --- [Step 1] Enter user info ---
    if st.session_state.pred_step == 1:
        st.subheader("Step 1: 👤 Enter User Info")

        # Initialize to remember the previous input (guarantee an age range of 50 to 102)
        today = date.today()
        min_date = date(1900, 1, 1) # allow back to 1900, further back than age 102
        max_date = date(today.year - 50, today.month, today.day) # age 50

        if 'gender' not in st.session_state:
            st.session_state.gender = "Male"
        if 'birth' not in st.session_state:
            st.session_state.birth = date(today.year - 50, 1, 1)

        default_birth = st.session_state.birth
        if default_birth < min_date:
            default_birth = min_date
        elif default_birth > max_date:
            default_birth = max_date

        gender = st.radio("Sex", ["Male", "Female"], horizontal=True, index=0 if st.session_state.gender == "Male" else 1)
        birth = st.date_input(
            "Date of birth",
            value=default_birth,
            min_value=min_date,
            max_value=max_date
        )
        age_code, real_age = get_age_code(birth)
        st.info(f"Current age: **{real_age}**")

        # Move to the next step
        if st.button("Next ➡️", use_container_width=True):
            st.session_state.gender = gender
            st.session_state.birth = birth
            st.session_state.age_code = age_code
            st.session_state.pred_step = 2
            st.rerun()

    # --- [Step 2] Check sleep symptoms ---
    elif st.session_state.pred_step == 2:
        st.subheader("Step 2: 💤 Check Sleep Symptoms")
        st.write("Please check any symptoms that apply.")

        # Single-column layout: unlike the original Korean sentences, the English
        # ones are long enough that a 2-column split overlapped the two columns'
        # text at this font size.
        inso  = st.checkbox("1. I have trouble falling asleep, or trouble falling back asleep after waking.")
        hyper = st.checkbox("2. I feel unbearably sleepy during the day even after sleeping enough at night.")
        rhy   = st.checkbox("3. My sleep/wake times are irregular due to shift work, etc.")
        apnea = st.checkbox("4. I often stop breathing or wake up gasping during sleep.")
        narco = st.checkbox("5. I suddenly go limp and fall asleep when laughing or getting angry.")
        beha  = st.checkbox("6. I act out my dreams, with severe talking or thrashing in my sleep.")
        unspec = st.checkbox("7. I have other sleep discomfort that's hard to describe.")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("⬅️ Back", use_container_width=True):
                st.session_state.pred_step = 1
                st.rerun()
        with col2:
            if st.button("🚀 Submit and Analyze", type="primary", use_container_width=True):
                # Save the entered symptoms
                st.session_state.symptoms = {
                    'inso': inso, 'hyper': hyper, 'rhy': rhy,
                    'apnea': apnea, 'narco': narco, 'beha': beha, 'unspec': unspec
                }

                matched_codes = []
                if inso:  matched_codes.append('G470')
                if hyper: matched_codes.append('G471')
                if rhy:   matched_codes.append('G472')
                if apnea: matched_codes.append('G473')
                if narco: matched_codes.append('G474')
                if beha:  matched_codes.append('G478')
                if unspec:matched_codes.append('G479')
                st.session_state.matched_codes = matched_codes

                # Move to the step-3 loading screen
                st.session_state.pred_step = 3
                st.rerun()

    # --- [Step 3] Loading screen ---
    elif st.session_state.pred_step == 3:
        st.subheader("⏳ Running Machine Learning Analysis...")
        # Render a waiting UI via spinner
        with st.spinner("Analyzing your brain-health risk based on the information you entered..."):
            time.sleep(2) # wait effect of 2 seconds (adjust timing as needed)
            st.session_state.pred_step = 4
            st.rerun()

    # --- [Step 4] Show results ---
    elif st.session_state.pred_step == 4:
        st.subheader("🔍 Analysis Result Report")

        # Load the saved session_state values
        gender = st.session_state.gender
        age_code = st.session_state.age_code
        symp = st.session_state.symptoms
        matched_codes = st.session_state.matched_codes

        if model is not None and best_threshold is not None:
            g_val = 1 if gender == "Male" else 2

            # 1. Compute the base probability (age/sex-based risk with no sleep symptoms)
            base_features = pd.DataFrame(
                [[g_val, age_code, 0, 0, 0, 0, 0, 0, 0]],
                columns=['성별코드', '연령대코드', 'insomnia', 'hypersomnia',
                         'rhythm', 'apnea', 'narcolepsy', 'behavior', 'unspecified']
            )
            prob_base = model.predict_proba(base_features)[0][1] * 100

            # 2. Add each symptom's contribution (a monotonic combination to avoid XGBoost's
            # data-sparsity error)
            total_added = 0.0
            symptom_keys = ['inso', 'hyper', 'rhy', 'apnea', 'narco', 'beha', 'unspec']
            symptom_cols = ['insomnia', 'hypersomnia', 'rhythm', 'apnea', 'narcolepsy', 'behavior', 'unspecified']

            for key, col in zip(symptom_keys, symptom_cols):
                if symp[key]:
                    temp_symp = {k: 0 for k in symptom_keys}
                    temp_symp[key] = 1

                    features_i = pd.DataFrame(
                        [[g_val, age_code, temp_symp['inso'], temp_symp['hyper'], temp_symp['rhy'],
                          temp_symp['apnea'], temp_symp['narco'], temp_symp['beha'], temp_symp['unspec']]],
                        columns=['성별코드', '연령대코드', 'insomnia', 'hypersomnia',
                                 'rhythm', 'apnea', 'narcolepsy', 'behavior', 'unspecified']
                    )
                    prob_i = model.predict_proba(features_i)[0][1] * 100
                    added_i = max(0.0, prob_i - prob_base)
                    total_added += added_i

            if not matched_codes:
                prob = 0.0
            else:
                final_prob = prob_base + total_added
                prob = min(final_prob, 95.0)

            threshold_percent = best_threshold * 100
            grade_label, grade_css, grade_icon = get_grade(prob, threshold_percent)

            res_c1, res_c2 = st.columns([1, 1])

            with res_c1:
                st.markdown(f"""
                <div style='margin-top:12px;'>
                    <div style='font-size:1rem; font-weight:bold; margin-bottom:4px;'>
                        Predicted Sleep Risk Grade
                    </div>
                    <div class='grade-badge grade-{grade_css}'>
                        {grade_icon} {grade_label} &nbsp;|&nbsp; Score: {prob:.2f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if prob >= threshold_percent:
                    st.error("🚨 **High-risk group**: a detailed checkup may be needed.")
                else:
                    st.success("✅ **Safe range**: please keep maintaining your current habits.")

            with res_c2:
                gauge_color = (
                    '#e74c3c' if prob >= (threshold_percent * 1.5) else
                    '#e67e22' if prob >= threshold_percent else
                    '#f1c40f' if prob >= (threshold_percent * 0.5) else '#2ecc71'
                )
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob,
                    number={'suffix': '%', 'font': {'size': 34}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 2},
                        'bar': {'color': gauge_color},
                        'steps': [
                            {'range': [0, threshold_percent * 0.5], 'color': '#eafaf1'},
                            {'range': [threshold_percent * 0.5, threshold_percent], 'color': '#fef9e7'},
                            {'range': [threshold_percent, threshold_percent * 1.5], 'color': '#fdf2e9'},
                            {'range': [threshold_percent * 1.5, 100], 'color': '#fdedec'},
                        ],
                    },
                    title={'text': "Predicted Sleep Risk Grade", 'font': {'size': 16}}
                ))
                fig_gauge.update_layout(height=240, margin=dict(t=40, b=10, l=20, r=20))
                st.plotly_chart(fig_gauge, use_container_width=True)

            if matched_codes:
                st.divider()
                st.markdown("#### 💡 Personalized Action Guide")

                grade_intros = {
                    'safe':    "There is no clear sleep-risk signal right now. Please keep up your current habits.",
                    'caution': "There is mild sleep discomfort. This can improve sufficiently with lifestyle changes.",
                    'warning': "Your sleep disorder is at a stage that could affect brain health. Active management is needed.",
                    'danger':  "You show a combination of sleep symptoms strongly associated with brain disease. We strongly recommend consulting a specialist.",
                }
                st.info(grade_intros[grade_css])

                guide_tab1, guide_tab2 = st.tabs(["🚨 Do Right Now", "📅 Do Long-Term"])

                with guide_tab1:
                    for code in matched_codes:
                        g = GUIDES.get(code)
                        if not g:
                            continue
                        box_class = 'guide-box-urgent' if g['urgent'] else 'guide-box'
                        icon = '🚨' if g['urgent'] else '📌'
                        items_html = "".join(f"<li style='margin-bottom:6px;'>{item}</li>" for item in g['now'])
                        st.markdown(f"""
                        <div class='{box_class}'>
                            <b>{icon} {g['name']}</b>
                            <ul style='margin-top:8px;'>{items_html}</ul>
                        </div>
                        """, unsafe_allow_html=True)

                with guide_tab2:
                    for code in matched_codes:
                        g = GUIDES.get(code)
                        if not g:
                            continue
                        items_html = "".join(f"<li style='margin-bottom:6px;'>{item}</li>" for item in g['long'])
                        st.markdown(f"""
                        <div class='guide-box'>
                            <b>📅 {g['name']}</b>
                            <ul style='margin-top:8px;'>{items_html}</ul>
                        </div>
                        """, unsafe_allow_html=True)

                st.warning("⚠️ The guidance above reflects statistical tendencies based on public data. If symptoms persist or concern you, please **consult a neurologist**.")

            # 2. Basis statement
                st.markdown("""
                <div style="background-color: #f8f9fa; padding: 15px; border-radius: 10px; border: 1px solid #e9ecef;">
                    <h5 style="margin-top: 0; color: #495057;">💡 Notice</h5>
                    <p style="font-size: 0.9rem; line-height: 1.6; color: #6c757d; margin-bottom: 10px;">
                        The step-by-step action guides provided by this service are based on globally recognized clinical
                        guidelines, including the <b>American Academy of Sleep Medicine (AASM)</b> standard guidelines and the
                        <b>International Classification of Sleep Disorders (ICSD-3)</b>. They also reflect the domestic
                        clinical guidance of the <b>Korean Sleep Research Society</b> and the <b>Korean Society of Sleep
                        Medicine</b>, providing information optimized for the sleep characteristics of Koreans.
                    </p>
                    <hr style="margin: 10px 0; border: 0.5px solid #dee2e6;">
                    <div style="font-size: 0.8rem; color: #adb5bd;">
                        <b>Reference organizations:</b> AASM, ICSD-3, JCSM, Korean Sleep Research Society, Korean Society of Sleep Medicine
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Also provide guides below for the remaining symptoms that weren't selected
                st.write("")
                with st.expander("🔍 View Guides for Other Sleep Symptoms"):
                    other_codes = [c for c in ['G470', 'G471', 'G472', 'G473', 'G474', 'G478', 'G479'] if c not in matched_codes]
                    for code in other_codes:
                        g = GUIDES.get(code)
                        if g:
                            st.markdown(f"##### 📌 {g['name']} ({code[:3]}.{code[3]})")
                            col1, col2 = st.columns(2)
                            with col1:
                                st.markdown("**Do right now:**")
                                for item in g['now']:
                                    st.markdown(f"- {item}")
                            with col2:
                                st.markdown("**Do long-term:**")
                                for item in g['long']:
                                    st.markdown(f"- {item}")
                            st.divider()

            else:
                st.divider()
                st.markdown("#### 💡 Detailed Guide for All Symptom Types")
                st.info("You haven't checked any sleep symptoms. Below you can view the prevention and management guide for every sleep disorder type.")

                all_codes = ['G470', 'G471', 'G472', 'G473', 'G474', 'G478', 'G479']
                for code in all_codes:
                    g = GUIDES.get(code)
                    if g:
                        with st.expander(f"📌 {g['name']} ({code[:3]}.{code[3]})"):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.markdown("**🚨 Do right now**")
                                for item in g['now']:
                                    st.markdown(f"- {item}")
                            with col2:
                                st.markdown("**📅 Do long-term**")
                                for item in g['long']:
                                    st.markdown(f"- {item}")

        else:
            st.error("Could not find the AI model file. Please check the path and format of the model file (.pkl).")

        # Retake test button
        st.divider()
        if st.button("🔄 Retake the Test", use_container_width=True):
            st.session_state.pred_step = 1
            st.rerun()

# ---------------------------------------------------------
# [Screen 3] Big data statistics (existing logic fully preserved)
# ---------------------------------------------------------
elif st.session_state.page == 'stats':
    st.markdown("### 🌙 Correlation Between Sleep Disorders and Neurodegenerative Disease (2023 Public Data)")

    if final_df is not None:
        code_to_name = {
            'G470': 'G47.0 Insomnia',
            'G471': 'G47.1 Hypersomnia',
            'G472': 'G47.2 Circadian rhythm sleep-wake disorder',
            'G473': 'G47.3 Sleep apnea',
            'G474': 'G47.4 Narcolepsy and cataplexy',
            'G478': 'G47.8 Other sleep disorders',
            'G479': 'G47.9 Unspecified sleep disorder'
        }

        final_result = final_df['overall'].copy()
        final_result = final_result.drop(index=['G47'], errors='ignore')

        final_result.index = final_result.index.map(lambda x: code_to_name.get(x, x))
        final_result.index.name = "Sleep Disorder Type"
        final_result = final_result.sort_values(by='위험도(%)', ascending=False)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("##### 📋 Statistics by Sleep Disorder Type")
            display_df = final_result.drop(columns=['환자수'], errors='ignore')
            st.dataframe(display_df, use_container_width=True)
            st.caption("💡 Types with few patients can show large swings in risk value, so interpret them alongside the patient count.")

        with col2:
            st.markdown("##### 📊 Disease-Associated Risk (%)")
            chart_data = final_result.reset_index().sort_values(by='위험도(%)', ascending=False)

            fig = px.bar(
                chart_data,
                x="Sleep Disorder Type",
                y="위험도(%)",
                color="위험도(%)",
                color_continuous_scale=["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"],
                category_orders={"Sleep Disorder Type": chart_data["Sleep Disorder Type"].tolist()},
                text="위험도(%)"
            )
            fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
            fig.update_layout(coloraxis_showscale=False, margin=dict(t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Could not load the data file.")


# --- Footer ---
st.markdown("<br><br>", unsafe_allow_html=True)
st.divider()
st.markdown(
    "<div style='text-align: center; color: gray;'>Produced by Team Kkamjolkkamkka | Service: Alpa-Ca</div>",
    unsafe_allow_html=True
)
