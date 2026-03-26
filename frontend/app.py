import streamlit as st
import pandas as pd
import joblib

# 1. Load BOTH saved models
reg_model = joblib.load('diabetes_model.pkl')
clf_model = joblib.load('diabetes_clf_model.pkl')

if not hasattr(clf_model, 'multi_class'):
    clf_model.multi_class = 'auto'

# 2. Create a Sidebar for Navigation
st.sidebar.title("🩺 AI Medical Tools")
app_mode = st.sidebar.selectbox(
    "Choose a tool:", 
    [
        "HbA1c Predictor (Regression)", 
        "Diabetes Diagnosis (Classification)",
        "Model Performance Dashboard"
    ]
)

# ==========================================
# TOOL 1: REGRESSION (Your original code)
# ==========================================
if app_mode == "HbA1c Predictor (Regression)":
    st.title("📈 HbA1c Predictor")
    st.write("Enter your fasting glucose level below to predict your HbA1c.")
    
    glucose_input = st.number_input("Fasting Glucose (mg/dL)", min_value=50, max_value=350, value=100)
    
    if st.button("Predict HbA1c"):
        input_data = pd.DataFrame({'glucose_fasting': [glucose_input]})
        prediction = reg_model.predict(input_data)[0]
        st.success(f"**Predicted HbA1c:** {prediction:.2f}")

# ==========================================
# TOOL 2: CLINICAL-GRADE AI (Tuned Random Forest)
# ==========================================
elif app_mode == "Diabetes Diagnosis (Classification)":
    st.title("🏥 Clinical-Grade Diabetes Predictor")
    st.write("This AI has been strictly tuned for medical safety to minimize False Negatives.")
    
    # 1. LOAD THE NEW MEDICAL MODEL HERE!
    try:
        rf_model = joblib.load('diabetes_medical_rf.pkl')
    except:
        st.error("Model not found. Please run the training script first!")
        st.stop()

    # Create 3 columns for a beautiful layout
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Basic Vitals**")
        age_input = st.number_input("Age", min_value=1, max_value=120, value=45)
        bmi_input = st.number_input("BMI", min_value=10.0, max_value=60.0, value=28.0)
        
    with col2:
        st.markdown("**Blood Work**")
        glucose_input = st.number_input("Fasting Glucose", min_value=50, max_value=350, value=110)
        bp_input = st.number_input("Systolic BP", min_value=70, max_value=200, value=125)
        chol_input = st.number_input("Total Cholesterol", min_value=100, max_value=400, value=200)
        trig_input = st.number_input("Triglycerides", min_value=50, max_value=500, value=150)

    with col3:
        st.markdown("**Lifestyle**")
        activity_input = st.number_input("Activity (Mins/Week)", min_value=0, max_value=1000, value=150)
        sleep_input = st.number_input("Sleep (Hours/Day)", min_value=2, max_value=14, value=7)
    
    if st.button("Run Clinical Assessment"):
        # Format the data exactly matching our 8 features
        input_data = pd.DataFrame({
            'glucose_fasting': [glucose_input],
            'bmi': [bmi_input],
            'age': [age_input],
            'systolic_bp': [bp_input],
            'cholesterol_total': [chol_input],
            'triglycerides': [trig_input],
            'physical_activity_minutes_per_week': [activity_input],
            'sleep_hours_per_day': [sleep_input]
        })
        
        # Get predictions from the NEW model
        prediction = rf_model.predict(input_data)[0]
        probability = rf_model.predict_proba(input_data)[0][1] 
        
        st.markdown("---")
        st.subheader("📋 Clinical Diagnosis Results")
        
        # Because the model is heavily penalized for False Negatives, 
        # it might flag "High Risk" even at a slightly lower raw probability!
        if prediction == 1:
            st.error(f"⚠️ **High Risk of Diabetes detected.** (AI Confidence: {probability*100:.1f}%)")
            st.warning("Note: This model is tuned for maximum sensitivity to prevent missed diagnoses.")
        else:
            st.success(f"✅ **Low Risk of Diabetes.** (AI Confidence: {(1-probability)*100:.1f}%)")
            
        # ==========================================
        # EXPLAINABLE AI
        # ==========================================
        st.markdown("---")
        st.subheader("🧠 Clinical Feature Importance")
        
        importances = rf_model.feature_importances_
        features_list = [
            'Glucose', 'BMI', 'Age', 'Systolic BP', 
            'Cholesterol', 'Triglycerides', 'Activity', 'Sleep'
        ]
        
        importance_df = pd.DataFrame({
            'Metric': features_list,
            'Importance Score': importances
        }).set_index('Metric')
        
        importance_df = importance_df.sort_values(by='Importance Score', ascending=False)
        st.bar_chart(importance_df)
# ==========================================
# TOOL 3: MODEL PERFORMANCE DASHBOARD
# ==========================================
elif app_mode == "Model Performance Dashboard":
    st.title("📊 AI Performance Dashboard")
    st.write("Evaluating the **Clinical-Grade Random Forest** on 20,000 unseen test patients.")
    
    # 1. Load the model AND the dedicated test data
    try:
        rf_model = joblib.load('diabetes_medical_rf.pkl')
        test_df = pd.read_csv('test_patients.csv')
    except:
        st.error("Missing files! Please run the train_medical_model.py script first.")
        st.stop()
        
    from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
    
    # 2. Separate the test features from the answers
    X_test = test_df.drop('diagnosed_diabetes', axis=1)
    y_test = test_df['diagnosed_diabetes']
    
    # 3. Get the AI's predictions
    y_pred = rf_model.predict(X_test)
    
    # --- DISPLAY HIGH-LEVEL METRICS ---
    st.markdown("### 🏆 Core Clinical Metrics")
    col1, col2, col3 = st.columns(3)
    
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    col1.metric("Recall (Sensitivity)", f"{recall*100:.1f}%", "Crucial for catching sick patients")
    col2.metric("Precision", f"{precision*100:.1f}%", "Accuracy of 'High Risk' flags")
    col3.metric("F1-Score", f"{f1*100:.1f}%", "Overall Balance")
    
    st.markdown("---")
    
    # --- DISPLAY THE CONFUSION MATRIX ---
    st.markdown("### 🧩 The Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, 
                         index=['Actual: Healthy', 'Actual: Diabetic'], 
                         columns=['AI Guessed: Healthy', 'AI Guessed: Diabetic'])
    
    st.dataframe(
        cm_df.style.background_gradient(cmap='Reds', axis=None),
        use_container_width=True
    )