import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Investment Risk Analyzer", layout="centered")
st.title("Investment Risk Analyzer & Explainer")
st.write("أدخلي معطيات المستثمر لقياس مستوى المخاطرة وفهم الأسباب المؤثرة في القرار.")

data = pd.DataFrame({
    "age": [24, 58, 30, 62, 27, 45, 35, 52, 22, 48],
    "monthly_income": [40000, 90000, 120000, 50000, 35000, 110000, 85000, 70000, 30000, 95000],
    "high_risk_pct": [85, 15, 70, 20, 90, 40, 60, 25, 80, 35],
    "horizon_years": [10, 2, 7, 3, 1, 8, 5, 4, 2, 6],
    "risk_level": ["High", "Low", "Medium", "Low", "High", "Medium", "Medium", "Low", "High", "Low"]
})

features = ["age", "monthly_income", "high_risk_pct", "horizon_years"]
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(data[features], data["risk_level"])
importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)

age = st.slider("العمر (Age)", 18, 75, 25)
monthly_income = st.number_input("الدخل الشهري (Monthly Income)", min_value=10000, value=45000, step=5000)
high_risk_pct = st.slider("نسبة الأصول عالية المخاطر % (High Risk %)", 0, 100, 85, step=5)
horizon_years = st.slider("مدة الاستثمار بالسنوات (Horizon Years)", 1, 25, 2)

if st.button("تحليل المخاطرة (Analyze Risk)"):
    investor_df = pd.DataFrame([{
        "age": age,
        "monthly_income": monthly_income,
        "high_risk_pct": high_risk_pct,
        "horizon_years": horizon_years
    }])
    pred = model.predict(investor_df)[0]
    st.subheader(f"مستوى المخاطرة المتوقع: {pred}")

    st.markdown("**لماذا ظهرت هذه النتيجة؟**")
    st.write(f"- العامل الأكثر تأثيراً في النموذج: **{importances.index[0]}** ({importances.iloc[0]*100:.1f}%).")
    if high_risk_pct >= 70:
        st.write(f"- نسبة الأصول عالية المخاطر مرتفعة ({high_risk_pct}%)، مما يزيد التقلبات.")
    elif high_risk_pct <= 25:
        st.write(f"- نسبة الأصول عالية المخاطر منخفضة ({high_risk_pct}%)، مما يمنح استقراراً أكبر.")
    if horizon_years <= 3 and high_risk_pct >= 50:
        st.write(f"- مدة الاستثمار قصيرة ({horizon_years} سنوات) مع مخاطرة عالية، مما يرفع خطر الخسارة.")
    elif horizon_years >= 7:
        st.write(f"- مدة الاستثمار طويلة ({horizon_years} سنوات)، مما يساعد على امتصاص التقلبات.")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    importances.sort_values(ascending=True).plot(kind="barh", color="#2563EB", ax=ax)
    ax.set_title("Feature Importance in Risk Decision")
    ax.set_xlabel("Importance Score")
    st.pyplot(fig)
