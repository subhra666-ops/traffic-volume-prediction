import streamlit as st, pandas as pd, joblib, json, datetime as dt

st.set_page_config(page_title="Traffic Volume Predictor", page_icon="🚗")

@st.cache_resource
def load():
    return joblib.load("model.pkl"), json.load(open("metrics.json"))
model, metrics = load()

st.title("🚗 I-94 Hourly Traffic Volume Predictor")
st.caption("Westbound I-94, Minneapolis-St Paul | Model: " + metrics["best_model"])

c1, c2 = st.columns(2)
with c1:
    date = st.date_input("Date", dt.date.today())
    hour = st.slider("Hour of day", 0, 23, 8)
    holiday = st.checkbox("Public holiday")
    weather = st.selectbox("Weather", ["Clear","Clouds","Drizzle","Fog","Haze","Mist",
                                       "Rain","Smoke","Snow","Squall","Thunderstorm"])
with c2:
    temp = st.slider("Temperature (°C)", -30.0, 40.0, 15.0)
    rain = st.slider("Rain in last hour (mm)", 0.0, 50.0, 0.0)
    snow = st.slider("Snow in last hour (mm)", 0.0, 5.0, 0.0)
    clouds = st.slider("Cloud cover (%)", 0, 100, 40)

def row(h):
    return {"hour": h, "dayofweek": date.weekday(), "month": date.month,
            "is_weekend": int(date.weekday() >= 5), "is_holiday": int(holiday),
            "temp_c": temp, "rain_1h": rain, "snow_1h": snow,
            "clouds_all": clouds, "weather_main": weather}

if st.button("Predict traffic", type="primary"):
    pred = max(0, int(model.predict(pd.DataFrame([row(hour)]))[0]))
    level = "Light" if pred < 2000 else "Moderate" if pred < 4500 else "Heavy"
    st.metric("Predicted traffic volume", f"{pred:,} vehicles/hour")
    st.subheader(f"Traffic level: {level}")
    day = pd.DataFrame([row(h) for h in range(24)])
    prof = pd.Series(model.predict(day).clip(0), index=range(24), name="Predicted volume")
    st.line_chart(prof)
    st.caption(f"Model test MAE: {metrics['MAE']:.0f} vehicles/hour, R²: {metrics['R2']:.2f}")
