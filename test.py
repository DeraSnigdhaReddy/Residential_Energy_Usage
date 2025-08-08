import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Read and preprocess data
df = pd.read_csv("residential_energy_usage.csv", parse_dates=["Date"])
df["Date"] = pd.to_datetime(df["Date"], format='mixed', errors='coerce')  # Handles inconsistent dates
df["7Days_Avg"] = df["Appliance_Usage_kWh"].rolling(window=7).mean()
df["Day_name"] = df["Date"].dt.day_name()
df["Day_of_Year"] = df["Date"].dt.dayofyear

st.set_page_config(layout="wide")
st.title("🏡 Residential Energy Usage Dashboard")

# Define tabs
tab1, tab2, tab3, tab4 = st.tabs(["📩 Add New Entry", "📈 Usage Trends", "📊 Regression Prediction", "📅 Bar Chart by Day"])

# ------------------- Tab 1: Add New Entry -------------------
with tab1:
    st.header("➕ Add New Energy Usage Entry")

    new_date = st.text_input("Enter the date (YYYY-MM-DD)")
    new_usage = st.text_input("Enter the usage (kWh)")

    if st.button("Add Entry"):
        if new_date and new_usage:
            if new_date.count("-") == 2 and new_usage.replace('.', '', 1).isdigit():
                if str(pd.to_datetime(new_date).date()) not in df["Date"].dt.date.astype(str).values:
                    new_row = pd.DataFrame({"Date": [new_date], "Appliance_Usage_kWh": [float(new_usage)]})
                    df = pd.concat([df, new_row], ignore_index=True)
                    df.to_csv("residential_energy_usage.csv", index=False, date_format="%Y-%m-%d")
                    st.success("✅ New entry added!")
                else:
                    st.warning("⚠ This date already exists.")
            else:
                st.error("❌ Enter a valid date (YYYY-MM-DD) and numeric usage.")
        else:
            st.warning("⚠ Both fields are required.")

# ------------------- Tab 2: Usage Trend Plot -------------------
with tab2:
    st.header("📈 Energy Consumption Trend (Line Plot)")

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["Date"], df["Appliance_Usage_kWh"], label="Daily Usage", color="red")
    ax.plot(df["Date"], df["7Days_Avg"], label="7-Day Average", color="green")
    ax.set_title("Energy Consumption Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Appliance Usage (kWh)")
    ax.grid(True)
    ax.legend()
    st.pyplot(fig)

    st.subheader("🔍 Days with Usage > 19.0 kWh")
    st.dataframe(df[df["Appliance_Usage_kWh"] > 19.0])

# ------------------- Tab 3: Linear Regression Prediction -------------------
with tab3:
    st.header("🤖 Predict Usage with Linear Regression")

    x = df[["Day_of_Year"]]
    y = df["Appliance_Usage_kWh"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    fig2, ax2 = plt.subplots(figsize=(14, 5))
    ax2.scatter(x_test, y_test, label="Actual Usage", color="blue")
    ax2.scatter(x_test, predictions, label="Predicted Usage", color="orange")
    ax2.set_title("Actual vs Predicted Energy Usage")
    ax2.set_xlabel("Day of Year")
    ax2.set_ylabel("Appliance Usage (kWh)")
    ax2.legend()
    st.pyplot(fig2)

# ------------------- Tab 4: Bar Chart by Day Name -------------------
with tab4:
    st.header("📅 Energy Usage by Day of Week")

    fig3, ax3 = plt.subplots(figsize=(14, 5))
    ax3.bar(df["Day_name"], df["Appliance_Usage_kWh"], color="purple")
    ax3.set_title("Usage by Day of Week")
    ax3.set_xlabel("Day")
    ax3.set_ylabel("Appliance Usage (kWh)")
    st.pyplot(fig3)