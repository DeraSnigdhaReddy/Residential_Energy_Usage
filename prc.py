import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df=pd.read_csv("D:\\Residential_energy\\residential_energy_usage.csv",parse_dates=["Date"])

# df["7Days_Avg"]=df["Appliance_Usage_kWh"].rolling(window=7).mean()
# x = df["Date"].dt.dayofyear.values.reshape(-1, 1)
df["dates"]=df["Date"].dt.dayofyear
x=df[["dates"]]
y=df["Appliance_Usage_kWh"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)

ml=LinearRegression()
ml.fit(x_train,y_train)

datess=pd.DataFrame({"dates":list(range(214,221))})
prd=ml.predict(datess)

print(pd.DataFrame({"Dates"}))
print(prd)
# ----------------------------------------------------

# inp_date=input("Enter Date")
# inp_use=input("Enter usage")
# date=pd.to_datetime(inp_date)
# row=pd.DataFrame({"Date":[date],"Appliance_Usage_kWh":[inp_use]})

# df_upd=pd.concat([df,row],ignore_index=True)
# df_upd.to_csv("residential_energy_usage.csv",index=False)

# print(df_upd.tail(1))
# -------------------------------------------
# df["Days"]=df["Date"].dt.day_name()
# print(df.head())

# plt.figure(figsize=(14,5))
# plt.bar(df["Days"],df["Appliance_Usage_kWh"],label="Actual")

# plt.title("Energy Consumption")
# plt.legend()
# plt.show()

# ------------------------------------------






# new_date=pd.to_datetime("2025-08-01")
# new_usage=15.9

# new_row = pd.DataFrame({
#     "Date": [new_date],
#     "Appliance_Usage_kWh": [new_usage]
# })

# df_upd = pd.concat([df, new_row], ignore_index=True)

# df_upd.to_csv("residential_energy_usage.csv",index=False)

# ---------------------------------------

# df["7Days_Avg"]=df["Appliance_Usage_kWh"].rolling(window=7).mean()
# # x = df["Date"].dt.dayofyear.values.reshape(-1, 1)
# df["dates"]=df["Date"].dt.dayofyear
# x=df[["dates"]]
# y=df["Appliance_Usage_kWh"]

# x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)

# ml=LinearRegression()
# ml.fit(x_train,y_train)

# prd=ml.predict(x_test)

# plt.figure(figsize=(14,5))
# plt.scatter(x_test,y_test,label="Actual")
# plt.scatter(x_test,prd,label="Predict")
# plt.legend()
# plt.show()


# -------------------------------------------------
# import pandas as pd 
# import matplotlib.pyplot as plt

# df=pd.read_csv("D:\\Residential_energy\\residential_energy_usage.csv")

# df["7Days_Avg"]=df["Appliance_Usage_kWh"].rolling(window=7).mean()

# plt.figure(figsize=(14,5))

# plt.plot(df["Date"],df["Appliance_Usage_kWh"],label="Daily color",color="red")

# print(df[df["Appliance_Usage_kWh"]>19.0])

# plt.plot(df["Date"], df["7Days_Avg"], label="Weekly Avg",color="blue")
# plt.title("Energy Consumption Trend")
# plt.xlabel("Date")
# plt.ylabel("Energy Usage")
# plt.grid(True)
# plt.legend()
# plt.show()
