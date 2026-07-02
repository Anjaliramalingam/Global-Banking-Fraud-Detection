
# ==========================================================
# GLOBAL BANKING FRAUD DETECTION SYSTEM
# Complete Data Science Workflow (Educational Demo)
# ==========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

np.random.seed(42)

print("="*70)
print("STEP 1 : DEFINE RESEARCH GOALS")
print("="*70)
print("Goal: Detect fraudulent credit card transactions in real time.")

print("\nSTEP 2 : RETRIEVE DATA")

n = 1000
countries = ["India","USA","UK","Singapore","Germany"]
merchant = ["Amazon","Flipkart","Walmart","Apple","Netflix","ATM","POS"]

df = pd.DataFrame({
    "TransactionID": np.arange(1,n+1),
    "CustomerID": np.random.randint(1000,1200,n),
    "Country": np.random.choice(countries,n),
    "Merchant": np.random.choice(merchant,n),
    "Amount": np.random.randint(50,100000,n),
    "Hour": np.random.randint(0,24,n),
    "CardPresent": np.random.choice(["Yes","No"],n,p=[0.7,0.3]),
})

# Simulate fraud
fraud = (
    ((df["Amount"]>70000) & (df["CardPresent"]=="No")) |
    ((df["Hour"]<5) & (df["Amount"]>30000))
).astype(int)

noise = np.random.choice(df.index, size=40, replace=False)
fraud.loc[noise] = 1

df["Fraud"] = fraud

print(df.head())
print("\nDataset Shape:",df.shape)

print("\nSTEP 3 : DATA PREPARATION")
print(df.isnull().sum())
df.drop_duplicates(inplace=True)

enc = LabelEncoder()
for col in ["Country","Merchant","CardPresent"]:
    df[col] = enc.fit_transform(df[col])

print(df.head())

print("\nSTEP 4 : DATA WAREHOUSE (Fact & Dimension Simulation)")
fact = df[["TransactionID","CustomerID","Amount","Hour","Fraud"]]
dim_customer = df[["CustomerID","Country"]].drop_duplicates()
dim_merchant = df[["Merchant"]].drop_duplicates()

print("Fact Table:", fact.shape)
print("Customer Dimension:", dim_customer.shape)
print("Merchant Dimension:", dim_merchant.shape)

print("\nSTEP 5 : EXPLORATORY DATA ANALYSIS")

plt.figure(figsize=(6,4))
df["Fraud"].value_counts().plot(kind="bar")
plt.title("Fraud Distribution")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6,4))
plt.hist(df["Amount"], bins=20)
plt.title("Transaction Amount Distribution")
plt.tight_layout()
plt.show()

print(df.describe())

print("\nSTEP 6 : FEATURE ENGINEERING")
X = df.drop(columns=["TransactionID","Fraud"])
y = df["Fraud"]

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y
)

print("\nSTEP 7 : BUILD DATA MINING MODEL")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train,y_train)

pred = model.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test,pred)*100,2),"%")
print("\nClassification Report")
print(classification_report(y_test,pred))

cm = confusion_matrix(y_test,pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.show()

print("\nSTEP 8 : REAL-TIME FRAUD DETECTION")

def predict_transaction(customer,country,merchant_name,amount,hour,card_present):
    temp = pd.DataFrame({
        "CustomerID":[customer],
        "Country":[country],
        "Merchant":[merchant_name],
        "Amount":[amount],
        "Hour":[hour],
        "CardPresent":[card_present]
    })

    # Encode with training mappings
    maps = {
        "Country": dict(zip(enc.classes_, range(len(enc.classes_))))
    }

    # Separate encoders
    from sklearn.preprocessing import LabelEncoder
    e_country = LabelEncoder().fit(["Germany","India","Singapore","UK","USA"])
    e_mer = LabelEncoder().fit(["ATM","Amazon","Apple","Flipkart","Netflix","POS","Walmart"])
    e_card = LabelEncoder().fit(["No","Yes"])

    temp["Country"] = e_country.transform(temp["Country"])
    temp["Merchant"] = e_mer.transform(temp["Merchant"])
    temp["CardPresent"] = e_card.transform(temp["CardPresent"])

    result = model.predict(temp)[0]
    prob = model.predict_proba(temp)[0][1]

    print("\nTransaction")
    print(temp)

    if result==1:
        print("ALERT : FRAUD DETECTED")
    else:
        print("Transaction is Genuine")

    print("Fraud Probability:",round(prob*100,2),"%")

predict_transaction(
    customer=1150,
    country="India",
    merchant_name="Amazon",
    amount=90000,
    hour=2,
    card_present="No"
)

print("\nSTEP 9 : OPERATIONAL FINDINGS")

print("Total Transactions:",len(df))
print("Fraud Transactions:",df["Fraud"].sum())
print("Fraud Percentage:",round(df["Fraud"].mean()*100,2),"%")

country_summary = df.groupby("Country")["Fraud"].sum()
print("\nFraud by Country Code")
print(country_summary)

print("\nSTEP 10 : EXPORT REPORT")
report = df[df["Fraud"]==1]
report.to_excel("fraud_report.xlsx", index=False)
print("Saved fraud_report.xlsx")

print("""
==================== WORKFLOW ====================

Research Goal
      |
Retrieve Banking Data
      |
Data Preparation
      |
Data Warehouse
      |
EDA
      |
Feature Engineering
      |
Random Forest Model
      |
Real-Time Fraud Detection
      |
Business Findings
      |
Excel Fraud Report

==================================================
""")
