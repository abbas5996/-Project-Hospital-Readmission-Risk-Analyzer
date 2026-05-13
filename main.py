import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



df = pd.read_csv("hospital_readmission_dataset.csv")

print(df.head())
print("Dataset Load sucessfully....")
print("Dataset shape  : ",df.shape)
print("\nData type checked : ",df.dtypes)
print("\nColumns name : ",df.columns.to_list())

print("\nNull value count : ",df.isnull().sum())
print("\nDuplicate values count : ",df.duplicated().sum())
print(df.describe())
print(df.nunique())



# step 1 :  datatype convert object to date on  admission_date 
df["admission_date"] = pd.to_datetime(df["admission_date"],errors="coerce")
print(df["admission_date"].isnull().sum())



# df.boxplot(figsize=(10,5))    
# plt.show()


for col in df.select_dtypes(include=np.number).columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    print(f"{col} → Outliers: {len(outliers)}")

# remove space
df = df.apply(lambda x : x.str.strip() if x.dtype == "object" else x)
print(df)

# lower case consistency
df = df.apply(lambda x : x.str.lower() if x.dtype == "object" else x)
print(df)

# unique value check
for col in df.select_dtypes(include="object"):
    print(col,df[col].unique())


# capping method for outliers not remove but replace the boundaires values
df["length_of_stay"] = np.where(df["length_of_stay"]> upper , upper , df['length_of_stay'])
print(df["length_of_stay"])


# medications_count -> outlier = 67 so apply the capping method  so put upper limit = 20
df["medications_count"] = np.where(df["medications_count"]>25 , 25,df["medications_count"])
print(df["medications_count"])

# followup_visits_last_year -> outlier = 166 so apply the capping method so put upper limit = 30
df["followup_visits_last_year"] = np.where(df["followup_visits_last_year"]>30 , 30 , df["followup_visits_last_year"])
print(df["followup_visits_last_year"])


# prev_readmission -> outlier = 344 so the if 20 upper do value nan then after fill with median
df.loc[df['prev_readmissions'] > 20 ,"prev_readmissions"] = np.nan
df["prev_readmissions"].fillna(df["prev_readmissions"].median(),inplace=True)
# now appply capping method
df["prev_readmissions"] = np.where(df["prev_readmissions"]> 10 , 10 , df["prev_readmissions"])
print(df["prev_readmissions"])


# readmission_risk_score -> outlier = 8 so if the 1 upper do value nan then after fill with median
df.loc[df["readmission_risk_score"] > 1 , "readmission_risk_score"] = np.nan
df["readmission_risk_score"].fillna(df["readmission_risk_score"].median(),inplace=True)
# now apply capping method
df["readmission_risk_score"] = np.where(df['readmission_risk_score']>1 ,1,df["readmission_risk_score"])
print(df["readmission_risk_score"])


# new column create for label
df["label_name"] = df["label"].map({0: "Not Readmitted" , 1 : "Readmitted"})
print(df["label_name"])

# extra column for feature engerining
# Age group
df["age_group"] = pd.cut(df["age"],
                        bins=[0,18,40,60,100],
                        labels=["Child","Adult","Middle","Senior"])

print(df["age_group"])
# Long stay
df["long_stay"] = df["length_of_stay"].apply(lambda x: 1 if x > 10 else 0)
print(df["long_stay"])
# High medication
df["high_medication"] = df["medications_count"].apply(lambda x: 1 if x > 10 else 0)
print(df["high_medication"])



# clean csv 
df.to_csv("clean_hospital_readmission_dataset.csv", index=False)
print("Finally project done and clean data export clean hospital readmission dataset.csv")

