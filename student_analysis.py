import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

df=pd.read_csv("studentsperformance.csv")
print(df.columns)
print(df.describe())
print(df.size)
print(df.shape)
print(df.isnull().sum())

df["Total Marks"]=df["math score"]+df["reading score"]+df["writing score"]
df.rename(columns={'math score':'math','reading score':'reading','writing score':'writing','parental level of education':'parents_education','test preparation course':'prep_test'},inplace=True)
# print(df)

courses=df[['math','reading','writing']]
courses_mean=courses.mean()
print("courses mean")
print(courses_mean.sort_values(ascending=False))
courses_median=courses.median()
print("courses median")
print(courses_median.sort_values(ascending=False))
courses_std=courses.std()
print("courses std")
print(courses_std.sort_values(ascending=False))

gender_comapre=df[["gender","Total Marks"]].groupby("gender")["Total Marks"].mean()
print(gender_comapre.sort_values(ascending=False))
sns.histplot(gender_comapre,bins=5,kde=True)
plt.title("Gender Comparision")
plt.ylabel("gender")
plt.xlabel("total marks")
plt.show()

parent_edu_comapre=df[["parents_education","Total Marks"]].groupby("parents_education")["Total Marks"].mean()
print(parent_edu_comapre.sort_values(ascending=False))
sns.histplot(parent_edu_comapre,bins=7,kde=True)
plt.title("Parent Education Comparision")
plt.ylabel("Parent Education")
plt.xlabel("total marks")
plt.show()

prep_test_comapre=df[["prep_test","Total Marks"]].groupby("prep_test")["Total Marks"].mean()
print(prep_test_comapre.sort_values(ascending=False))
sns.histplot(prep_test_comapre,bins=5,kde=True)
plt.title("Prep Test Comparision")
plt.ylabel("Prep Test")
plt.xlabel("total marks")
plt.show()

sns.histplot(df["Total Marks"] , kde=True)
plt.title("Total Marks")
plt.show()

sns.boxplot(y=df["math"])
plt.title("Math Score")
plt.show()

sns.boxplot(y=df["reading"])
plt.title("reading Score")
plt.show()

sns.boxplot(y=df["writing"])
plt.title("writing score")
plt.show()

corr_map=df[['math','reading','writing']].corr()
sns.heatmap(corr_map,annot=True)
plt.title("scores heatmap")
plt.show()

sns.pairplot(corr_map)
plt.title("scores pairplot")
plt.show()

sns.boxplot(y=df["Total Marks"])
plt.title("total marks")
plt.show()


q1=df['Total Marks'].quantile(0.25)
q3=df['Total Marks'].quantile(0.75)

iqr=q3-q1

lower_bound=q1-(1.5*iqr)
upper_bound=q3+(1.5*iqr)

outliers_removed=df[(df["Total Marks"]>=lower_bound) & (df["Total Marks"]<=upper_bound) ]
print(outliers_removed)
sns.boxplot(y=outliers_removed["Total Marks"])
plt.title("outliers removed total marks")
plt.show()


completed = df[df['prep_test'] == 'completed']['Total Marks']
none = df[df['prep_test'] == 'none']['Total Marks']
t_stat, p_value = stats.ttest_ind(completed, none)
print(f"p-value: {p_value}")





