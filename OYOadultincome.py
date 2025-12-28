import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pandas.plotting import scatter_matrix

salary_dataset = pd.read_csv("adult.csv")

salary_dataset.columns = ["age","workclass","fnlwgt", "education", "educational-num",
"marital-status", "occupation", "relationship","race","gender",
"capital-gain","capital-loss","hours-per-week","native-country","income"]

salary_dataset.rename(columns={"capital-gain": "capital gain",
								"capital-loss": "capital loss",
								"native-country": "country",
								"hours-per-week": "hours per week",
								"marital-status": "marital"}, inplace=True)

#describe
print(salary_dataset.describe())

#info/count
print(salary_dataset.info())

#count missing vals
print(salary_dataset.isnull().sum())

#find special char.
print(salary_dataset.isin(['?']).sum(axis=0))

salary_dataset["country"] = salary_dataset["country"].replace('?',np.nan)
salary_dataset["workclass"] = salary_dataset["workclass"].replace('?',np.nan)
salary_dataset["occupation"] = salary_dataset["occupation"].replace('?',np.nan)

#droping nan values
salary_dataset.dropna(how='any', inplace=True)

#running loop for value counts of each column
for c in salary_dataset.columns:
    print ("---- %s ---" % c)
    print (salary_dataset[c].value_counts())
    
#dropping unused data from dataset
salary_dataset.drop(["educational-num","age","hours per week", "fnlwgt", "capital gain", "capital loss","country"], axis=1, inplace=True)

income = set(salary_dataset["income"])
print(income)

#mapping into numerical
salary_dataset["income"] = salary_dataset["income"].map({" <=50K": 0, ">50K":1}).astype(int)

salary_dataset.head()

#mapping VALUES into numerical
salary_dataset["gender"] = salary_dataset["gender"].map({" Male":0," Female":1}).astype(int)

salary_dataset["race"] = salary_dataset["race"].map({" Black":0," Asian-Pac-Islander":1, " Other":2," White":3," Amer-Indian-Eskimo":4}).astype(int)

salary_dataset["marital"] = salary_dataset["marital"].map({" Married-spouse-absent":0," Widowed":1," Married-civ-spouse":2," Separated":3," Divorced":4, "Never-married":5," Married-AF-spouse":6}).astype(int)

salary_dataset["workclass"] = salary_dataset["workclass"].map({" Self-emp-inc":0," State-gov":1," Federal-gov":2," Without-pay":3," Local-gov":4, " Private":5," Self-emp-not-inc":6," ?":7}).astype(int)

#classify as number instead of names
salary_dataset["occupation"] = salary_dataset["occupation"].map({
    " Farming-fishing":1,
    " Tech-support":2,
    " Adm-clerical":3,
    " Handlers-cleaners":4,
    " Prof-specialty":5,
    " Machine-op-inspct":6,
    " Exec-managerial":7,
    " Priv-house-serv":8,
    " Craft-repair":9,
    " Sales":10,
    " Transport-moving":11,
    " Armed-Forces":12,
    " Other-service":13,
    " Protective-serv":14
}).astype(int)

#mapping val to numerical val
salary_dataset["relationship"] = salary_dataset["relationship"].map({
    " Not-in-family":0,
    " Wife":1,
    " Other-relative":2,
    " Unmarried":3,
    " Husband":4,
    " Own-child":5
}).astype(int)

#plotting a bar graph for education income
salary_dataset.groupby("education").income.mean().plot(kind="bar")
plt.show()
