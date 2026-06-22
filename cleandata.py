import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
import missingno as msno
import matplotlib.pyplot as plt

def join_datasets(
    locations = ["cleveland","hungarian","switzerland","va"],
    path = r"C:\Users\emilb\Documents\DesEng 2025\Data Science\AP2\datas",
    columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']):
    dataframes = []
    for name in locations:
        data_path = path + r"\processed." + name + ".data"
        df = pd.read_csv(data_path)
        df.columns = columns #add column names
        dataframes.append(df)
    joined_datasets = pd.concat(dataframes, ignore_index=True, header = None, sort=False)
    joined_datasets.to_csv((path+r'\heart_disease.csv'), index=False)
    return joined_datasets

def clean_data(df):
    df = df[df['sex'] == 1] #remove women, as we are only looking at men 
    df.drop('sex', axis = 1, inplace=True) #remove the sex column
    df.drop_duplicates(inplace=True) #remove duplicate rows - it is very unlikely that 2 people will have the same data
    #missing % tresbps 7.9, chol 3.19, fbs 10.8, restecg 0.27, thalach 7.35, exang 7.35, oldpeak 8.46, slope 34.12, ca 70.73, thal 55.34
    df.drop('ca', axis = 1, inplace = True) #as ca is almost entirely missing, we can drop the column
    df.dropna(subset = ['num'], inplace = True)
    df.dropna(thresh = 12-4, inplace = True) #remove rows that are mostly missing data
    df['chol'] = df['chol'].replace(0,np.nan)
    thal_map = {3:0,6:1,7:2} #make thal into consecutive 0, 1, 2 so it is similar to other data
    num_map = {0:0,1:1,2:1,3:1,4:1} #make num from 0-4 to 0-1 (where 1 indicates heart disease)
    df['thal'] = df['thal'].map(thal_map)
    df['num'] = df['num'].map(num_map) 
    return df
    
    
df = pd.read_csv(r"C:\Users\emilb\Documents\DesEng 2025\Data Science\AP2\datas\heart_disease.csv",
                 na_values = "?")

df = clean_data(df)
df.to_csv(r"C:\Users\emilb\Documents\DesEng 2025\Data Science\AP2\datas\clean_heart_disease.csv")
