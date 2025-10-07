import statistics as stat
import pandas as pd
import numpy as np

df = pd.read_csv('./iris.csv',names = ['Sepal Length','Sepal Width','Petal Length','Petal Width','Class'],header = None)
cat_data = df[df.columns[:-1]]

mean_val = cat_data.mean()
median_val = cat_data.median()
mode_val = cat_data.mode()
stan_dev = cat_data.std()
nor_dis = (1/(np.sqrt(2*np.pi)*stan_dev)) * np.exp(-((cat_data - mean_val)**2)/(2 * stan_dev**2))
correlation_val = cat_data.corr()
covariance_val = cat_data.cov()

print("Mean: \n",mean_val)
print("\nMedian: \n",median_val)
print("\nMode: \n",mode_val)
print("\nStandard Deviation: \n",stan_dev)
print("\nNormal Distribution: \n",nor_dis.head())
print("\nCorrelation: \n",correlation_val)
print("\nCovariance \n",covariance_val)