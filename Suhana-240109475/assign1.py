import pandas as pd
import numpy as np
import statistics as stat
import matplotlib.pyplot as plt
dataframe = pd.read_csv("C:/Users/suhan/OneDrive/Desktop/ml workshop/dataset/iris.csv",
                        names=["Sepal Length", "Sepal Width", "Petal Length", "Petal Width", "Class"])

print(dataframe.head())
petal_length = dataframe["Petal Length"]
print("MEAN =", stat.mean(petal_length))
print("MODE =", stat.mode(petal_length))
print("MEDIAN =", stat.median(petal_length))
mean = np.mean(petal_length)
std = np.std(petal_length)

dataframe_null=dataframe.isnull()
dataframe_not_null=dataframe.dropna(axis=0)
print(dataframe_not_null)

randarray=np.random.randn(1000)
np.random.normal()

plt.hist(randarray,bins=100)
plt.title("Normal Distribution")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.show()


correlation = dataframe.corr(numeric_only=True)
print("\nCORRELATION MATRIX:\n", correlation)

covariance = dataframe.cov(numeric_only=True)
print("\nCOVARIANCE MATRIX:\n", covariance)
