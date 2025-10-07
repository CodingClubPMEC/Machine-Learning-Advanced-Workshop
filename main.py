import pandas as pd
import statistics as stat

# reading the dataset
dataframe = pd.read_csv(
    "A:\ML-workshop\iris\irisdata.csv",
    names=["Sepal Length", "Sepal Width", "Petal Length", "Petal Width", "Class"]
)
# mean
print("Mean of Petal Length:", stat.mean(dataframe["Petal Length"]))
print("Mean of Petal Width:", stat.mean(dataframe["Petal Width"]))

# median
print("Median of Petal Length:", stat.median(dataframe["Petal Length"]))
print("Median of Petal Width:", stat.median(dataframe["Petal Width"]))

# mode
print("Mode of Petal Length:", stat.mode(dataframe["Petal Length"]))
print("Mode of Petal Width:", stat.mode(dataframe["Petal Width"]))

# standard deviation
print("Standard Deviation of Petal Length:", stat.stdev(dataframe["Petal Length"]))
print("Standard Deviation of Petal Width:", stat.stdev(dataframe["Petal Width"]))

# correlation
print("\nCorrelation Matrix:")
print(dataframe.corr(numeric_only=True))

# covariance
print("\nCovariance Matrix:")
print(dataframe.cov(numeric_only=True))
