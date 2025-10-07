import pandas as pd
from scipy import stats

dataframe = pd.read_csv("Machine-Learning-Advanced-Workshop-CDD\iris\irisdata.csv", names=["Sepal Length", "Sepal Width", "Petal Length", "Petal Width", "Class"])
print("Iris Dataset:\n", dataframe.head(), "\n")

numeric_cols = dataframe.select_dtypes(include='number')

mean = numeric_cols.mean()
print("Mean values:\n", mean, "\n")

median = numeric_cols.median()
print("Median values:\n", median, "\n")

mode = numeric_cols.mode().iloc[0]
print("Mode values:\n", mode, "\n")

standard_deviation = numeric_cols.std()
print("Standard Deviation:\n", standard_deviation, "\n")

z_scores = stats.zscore(numeric_cols)
z_scores_df = pd.DataFrame(z_scores, columns=numeric_cols.columns)
print("Normal Distribution (Z-scores, first 5 rows):\n", z_scores_df.head(), "\n")

correlation_matrix = numeric_cols.corr()
print("Correlation Matrix:\n", correlation_matrix, "\n")

covariance_matrix = numeric_cols.cov()
print("Covariance Matrix:\n", covariance_matrix, "\n")