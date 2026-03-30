import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("../data/cleaned_data.csv")

sns.countplot(x="fraud_reported", data=data)
plt.title("Fraud vs Genuine Claims")
plt.show()

sns.heatmap(data.corr(), cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()