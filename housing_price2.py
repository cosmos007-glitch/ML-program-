import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv(r'C:\Users\suman\Downloads\melb_data.csv.zip')
# print(df.head())
dataset = pd.DataFrame(df.Rooms)

# print(dataset)
dataset = df.CouncilArea
# print(df.head())

# Independent and Dependent features

df_clean = df.dropna(subset = ['Rooms', 'Car', 'Longtitude', 'Price'])
# df - is our original dataset, dropma() - removes the rows with missing values, subset[....] - only check these specific column 

X = df_clean[['Rooms', 'Car', 'Longtitude']]
y = df_clean['Price']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=39)
# print(X_train)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.linear_model import LinearRegression 

# Cross validation - it is a way to test your model multiple times on different splits of data instead of trusting a single train-test split.

from sklearn.model_selection import cross_val_score

regression = LinearRegression()

mse = cross_val_score(regression, X_train, y_train, scoring = 'neg_mean_squared_error', cv=10)
a = np.mean(mse)
print(a)
regression.fit(X_train, y_train)
pred = regression.predict(X_test)
print(pred)

from sklearn.metrics import r2_score
score = r2_score(y_test, pred)
print("The r^2 score is: ", score)

# If r2_score is 0 - then Same as predicting mean (useless model), 1 - Perfect prediction, <0 - Worse than mean (your model is garbage)

import seaborn as sns
sns.displot(pred - y_test, kde = True)
plt.title("Linear Model distribution")
plt.xlabel("y_test")
plt.ylabel("prediction value")
plt.show()
