import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv(r'C:\Users\suman\Downloads\melb_data.csv.zip')
# print(df.head())
# print(df.info())
# print(df.describe())

#a = sns.jointplot(x = "Price", y = "Car", data=df, alpha = 0.5)   #alpha controls the transparency of the points
# print(a)
# plt.show()

b = sns.pairplot(df, kind='scatter', plot_kws={'alpha' : 0.4})  #pairplot creates the pair of every function with everyone
# plt.show()                                                  #“Create a matrix of scatter plots showing how every numerical variable in my dataset relates to every other variable.”


sns.lmplot(x = "Price", y = "Car", data=df, scatter_kws = {'alpha':0.4}) #it shows the relationship between two variables and automatically fits a linear regression line
# c = plt.show() 
# print(c)  #plot tries to say that Does the number of cars associated with a house change as the price changes?

from sklearn.model_selection import train_test_split

x = df[['Rooms', 'Lattitude', 'Propertycount']]
y = df['Price']
t = x_train, x_test, y_train, y_test = train_test_split (x, y, test_size=0.3, random_state=37)
# print(x_train)



# Training the model!!! 

from sklearn.linear_model import LinearRegression
lm = LinearRegression()
lm.fit(x_train, y_train)
lm.coef_

cdf = pd.DataFrame(lm.coef_, x.columns, columns=['Coef'])
print(cdf)

pred = lm.predict(x_test)
print(pred)

v = sns.scatterplot(x = pred, y = y_test)
# plt.xlabel("Predictions")
# plt.title("linear Model evaluation")
# plt.show()



from sklearn.metrics import mean_squared_error, mean_absolute_error
import math

# print("Mean squared error: ", mean_squared_error(y_test, pred))
# print("Mean absolute error: ", mean_absolute_error(y_test, pred))
# print("Root mean squared error: ", math.sqrt(mean_squared_error(y_test, pred)))

# residuals
residuals = y_test - pred
print(residuals)
sns.displot(residuals, bins = 50, kde=True)
plt.title("Residual Distribution")
plt.show()
