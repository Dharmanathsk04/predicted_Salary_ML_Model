import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([1,2,3,4,5]).reshape(-1,1)

Y = np.array([30000,35000,40000,45000,50000])

model = LinearRegression()

model.fit(X,Y)

prediction = model.predict([[6]])

print("predicted Salary: ",prediction[0])