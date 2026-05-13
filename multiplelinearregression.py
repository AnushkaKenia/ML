import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.linear_model import LinearRegression

np.random.seed(10)

data=pd.DataFrame({
    'Study_Hours':np.random.randint(1,10,50),
    'Sleep_Hours': np.random.randint(4, 9, 50),
    'Attendance': np.random.randint(60, 100, 50),
    'Assignments': np.random.randint(1, 10, 50)
    
})

data['Marks']=(
    data['Study_Hours']*0.4+
    data['Sleep_Hours']*0.3+
    data['Attendance']*0.2+
    data['Assignments']*0.1+np.random.randint(-5,5,50)
)

X=data[['Study_Hours','Sleep_Hours','Attendance','Assignments']]
y=data['Marks']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=LinearRegression()
model.fit(X_train,y_train)

y_train_pred=model.predict(X_train)
y_test_pred=model.predict(X_test)

train_r2=r2_score(y_train,y_train_pred)
train_loss=mean_squared_error(y_train,y_train_pred)
test_r2=r2_score(y_test,y_test_pred)
test_loss=mean_squared_error(y_test,y_test_pred)


plt.scatter(y_train,y_train_pred)
plt.xlabel('Actual Marks')
plt.ylabel('Predicted Marks')
plt.title('Training Set Result')
plt.show()

plt.scatter(y_test,y_test_pred)
plt.xlabel('Actual Marks')
plt.ylabel('Predicted Marks')
plt.title('Testing Results')
plt.show()