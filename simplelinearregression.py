import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.linear_model import LinearRegression

# Dataset
np.random.seed(10)

data = pd.DataFrame({
    'Study_Hours': np.random.randint(1, 10, 50)
})

# Target Variable
data['Marks'] = (
    8 * data['Study_Hours'] +
    np.random.randint(-5, 5, 50)
)

# Independent and Dependent Variables
X = data[['Study_Hours']]
y = data['Marks']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=LinearRegression()
model.fit(X_train,y_train)

y_train_pred=model.predict(X_train)
y_test_pred=model.predict(X_test)

#metrics
train_accuracy=r2_score(y_train,y_train_pred)
train_loss=mean_squared_error(y_train,y_train_pred)
test_accuracy=r2_score(y_test,y_test_pred)
test_loss=mean_squared_error(y_test,y_test_pred)

print("Train Accuracy: ",train_accuracy)
print("Train Loss: ",train_loss)
print("Test Accuracy: ",test_accuracy)
print("Test Loss: ",test_loss)
rmse=np.sqrt(test_loss)
print(f"RMSE: ",{rmse})
#plot
plt.scatter(X_train,y_train,color='red')
plt.plot(X_train,y_train_pred,color='blue')
plt.xlabel('StudyHours')
plt.ylabel('Marks')
plt.title('Training Set Result')
plt.show()

plt.scatter(X_test,y_test,color='red')
plt.plot(X_test,y_test_pred,color='blue')
plt.xlabel('StudyHours')
plt.ylabel('Marks')
plt.title('Testing Results')
plt.show()