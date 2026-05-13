#classification
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report,precision_score,recall_score,f1_score
from sklearn.tree import DecisionTreeClassifier,plot_tree

# Dataset1

np.random.seed(10)

data = pd.DataFrame({
    'Study_Hours': np.random.randint(1, 10, 50),
    'Attendance': np.random.randint(60, 100, 50),
    'Assignments': np.random.randint(1, 10, 50)
})

# Target Variable
data['Result'] = np.where(
    (
        data['Study_Hours'] +
        data['Attendance']/10 +
        data['Assignments']
    ) > 20,
    1,
    0
)

# Independent and Dependent Variables
X = data[['Study_Hours', 'Attendance', 'Assignments']]
y = data['Result']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=DecisionTreeClassifier(criterion='gini')
model.fit(X_train,y_train)

y_train_pred=model.predict(X_train)
y_test_pred=model.predict(X_test)

train_accuracy=accuracy_score(y_train,y_train_pred)
test_accuracy=accuracy_score(y_test,y_test_pred)
precision=precision_score(y_test,y_test_pred)
recall=recall_score(y_test,y_test_pred)
f1=f1_score(y_test,y_test_pred)

cf=confusion_matrix(y_test,y_test_pred)
cr=classification_report(y_test,y_test_pred)

print(f'Train Accuracy: {train_accuracy}')
print(f'Test Accuracy: {test_accuracy}')
print(f'Precision: {precision}')
print(f'Recall: {recall}')
print(f'F1 Score: {f1}')
print(f'Confusion Matrix:\n{cf}')
print(f'Classification Report:\n{cr}')

plot_tree(
    model,
    feature_names=['Study_Hours','Attendance','Assignments'],
    class_names=['Fail','Pass'],
    filled=True
)
plt.title('Decision Tree')
plt.show()


