from sklearn.datasets import load_iris
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
iris=load_iris()


#Data exploration
x=iris.data
y=iris.target
print("Features:\n",x[0:5])
print("Targets:\n",y[0:5])
print("Feature names:\n",iris.feature_names)
print("Target names:\n",iris.target_names)


#Data visualisation
plt.scatter(x[:,2],x[:,3],c=y)
plt.xlabel("Petal length")
plt.ylabel("Petal width")
plt.title("Petal length vs Petal width")
plt.show()


#Train test split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
#Feature scaling
scaler=StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
x_test_scaled=scaler.transform(x_test)


#KNN
model=KNeighborsClassifier(n_neighbors=5)
model.fit(x_train_scaled,y_train)
predictions=model.predict(x_test_scaled)


#Logistic Regression
model_lr=LogisticRegression(max_iter=200)
model_lr.fit(x_train_scaled,y_train)
predictions_lr=model_lr.predict(x_test_scaled)


#Decision Tree
model_dt=DecisionTreeClassifier(max_depth=3,random_state=42)
model_dt.fit(x_train,y_train)
predictions_dt=model_dt.predict(x_test)

#  Model evaluation
print("KNN Accuracy score:\n",accuracy_score(y_test,predictions))
print("Logistic regrssion Accuracy score:\n",accuracy_score(y_test,predictions_lr))
print("Decision tree Accuracy score:\n",accuracy_score(y_test,predictions_dt))
print("Confusion matrix:\n",confusion_matrix(y_test,predictions))
print("classification report:\n",classification_report(y_test,predictions))

#predicting new flower
new_flower=[[5.1, 3.5, 1.4, 0.2]]
new_flower_scaled=scaler.transform(new_flower)
prediction=model.predict(new_flower_scaled)
print("predicted species:",iris.target_names[prediction[0]])








