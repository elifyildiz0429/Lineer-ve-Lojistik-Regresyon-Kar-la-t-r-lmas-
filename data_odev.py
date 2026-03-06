import numpy as  np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression

hours = np.array ([1,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10,10.5,11]).reshape(-1,1)
scores = np.array ([15,18,25,30,35,40,45,50,55,60,65,70,72,78,82,85,88,92,95,98] )
passed = np.array ([0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1])

lin_model= LinearRegression()
lin_model.fit(hours,scores)

x_line= np.linspace(1, 11, 100).reshape(-1,1)
y_line_pred= lin_model.predict(x_line) 

log_model=LogisticRegression()
log_model.fit (hours, passed)
y_prob= log_model.predict_proba(x_line)[:, 1]

plt.figure()

plt.subplot(1,2,1)
plt.scatter(hours,scores, color="blue", label="Gerçek veri")
plt.plot(x_line,y_line_pred, color="red", label="Doğrusal Hat")
plt.title("Lineer Regresyon")
plt.xlabel("çalışma süresi")
plt.ylabel("notu")
plt.legend()

plt.subplot(1,2,2)
plt.scatter(hours, passed, color="purple", label="Geçti(1)/ Kaldı(0)")
plt.plot(x_line,y_prob , color="yellow", label="Sigmoid Eğrisi")
plt.title("Logistic Regresyon")
plt.xlabel("çalışma süresi")
plt.ylabel("olasılık")
plt.legend()

plt.tight_layout()
plt.show

print("Lineer Regresyon Katsayısı:", lin_model.coef_[0])
print("Lineer Regresyon Sabiti:", lin_model.intercept_)