#importing required librieries
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
#fetching data
data=yf.download("ADA-INR",start="2020-01-01",end="2025-01-01")
data.columns=['close','high','low','open','volume']
#features
data['target']=(data['close'].shift(-1)>data['close']).astype(int)
data['price_change']=data['close'].pct_change()
data['price_position']=(data['close']-data['low'])/(data['high']-data['low'])
data['hl_range']=data['high']-data['low']
data['ma_7']=data['close'].rolling(7).mean()
data['ma_21']=data['close'].rolling(21).mean()
data['moving_range']=data['ma_7']-data['ma_21']
data['volume_change']=data['volume'].pct_change()
data['rsi']=100-(100/(1+data['close'].diff(1).clip(lower=0).rolling(14).mean()/data['close'].diff(1).clip(upper=0).abs().rolling(14).mean()))
data.dropna(inplace=True)
features=['price_change','price_position','hl_range','ma_7','ma_21','moving_range','volume_change','rsi']
x=data[features]
y=data['target']
#train and split the data
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,shuffle=False)
#model
model=LogisticRegression(max_iter=1000)
model.fit(x_train,y_train)
#prediction
predictions=model.predict(x_test)
#accuracy
accuaracy=accuracy_score(y_test,predictions)
print("accuracy:",accuaracy)
plt.figure(figsize=(10,4))
plt.title("ada price prediction")
plt.xlabel("date")
plt.ylabel("price")
plt.plot(data['close'],label="ada price")
plt.legend()
plt.show()
