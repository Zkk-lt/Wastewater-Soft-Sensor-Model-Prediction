# -*- coding: UTF-8 -*-
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

# 加载总数?
data = pd.read_csv(r"E:\xiangmu\data_select.csv")



# 数据分离
input_data1 = data.iloc[:, 1:5].values.T
output_data1 = data.iloc[:, 5].values.T

# 数据归一�?
scaler_x = MinMaxScaler(feature_range=(-1, 1))
scaler_y = MinMaxScaler(feature_range=(-1, 1))

input_data1_scaled = scaler_x.fit_transform(input_data1.T).T
output_data1_scaled = scaler_y.fit_transform(output_data1.reshape(-1, 1)).T

# 提取训练和测试数�?
ratio = 0.7
train_number = int(ratio * data.shape[0])
test_number = data.shape[0] - train_number

xTrain = input_data1_scaled[:, :train_number]
yTrain = output_data1_scaled[:, :train_number]
xTest = input_data1_scaled[:, train_number:]
yTest = output_data1_scaled[:, train_number:]

# 确保输入数据是三维的
xTrain = np.expand_dims(xTrain.T, axis=1)  # 扩展�? (batch_size, time_steps, num_features)
xTest = np.expand_dims(xTest.T, axis=1)    # 扩展�? (batch_size, time_steps, num_features)

# 构建 LSTM 网络
num_features = input_data1.shape[0]
num_responses = 1
num_hidden_units = 20
mini_batch_size = 64

model = Sequential()
model.add(Input(shape=(1, num_features)))  # 定义输入�?
model.add(LSTM(num_hidden_units, return_sequences=True))
model.add(Dropout(0.4))
model.add(Dense(10))
model.add(Dropout(0.4))
model.add(Dense(num_responses))
model.compile(optimizer=Adam(learning_rate=0.005), loss='mean_squared_error')

# 训练网络
model.fit(xTrain, yTrain.T, epochs=1000, batch_size=mini_batch_size, verbose=1, shuffle=False)

# 训练集拟合效�?
yTrain_pre = model.predict(xTrain)
yTrain_pre = yTrain_pre.reshape(-1, yTrain_pre.shape[-1])  # 将三维转为二�?
yTrain_pre = scaler_y.inverse_transform(yTrain_pre)
yTrain = yTrain.T.reshape(-1, yTrain.T.shape[-1])  # �? yTrain 也转为二�?
yTrain = scaler_y.inverse_transform(yTrain)

# 计算误差
err_train = yTrain_pre - yTrain
MAPE1 = mean_absolute_percentage_error(yTrain, yTrain_pre)
rmse_train = np.sqrt(mean_squared_error(yTrain, yTrain_pre))

# 画图
line_acc = 0.002 * np.ones(train_number)
plt.figure(figsize=(18, 8))

plt.subplot(1, 2, 1)
plt.plot(yTrain, '-o', label='True')
plt.plot(yTrain_pre, '-*', label='Predicted')
plt.xlabel('Training Iterations')
plt.ylabel('Rate')
plt.title('LSTM Train Fitting')
plt.legend()

plt.subplot(1, 2, 2)
plt.stem(err_train)
plt.plot(line_acc, 'b')
plt.plot(-line_acc, 'b')
plt.xlabel('Training Iterations')
plt.ylabel('Rate Difference')
plt.title(f'LSTM Train Error (RMSE = {rmse_train:.4f})')

plt.show()

# 测试集预测效�?
yTest_pre = model.predict(xTest)
yTest_pre = yTest_pre.reshape(-1, yTest_pre.shape[-1])  # 将三维转为二�?
yTest_pre = scaler_y.inverse_transform(yTest_pre)
yTest = yTest.T.reshape(-1, yTest.T.shape[-1])  # �? yTest 也转为二�?
yTest = scaler_y.inverse_transform(yTest)

# 计算误差
err_test = yTest_pre - yTest
MAPE2 = mean_absolute_percentage_error(yTest, yTest_pre)
rmse_test = np.sqrt(mean_squared_error(yTest, yTest_pre))

# 画图
plt.figure(figsize=(18, 8))

plt.subplot(1, 2, 1)
plt.plot(yTest, '-o', label='True')
plt.plot(yTest_pre, '-*', label='Predicted')
plt.xlabel('Training Iterations')
plt.ylabel('Rate')
plt.title('LSTM Test Fitting')
plt.legend()

plt.subplot(1, 2, 2)
plt.stem(err_test)
plt.plot(line_acc[:test_number], 'b')
plt.plot(-line_acc[:test_number], 'b')
plt.xlabel('Training Iterations')
plt.ylabel('Rate Difference')
plt.title(f'LSTM Test Error (RMSE = {rmse_test:.4f})')

plt.show()

# 保存模型和归一化参�?
model.save('net_model4.h5')
np.savez('scalers.npz', scaler_x=scaler_x, scaler_y=scaler_y)
