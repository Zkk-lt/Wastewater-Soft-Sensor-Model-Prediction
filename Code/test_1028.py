# -*- coding: utf-8 -*- 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import tensorflow as tf
import re
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
from tensorflow.keras.losses import MSE,Huber
import os


warnings.filterwarnings("ignore")  # 过滤掉警告

# 读取 Excel 文件
file_path = "D:\\User\\污水\\pro_-git_-tjq\\Data\\YL_data_test_adjusted.xlsx"
data = pd.read_excel(file_path)

# 检查数据列名称
print("Available columns in data:", data.columns)

# --- 数据按时间排序 ---
data['调整后的时间'] = pd.to_datetime(data['调整后的时间'])  # 将'调整后的时间'转换为datetime格式
data = data.sort_values(by='调整后的时间').reset_index(drop=True)  # 根据'调整后的时间'排序

# --- Step 1: 数据清洁 - 根据整点参考值去除异常值 ---
specified_columns = ['2#生物池进口硝态氮', '2#生物池出水氨氮', '出水氨氮', '出水总氮','进水总氮','1#生物池进口硝态氮']  # 包括目标列在内

# 提取整点时间的数据作为参考值
# 使用整点数据进行参考值计算
hourly_data = data[data['调整后的时间'].dt.minute == 0]  # 仅提取小时整点的数据

# # 导出小时整点数据到 Excel 文件
# hourly_data_output_path = 'D:\\User\\污水\\pro_-git_-tjq\\Data\\hourly_data_processed.xlsx'
# hourly_data.to_excel(hourly_data_output_path, index=False)

# 使用整点参考值来检测异常值
for column in specified_columns:
    if column in data.columns and np.issubdtype(data[column].dtype, np.number):
        # 计算每小时内的标准差
        std = hourly_data[column].std()
        for idx, row in hourly_data.iterrows():
            current_hour = row['调整后的时间']
            reference_value = hourly_data[column].mean()  # 使用整点数据的平均值作为参考值
            lower_bound = reference_value - 3 * std
            upper_bound = reference_value + 3 * std
            # 将下一小时内超出上下界的数据设为 NaN，表示异常
            mask = (data['调整后的时间'] > current_hour) & (data['调整后的时间'] <= current_hour + pd.Timedelta(hours=1))
            data.loc[mask & ((data[column] < lower_bound) | (data[column] > upper_bound)), column] = np.nan

# # 导出处理后的数据到 Excel 文件
# processed_data_output_path = 'D:\\User\\污水\\pro_-git_-tjq\\Data\\YL_data_processed.xlsx'
# data.to_excel(processed_data_output_path, index=False)

# --- Step 2: 填充缺失值 ---
# 使用插值方法填充缺失值，并用列均值对仍有的 NaN 进行填充
for column in specified_columns:
    if column in data.columns:
        data[column].interpolate(method='linear', inplace=True)
        data[column].fillna(data[column].mean(), inplace=True)

# # --- Step 3: 去除重复数据 ---
# # 删除连续四组相同的行
# duplicate_count = 4
# for i in range(len(data) - duplicate_count + 1):
#     if data.iloc[i:i + duplicate_count].duplicated().all():
#         data.drop(index=data.index[i:i + duplicate_count], inplace=True)
        
# --- Step 4: 数据归一化 - 使用 MinMaxScaler 进行归一化 ---
scaler_x = MinMaxScaler(feature_range=(-1, 1))
scaler_y = MinMaxScaler(feature_range=(-1, 1))

# 指定输入特征列和输出目标列
input_columns = ['2#生物池进口硝态氮', '2#生物池出水氨氮', '出水氨氮','进水总氮','1#生物池进口硝态氮']  # 输入特征列
output_column = '出水总氮'  # 输出目标列



# # 对齐数据集，使'出水氨氮'偏移两步，与其他特征对齐
# aligned_data = data.copy()
# aligned_data['出水氨氮'] = aligned_data['出水氨氮'].shift(-2)
# # 删除由于偏移导致的 NaN 值
# aligned_data.dropna(inplace=True)
# # # 导出处理后的数据到 Excel 文件
# # aligned_data_output_path = r'D:\User\污水\pro_-git_-tjq\Data\aligned_data_processed.xlsx'
# # aligned_data.to_excel(aligned_data_output_path, index=False)


# 添加权重以表达对输出的影响因子
weights = {
    '2#生物池进口硝态氮': 0.41,
    '2#生物池出水氨氮': 0.29,
    '出水氨氮': 0.51,
    '进水总氮': 0.16,
    '1#生物池进口硝态氮': 0.27

}


input_data1 = data[input_columns].values
output_data1 = data[output_column].values

# 删除 NaN 数据行，确保没有缺失值
non_nan_indices = ~np.isnan(output_data1).flatten()
input_data1 = input_data1[non_nan_indices]
output_data1 = output_data1[non_nan_indices]

# 归一化输入和输出数据
# 归一化输入和输出数据
scaler_x.fit(input_data1)
scaler_y.fit(output_data1.reshape(-1, 1))

input_data1 = scaler_x.transform(input_data1)
output_data1 = scaler_y.transform(output_data1.reshape(-1, 1))

# 为归一化后的输入特征添加权重
for column, weight in weights.items():
    column_index = input_columns.index(column)
    input_data1[:, column_index] = input_data1[:, column_index] * weight



# 创建时间序列数据
time_steps = 1  # 时间步长为 8
x_data, y_data = [], []
for i in range(len(input_data1) - time_steps):
    x_data.append(input_data1[i:(i + time_steps)])
    y_data.append(output_data1[i + time_steps])

x_data = np.array(x_data)
y_data = np.array(y_data)

# 检查 x_data 和 y_data 是否为空
if x_data.size == 0 or y_data.size == 0:
    raise ValueError("Time series data (x_data or y_data) is empty. Please check the time series creation step.")


# 提取训练和测试数据
ratio = 0.75
train_number = int(ratio * len(x_data))

xTrain = x_data[:train_number]
yTrain = y_data[:train_number]
xTest = x_data[train_number:]
yTest = y_data[train_number:]

# 确保 yTrain 和 yTest 的形状正确
yTrain = yTrain.reshape(-1, 1)
yTest = yTest.reshape(-1, 1)

# 检查是否存在已保存的模型
model_path = r'D:\User\污水\pro_-git_-tjq\Model\net_model4_500.h5'
scaler_path = r'D:\User\污水\pro_-git_-tjq\Model\scalers_500.npz'

if os.path.exists(model_path) and os.path.exists(scaler_path):
    # 如果存在模型，则加载模型和归一化参数
    model = load_model(model_path, compile=False)
    scalers = np.load(scaler_path, allow_pickle=True)
    scaler_x = scalers['scaler_x'].item()
    scaler_y = scalers['scaler_y'].item()

    print("Model and scalers loaded successfully.")
else:
    # 如果不存在模型，则重新训练模型
    print("Model not found. Training a new model.")
    # 构建 LSTM 网络
    num_features = x_data.shape[2]
    num_responses = 1
    num_hidden_units = 20  # 增加 LSTM 层中的隐藏单元数量
    mini_batch_size = 32  # 减小批次大小，以提高模型泛化能力

    model = Sequential()
    model.add(Input(shape=(time_steps, num_features)))  # 定义输入层，时间步长和特征数量
    model.add(LSTM(num_hidden_units, return_sequences=True))
    model.add(Dropout(0.6))  # 减小Dropout比例
    model.add(Dense(5))  # 增加隐藏层节点数量
    model.add(Dropout(0.6))
    model.add(Dense(num_responses))
    model.compile(optimizer=RMSprop(learning_rate=0.0005, clipnorm=1.0), loss=Huber())  # 使用较小的学习率并改用Huber loss

    # 训练网络
    model.fit(
        xTrain, yTrain,
        validation_data=(xTest, yTest),
        epochs=5,  # 增加最大训练轮数
        batch_size=mini_batch_size,
        verbose=1,
        shuffle=False  # 确保按时间顺序遍历
    )


    # 保存模型和归一化参数
    model.save(model_path)
    np.savez(scaler_path, scaler_x=scaler_x, scaler_y=scaler_y)
    print("Model and scalers saved successfully.")

# 训练集拟合效果
yTrain_pre = model.predict(xTrain)
yTrain_pre = scaler_y.inverse_transform(yTrain_pre.reshape(-1, 1)).flatten()  # 反归一化预测值并保持一维
yTrain = scaler_y.inverse_transform(yTrain.reshape(-1, 1)).flatten()  # 反归一化真实值并保持一维

# 修正长度不匹配问题
yTrain_pre = yTrain_pre[:len(yTrain)]  # 截取预测值以匹配真实值的长度

# 计算误差
err_train = yTrain_pre - yTrain
MAPE1 = mean_absolute_percentage_error(yTrain, yTrain_pre)
rmse_train = np.sqrt(mean_squared_error(yTrain, yTrain_pre))
r2_train = r2_score(yTrain, yTrain_pre)

# 打印训练集的准确率
print(f'Train Accuracy: {100 - MAPE1 * 100:.2f}%, Train MAPE: {MAPE1:.4f}, Train RMSE: {rmse_train:.4f}, Train R²: {r2_train:.4f}')

# 画图
line_acc = 0.002 * np.ones(len(yTrain))
plt.figure(figsize=(18, 8))

plt.subplot(1, 2, 1)
plt.plot(yTrain, '-o', label='True')
plt.plot(yTrain_pre, '-*', label='Predicted')
plt.xlabel('Index')
plt.ylabel('Rate')
plt.title('LSTM Train Fitting')
plt.legend()

plt.subplot(1, 2, 2)
plt.stem(err_train)
plt.plot(line_acc, 'b')
plt.plot(-line_acc, 'b')
plt.xlabel('Index')
plt.ylabel('Rate Difference')
plt.title(f'Train Accuracy: {100 - MAPE1 * 100:.2f}%')

plt.show()

# 测试集预测效果
yTest_pre = model.predict(xTest)
yTest_pre = scaler_y.inverse_transform(yTest_pre.reshape(-1, 1)).flatten()  # 反归一化预测值并保持一维
yTest = scaler_y.inverse_transform(yTest.reshape(-1, 1)).flatten()  # 反归一化真实值并保持一维

# 修正长度不匹配问题
yTest_pre = yTest_pre[:len(yTest)]  # 截取预测值以匹配真实值的长度

# 计算误差
err_test = yTest_pre - yTest
MAPE2 = mean_absolute_percentage_error(yTest, yTest_pre)
rmse_test = np.sqrt(mean_squared_error(yTest, yTest_pre))
r2_test = r2_score(yTest, yTest_pre)

# 打印测试集的准确率
print(f'Test Accuracy: {100 - MAPE2 * 100:.2f}%, Test MAPE: {MAPE2:.4f}, Test RMSE: {rmse_test:.4f}, Test R²: {r2_test:.4f}')

# 画图
plt.figure(figsize=(18, 8))

plt.subplot(1, 2, 1)
plt.plot(yTest, '-o', label='True')
plt.plot(yTest_pre, '-*', label='Predicted')
plt.xlabel('Index')
plt.ylabel('Rate')
plt.title('LSTM Test Fitting')
plt.legend()

plt.subplot(1, 2, 2)
plt.stem(err_test)
plt.plot(line_acc[:len(yTest)], 'b')
plt.plot(-line_acc[:len(yTest)], 'b')
plt.xlabel('Index')
plt.ylabel('Rate Difference')
plt.title(f'Train Accuracy: {100 - MAPE2 * 100:.2f}%')
plt.show()

# 比较总氮真实值和预测值
df_comparison = pd.DataFrame({
    'True Total Nitrogen': yTest,
    'Predicted Total Nitrogen': yTest_pre
})

print(df_comparison.head())

# 可视化真实值与预测值的差异
plt.figure(figsize=(18, 8))
plt.plot(yTest, '-o',label='True Total Nitrogen', color='blue')
plt.plot(yTest_pre, '-*',label='Predicted Total Nitrogen', color='red')
plt.xlabel('Index')
plt.ylabel('Total Nitrogen')
plt.title('Comparison of True and Predicted Total Nitrogen')
plt.legend()
plt.show()


# 进行测试集预测
# 进行测试集预测
# yTest_pred = model.predict(xTest)
# # 将 yTest_pred 转换为二维以符合 scaler_y 的输入要求
# yTest_pred = yTest_pred.reshape(-1, 1)
# yTest_pred = scaler_y.inverse_transform(yTest_pred).flatten()  # 反归一化预测值
# yTest_true = scaler_y.inverse_transform(yTest.reshape(-1, 1)).flatten()  # 反归一化真实值

# # 比较总氮真实值和预测值
# df_comparison = pd.DataFrame({
#     'True Total Nitrogen': yTest_true,
#     'Predicted Total Nitrogen': yTest_pred
# })

# print(df_comparison.head())

# # 可视化真实值与预测值的差异
# plt.figure(figsize=(18, 8))
# plt.plot(yTest_true, label='True Total Nitrogen', color='blue')
# plt.plot(yTest_pred, label='Predicted Total Nitrogen', color='red')
# plt.xlabel('Index')
# plt.ylabel('Total Nitrogen')
# plt.title('Comparison of True and Predicted Total Nitrogen')
# plt.legend()
# plt.show()