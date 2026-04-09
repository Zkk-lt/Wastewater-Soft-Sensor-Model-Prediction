# -*- coding: utf-8 -*- 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import tensorflow as tf
import re
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
import tensorflow.keras.backend as K
from tensorflow.keras.losses import MeanSquaredError
import tensorflow as tf
from tensorflow.keras.regularizers import l2
from tensorflow.keras.layers import Layer
from tensorflow.keras.losses import MSE,Huber
import os
import numpy as np
import tensorflow as tf
import random
from imblearn.over_sampling import SMOTE
seed = 42
np.random.seed(seed)
tf.random.set_seed(seed)
random.seed(seed)


warnings.filterwarnings("ignore")  # 过滤掉警告

# 读取 Excel 文件
file_path = "D:\\User\\wushui\\pro_-git_-tjq\\Data\\contro\\tn_sample.csv"
# file_path = "D:\\User\\wushui\\pro_-git_-tjq\\Data\\tn_sample.csv"
data = pd.read_csv(file_path,encoding='ANSI')

data.columns = [ '调整后的时间','进水流量', '1#生物池出口硝态氮', '1#生物池出水氨氮','1#生物池污泥浓度',
                '2#生物池进口硝态氮', '2#生物池出水氨氮','2#生物池污泥浓度','出水总氮' ]

# data.columns = ['Unnamed: 0', '时间', '调整后的时间', '1#生物池DO1', '1#生物池DO2', '1#生物池DO3',
#        '1#生物池出口硝态氮', '1#生物池出水氨氮', '1#生物池进口氨氮', '1#生物池进口硝态氮', '1#生物池污泥浓度',
#        '2#生物池DO1', '2#生物池DO2', '2#生物池DO3', '2#生物池出口硝态氮', '2#生物池出水氨氮',
#        '2#生物池进口氨氮', '2#生物池进口硝态氮', '2#生物池污泥浓度', '出水COD', '出水PH', '出水氨氮', '出水流量',
#        '出水浊度', '出水总氮', '出水总磷', '进水cod', '进水ph', '进水氨氮', '进水流量', '进水悬浮物',
#        '进水总氮', '进水总磷']
# 检查数据列名称
print("Available columns in data:", data.columns)

# --- 数据按时间排序 ---

# 转换 '调整后的时间' 列为 datetime 格式
data['调整后的时间'] = pd.to_datetime(data['调整后的时间'], format="%d/%m/%Y %H:%M:%S", errors='coerce', dayfirst=True)

data = data.sort_values(by='调整后的时间').reset_index(drop=True)  # 根据'调整后的时间'排序

# 创建新的特征列 '整合氨氮'，为 '2#生物池出水氨氮' 和 '1#生物池出水氨氮' 的加和值
data['整合氨氮'] = data['2#生物池出水氨氮'] + data['1#生物池出水氨氮']

# --- Step 1: 数据清洁 - 根据整点参考值去除异常值 ---
specified_columns = ['2#生物池进口硝态氮', '2#生物池出水氨氮','1#生物池污泥浓度',  '1#生物池出水氨氮','进水流量','2#生物池污泥浓度', '出水总氮','1#生物池出口硝态氮', '整合氨氮']  # 包括目标列在内
# 提取整点时间的数据作为参考值


# # 使用整点数据进行参考值计算
# hourly_data = data[data['调整后的时间'].dt.minute == 0]  # 仅提取小时整点的数据

# # 导出小时整点数据到 Excel 文件
# hourly_data_output_path = 'D:\User\污水\pro_-git_-tjq\Data\hourly_data_processed.xlsx'
# hourly_data.to_excel(hourly_data_output_path, index=False)
# 删除出水总氮超出范围的数据

data = data[(data['出水总氮'] >= 1) & (data['出水总氮'] <= 15)].reset_index(drop=True)
data['log_出水总氮'] = np.log1p(data['出水总氮']) 
# 使用整点参考值来检测异常值
# --- Step 2: 数据平滑 ---
# for column in specified_columns:
#     if column in data.columns and np.issubdtype(data[column].dtype, np.number):
#         # 计算每小时内的标准差
#         std = hourly_data[column].std()
#         for idx, row in hourly_data.iterrows():
#             current_hour = row['调整后的时间']
#             reference_value = hourly_data[column].mean()  # 使用整点数据的平均值作为参考值
#             lower_bound = reference_value - 3 * std
#             upper_bound = reference_value + 3 * std
#             # 将下一小时内超出上下界的数据设为 NaN，表示异常
#             mask = (data['调整后的时间'] > current_hour) & (data['调整后的时间'] <= current_hour + pd.Timedelta(hours=1))
#             data.loc[mask & ((data[column] < lower_bound) | (data[column] > upper_bound)), column] = np.nan



# # --- Step 3: 去除单列连续四组空值的行 ---
# # 针对指定列，删除连续四组数据为空的行
# empty_count = 4
# for column in specified_columns:
#     if column in data.columns:
#         consecutive_empty = 0
#         indices_to_drop = []
#         for idx in range(len(data)):
#             if pd.isna(data.iloc[idx][column]):
#                 consecutive_empty += 1
#             else:
#                 if consecutive_empty >= empty_count:
#                     indices_to_drop.extend(range(idx - consecutive_empty, idx))
#                 consecutive_empty = 0
#         # 如果最后几行也是空白的，需要手动处理
#         if consecutive_empty >= empty_count:
#             indices_to_drop.extend(range(len(data) - consecutive_empty, len(data)))
#         # 删除满足条件的行
#         data.drop(index=indices_to_drop, inplace=True)
#         data.reset_index(drop=True, inplace=True)  # 每次删除后重置索引

# # 重置索引
# data.reset_index(drop=True, inplace=True)


# # 导出去除空白行后的数据到 Excel 文件
# cleaned_data_output_path = 'D:\\User\\wushui\\pro_-git_-tjq\\Data\\cleaned_data.xlsx'
# data.to_excel(cleaned_data_output_path, index=False)

# # 导出处理后的数据到 Excel 文件
# processed_data_output_path = 'D:\User\污水\pro_-git_-tjq\Data\YL_data_processed.xlsx'
# data.to_excel(processed_data_output_path, index=False)

# --- Step 2: 填充缺失值 ---
# 使用插值方法填充缺失值，并用列均值对仍有的 NaN 进行填充
for column in specified_columns:
    if column in data.columns:
        data[column].interpolate(method='linear', inplace=True)
        data[column].fillna(data[column].mean(), inplace=True)

# 为每个特征增加变化率（时间序列的差分）
data['整合氨氮_diff'] = data['整合氨氮'].diff().fillna(0)
specified_columns.append('整合氨氮_diff')  # 将新增的变化率特征添加到输入特征中


# --- Step 4: 数据归一化 - 使用 StandardScaler 进行归一化 ---
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()


# 指定输入特征列和输出目标列

input_columns = ['2#生物池进口硝态氮', '2#生物池出水氨氮', '1#生物池污泥浓度', '1#生物池出水氨氮', '进水流量', '2#生物池污泥浓度', '1#生物池出口硝态氮', '整合氨氮','整合氨氮_diff'] 
output_column = '出水总氮'  # 输出目标列

# class FeatureScaler(Layer):
#     def __init__(self, **kwargs):
#         super(FeatureScaler, self).__init__(**kwargs)

#     def build(self, input_shape):
#         # 为每个特征创建一个可训练的缩放参数，初始化为1
#         self.scalers = self.add_weight(
#             name='feature_scalers',
#             shape=(input_shape[-1],),
#             initializer='ones',
#             trainable=True
#         )
#         super(FeatureScaler, self).build(input_shape)

#     def call(self, inputs):
#         # 将每个特征乘以其对应的缩放因子
#         return inputs * self.scalers

#     def get_config(self):
#         base_config = super(FeatureScaler, self).get_config()
#         return base_config

input_data1 = data[input_columns].values
output_data1 = data[output_column].values


# 删除 NaN 数据行，确保没有缺失值
non_nan_indices = ~np.isnan(output_data1).flatten()
input_data1 = input_data1[non_nan_indices]
output_data1 = output_data1[non_nan_indices]

# 归一化输入和输出数据
scaler_x.fit(input_data1)
scaler_y.fit(output_data1.reshape(-1, 1))

input_data1 = scaler_x.transform(input_data1)
output_data1 = scaler_y.transform(output_data1.reshape(-1, 1))

# --- Step 5: 数据步长转换 ---
# 以 8 个数据为一组进行平均值计算，形成新的数据集
num_steps = 6
new_input_data = []
new_output_data = []
new_time_series = []

for i in range(0, len(input_data1) - num_steps + 1, num_steps):
    avg_input = np.mean(input_data1[i:i + num_steps], axis=0)
    avg_output = np.mean(output_data1[i:i + num_steps], axis=0)
    new_time_series.append(data['调整后的时间'].iloc[i] + pd.Timedelta(minutes=15 * num_steps))
    new_input_data.append(avg_input)
    new_output_data.append(avg_output)
   


new_input_data = np.array(new_input_data)
new_output_data = np.array(new_output_data)

# --- Step 6: 导出数据到 Excel 文件 ---
# 将转换后的数据导出为 Excel 文件
output_excel_path = 'D:\\User\\wushui\\pro_-git_-tjq\\Data\\final_processed_data.xlsx'
processed_df = pd.DataFrame(data=new_input_data, columns=input_columns)
processed_df.insert(0, '时间序列', new_time_series)  # 将时间序列放在第一列
processed_df['整合氨氮'] = processed_df['2#生物池出水氨氮'] + processed_df['1#生物池出水氨氮']  # 添加'整合氨氮'特征列
processed_df[output_column] = new_output_data

# #导出整理后的数据
processed_df.to_excel(output_excel_path, index=False)



input_data1 = processed_df[input_columns].values
output_data1 = processed_df[output_column].values



# 将 NumPy 数组转换为 pandas Series
output_series = pd.Series(output_data1)

# 设置输出列为输入行的下一列
output_series_shifted = output_series.shift(-1)  # 将 '出水总氮' 列向上移动一行

# 如果需要，将 Series 转回 NumPy 数组
output_data1_shifted = output_series_shifted.values

# 创建时间序列数据
time_steps = 2  # 时间步长为 8
x_data, y_data = [], []
for i in range(len(input_data1) - time_steps):
    x_data.append(input_data1[i:(i + time_steps)])
    y_data.append(output_data1_shifted[i + time_steps])

x_data = np.array(x_data)
y_data = np.array(y_data)

# # 确保输出 x_data 的形状是 (n_samples, time_steps, n_features)
# if len(x_data.shape) != 3:
#     raise ValueError(f"x_data 应该是三维的，但它的形状是 {x_data.shape}")

# 确保 y_data 的形状是 (n_samples, 1)
y_data = y_data.reshape(-1, 1)

# print("Shape of x_data:", x_data.shape)  # 应该是 (n_samples, time_steps, n_features)
# print("Shape of y_data:", y_data.shape)  # 应该是 (n_samples, 1)

# 检查 x_data 和 y_data 是否为空
if x_data.size == 0 or y_data.size == 0:
    raise ValueError("Time series data (x_data or y_data) is empty. Please check the time series creation step.")

def weighted_loss(y_true, y_pred):
    # 设置加权系数
    y_true_original = y_true * (15 - 1) + 1  # 反归一化到 [1, 15]
    weight = tf.where(y_true_original < 6, 15.0, 1.0)  # 对于目标值在1到7之间的样本给予更高的权重（例如权重为10）
    # 使用加权 MSE 或其他损失函数
    mse_loss = MeanSquaredError()(y_true, y_pred)
    # 加权损失
    return tf.reduce_mean(weight * mse_loss)
# 提取训练和测试数据
ratio = 0.75
train_number = int(ratio * len(x_data))

xTrain = x_data[:train_number]
yTrain = y_data[:train_number]
xTest = x_data[train_number:]
yTest = y_data[train_number:]


# 删除包含 NaN 的行
valid_indices = ~(np.isnan(yTest)).flatten()  # 获取没有 NaN 的行的索引
xTest = xTest[valid_indices]
yTest = yTest[valid_indices]

# 确保 yTrain 和 yTest 的形状正确
yTrain = yTrain.reshape(-1, 1)
yTest = yTest.reshape(-1, 1)


# 检查是否存在已保存的模型
model_path = r'D:\User\wushui\pro_-git_-tjq\Model\net_model4_500.h5'
scaler_path = r'D:\User\wushui\pro_-git_-tjq\Model\scalers_500.npz'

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
    num_hidden_units = 50  # 增加 LSTM 层中的隐藏单元数量
    mini_batch_size = 32  # 减小批次大小，以提高模型泛化能力

    model = Sequential()
    model.add(Input(shape=(time_steps, num_features)))  # 定义输入层，时间步长和特征数量
    # model.add(FeatureScaler())  # 添加可学习的特征缩放层
    model.add(LSTM(num_hidden_units,return_sequences=False, kernel_regularizer=l2(0.001)))
    model.add(Dropout(0.5))  # 减小Dropout比例
    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=0.001, clipnorm=1.0), loss=weighted_loss)  # 使用Adam优化器，并改用Huber loss
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.8, patience=50, min_lr=1e-6)
    # 训练网络
    model.fit(
        xTrain, yTrain,
        validation_data=(xTest, yTest),
        epochs=100,  # 增加最大训练轮数
        batch_size=mini_batch_size,
        verbose=1,
        shuffle=False,  # 确保按时间顺序遍历
        callbacks=[reduce_lr]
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