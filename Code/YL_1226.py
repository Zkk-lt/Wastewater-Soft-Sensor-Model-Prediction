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
import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras.losses import MSE,Huber
import os
import numpy as np
import tensorflow as tf
import random

seed = 42
np.random.seed(seed)
tf.random.set_seed(seed)
random.seed(seed)


warnings.filterwarnings("ignore")  # 过滤掉警告

# 读取 Excel 文件
file_path = "D:\\User\\wushui\\pro_-git_-tjq\\Data\\tn_sample.csv"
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
data['调整后的时间'] = pd.to_datetime(data['调整后的时间'])  # 将'调整后的时间'转换为datetime格式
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

data = data[(data['出水总氮'] >= 0) & (data['出水总氮'] <= 15)].reset_index(drop=True)

# 使用整点参考值来检测异常值
# --- Step 2: 数据平滑 ---
# window_size = 8 # 移动平均窗口大小
# alpha = 0.3  # 指数加权移动平均的平滑因子

# data = data.reset_index(drop=True)  # 确保索引从0开始且连续
# data['group'] = data.index // 6

# # 遍历每个组
# for group_id, group in data.groupby('group'):
#     # 找到该组中的整点数据
#     hourly_data = group[group['调整后的时间'].dt.minute == 0]
    
#     if hourly_data.empty:
#         # 如果该组中没有整点数据，跳过处理
#         continue
    
#     # 对于每个指定的列，进行异常值检测
#     for column in specified_columns:
#         if column in data.columns and np.issubdtype(data[column].dtype, np.number):
#             # 计算该组整点数据的均值和标准差
#             mean = hourly_data[column].mean()
#             std = hourly_data[column].std()
#             lower_bound = mean - 3 * std
#             upper_bound = mean + 3 * std
            
#             # 定义该组的时间范围
#             # 假设整点数据的时间为当前小时的开始，范围为当前小时到下一小时
#             for _, row in hourly_data.iterrows():
#                 current_hour = row['调整后的时间']
#                 mask = (
#                     (data['调整后的时间'] > current_hour) & 
#                     (data['调整后的时间'] <= current_hour + pd.Timedelta(hours=1)) &
#                     (data['group'] == group_id)  # 确保只在当前组内操作
#                 )
#                 # 将超出上下限的值替换为 NaN
#                 data.loc[
#                     mask & ((data[column] < lower_bound) | (data[column] > upper_bound)), 
#                     column
#                 ] = np.nan


# --- Step 3: 去除单列连续四组空值的行 ---
# 针对指定列，删除连续四组数据为空的行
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
scaler_x = StandardScaler()
scaler_y = StandardScaler()

# 指定输入特征列和输出目标列

input_columns = ['2#生物池进口硝态氮', '2#生物池出水氨氮', '1#生物池污泥浓度', '1#生物池出水氨氮', '进水流量', '2#生物池污泥浓度', '1#生物池出口硝态氮', '整合氨氮','整合氨氮_diff'] 
output_column = '出水总氮'  # 输出目标列

class FeatureScaler(Layer):
    def __init__(self, **kwargs):
        super(FeatureScaler, self).__init__(**kwargs)

    def build(self, input_shape):
        # 为每个特征创建一个可训练的缩放参数，初始化为1
        self.scalers = self.add_weight(
            name='feature_scalers',
            shape=(input_shape[-1],),
            initializer='ones',
            trainable=True
        )
        super(FeatureScaler, self).build(input_shape)

    def call(self, inputs):
        # 将每个特征乘以其对应的缩放因子
        return inputs * self.scalers

    def get_config(self):
        base_config = super(FeatureScaler, self).get_config()
        return base_config
# # 添加权重以表达对输出的影响因子
# weights = {
    

#     '2#生物池进口硝态氮': 1 ,
#     '2#生物池出水氨氮': 1,
#     '进水流量': 1 ,
#     '2#生物池污泥浓度': 1 ,
#     '1#生物池污泥浓度': 1 ,
#     '1#生物池出水氨氮':  1,
#     '1#生物池出口硝态氮': 1,
#     '整合氨氮': 1,
#     '整合氨氮_diff': 1


# }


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

# # 为归一化后的输入特征添加权重
# for column, weight in weights.items():
#     column_index = input_columns.index(column)
#     input_data1[:, column_index] = input_data1[:, column_index] * weight

# --- Step 5: 数据步长转换 ---
# 以 8 个数据为一组进行平均值计算，形成新的数据集
# --- Step 4: 数据步长转换 ---
num_steps = 6
new_input_data = []
new_output_data = []
new_time_series = []

for i in range(0, len(data) - num_steps + 1, num_steps):
    avg_input = np.mean(data[input_columns].iloc[i:i + num_steps].values, axis=0)
    avg_output = np.mean(data[output_column].iloc[i:i + num_steps].values, axis=0)
    new_time_series.append(data['调整后的时间'].iloc[i] + pd.Timedelta(minutes=10 * num_steps))
    new_input_data.append(avg_input)
    new_output_data.append(avg_output)

new_input_data = np.array(new_input_data)
new_output_data = np.array(new_output_data)

# --- Step 5: 设置输出列为输入行的下一列 ---
# 将 '出水总氮' 列向上移动一行
output_series = pd.Series(new_output_data)
output_series_shifted = output_series.shift(-1)  # 将 '出水总氮' 列向上移动一行


# 训练和测试数据（排除最后一行，因为 y 是 NaN）
train_test_input = new_input_data[:-1]
train_test_output = output_series_shifted[:-1].values

# 预测数据（最后一条输入数据，用于预测）
predict_input = new_input_data[-1].reshape(1, -1)  # 形状为 (1, n_features)

# --- Step 7: 归一化训练/测试集 ---
# 归一化输入和输出数据
scaler_x.fit(train_test_input)
scaler_y.fit(train_test_output.reshape(-1, 1))

input_train_test_scaled = scaler_x.transform(train_test_input)
output_train_test_scaled = scaler_y.transform(train_test_output.reshape(-1, 1))

input_predict_scaled = scaler_x.transform(predict_input)


# 创建时间序列数据
time_steps = 1  # 时间步长为 8
x_data, y_data = [], []
for i in range(len(input_train_test_scaled) - time_steps):
    x_data.append(input_train_test_scaled[i:(i + time_steps)])
    y_data.append(output_train_test_scaled[i + time_steps])

x_data = np.array(x_data)
y_data = np.array(y_data)

# 确保 y_data 的形状是 (n_samples, 1)
y_data = y_data.reshape(-1, 1)
# 创建时间序列数据
xPredict = input_predict_scaled.reshape(1, time_steps, -1)  # 形状为 (1, 1, n_features)

# 检查 x_data 和 y_data 是否为空
if x_data.size == 0 or y_data.size == 0:
    raise ValueError("Time series data (x_data or y_data) is empty. Please check the time series creation step.")

def custom_huber_with_penalty(y_true, y_pred):
    # 标准 Huber 损失
    huber = Huber()(y_true, y_pred)
    
    # 计算超过15的预测值
    penalty = K.maximum(y_pred - 15, 0)
    
    # 可以选择线性惩罚
    penalty = K.mean(penalty)
    
    # # 或者选择二次惩罚
    # penalty = K.mean(K.square(K.maximum(y_pred - 15, 0)))
    
    # 设置一个惩罚系数，例如10.0，根据需要调整
    penalty_coefficient = 10.0
    
    # 总损失 = Huber 损失 + 惩罚项
    total_loss = huber + penalty_coefficient * penalty
    return total_loss

# 提取训练和测试数据
ratio = 0.7
train_number = int(ratio * len(x_data))

xTrain = x_data[:train_number]
yTrain = y_data[:train_number]
xTest = x_data[train_number:]
yTest = y_data[train_number:]

# # 删除包含 NaN 的行
# valid_indices = ~(np.isnan(yTest)).flatten()  # 获取没有 NaN 的行的索引
# xTest = xTest[valid_indices]
# yTest = yTest[valid_indices]


# 确保 yTrain 和 yTest 的形状正确
yTrain = yTrain.reshape(-1, 1)
yTest = yTest.reshape(-1, 1)


# 检查是否存在已保存的模型
model_path = r'D:\User\wushui\pro_-git_-tjq\Model\net_model4_500.h5'
scaler_path = r'D:\User\wushui\pro_-git_-tjq\Model\scalers_500.npz'

if os.path.exists(model_path) and os.path.exists(scaler_path):
    # 如果存在模型，则加载模型和归一化参数
    model = load_model(model_path, compile=False, custom_objects={'FeatureScaler': FeatureScaler})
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
    model.add(FeatureScaler())  # 添加可学习的特征缩放层
    model.add(LSTM(num_hidden_units,return_sequences=True))
    model.add(Dropout(0.3))  # 减小Dropout比例
    model.add(Dense(20))
    model.add(Dropout(0.3))
    model.add(Dense(num_responses))
    model.compile(optimizer=Adam(learning_rate=0.0005, clipnorm=1.0), loss=custom_huber_with_penalty)  # 使用Adam优化器，并改用Huber loss
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=80, min_lr=1e-6)
    # 训练网络
    model.fit(
        xTrain, yTrain,
        validation_data=(xTest, yTest),
        epochs=800,  # 增加最大训练轮数
        batch_size=mini_batch_size,
        verbose=1,
        shuffle=True,  # 确保按时间顺序遍历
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
# --- Step 14: 对预测集进行预测并导出结果 ---
# 使用训练好的模型对预测集进行预测
yPredict_pre = model.predict(xPredict)
yPredict_pre = scaler_y.inverse_transform(yPredict_pre.reshape(-1, 1)).flatten()  # 反归一化预测值
# 矫正预测值：如果预测值 > 15，则将其设为15
yPredict_pre_corrected = np.where(yPredict_pre > 15, 15, yPredict_pre)

# 创建 DataFrame 保存预测结果   
df_prediction = pd.DataFrame({
    '预测时间': data['调整后的时间'].iloc[-1],
    '预测出水总氮': yPredict_pre_corrected
}, index=[0])

# 导出预测结果到 CSV 文件
prediction_csv_path = 'D:\\User\\wushui\\pro_-git_-tjq\\Data\\prediction_result.csv'
df_prediction.to_csv(prediction_csv_path, index=False)

print("预测完成，结果已保存到 'prediction_result.csv'")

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