# -*- coding: utf-8 -*- 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import tensorflow as tf
import re
import pywt
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow.keras.models import Sequential, load_model, Model
from tensorflow.keras.layers import Input, Conv1D, LSTM, Bidirectional, Flatten, Dropout, Dense, LayerNormalization, MultiHeadAttention
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
from tensorflow.keras.losses import MSE, Huber
from tensorflow.keras.layers import Layer
from sklearn.model_selection import GridSearchCV
from tensorflow.keras import backend as K  # 导入 Keras 后端库
import os
import pandas as pd
import joblib

import xgboost as xgb

warnings.filterwarnings("ignore")  # 过滤掉警告

# --- 数据加载与预处理 ---
file_path = "D:\\User\\wushui\\pro_-git_-tjq\\Data\\merged_file.xlsx"
data = pd.read_excel(file_path)

# # 检查数据列名称
# print("Available columns in data:", data.columns)

# # --- 数据按时间排序 ---
# data['调整后的时间'] = pd.to_datetime(data['调整后的时间'])  # 将'调整后的时间'转换为datetime格式
# data = data.sort_values(by='调整后的时间').reset_index(drop=True)  # 根据'调整后的时间'排序

# 创建新的特征列 '整合氨氮'，为 '2#生物池出水氨氮' 和 '1#生物池出水氨氮' 的加和值
data['diff'] = data['flow_x'] - data['flow_y']
data['diff1'] = data['cod_x'] - data['cod_y']
data['diff2'] = data['no_x'] - data['no_y']

data = data[(data['no_x'] != 0) | (data['no_y'] != 0)]

# 在原有数据上添加支管的水质和流量
data['flow_branch'] = (data['flow_x'] + data['flow_y']) / 2  # 假设支管流量是主管流量的平均值，或者其他函数关系
data['cod_branch'] =data['cod_x'] * (data['flow_x'] / (data['flow_x'] + data['flow_y'])) + data['cod_y'] * (data['flow_y'] / (data['flow_x'] + data['flow_y']))  # 假设支管COD是主管COD的平均值
data['nh_branch'] = data['no_x'] * (data['flow_x'] / (data['flow_x'] + data['flow_y'])) + data['no_y'] * (data['flow_y'] / (data['flow_x'] + data['flow_y']))  # 假设支管氨氮是主管氨氮和总氮的平均值


# 数据清洁 - 根据整点参考值去除异常值 ---
specified_columns = ['cod_x', 'cod_y','flow_x', 'no_x', 'flow_y','no_y', 'speed_x','speed_y','diff1','diff','diff2','nh_branch']  # 包括目标列在内



# 使用整点参考值来检测异常值
# --- Step 2: 数据平滑 ---
window_size = 4 # 移动平均窗口大小
alpha = 0.3  # 指数加权移动平均的平滑因子
# data['hour'] = data['调整后的时间'].dt.floor('H')  # 将时间按小时进行分组

# # 使用整点数据进行参考值计算
# hourly_data = data[data['调整后的时间'].dt.minute == 0]  # 仅提取小时整点的数据

# # 函数：检测每小时数据的 IQR 异常值
# def detect_outliers_iqr_hourly(data, column):
#         # 计算当前组（即当前小时）中的 Q1 和 Q3
#         Q1 = data[column].quantile(0.25)
#         Q3 = data[column].quantile(0.75)
#         IQR = Q3 - Q1
        
#         # 定义异常值范围（1.5倍 IQR）
#         lower_bound = Q1 - 1.5*IQR
#         upper_bound = Q3 + 1.5*IQR
        
#         # 找出当前小时组中的异常值
#         outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)].index
#         return outliers

for column in specified_columns:
    if column in data.columns and np.issubdtype(data[column].dtype, np.number):
        # 计算每小时内的标准差
        std = data[column].std()
        for idx, row in data.iterrows():
            reference_value = data[column].mean()  # 使用整点数据的平均值作为参考值
            lower_bound = reference_value - 3 * std
            upper_bound = reference_value + 3 * std
            # 将下一小时内超出上下界的数据设为 NaN，表示异常
            data.loc[ ((data[column] < lower_bound) | (data[column] > upper_bound)), column] = np.nan


# 将时间按照每两个小时分组
data['time_group'] = data['samplingtime'].dt.floor('2H')  # 每两个小时一组

def batch_interpolate(data, column, batch_size=2):
    # 按照每两个小时分组处理
    groups = data.groupby('time_group')
    for group_name, group_data in groups:
        # 检查该组数据的大小
        if len(group_data) < 4:  # 如果该批次的有效数据点少于4个，跳过插值或使用线性插值
            print(f"Skipping group {group_name} due to insufficient data points.")
            continue
        
        # 对每个分组的数据进行插值，使用线性插值（更简单、更安全）
        group_data[column] = group_data[column].interpolate(method='linear')
        
        # 将插值后的数据写回原始数据
        data.loc[group_data.index, column] = group_data[column]
    return data

# --- Step 2: 使用 IQR 检测异常值并填充 ---
specified_columns = ['diff1','diff2','no_x','no_y', 'speed_x','speed_y','diff','nh_branch']  # 包括目标列在内

# for column in specified_columns:
#     if column in data.columns:
#         # 使用 IQR 方法检测异常值
#         outliers = detect_outliers_iqr_hourly(data, column)
#         # 将异常值设为 NaN
#         data.loc[outliers, column] = np.nan  # 将检测到的异常值设置为 NaN

#         # # 每两个小时分批插值处理
#         # data = batch_interpolate(data, column)


# --- Step 2: 填充异常值（NaN） ---
# 使用线性插值填充 NaN，也可以选择前向填充或后向填充
def wavelet_transform_interpolation(data, column, wavelet='db4', level=5):
    """
    使用小波变换进行插值处理，填充缺失值。
    :param data: 输入数据（DataFrame）
    :param column: 要进行插值的列名
    :param wavelet: 小波函数，默认为 Daubechies 4（'db4'）
    :param level: 小波分解的层数，默认为5层
    :return: 插值后的数据
    """
    # 获取列数据
    signal = data[column].values
    
    # 使用小波变换分解信号
    coeffs = pywt.wavedec(signal, wavelet, level=level)

    # 对高频部分进行插值处理（低频部分通常包含信号的主要信息，保持不变）
    coeffs[1:] = [pywt.threshold(c, value=0.1, mode='soft') for c in coeffs[1:]]

    # 重构信号
    reconstructed_signal = pywt.waverec(coeffs, wavelet)

    # 对重构后的信号进行插值处理，确保长度一致
    if len(reconstructed_signal) > len(signal):
        reconstructed_signal = reconstructed_signal[:len(signal)]
    elif len(reconstructed_signal) < len(signal):
        reconstructed_signal = np.pad(reconstructed_signal, (0, len(signal) - len(reconstructed_signal)))

    # 用小波变换后的信号填充缺失值
    data[column] = np.where(np.isnan(signal), reconstructed_signal, signal)

    return data

# 对指定列应用小波变换进行插值
for column in specified_columns:
    if column in data.columns:
        # 进行小波变换插值
        data = wavelet_transform_interpolation(data, column)
        
        # 如果仍然存在 NaN 值，可以进行前向填充（也可以使用其他填充方法）
        data[column].fillna(method='ffill', inplace=True)

# for column in specified_columns:
#     if column in data.columns:
#         # 使用立方样条插值填充缺失值
#         data[column].interpolate(method='spline', order=3, inplace=True)  # order=3 表示三次样条插值
#         data[column].fillna(method='ffill', inplace=True)  # 前向填充



# 使用移动平均
for column in specified_columns:
    if column in data.columns:
        data[column] = data[column].rolling(window=window_size, min_periods=1, center=True).mean()

 


# --- Step 3: 去除单列连续四组空值的行 ---
# 针对指定列，删除连续四组数据为空的行
empty_count = 4
for column in specified_columns:
    if column in data.columns:
        consecutive_empty = 0
        indices_to_drop = []
        for idx in range(len(data)):
            if pd.isna(data.iloc[idx][column]):
                consecutive_empty += 1
            else:
                if consecutive_empty >= empty_count:
                    indices_to_drop.extend(range(idx - consecutive_empty, idx))
                consecutive_empty = 0
        # 如果最后几行也是空白的，需要手动处理
        if consecutive_empty >= empty_count:
            indices_to_drop.extend(range(len(data) - consecutive_empty, len(data)))
        # 删除满足条件的行
        data.drop(index=indices_to_drop, inplace=True)
        data.reset_index(drop=True, inplace=True)  # 每次删除后重置索引

# 重置索引
data.reset_index(drop=True, inplace=True)


# # 导出去除空白行后的数据到 Excel 文件
# cleaned_data_output_path = 'D:\\User\\wushui\\pro_-git_-tjq\\Data\\cleaned_data.xlsx'
# data.to_excel(cleaned_data_output_path, index=False)

# # 导出处理后的数据到 Excel 文件
# processed_data_output_path = 'D:\User\污水\pro_-git_-tjq\Data\YL_data_processed.xlsx'
# data.to_excel(processed_data_output_path, index=False)

# # --- Step 2: 填充缺失值 ---
# # 使用插值方法填充缺失值，并用列均值对仍有的 NaN 进行填充
# for column in specified_columns:
#     if column in data.columns:
#         data[column].fillna(method='ffill', inplace=True)  # 前向填充
#         data[column].fillna(data[column].mean(), inplace=True)

# # 为每个特征增加变化率（时间序列的差分）
# data['整合氨氮_diff'] = data['整合氨氮'].diff().fillna(0)
# specified_columns.append('整合氨氮_diff')  # 将新增的变化率特征添加到输入特征中


# --- Step 4: 数据归一化 - 使用 StandardScaler 进行归一化 ---
scaler_x = StandardScaler()
scaler_y = StandardScaler()


input_columns =  ['diff1','diff','diff2','no_x','no_y','speed_x', 'speed_y']
output_column = 'nh_branch'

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
#     'diff1': 1.2 ,
#     'nh': 0.2 ,
#     'tn': 0.3,
#     'no':  0.3,
#     'speed': 1.2,
#     'diff' : 1.2

    # '2#生物池进口硝态氮': 0.45 ,
    # '2#生物池出水氨氮':  1.5,
    # '出水氨氮': 0.3,
    # '进水总氮': 0.2 ,
    # '进水流量': 0.2 ,
    # '2#生物池污泥浓度': 0.2 ,
    # '1#生物池污泥浓度': 0.2,
    # '1#生物池进口硝态氮': 0.35 ,
    # '1#生物池出口硝态氮': 0.35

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
num_steps = 2
new_input_data = []
new_output_data = []

for i in range(0, len(input_data1) - num_steps + 1, num_steps):
    avg_input = np.mean(input_data1[i:i + num_steps], axis=0)
    avg_output = np.mean(output_data1[i:i + num_steps], axis=0)
    new_input_data.append(avg_input)
    new_output_data.append(avg_output)
   
input_data1 = np.array(input_data1)
output_data1 = np.array(output_data1)


new_input_data = np.array(new_input_data)
new_output_data = np.array(new_output_data)

# --- Step 6: 导出数据到 Excel 文件 ---
# 将转换后的数据导出为 Excel 文件
processed_df = pd.DataFrame(data=new_input_data, columns=input_columns)
processed_df[output_column] = new_output_data


input_data1 = processed_df[input_columns].values
output_data1 = processed_df[output_column].values


output_series = pd.Series(output_data1)


output_series_shifted = output_series.shift(1)  # 将 '出水总氮' 列向上移动一行


output_data1_shifted = output_series_shifted.values

# 创建时间序列数据
time_steps = 1 
x_data, y_data = [], []
for i in range(len(input_data1) - time_steps):
    x_data.append(input_data1[i:(i + time_steps)])  
    y_data.append(output_data1_shifted[i + time_steps])

x_data = np.array(x_data)
y_data = np.array(y_data)

valid_indices = ~np.isnan(y_data).flatten()  # Remove rows where the output has NaN
x_data = x_data[valid_indices]
y_data = y_data[valid_indices]


y_data = y_data.reshape(-1, 1)

def custom_huber_with_penalty(y_true, y_pred):
    # 标准 Huber 损失
    huber = Huber()(y_true, y_pred)
    
    # # 计算超过15的预测值
    # penalty = K.maximum(y_pred - 15, 0)
    
    # 可以选择线性惩罚
    penalty = K.mean(huber)
    
    # # 或者选择二次惩罚
    # penalty = K.mean(K.square(K.maximum(y_pred - 15, 0)))
    
    # 设置一个惩罚系数，例如10.0，根据需要调整
    penalty_coefficient = 2.0
    
    # 总损失 = Huber 损失 + 惩罚项
    total_loss = huber + penalty_coefficient * penalty
    return total_loss

# --- 划分训练集和测试集 ---

ratio = 0.7
train_number = int(ratio * len(x_data))

xTrain = x_data[:train_number]
yTrain = y_data[:train_number]
xTest = x_data[train_number:]
yTest = y_data[train_number:]

# 删除包含 NaN 的行
valid_indices = ~(np.isnan(yTest))  # 获取没有 NaN 的行的索引
yTest = yTest[valid_indices]  # 删除对应的 yTest 数据

yTrain = yTrain.reshape(-1, 1)
yTest = yTest.reshape(-1, 1)

def xgb_model(train_data, train_labels, test_data):
    model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, max_depth=6,learning_rate=0.1)
    model.fit(train_data, train_labels)
    yhat = model.predict(test_data)
    return yhat
def attention_3d_block(inputs):
    # time_steps = K.int_shape(inputs)[1]
    # input_dim = K.int_shape(inputs)[2]
    # a = Permute((2, 1))(inputs)
    # a = Dense(time_steps, activation='softmax')(a)
    # a_probs = Permute((2, 1))(a)
    # output_attention_mul = Multiply()([inputs, a_probs])
    # return output_attention_mul
        # 引入自注意力机制（Multi-Head Attention）
    attention = MultiHeadAttention(num_heads=8, key_dim=64)(inputs, inputs)  # 8 个注意力头
    attention = LayerNormalization()(attention)  # LayerNormalization
    return attention

def cnn_lstm_attention_model(input_shape):
    inputs = Input(shape=input_shape)
    x = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inputs)
    x = Dropout(0.3)(x)

    attention_out = attention_3d_block(x)  # 在卷积层后添加自注意力

    lstm_out = Bidirectional(LSTM(32, return_sequences=True))(attention_out)
    lstm_out = Dropout(0.2)(lstm_out)
    # 添加 FeatureScaler 层
    x = FeatureScaler()(lstm_out)
    attention_mul = Flatten()(x)
    output = Dense(1)(attention_mul)

    model = Model(inputs=[inputs], outputs=output)
    return model
# --- Step 6: 保存模型和归一化参数 ---
model_path = r'D:\\User\\wushui\\pro_-git_-tjq\\Model\\cnn_lstm_attention_model.h5'
scaler_path = r'D:\\User\\wushui\\pro_-git_-tjq\\Model\\scalers_attention.npz'
predictions_output_path = 'model_predictions_combined.xlsx'

# 检查模型是否已经存在
if os.path.exists(model_path) and os.path.exists(scaler_path):
    print("模型和缩放器已存在，正在加载它们...")
    
    # 加载模型
    model = load_model(model_path, custom_objects={'FeatureScaler': FeatureScaler, 'custom_huber_with_penalty': custom_huber_with_penalty})
    
    # 加载缩放器
    scalers = np.load(scaler_path)
    joblib.dump(scaler_x, 'D:\\User\\wushui\\pro_-git_-tjq\\Model\\scaler_x.pkl')
    joblib.dump(scaler_y, 'D:\\User\\wushui\\pro_-git_-tjq\\Model\\scaler_y.pkl')
    
    # 进行预测
    y_train_lstm = model.predict(xTrain)
    y_test_lstm = model.predict(xTest)
    
    # 使用XGBoost进一步增强预测
    y_train_lstm = y_train_lstm.flatten()
    y_test_lstm = y_test_lstm.flatten()
    
    xgb_train_preds = xgb_model(xTrain.reshape(xTrain.shape[0], -1), y_train_lstm, xTest.reshape(xTest.shape[0], -1))
    
    # 反归一化
    y_test_lstm = scaler_y.inverse_transform(y_test_lstm.reshape(-1, 1)).flatten()
    xgb_train_preds = scaler_y.inverse_transform(xgb_train_preds.reshape(-1, 1)).flatten()
    yTest = scaler_y.inverse_transform(yTest.reshape(-1, 1)).flatten()
    
    # 计算误差
    MAPE = mean_absolute_percentage_error(xgb_train_preds, yTest)
    rmse = np.sqrt(mean_squared_error(xgb_train_preds, yTest))
    r2 = r2_score(xgb_train_preds, yTest)
    
    # 打印误差
    print(f'Test MAPE: {MAPE:.4f}, Test RMSE: {rmse:.4f}, Test R²: {r2:.4f}')
    
    # 可视化预测结果
    plt.figure(figsize=(10, 6))
    plt.plot(yTest,  '-o',label='True')
    plt.plot(xgb_train_preds, '-*', label='Predicted')
    plt.xlabel('Time')
    plt.ylabel('Total Nitrogen')
    plt.title(f'LSTM + XGBoost Hybrid Model  Train Accuracy: {100 - MAPE * 100:.2f}%')
    plt.legend()
    plt.show()
    
    # 加载并保存预测结果
    samplingtime = data['samplingtime']
    
    # df_train = pd.DataFrame({
    #     'Time': samplingtime[:len(y_train_lstm)],
    #     'Prediction': y_train_lstm.flatten()
    # })
    
    df_test = pd.DataFrame({
        'Time': samplingtime[len(y_train_lstm):len(y_train_lstm) + len(y_test_lstm)],
        'Prediction': y_test_lstm.flatten()
    })
    
    # df_combined = pd.concat([df_train, df_test], ignore_index=True)
    df_test.to_excel(predictions_output_path, sheet_name='Predictions', index=False)
    
    print(f"预测结果已加载并保存到 {predictions_output_path}")
    
else:
    print("模型不存在，开始训练模型...")


    model = cnn_lstm_attention_model((time_steps, len(input_columns)))
    model.summary()

        # 编译并训练模型
            # 编译并训练模型
    adam = Adam(learning_rate=0.0005)
    model.compile(optimizer=adam, loss=Huber(), metrics=['accuracy'])
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=500, min_lr=1e-6)
    early_stop = EarlyStopping(monitor='val_loss', patience=1000, restore_best_weights=True)

    history = model.fit(
        xTrain, yTrain, 
        epochs=500, 
        batch_size=32, 
        validation_data=(xTest, yTest), 
        verbose=1,
        callbacks=[reduce_lr, early_stop]
    )

    # --- Step 5: XGBoost增强学习 ---

    # 从LSTM模型获取预测输出
    y_train_lstm = model.predict(xTrain)
    y_test_lstm = model.predict(xTest)


    # 使用XGBoost进一步增强预测
    y_train_lstm = y_train_lstm.flatten()
    y_test_lstm = y_test_lstm.flatten()

    # 将LSTM的输出作为特征输入到XGBoost中
    xgb_train_preds = xgb_model(xTrain.reshape(xTrain.shape[0], -1), y_train_lstm, xTest.reshape(xTest.shape[0], -1))

    # 反归一化
    y_test_lstm = scaler_y.inverse_transform(y_test_lstm.reshape(-1, 1)).flatten()
    xgb_train_preds = scaler_y.inverse_transform(xgb_train_preds.reshape(-1, 1)).flatten()
    yTest = scaler_y.inverse_transform(yTest.reshape(-1, 1)).flatten()

    # 计算误差
    err_train = xgb_train_preds - yTest
    MAPE = mean_absolute_percentage_error(xgb_train_preds, yTest)
    rmse = np.sqrt(mean_squared_error(xgb_train_preds, yTest))
    r2 = r2_score(xgb_train_preds, yTest)

    # 打印误差
    print(f'Test MAPE: {MAPE:.4f}, Test RMSE: {rmse:.4f}, Test R²: {r2:.4f}')

    # 可视化预测结果
    plt.figure(figsize=(10, 6))
    plt.plot(yTest,  '-o',label='True')
    plt.plot(xgb_train_preds, '-*', label='Predicted')
    plt.xlabel('Time')
    plt.ylabel('Total Nitrogen')
    plt.title(f'LSTM + XGBoost Hybrid Model  Train Accuracy: {100 - MAPE * 100:.2f}%')
    plt.legend()
    plt.show()

    # --- Step 6: 保存模型和归一化参数 ---
    model_path = r'D:\\User\\wushui\\pro_-git_-tjq\\Model\\cnn_lstm_attention_model.h5'
    scaler_path = r'D:\\User\\wushui\\pro_-git_-tjq\\Model\\scalers_attention.npz'

    # 保存CNN-LSTM模型
    model.save(model_path)

    # 保存归一化参数
    np.savez(scaler_path, scaler_x=scaler_x, scaler_y=scaler_y)
    # 假设你的输入数据包含 'samplingtime' 列
    samplingtime = data['samplingtime']

    # 创建 DataFrame
    df_train = pd.DataFrame({
        'Time': samplingtime[:len(y_train_lstm)],
        'Prediction': y_train_lstm.flatten()
    })

    # 创建 DataFrame
    df_test = pd.DataFrame({
        'Time': samplingtime[len(y_train_lstm):len(y_train_lstm) + len(y_test_lstm)],
        'Prediction': y_test_lstm.flatten()
    })

    # 合并训练和测试数据
    df_combined = pd.concat([df_train, df_test], ignore_index=True)

    # 导出到 Excel 文件
    df_combined.to_excel('model_predictions_combined.xlsx', sheet_name='Predictions', index=False)
    print(f"Model and scalers saved successfully at {model_path} and {scaler_path}")

