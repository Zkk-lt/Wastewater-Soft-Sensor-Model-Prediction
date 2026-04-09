# -*- coding: utf-8 -*- 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import tensorflow as tf
import re
import pywt
# >>> import tensorflow as tf
# >>> import keras
# >>> print(tf.keras.__path__)
# ['D:\\SOFTWARE\\py\\Python3.9.13\\lib\\site-packages\\keras\\api\\_v2\\keras']
# >>> print(keras.__path__)_
#   File "<stdin>", line 1
#     print(keras.__path__)_
#                          ^
# SyntaxError: invalid syntax
# >>> print(keras.__path__)
# ['D:\\SOFTWARE\\py\\Python3.9.13\\lib\\site-packages\\keras']
# keras.api._v2.keras
from keras.api._v2.keras.regularizers import l2
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from keras.api._v2.keras.models import Sequential, load_model, Model
from keras.api._v2.keras.layers import Input, Conv1D, LSTM, Bidirectional, Flatten, Dropout, Dense, LayerNormalization, MultiHeadAttention
from keras.api._v2.keras.optimizers import Adam, RMSprop
from keras.api._v2.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
from keras.api._v2.keras.losses import MSE, Huber
from keras.api._v2.keras.layers import Layer
from sklearn.model_selection import GridSearchCV
from keras.api._v2.keras import backend as K  # 导入 Keras 后端库
import os
import pandas as pd
import joblib

import xgboost as xgb

warnings.filterwarnings("ignore")  # 过滤掉警告

# if tf.config.list_physical_devices('GPU'):
#     print("GPU 可用")
# else:
#     print("GPU 不可用")

# # 限制 GPU 显存的增长，避免占用所有显存
# gpus = tf.config.list_physical_devices('GPU')
# if gpus:
#     try:
#         # 设置 GPU 允许动态增长显存
#         for gpu in gpus:
#             tf.config.experimental.set_memory_growth(gpu, True)
#         # tf.config.set_visible_devices(gpus[0], 'GPU') # 只使用第一个 GPU
#     except RuntimeError as e:
#         print(e)


# 读取 Excel 文件

script_dir = os.path.dirname(os.path.abspath(__file__))

parent_dir = os.path.dirname(script_dir)

file_path = os.path.join(parent_dir, 'Data', 'tn_sample.csv')

# file_path = "D:\\User\\wushui\\pro_-git_-tjq\\Data\\tn_sample.csv"
data = pd.read_csv(file_path,encoding='ANSI')

data.columns = ['samplingtime','进水流量', '1#生物池出口硝态氮', '1#生物池出水氨氮','1#生物池污泥浓度',
                '2#生物池进口硝态氮', '2#生物池出水氨氮','2#生物池污泥浓度','出水总氮' ]


# 检查数据列名称
print("Available columns in data:", data.columns)

# --- 数据按时间排序 ---
# 将'samplingtime'转换为datetime格式
# data['samplingtime'] = pd.to_datetime(data['samplingtime'], format="%Y/%m/%d %H:%M")//tn_sample_converted.csv

data['samplingtime'] = pd.to_datetime(data['samplingtime'], format="%d/%m/%Y %H:%M:%S")#//tn_sample.csv
data = data.sort_values(by='samplingtime').reset_index(drop=True)  # 根据'调整后的时间'排序
# data['samplingtime'] = pd.to_datetime(data['samplingtime'])


data = data[(data['出水总氮'] >= 1) & (data['出水总氮'] <= 16)].reset_index(drop=True)
# 创建新的特征列 '整合氨氮'，为 '2#生物池出水氨氮' 和 '1#生物池出水氨氮' 的加和值
data['整合氨氮'] = data['2#生物池出水氨氮'] + data['1#生物池出水氨氮']
data['整合污泥浓度'] = data['2#生物池污泥浓度'] + data['1#生物池污泥浓度']
data['生物池进口硝态氮'] = data['2#生物池进口硝态氮'] + data['1#生物池出口硝态氮']


data['整合氨氮差值'] = data['整合氨氮'] - data['整合氨氮'].shift(1)
data['整合污泥浓度差值'] = data['整合污泥浓度'] - data['整合污泥浓度'].shift(1)
data['生物池进口硝态氮差值'] = data['生物池进口硝态氮'] - data['生物池进口硝态氮'].shift(1)

# # 删除首行NaN值
# data = data.dropna().reset_index(drop=True)

# data['出水总氮差值'] = data['出水总氮'] - data['出水总氮'].shift(1)

# --- Step 1: 数据清洁 - 根据整点参考值去除异常值 ---
specified_columns = ['2#生物池进口硝态氮', '2#生物池出水氨氮','1#生物池污泥浓度', '整合污泥浓度','生物池进口硝态氮', '1#生物池出水氨氮','进水流量','2#生物池污泥浓度', '出水总氮','1#生物池出口硝态氮', 
                     '整合氨氮','整合氨氮差值','整合污泥浓度差值','生物池进口硝态氮差值']  # 包括目标列在内

# 使用整点参考值来检测异常值
# --- Step 2: 数据平滑 ---
window_size = 4 # 移动平均窗口大小
alpha = 0.3  # 指数加权移动平均的平滑因子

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
    if data[column].isnull().all():
        raise ValueError(f"列 {column} 为空或包含全部 NaN 值。")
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



# 使用移动平均
for column in specified_columns:
    if column in data.columns:
        data[column] = data[column].rolling(window=window_size, min_periods=1, center=True).mean()

 



# --- Step 4: 数据归一化 - 使用 StandardScaler 进行归一化 ---
scaler_x = StandardScaler()
scaler_y = StandardScaler()



input_columns =['2#生物池进口硝态氮', '2#生物池出水氨氮','1#生物池污泥浓度', '整合污泥浓度','生物池进口硝态氮', '1#生物池出水氨氮','进水流量','2#生物池污泥浓度','1#生物池出口硝态氮', 
                     '整合氨氮','整合氨氮差值','整合污泥浓度差值','生物池进口硝态氮差值']  
output_column = '出水总氮'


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



input_data1 = data[input_columns].values
output_data1 = data[output_column].values
nitrogen_data = data['出水总氮'].values  # 保存真实的出水总氮值

# 删除 NaN 数据行，确保没有缺失值
non_nan_indices = ~np.isnan(output_data1).flatten()
input_data1 = input_data1[non_nan_indices]
output_data1 = output_data1[non_nan_indices]
nitrogen_data = nitrogen_data[non_nan_indices]





num_steps = 6
new_input_data = []
new_output_data = []
new_time_series = []  # 新增时间序列列表
new_nitrogen = []  # 用于保存每组的出水总氮值
new_differ= []
for i in range(0, len(input_data1) - num_steps + 1, num_steps):
    avg_input = np.mean(input_data1[i:i + num_steps], axis=0)
    avg_output = np.mean(output_data1[i:i + num_steps], axis=0)
    # 选择每组的第一个出水总氮值作为该组的出水总氮
    last_nitrogen = nitrogen_data[i]
    new_input_data.append(avg_input)
    new_output_data.append(avg_output)
    # 更新时间序列，假设每个步长为10分钟
    new_time = data['samplingtime'].iloc[i] 
    # + pd.Timedelta(minutes=0 * num_steps)
    new_time_series.append(new_time)
    new_nitrogen.append(last_nitrogen)



new_output_data = pd.DataFrame(new_output_data, columns=['出水总氮'])
new_differ = new_output_data['出水总氮'] - new_output_data['出水总氮'].shift(1)
new_output_data = new_differ

input_data1 = np.array(new_input_data)
output_data1 = np.array(new_output_data)
new_nitrogen = np.array(new_nitrogen).reshape(-1, 1)
new_time_series = np.array(new_time_series)  # 转换为 NumPy 数组

# --- Step 6: 导出数据到 Excel 文件 ---
# 将转换后的数据导出为 Excel 文件
processed_df = pd.DataFrame(data=input_data1, columns=input_columns)
processed_df['差值'] = output_data1
processed_df['出水总氮'] = new_nitrogen  # 添加真实的出水总氮值
processed_df['Time'] = new_time_series  # 添加更新后的时间序列
# 导出为 Excel 文件
processed_df.to_excel("processed_data.xlsx", index=False)
# 更新变量以供后续使用
input_data1 = processed_df[input_columns].values
output_data1 = processed_df['差值'].values
nitrogen_data = processed_df['出水总氮'].values
time_data = processed_df['Time'].values  # 获取更新后的时间序列


# 将 '出水总氮' 向前偏移一行
nitrogen_data = pd.Series(nitrogen_data)
nitrogen_data_shifted = nitrogen_data.shift(-1)  # 将 '出水总氮差值' 列向上移动一行
nitrogen_data1_shifted = nitrogen_data_shifted.values

# 将 '出水总氮差值' 向前偏移一行
output_series = pd.Series(output_data1)
output_series_shifted = output_series.shift(-1)  # 将 '出水总氮差值' 列向上移动一行
output_data1_shifted = output_series_shifted.values

# 删除因偏移操作导致的最后一行 NaN
valid_shift_indices = ~np.isnan(output_data1_shifted)
input_data1 = input_data1[valid_shift_indices]
output_data1_shifted = output_data1_shifted[valid_shift_indices]
nitrogen_data = nitrogen_data1_shifted[valid_shift_indices]
time_data_shifted = time_data[valid_shift_indices]


# 归一化输入和输出数据
scaler_x.fit(input_data1)
scaler_y.fit(output_data1_shifted.reshape(-1, 1))

input_data1 = scaler_x.transform(input_data1)
output_data1 = scaler_y.transform(output_data1_shifted.reshape(-1, 1))


# 定义时间步长
time_steps = 2
x_data, y_data, y_nitrogen, y_time = [], [], [], []

for i in range(len(input_data1) - time_steps):
    x_data.append(input_data1[i:(i + time_steps)])  
    y_data.append(output_data1[i + time_steps])
    y_nitrogen.append(nitrogen_data[i + time_steps - 1])  # 对应的出水总氮值
    y_time.append(time_data_shifted[i + time_steps])

# 转换为 NumPy 数组
x_data = np.array(x_data)
y_data = np.array(y_data)
y_nitrogen = np.array(y_nitrogen).reshape(-1, 1)
y_time = np.array(y_time)


# 删除包含 NaN 的行（如果有）
valid_indices = ~np.isnan(y_data).flatten()  # Remove rows where the output has NaN
x_data = x_data[valid_indices]
y_data = y_data[valid_indices]
y_nitrogen = y_nitrogen[valid_indices]
y_time = y_time[valid_indices]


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

ratio = 0.75
train_number = int(ratio * len(x_data))

xTrain = x_data[:train_number]
yTrain = y_data[:train_number]
xTest = x_data[train_number:]
yTest = y_data[train_number:]
y_nitrogen_test = y_nitrogen[train_number:]  # 测试集的出水总氮值
y_time_test = y_time[train_number:]  # 测试集的时间序列


# 删除包含 NaN 的行（如果有）
valid_indices = ~np.isnan(yTest).flatten()  # 获取没有 NaN 的行的索引
xTest = xTest[valid_indices]
yTest = yTest[valid_indices]
y_nitrogen_test = y_nitrogen_test[valid_indices]
y_time_test = y_time_test[valid_indices]

yTrain = yTrain.reshape(-1, 1)
yTest = yTest.reshape(-1, 1)

y_nitrogen_test = y_nitrogen_test.reshape(-1, 1)
y_time_test = y_time_test.reshape(-1, 1)

def xgb_model(train_data, train_labels, test_data):
    model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, max_depth=6,learning_rate=0.1)
    model.fit(train_data, train_labels)
    yhat = model.predict(test_data)
    return yhat
def attention_3d_block(inputs):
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


model_path = os.path.join(parent_dir, 'Model', 'YL_Differ_model.h5')
scaler_path = os.path.join(parent_dir, 'Model', 'YL_Differ_scalers.npz')

predictions_output_path = os.path.join(parent_dir, 'Data' ,'model_predictions_combined.xlsx')

# 检查模型是否已经存在
if os.path.exists(model_path) and os.path.exists(scaler_path):
    print("模型和缩放器已存在，正在加载它们...")
    
    # 加载模型
    model = load_model(model_path, custom_objects={'FeatureScaler': FeatureScaler, 'custom_huber_with_penalty': custom_huber_with_penalty})
    scaler_x_path = os.path.join(parent_dir, 'Model', 'scaler_x.pkl')
    scaler_y_path = os.path.join(parent_dir, 'Model', 'scaler_y.pkl')

    # 加载缩放器
    scalers = np.load(scaler_path)
    joblib.dump(scaler_x, scaler_x_path)
    joblib.dump(scaler_y, scaler_y_path)
    
    # 进行预测
    y_train_lstm = model.predict(xTrain)
    y_test_lstm = model.predict(xTest)
    
    # 使用XGBoost进一步增强预测
    y_train_lstm = y_train_lstm.flatten()
    y_test_lstm = y_test_lstm.flatten()
   
    xgb_train_preds = xgb_model(xTrain.reshape(xTrain.shape[0], -1), y_train_lstm, xTest.reshape(xTest.shape[0], -1))
    
    # 反归一
    y_test_lstm = scaler_y.inverse_transform(y_test_lstm.reshape(-1, 1)).flatten()
    xgb_train_preds = scaler_y.inverse_transform(xgb_train_preds.reshape(-1, 1)).flatten()
    yTest = scaler_y.inverse_transform(yTest.reshape(-1, 1)).flatten()
    y_nitrogen_test = y_nitrogen_test.flatten()  # 保持原始出水总氮值
    
    # 计算 yTest_pre
    yTest_pre = y_nitrogen_test + xgb_train_preds  # 预测的出水总氮值
    yTest_real = y_nitrogen_test +yTest # 真实的出水总氮值
    print("First 5 real values of 出水总氮:", y_nitrogen_test[:5])
    print("First 5 predicted values of 出水总氮:", xgb_train_preds[:5])
    print("First 5 predicted values of 出水总氮:", yTest[:5])
    # 计算误差
    MAPE = mean_absolute_percentage_error(yTest_real, yTest_pre)
    rmse = np.sqrt(mean_squared_error(yTest_real, yTest_pre))
    r2 = r2_score(yTest_real, yTest_pre)
    
    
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
    # 保存预测结果
    df_test = pd.DataFrame({
        'Time': y_time_test.flatten(),
        'TN_Rel': yTest_real,
        'TN_PRE': yTest_pre
    })
    
    # df_combined = pd.concat([df_train, df_test], ignore_index=True)
    df_test.to_excel(predictions_output_path, sheet_name='Predictions', index=False)
    
    print(f"预测结果已加载并保存到 {predictions_output_path}")

    # 只保存 df_test 的最后一行
    df_test_last = df_test[['TN_PRE']].tail(1)
    Last_predictions_output_path = os.path.join(parent_dir, 'Data' ,'Last_model_predictions_combined.xlsx')

    df_test_last.to_excel(Last_predictions_output_path, sheet_name='Predictions', index=False)

    print("仅最后一行数据已保存到 'Last_model_predictions_combined.xlsx'")
    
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
        epochs=800, 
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
    print("First 5 predicted values of 出水总氮:", y_test_lstm[:5])
    # 将LSTM的输出作为特征输入到XGBoost中
    xgb_train_preds = xgb_model(xTrain.reshape(xTrain.shape[0], -1), y_train_lstm, xTest.reshape(xTest.shape[0], -1))

    # 反归一化
    y_test_lstm = scaler_y.inverse_transform(y_test_lstm.reshape(-1, 1)).flatten()
    xgb_train_preds = scaler_y.inverse_transform(xgb_train_preds.reshape(-1, 1)).flatten()
    yTest = scaler_y.inverse_transform(yTest.reshape(-1, 1)).flatten()
    y_nitrogen_test = y_nitrogen_test.flatten()  # 保持原始出水总氮值

    # 计算 yTest_pre
  
    yTest_pre = y_nitrogen_test + xgb_train_preds  # 预测的出水总氮值
    yTest_real = y_nitrogen_test + yTest  # 真实的出水总氮值
    print("First 5 real values of 出水总氮:", y_nitrogen_test[:5])
    print("First 5 predicted values of 出水总氮:", xgb_train_preds[:5])
    print("First 5 predicted values of 出水总氮:", yTest[:5])
    # 计算误差
    MAPE = mean_absolute_percentage_error(yTest_real, yTest_pre)
    rmse = np.sqrt(mean_squared_error(yTest_real, yTest_pre))
    r2 = r2_score(yTest_real, yTest_pre)

    # 打印误差
    print(f'Test MAPE: {MAPE:.4f}, Test RMSE: {rmse:.4f}, Test R²: {r2:.4f}')

    # 可视化预测结果
    plt.figure(figsize=(10, 6))
    plt.plot(yTest_real,  '-o', label='True')
    plt.plot(yTest_pre, '-*', label='Predicted')
    plt.xlabel('样本')
    plt.ylabel('出水总氮')
    plt.title(f'LSTM + XGBoost 混合模型 预测准确率: {100 - MAPE * 100:.2f}%')
    plt.legend()
    plt.show()


    # 保存CNN-LSTM模型
    model.save(model_path)

    # 保存归一化参数
    np.savez(scaler_path, scaler_x=scaler_x, scaler_y=scaler_y)

    xgb_model_path = os.path.join(parent_dir, 'Model', 'xgb_model.pkl')
    # 保存XGBoost模型
    joblib.dump(xgb_train_preds, xgb_model_path)


   # 加载并保存预测结果
    # 保存预测结果
    df_test = pd.DataFrame({
        'Time': y_time_test.flatten(),
        'TN_Rel': yTest_real,
        'TN_PRE': yTest_pre
    })

    

    df_test.to_excel('model_predictions_combined.xlsx', sheet_name='Predictions', index=False)
    print(f"模型和缩放器已成功保存到 {model_path} 和 {scaler_path}")
    print(f"预测结果已保存到 'model_predictions_combined.xlsx'")

    # 只保存 df_test 的最后一行
    df_test_last = df_test[['TN_PRE']].tail(1)

    Last_predictions_output_path = os.path.join(parent_dir, 'Data' ,'Last_model_predictions_combined.xlsx')


    df_test_last.to_excel(Last_predictions_output_path, sheet_name='Predictions', index=False)

    print("仅最后一行数据已保存到 'model_predictions_combined.xlsx'")

