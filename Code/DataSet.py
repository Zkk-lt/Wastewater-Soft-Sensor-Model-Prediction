# # -*- coding: utf-8 -*- 
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# import warnings
# import tensorflow as tf
# import re
# from sklearn.preprocessing import MinMaxScaler
# from tensorflow.keras.models import Sequential, load_model
# from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
# from tensorflow.keras.optimizers import Adam, RMSprop
# from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
# from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
# from tensorflow.keras.losses import MSE,Huber
# import os


# warnings.filterwarnings("ignore")  # 过滤掉警告

# # 读取 Excel 文件
# file_path = "D:\\User\\污水\\pro_-git_-tjq\\Data\\YL_data_test_adjusted.xlsx"
# data = pd.read_excel(file_path)

# # 检查数据列名称
# print("Available columns in data:", data.columns)

# # --- 数据按时间排序 ---
# data['调整后的时间'] = pd.to_datetime(data['调整后的时间'])  # 将'调整后的时间'转换为datetime格式
# data = data.sort_values(by='调整后的时间').reset_index(drop=True)  # 根据'调整后的时间'排序

# # --- Step 1: 数据清洁 - 根据整点参考值去除异常值 ---
# specified_columns = ['2#生物池进口硝态氮', '2#生物池出水氨氮', '出水氨氮', '出水总氮','进水总氮','1#生物池进口硝态氮','1#生物池出口硝态氮']  # 包括目标列在内

# # 提取整点时间的数据作为参考值
# # 使用整点数据进行参考值计算
# hourly_data = data[data['调整后的时间'].dt.minute == 0]  # 仅提取小时整点的数据

# # # 导出小时整点数据到 Excel 文件
# # hourly_data_output_path = 'D:\User\污水\pro_-git_-tjq\Data\hourly_data_processed.xlsx'
# # hourly_data.to_excel(hourly_data_output_path, index=False)

# # 使用整点参考值来检测异常值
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
# cleaned_data_output_path = 'D:\\User\\污水\\pro_-git_-tjq\\Data\\cleaned_data.xlsx'
# data.to_excel(cleaned_data_output_path, index=False)

# # # 导出处理后的数据到 Excel 文件
# # processed_data_output_path = 'D:\User\污水\pro_-git_-tjq\Data\YL_data_processed.xlsx'
# # data.to_excel(processed_data_output_path, index=False)

# # --- Step 2: 填充缺失值 ---
# # 使用插值方法填充缺失值，并用列均值对仍有的 NaN 进行填充
# for column in specified_columns:
#     if column in data.columns:
#         data[column].interpolate(method='linear', inplace=True)
#         data[column].fillna(data[column].mean(), inplace=True)



# # --- Step 4: 数据归一化 - 使用 MinMaxScaler 进行归一化 ---
# scaler_x = MinMaxScaler(feature_range=(-1, 1))
# scaler_y = MinMaxScaler(feature_range=(-1, 1))

# # 指定输入特征列和输出目标列
# input_columns = ['2#生物池进口硝态氮', '2#生物池出水氨氮', '出水氨氮','进水总氮','1#生物池进口硝态氮','1#生物池出口硝态氮']  # 输入特征列
# output_column = '出水总氮'  # 输出目标列


# # 添加权重以表达对输出的影响因子
# weights = {
#     '2#生物池进口硝态氮': 0.4,
#     '2#生物池出水氨氮': 0.35,
#     '出水氨氮': 0.45,
#     '进水总氮': 0.2,
#     '1#生物池进口硝态氮': 0.25,
#     '1#生物池出口硝态氮': 0.35

# }


# input_data1 = data[input_columns].values
# output_data1 = data[output_column].values

# # 删除 NaN 数据行，确保没有缺失值
# non_nan_indices = ~np.isnan(output_data1).flatten()
# input_data1 = input_data1[non_nan_indices]
# output_data1 = output_data1[non_nan_indices]

# # 归一化输入和输出数据
# scaler_x.fit(input_data1)
# scaler_y.fit(output_data1.reshape(-1, 1))

# input_data1 = scaler_x.transform(input_data1)
# output_data1 = scaler_y.transform(output_data1.reshape(-1, 1))

# # 为归一化后的输入特征添加权重
# for column, weight in weights.items():
#     column_index = input_columns.index(column)
#     input_data1[:, column_index] = input_data1[:, column_index] * weight

# # --- Step 5: 数据步长转换 ---
# # 以 8 个数据为一组进行平均值计算，形成新的数据集
# num_steps = 8
# new_input_data = []
# new_output_data = []
# new_time_series = []

# for i in range(0, len(input_data1) - num_steps + 1, num_steps):
#     avg_input = np.mean(input_data1[i:i + num_steps], axis=0)
#     avg_output = np.mean(output_data1[i:i + num_steps], axis=0)
#     new_time_series.append(data['调整后的时间'].iloc[i] + pd.Timedelta(minutes=15 * num_steps))
#     new_input_data.append(avg_input)
#     new_output_data.append(avg_output)
   

# new_input_data = np.array(new_input_data)
# new_output_data = np.array(new_output_data)

# # --- Step 6: 导出数据到 Excel 文件 ---
# # 将转换后的数据导出为 Excel 文件
# output_excel_path = 'D:\\User\\污水\\pro_-git_-tjq\\Data\\final_processed_data.xlsx'
# processed_df = pd.DataFrame(data=new_input_data, columns=input_columns)
# processed_df.insert(0, '时间序列', new_time_series)  # 将时间序列放在第一列
# processed_df[output_column] = new_output_data
# processed_df.to_excel(output_excel_path, index=False)


#.csv整理数据
import pandas as pd
import numpy as np


# # 读取数据
# file_path = "your_file.csv"  # 替换为你的文件路径
# df = pd.read_csv(file_path)

# # 将数据根据 TAG_CODE 分组，并将 VAL 值转为列
# pivot_df = df.pivot(index="QCQUISITION_TIME", columns=['YL.tptn.cs_ad','YL.tptn.cs_flow','ab.cc.YLPDZ\AI1_5','ab.ccc.JS_AD',
#                                                        'ab.ccc.JS_COD','ab.ccc.JS_PH','ab.ccc.JSSS','ab.ccc.YLSHCB\AI2_7','ab.clc.AI2_7',
#                                                        'ab.clc.AI2_8','ab.Device1.JS_TN','ab.Device1.JS_TP','ab.swcn.1SWC_XD','ab.swcn.YLSHCB\AI2_1',
#                                                        'ab.swcn.YLSHCB\AI2_2','ab.swcn.YLSHCB\AI2_3','ab.swcn.YLSHCB\AI2_4','ab.swcn.YLSHCB\AI2_5','ab.swcs.AI2_XD',
#                                                        'ab.swcs.YLSHCN\AI2_1','ab.swcs.YLSHCN\AI2_2','ab.swcs.YLSHCN\AI2_3','ab.swcs.YLSHCN\AI2_4','ab.swcs.YLSHCN\AI2_5',
#                                                        'ab.tsb.JS_FLOW','ab.tsb.YLTSBF\AI2_6','ab.tsb.YLTSBF\AI2_9','YL.tptn.cs_ph','YL.tptn.tn','YL.tptn.tp'], values="VAL")

# # 重置列索引，便于保存
# pivot_df.reset_index(inplace=True)

# # 保存结果到新的 CSV 文件
# pivot_df.to_csv("processed_file.csv", index=False)

# print("处理完成，已保存为 processed_file.csv")


# 读取 CSV 文件
file_path = "D:\\User\\wushui\\pro_-git_-tjq\\Data\\contro\\yuelai_history241021-241220.csv"
df = pd.read_csv(file_path)

# 使用 pivot 将 TAG_CODE 的值作为列，QCQUISITION_TIME 作为行，VAL 作为值
pivot_df = df.pivot(index="QCQUISITION_TIME", columns="TAG_CODE", values="VAL")

# 重置索引，方便保存结果
pivot_df.reset_index(inplace=True)

# 保存结果到新文件
pivot_df.to_csv("yuelai_history241021-241220_output_file.csv", index=False)

print("处理完成，数据已保存为 output_file.csv")