# -*- coding: utf-8 -*-
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
import re



def YLWushui_TN():
    
  
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    parent_dir = os.path.dirname(script_dir)
   
    model_path = os.path.join(parent_dir, 'Model', 'net_model4_500.h5')
    scaler_path = os.path.join(parent_dir, 'Model', 'scalers_500.npz')

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("Model or scaler not found. Please ensure the model and scalers are saved at the specified paths.")

  
    model = load_model(model_path, compile=False)
    scalers = np.load(scaler_path, allow_pickle=True)
    scaler_x = scalers['scaler_x'].item()
    scaler_y = scalers['scaler_y'].item()

    file_path = "D:\\User\\wushui\\pro_-git_-tjq\\Data\\contro\\tn_sample.csv"
    # file_path = os.path.join(script_dir, 'Data', 'YL_TN.csv')
    data = pd.read_csv(file_path,encoding='ANSI')
    data.columns = [ 'TIME_ADJ','FLOW', 'V1OUTNO', 'V1OUTNH','V1MLSS',
                'V2INNO', 'V2OUTNH','V2MLSS','TN']
    # 如果 'TIME_ADJ' 还不是日期时间类型，则将其转换
    data['TIME_ADJ'] = pd.to_datetime(data['TIME_ADJ'], errors='coerce')
    # data.columns = ['VDATE'] + list(data.columns[1:])


    
    # data['VDATE'] = data['VDATE'].apply(lambda x: re.sub(r'上午', 'AM', str(x)) if isinstance(x, str) else str(x))
    # data['VDATE'] = data['VDATE'].apply(lambda x: re.sub(r'下午', 'PM', str(x)) if isinstance(x, str) else str(x))

    
    # data['VDATE'] = pd.to_datetime(data['VDATE'],  format="%Y年%m月%d日 %p%I:%M", errors='coerce')

   
    # data['TIME_ADJ'] = data['VDATE'] - pd.Timedelta(minutes=30)

    # data['TIME_ADJ'] = pd.to_datetime(data['TIME_ADJ'])  
    # data = data.sort_values(by='TIME_ADJ').reset_index(drop=True) 

    data['NH'] = data['V2OUTNH'] + data['V1OUTNH']

    specified_columns = ['V2INNO', 'V2OUTNH', 'V1MLSS', 'V1OUTNH', 
                        'FLOW', 'V2MLSS', 'V1OUTNO', 'NH']
    hourly_data = data[data['TIME_ADJ'].dt.minute == 0]


    data = data.reset_index(drop=True)  # 确保索引从0开始且连续
    data['group'] = data.index // 6

    # 遍历每个组
    for group_id, group in data.groupby('group'):
        # 找到该组中的整点数据
        hourly_data = group[group['TIME_ADJ'].dt.minute == 0]
        
        if hourly_data.empty:
            # 如果该组中没有整点数据，跳过处理
            continue
        
        # 对于每个指定的列，进行异常值检测
        for column in specified_columns:
            if column in data.columns and np.issubdtype(data[column].dtype, np.number):
                # 计算该组整点数据的均值和标准差
                mean = hourly_data[column].mean()
                std = hourly_data[column].std()
                lower_bound = mean - 3 * std
                upper_bound = mean + 3 * std
                
                # 定义该组的时间范围
                # 假设整点数据的时间为当前小时的开始，范围为当前小时到下一小时
                for _, row in hourly_data.iterrows():
                    current_hour = row['TIME_ADJ']
                    mask = (
                        (data['TIME_ADJ'] > current_hour) & 
                        (data['TIME_ADJ'] <= current_hour + pd.Timedelta(hours=1)) &
                        (data['group'] == group_id)  # 确保只在当前组内操作
                    )
                    # 将超出上下限的值替换为 NaN
                    data.loc[
                        mask & ((data[column] < lower_bound) | (data[column] > upper_bound)), 
                        column
                    ] = np.nan
   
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
            if consecutive_empty >= empty_count:
                indices_to_drop.extend(range(len(data) - consecutive_empty, len(data)))
            data.drop(index=indices_to_drop, inplace=True)
            data.reset_index(drop=True, inplace=True)


    for column in specified_columns:
        if column in data.columns:
            data[column] = data[column].interpolate(method='linear')
            data[column] = data[column].fillna(data[column].mean()) 

   
    data['NH_diff'] = data['NH'].diff().fillna(0)
    specified_columns.append('NH_diff')  

  

  
    input_columns = ['V2INNO', 'V2OUTNH', 'V1MLSS', 
                    'V1OUTNH', 'FLOW', 'V2MLSS', 
                    'V1OUTNO', 'NH','NH_diff']  
    


    weights = {
                'V2INNO': 1.2 ,
                'V2OUTNH': 0.3,
                'FLOW': 0.1 ,
                'V2MLSS': 0.1 ,
                'V1MLSS': 0.1 ,
                'V1OUTNH':  0.3,
                'V1OUTNO': 1.2,
                'NH': 0.3,
                'NH_diff': 1.5
                }
            
  
  
    data['TN_PRE'] = np.nan

    input_data = data[input_columns].values 
    
    scaler_x.fit(input_data)

    input_data1 = scaler_x.transform(input_data)

  
    for column, weight in weights.items():
        column_index = input_columns.index(column)
        input_data1[:, column_index] *= weight


    num_steps = 6
    new_input_data = []
    new_time_series = []

    for i in range(0, len(input_data1) - num_steps, num_steps):
        avg_input = np.mean(input_data1[i:i + num_steps], axis=0)
        new_time_series.append(data['TIME_ADJ'].iloc[i] + pd.Timedelta(minutes=15 * num_steps))
        new_input_data.append(avg_input)


    
    time_steps = 1  
    x_data = []
    for i in range(len(new_input_data) - time_steps + 1):
        x_data.append(new_input_data[i:(i + time_steps)])

    x_data = np.array(x_data)


    
    predictions = []


    predicted_normalized = model.predict(x_data)
    predicted_value = scaler_y.inverse_transform(predicted_normalized.reshape(-1, 1)).flatten()
    predictions.extend(predicted_value) 

  
    predictions = np.array(predictions)



    prediction_df = pd.DataFrame(predictions, columns=['TN_PRE'])

    output_path = os.path.join(parent_dir, 'Data', 'YL_TN_Pre.csv')
    prediction_df.to_csv(output_path, index=False)
    return
if __name__ == "__main__":
    YLWushui_TN()