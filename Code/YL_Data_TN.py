#-*- coding: UTF-8 -*-
import pandas as pd
import re


# # 读取 Excel 文件
# file_path = "D:\\User\\wushui\\pro_-git_-tjq\\Data\\tn_sample.csv"
# df = pd.read_csv(file_path)
# # df.columns = ['时间'] + list(df.columns[1:])


# df['SamplingTime'] = pd.to_datetime(df['SamplingTime'], format='%m/%d/%Y %H:%M:%S', errors='coerce')

# # 按照 '调整后的时间' 列进行升序排序
# data = df.sort_values(by='SamplingTime').reset_index(drop=True)


# # # 预处理 '时间' 列，将中文的 "上午"/"下午" 替换为英文 "AM"/"PM"
# # df['SamplingTime'] = df['SamplingTime'].apply(lambda x: re.sub(r'上午', 'AM', x))
# # df['SamplingTime'] = df['SamplingTime'].apply(lambda x: re.sub(r'下午', 'PM', x))

# # # 将'时间'列转换为 datetime 格式
# # df['SamplingTime'] = pd.to_datetime(df['SamplingTime'], format="%Y年%m月%d日 %p%I:%M", errors='coerce')

# # # 将时间列向前移动 30 分钟
# # df['调整后的时间'] = df['SamplingTime'] - pd.Timedelta(minutes=30)

# # 查看调整后的数据
# data.to_csv('D:\\User\\wushui\\pro_-git_-tjq\\Data\\sorted_data.csv', index=False, encoding='utf-8')



################水土支管数据合并####################
# import pandas as pd


file1 = pd.read_excel('D:\\User\\wushui\\pro_-git_-tjq\\Data\\js_sample_st.xlsx')
file2 = pd.read_excel('D:\\User\\wushui\\pro_-git_-tjq\\Data\\last_merged_file.xlsx')

# file1['samplingtime'] = pd.to_datetime(file1['samplingtime']) - pd.Timedelta(hours=0.5)


merged_data = pd.merge(file1, file2, on='samplingtime', how='inner')

merged_data.to_excel('D:\\User\\wushui\\pro_-git_-tjq\\Data\\last_merged_file.xlsx', index=False)

###############水土预测数据合并####################
# import pandas as pd


# file1 = pd.read_excel('D:\\User\\wushui\\pro_-git_-tjq\\Data\\js_sample_st.xlsx')
# file2 = pd.read_excel('D:\\User\\wushui\\pro_-git_-tjq\\Data\\model_predictions_combined.xlsx')
# file3 = pd.read_excel('D:\\User\\wushui\\pro_-git_-tjq\\Data\\merged_file.xlsx')

# file1['samplingtime'] = pd.to_datetime(file1['samplingtime']) - pd.Timedelta(hours=0.5)

# # 第一次合并 file1 和 file2
# merged_data_1 = pd.merge(file1, file2, on='samplingtime', how='inner')

# # 第二次合并 merged_data_1 和 file3
# merged_data = pd.merge(merged_data_1, file3, on='samplingtime', how='inner')

# merged_data.to_excel('D:\\User\\wushui\\pro_-git_-tjq\\Data\\ST\\Pre_merged_file.xlsx', index=False)