# -*- coding: utf-8 -*- 
# 导入必要的库
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import warnings
warnings.filterwarnings("ignore")  # 过滤掉警告

# 图片显示中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False  # 支持中文和负号显示

# 1. 读取 Excel 文件
file_path = "D:\\User\\wushui\\pro_-git_-tjq\\Data\\YL_data_test_adjusted.xlsx"
data = pd.read_excel(file_path)

# 2. 删除含有缺失值的行
# 删除包含 NaN 值的行，以便后续的聚类分析不会遇到错误
data = data.dropna(subset=['2#生物池进口硝态氮', '2#生物池出水氨氮', '1#生物池污泥浓度', '1#生物池出水氨氮', '进水流量', '2#生物池污泥浓度', '1#生物池出口硝态氮','出水总氮'])

# 3. 标准化数据
features = ['2#生物池进口硝态氮', '2#生物池出水氨氮', '1#生物池污泥浓度', '1#生物池出水氨氮', '进水流量', '2#生物池污泥浓度', '1#生物池出口硝态氮','出水总氮']
scaler = StandardScaler()
data[features] = scaler.fit_transform(data[features])

# 4. 使用肘部法选择最佳簇数
inertia = []
K = range(1, 10)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(data[features])
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 6))
plt.plot(K, inertia, 'bx-')
plt.xlabel('簇的数量')
plt.ylabel('簇内误差平方和 (Inertia)')
plt.title('肘部法用于确定最佳簇的数量')
plt.show()

# 5. 使用K-means算法进行聚类（假设选择的最佳簇数为5）
kmeans = KMeans(n_clusters=5, random_state=42)
data['工况类别'] = kmeans.fit_predict(data[features])

# 6. 反归一化数据并导出所有数据
# 使用反归一化恢复原始特征尺度
data[features] = scaler.inverse_transform(data[features])

# # 7. 将所有数据导出到一个 Excel 表格中
# data.to_excel("D:\\User\\污水\\pro_-git_-tjq\\Data\\reversed_clusters_combined.xlsx", index=False)
# print("反归一化后的所有数据已成功导出到文件: reversed_clusters_combined.xlsx")

# 8. 可视化（使用PCA进行降维后可视化）
from sklearn.decomposition import PCA
# 将多维特征降维到3维，以便可视化
pca = PCA(n_components=3)
reduced_data_3d = pca.fit_transform(data[features])

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# 绘制三维散点图
sc = ax.scatter(reduced_data_3d[:, 0], reduced_data_3d[:, 1], reduced_data_3d[:, 2], c=data['工况类别'], cmap='viridis', s=50, alpha=0.7, edgecolors='k')
ax.set_xlabel('主成分 1')
ax.set_ylabel('主成分 2')
ax.set_zlabel('主成分 3')
ax.set_title('K-means 聚类结果（PCA 3D 降维后）')
fig.colorbar(sc, label='工况类别')
plt.show()
