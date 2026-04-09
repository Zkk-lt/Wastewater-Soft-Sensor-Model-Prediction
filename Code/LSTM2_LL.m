clear;clc;close all;

%% 加载总数据
data = readtable('Data/data1202_processed.csv');  

input = data(1:end,2:end);
output = data(1:end,1);

%阈值控制
JS_TN_MIN = 8.0;
JS_TN_MAX = 70.0;
JS_NH4_MIN = 2.0;
JS_NH4_MAX = 40.0;
CS_TN_MIN = 1.0;
CS_TN_MAX = 15.0;

rowsToDelete1 = data.JS_TN > JS_TN_MAX | data.JS_TN < JS_TN_MIN;
data(rowsToDelete1,:)=[];

rowsToDelete2 = data.JS_NH4 > JS_NH4_MAX | data.JS_NH4 < JS_NH4_MIN;
data(rowsToDelete2,:)=[];

rowsToDelete3 = data.CS_TN > CS_TN_MAX | data.CS_TN < CS_TN_MIN;
data(rowsToDelete3,:)=[];

%3σ原则进行数据处理，mean均值，std标准差
threshold = 3;
for col=1:size(data,2)%生成1到size的行向量
    zScores = (data{:,col} - mean(data{:,col})) / std(data{:,col});
    outliers = abs(zScores) > threshold;
    data(outliers,:) = [];
end
filename = './Data/data1202_processed.csv';
writetable(data, filename);
%% 加载数据
clear all;
clc;
data = readtable('Data/data1202_processed.csv'); 
% MAX_value = [999,999,999,999,999,999];
% MIN_value = [-999,-999,-999,-999,-999,-999];
% for col = 1:size(data,2)
%     MAX_value(col) = max(data(:,col));
%     MIN_value(col) = min(data(:,col));
% end
    Psx.name = 'mapminmax';
    Psx.xrows = 5;
    Psx.xmax = [43.097000000000000;38.441000000000000;3.653550000000000e+03;14.895000000000000;3.478860000000000e+03];
    Psx.xmin = [8.005000000000000;2;1.459120000000000e+03;6.244000000000000;1.203540000000000e+03];
    Psx.xrange = [35.092000000000000;36.441000000000000;2.194430000000000e+03;8.651000000000000;2.275320000000000e+03];
    Psx.yrows = 5;
    Psx.ymax = 1;
    Psx.ymin = -1;
    Psx.yrange = 2;
    Psx.gain = [0.056993046848285;0.054883235915590;9.113984041413942e-04;0.231187145994683;8.789972399486665e-04];
    Psx.xoffset = [8.005000000000000;2;1.459120000000000e+03;6.244000000000000;1.203540000000000e+03];
    Psx.no_change = 0;
    
    Psy.name = 'mapminmax';
    Psy.xrows =1;
    Psy.xmax =1.6910;
    Psy.xmin = 0.2300;
    Psy.xrange = 1.4610;
    Psy.yrows = 1;
    Psy.ymax = 1;
    Psy.ymin = -1;
    Psy.yrange = 2;
    Psy.gain = 1.3689;
    Psy.xoffset = 0.2300;
    Psy.no_change = 0;
%% 归一化
% for col = 1:size(data,2)
%     for row = 1:size(data,1)
%         data(row,col) = (data(row,col)-MIN_value(col))/(MAX_value(col)-MIN_value(col));
%     end
% end
% input = data(1:end,2:end);
% output = data(1:end,1);
%向量化实现最大最小归一化
input_data1 = table2array(data(:, 2:6))';
output_data1 = table2array(data(1:end, 1))';
input_data1_scaled  = mapminmax('apply',input_data1,Psx);
output_data1_scaled = mapminmax('apply',output_data1,Psy);
%% 提取训练和测试数据
ratio = 0.7;
train_number = floor(ratio * size(data, 1));
test_number = size(data, 1) - train_number;

xTrain = input_data1_scaled(:,1:train_number);
yTrain = output_data1_scaled(:,1:train_number);
xTest = input_data1_scaled( :,train_number+1:end);
yTest = output_data1_scaled( :,train_number+1:end);

%% 构建 LSTM 网络并训练
bestNet = [];  % 初始化变量
model_path = 'Model/best_lstm_net.mat';

% 检查模型文件是否存在
if exist(model_path, 'file')
    load(model_path, 'bestNet');
    disp('加载已训练的模型');
else
    disp('未找到已训练的模型，开始训练新的模型...');

numFeatures = size(input_data1, 1);       % 输入特征的维度
numResponses = 1;                   % 输出响应维度
numHiddenUnits = 20;                % LSTM 网路包含的隐藏单元数目：20、60
miniBatchSize = 64;                 % 批量大小的下限，过大->欠拟合

layers = [sequenceInputLayer(numFeatures)
          dropoutLayer(0.4)         % 防止过拟合
          lstmLayer(numHiddenUnits)
          fullyConnectedLayer(10)
          dropoutLayer(0.4)
          fullyConnectedLayer(numResponses)
          regressionLayer];

options = trainingOptions('adam', ...
                          'ExecutionEnvironment', 'cpu', ...
                          'MaxEpochs', 10, ...
                          'MiniBatchSize', miniBatchSize, ...
                          'GradientThreshold', 1, ...%梯度阈值
                          'InitialLearnRate', 0.005, ...
                          'LearnRateSchedule', 'piecewise', ...
                          'LearnRateDropPeriod', 250, ...
                          'LearnRateDropFactor', 0.2, ...
                          'Shuffle','never', ...
                          'Verbose', false, ...
                          'Plots', 'training-progress');
                          
bestNet = trainNetwork(xTrain, yTrain, layers, options);    % 训练
    % 保存训练好的最佳模型
    save('Model/best_lstm_net.mat', 'bestNet');
    disp('保存训练好的模型到文件,Model/best_lstm_net.mat');
end
%% 训练集拟合效果
load('Model/best_lstm_net.mat');
yTrain_pre = predict(bestNet, xTrain, 'MiniBatchSize', 64, 'SequenceLength', 'longest');
%yTrain_pre = sim(net,xTrain);
% 反归一化
yTrain_pre = mapminmax('reverse',yTrain_pre,Psy)';
yTrain = mapminmax('reverse',yTrain,Psy)';

%% 比较训练集上拟合效果

% 差值
err_train = yTrain_pre - yTrain;
MAPE1 = mean(abs(err_train./yTrain));
disp(['训练集拟合准确率为：',num2str(100-MAPE1*100),'%'])
% 均方误差
rmse_train = rms(err_train);
line_acc = 0.002 * ones(1, train_number);

%% 画图
figure('Position', [10, 10, 900, 400]);
subplot(1, 2, 1);
plot(yTrain, '-o');
hold on
plot(yTrain_pre, '-*');
hold off
xlabel('序号');
ylabel('下浮率');
title('LSTM训练集拟合效果');
xlim([1, train_number]);

subplot(1, 2, 2);
stem(err_train);
hold on
plot(line_acc, 'b');
plot(-line_acc, 'b');
hold off
xlim([1, train_number]);
xlabel('序号');
ylabel('下浮率差值');
title(sprintf('LSTM训练集误差(rsme = %.4f)', rmse_train));

%% 测试集预测效果
yTest_pre = predict(bestNet, xTest, 'MiniBatchSize', 64, 'SequenceLength', 'longest');
% 反归一化
yTest_pre = mapminmax('reverse', yTest_pre, Psy)';
yTest =mapminmax('reverse',yTest, Psy)';

% 差值
err_test = yTest_pre - yTest;
MAPE2 = mean(abs(err_test./yTest));
disp(['测试集预测准确率为：',num2str(100-MAPE2*100),'%'])
% 均方误差
rmse_test = rms(err_test);
line_acc = 0.002 * ones(1, test_number);
%% 画图
figure('Position', [10, 10, 900, 400]);
subplot(1, 2, 1);
plot(yTest, '-o');
xlabel('序号');
ylabel('下浮率');
title('LSTM测试集拟合效果');
hold on
plot(yTest_pre, '-*');
hold off
xlim([1, test_number]);

subplot(1, 2, 2);
stem(err_test);
xlabel('序号');
ylabel('下浮率差值');
title(sprintf('LSTM测试集误差(rsme = %.4f)', rmse_test));
hold on
plot(line_acc, 'b');
plot(-line_acc, 'b');
hold off
xlim([1, test_number]);


