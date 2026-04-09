
clear; clc; close all;

%% 加载总数据
data = readtable('Data/data1202_processed.csv');  

% 提取输入和输出数据
input_features = data{:, 2:end}; % 注意：使用 {} 提取表格中的数值
output_target = data{:, 1};

% 阈值控制
JS_TN_MIN = 8.0;
JS_TN_MAX = 70.0;
JS_NH4_MIN = 2.0;
JS_NH4_MAX = 40.0;
CS_TN_MIN = 1.0;
CS_TN_MAX = 15.0;

% 按阈值条件删除数据
rowsToDelete1 = data.JS_TN > JS_TN_MAX | data.JS_TN < JS_TN_MIN;
data(rowsToDelete1, :) = [];

rowsToDelete2 = data.JS_NH4 > JS_NH4_MAX | data.JS_NH4 < JS_NH4_MIN;
data(rowsToDelete2, :) = [];

rowsToDelete3 = data.CS_TN > CS_TN_MAX | data.CS_TN < CS_TN_MIN;
data(rowsToDelete3, :) = [];

% 3σ原则进行数据处理
threshold = 3;
for col = 1:size(data, 2)
    zScores = (data{:, col} - mean(data{:, col})) / std(data{:, col});
    outliers = abs(zScores) > threshold;
    data(outliers, :) = [];
end

% 保存预处理后的数据
filename = './Data/data1202_processed.csv';
writetable(data, filename);

%% 加载数据
clear all;
clc;
data = readtable('Data/data1202_processed.csv');  
data_array = table2array(data);


%% 使用 Z-Score 标准化进行归一化
input_data1 = data_array(:, 2:6)';
output_data1 = data_array(:, 1)';

% 使用 Z-Score 标准化
[input_data1_scaled, mu_input, sigma_input] = zscore(input_data1, 0, 2); % 按行进行 Z-Score 标准化
[output_data1_scaled, mu_output, sigma_output] = zscore(output_data1, 0, 2);



%% 提取训练、验证和测试数据
ratio = 0.7;  % 训练集和验证集与测试集的比例
train_number = floor(ratio * size(data_array, 1));
test_number = size(data_array, 1) - train_number;

% 划分训练集和测试集
xTrain = input_data1_scaled(:, 1:train_number);
yTrain = output_data1_scaled(:, 1:train_number);
xTest = input_data1_scaled(:, train_number+1:end);
yTest = output_data1_scaled(:, train_number+1:end);

% 保存均值和标准差，以便反标准化
normalization_parameters.mu_input = mu_input;
normalization_parameters.sigma_input = sigma_input;
normalization_parameters.mu_output = mu_output;
normalization_parameters.sigma_output = sigma_output;
save('Model/normalization_parameters.mat', 'normalization_parameters');
% 输出划分的信息
disp(['训练集样本数：', num2str(size(xTrain, 2))]);
disp(['测试集样本数：', num2str(size(xTest, 2))]);




%% 改进后的 LSTM 网络构建和训练
bestNet = [];  % 初始化变量
model_path = 'Model/best_lstm_net.mat';

% 检查模型文件是否存在
if exist(model_path, 'file')
    load(model_path, 'bestNet');
    disp('加载已训练的模型');
else
    disp('未找到已训练的模型，开始训练新的模型...');

    numFeatures = size(input_data1, 1);        % 输入特征的维度
    numResponses = 1;                          % 输出响应维度
    numHiddenUnits = 50;                      % 增加隐藏单元数
    miniBatchSize = 32;                        % 尝试不同的批量大小

    % 构建 LSTM 网络层
    layers = [sequenceInputLayer(numFeatures)
              dropoutLayer(0.4)                % 增加dropout率以减少过拟合
              lstmLayer(numHiddenUnits)        % 增加一层LSTM
              fullyConnectedLayer(50)          % 增加全连接层的神经元数量
              dropoutLayer(0.3)                
              fullyConnectedLayer(numResponses)
              regressionLayer];
    % 配置训练选项
    options = trainingOptions('adam', ...
                              'ExecutionEnvironment', 'auto', ... 
                              'MaxEpochs', 1500, ...              % 增加迭代次数
                              'MiniBatchSize', miniBatchSize, ...
                              'GradientThreshold', 1, ...
                              'InitialLearnRate', 0.001, ...     % 降低学习率以更稳定地训练
                              'LearnRateDropPeriod', 300, ...     % 延长学习率下降周期
                              'LearnRateDropFactor', 0.2, ...
                              'Shuffle','every-epoch', ...        
                              'Verbose', false, ...
                              'Plots', 'training-progress'); % 提前停止，增加耐心值到10


    % 训练 LSTM 网络
    bestNet = trainNetwork(xTrain, yTrain, layers, options);

    % 保存训练好的最佳模型
    save('Model/best_lstm_net.mat', 'bestNet');
    disp('保存训练好的模型到文件,Model/best_lstm_net.mat');
end


%% 训练集拟合效果
load('Model\best_lstm_net.mat');
yTrain_pre = predict(bestNet, xTrain, 'MiniBatchSize', 64, 'SequenceLength', 'longest');
%yTrain_pre = sim(net,xTrain);
% 反归一化
yTrain_pre = (yTrain_pre .* normalization_parameters.sigma_output') + normalization_parameters.mu_output';
yTrain_true = (yTrain .* normalization_parameters.sigma_output') + normalization_parameters.mu_output';
%% 比较训练集上拟合效果
% 差值
err_train = yTrain_pre - yTrain_true;
MAPE1 = mean(abs(err_train./yTrain_true));
disp(['训练集拟合准确率为：',num2str(100-MAPE1*100),'%'])
% 均方误差
rmse_train = rms(err_train);
line_acc = 0.002 * ones(1, train_number);
%% 画图
figure('Position', [10, 10, 900, 400]);
subplot(1, 2, 1);
plot(yTrain_true, '-o');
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


%% 使用最佳 LSTM 网络进行预测
yTest_pre = predict(bestNet, xTest, 'MiniBatchSize', 64, 'SequenceLength', 'longest');

% 反归一化
% yTest_pre = mapminmax('reverse', yTest_pre, Psy)';
% yTest_true = mapminmax('reverse', yTest, Psy)';

yTest_pre = (yTest_pre .* normalization_parameters.sigma_output') + normalization_parameters.mu_output';
yTest_true = (yTest .* normalization_parameters.sigma_output') + normalization_parameters.mu_output';

% 差值
err_test = yTest_pre - yTest_true;
MAPE2 = mean(abs(err_test ./ yTest_true));
disp(['测试集预测准确率为：', num2str(100 - MAPE2 * 100), '%'])
% 均方误差
rmse_test = rms(err_test);

%% 画图
figure('Position', [10, 10, 900, 400]);
subplot(1, 2, 1);
plot(yTest_true, '-o');
xlabel('序号');
ylabel('下浮率');
title('LSTM测试集拟合效果');
hold on
plot(yTest_pre, '-*');
hold off
xlim([1, test_number]);

subplot(1, 2, 2);
stem(yTest_true);
xlabel('序号');
ylabel('下浮率差值');
title(sprintf('LSTM测试集误差(rsme = %.4f)', rmse_test));
hold on
plot(line_acc, 'b');
plot(-line_acc, 'b');
hold off
xlim([1, test_number]);

%% 提前停止函数
function stop = earlyStoppingCallback(info, patience)
    % earlyStoppingCallback 实现基于验证损失的早停
    %   info: 当前训练信息结构体
    %   patience: 允许在验证集损失未提升的轮次数

    % 持久变量用于保持验证集的最小损失和未改善的计数器
    persistent bestValLoss
    persistent numEpochsSinceImprovement

    % 初始化持久变量
    if info.Epoch == 1
        bestValLoss = inf;
        numEpochsSinceImprovement = 0;
    end

    % 默认不停止
    stop = false;

    % 检查验证集损失是否有更新
    if ~isempty(info.ValidationLoss) && ~isnan(info.ValidationLoss)
        if info.ValidationLoss < bestValLoss
            bestValLoss = info.ValidationLoss;
            numEpochsSinceImprovement = 0; % 重置计数器
        else
            numEpochsSinceImprovement = numEpochsSinceImprovement + 1;
        end

        % 如果没有改进的轮次数达到设定值，则停止训练
        if numEpochsSinceImprovement >= patience
            stop = true;
            disp(['停止训练，因为验证集上的性能在 ', num2str(patience), ' 次验证中未能改进。']);
        end
    end
end


% % 定义归一化参数结构体 Psx 和 Psy
%     Psx.name = 'mapminmax';
%     Psx.xrows = 5;
%     Psx.xmax = [43.097000000000000;38.441000000000000;3.653550000000000e+03;14.895000000000000;3.478860000000000e+03];
%     Psx.xmin = [8.005000000000000;2;1.459120000000000e+03;6.244000000000000;1.203540000000000e+03];
%     Psx.xrange = [35.092000000000000;36.441000000000000;2.194430000000000e+03;8.651000000000000;2.275320000000000e+03];
%     Psx.yrows = 5;
%     Psx.ymax = 1;
%     Psx.ymin = -1;
%     Psx.yrange = 2;
%     Psx.gain = [0.056993046848285;0.054883235915590;9.113984041413942e-04;0.231187145994683;8.789972399486665e-04];
%     Psx.xoffset = [8.005000000000000;2;1.459120000000000e+03;6.244000000000000;1.203540000000000e+03];
%     Psx.no_change = 0;
%     
%     Psy.name = 'mapminmax';
%     Psy.xrows =1;
%     Psy.xmax =1.6910;
%     Psy.xmin = 0.2300;
%     Psy.xrange = 1.4610;
%     Psy.yrows = 1;
%     Psy.ymax = 1;
%     Psy.ymin = -1;
%     Psy.yrange = 2;
%     Psy.gain = 1.3689;
%     Psy.xoffset = 0.2300;
%     Psy.no_change = 0;

%% 归一化
% input_data1 = data_array(:, 2:6)';
% output_data1 = data_array(:, 1)';
% 
% % 使用 mapminmax 进行归一化
% [input_data1_scaled, Psx] = mapminmax(input_data1, -1, 1);
% [output_data1_scaled, Psy] = mapminmax(output_data1, -1, 1);

% %% BP算法测试
% inputnum = size(input_data1, 1);  % 特征数
% outputnum = size(output_data1, 1); % 输出数
% 
% disp(['输入层节点数：', num2str(inputnum), ', 输出层节点数：', num2str(outputnum)]);
% disp(['隐含层节点数范围为 ', num2str(fix(sqrt(inputnum + outputnum)) + 1), ' 至 ', ...
%     num2str(fix(sqrt(inputnum + outputnum)) + 10)]);
% disp(' ');
% disp('最佳隐含层节点的确定...');
% 
% % 根据 hiddennum = sqrt(inputnum+outputnum) + a，a 取值 [1,10]
% MSE = 1e+5;                                     
% transform_func = {'tansig', 'purelin'};         
% train_func = 'trainlm';                         
% 
% for hiddennum = fix(sqrt(inputnum + outputnum)) + 1:fix(sqrt(inputnum + outputnum)) + 10
%     % 构建BP神经网络
%     net = newff(xTrain, yTrain, hiddennum, transform_func, train_func);
%     
%     % 设置网络参数
%     net.trainParam.epochs = 1000;
%     net.trainParam.lr = 0.01;
%     net.trainParam.goal = 0.000001;
%     
%     % 训练网络
%     net = train(net, xTrain, yTrain);
%     an0 = sim(net, xTrain);
%     mse0 = mse(yTrain - an0);
%     disp(['当隐含层节点数为 ', num2str(hiddennum), ' 时，训练集均方误差为：', num2str(mse0)]);
%     
%     % 更新最佳隐含层节点
%     if mse0 < MSE
%         MSE = mse0;
%         hiddennum_best = hiddennum;
%     end
% end
% 
% disp(['最佳隐含层节点数为：', num2str(hiddennum_best), ', 均方误差为：', num2str(MSE)]);
% disp('Done1');
% 
% %% 构建最佳隐含层的BP神经网络
% net = newff(xTrain, yTrain, hiddennum_best, transform_func, train_func);
% 
% % 设置网络参数
% net.trainParam.epochs = 1000;
% net.trainParam.lr = 0.01;
% net.trainParam.goal = 0.000001;
% disp('Done2');
% net = train(net, xTrain, yTrain);
% disp('Done3');
% 
% 







