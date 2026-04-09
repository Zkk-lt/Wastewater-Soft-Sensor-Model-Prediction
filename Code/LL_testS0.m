function out_data = LL_testS0(input_filepath,output_filepath,model_filepath)
    data = load(input_filepath);
    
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
    
%     MAX_value = [1.6910,43.0970,38.4410,3652.6,14.8950,3479];
%     MIN_value = [0.23,8.005,2,1459.1,6.2440,1203.5];
    data = data(1,1:5)';
    % 定义输入、输出数据 
%     for col = 1:size(data,2)
%         for row = 1:size(data,1)
%             data(row,col) = (data(row,col)-MIN_value(col+1))/(MAX_value(col+1)-MIN_value(col+1));
%         end
%     end
%     input_data1 = data';
    input_data1_scaled = mapminmax('apply',data,Psx);
    load(model_filepath);
%     out_data1 = sim(net1.net, input_data1);
    out_data1=predict(net, input_data1_scaled,'MiniBatchSize', 64 , 'SequenceLength', 'longest');
%     out_data1=net1.net.predict(input_data1,'MiniBatchSize', 32, 'SequenceLength', 'longest');
%     out_data1 = input_data1;
%     out_data1 = out_data1';
%     for row=1:size(out_data1,1)
%         out_data1(row,1) = out_data1(row,1)*(MAX_value(1)-MIN_value(1)) + MIN_value(1);
%     end
    out_data = mapminmax('reverse',out_data1,Psy);
    out_data = [out_data,0,0,0];
    csvwrite(output_filepath,out_data);
end




