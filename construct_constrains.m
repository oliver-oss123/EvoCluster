function [ML,CL] = construct_constrains(label)
%CONSTRUCT_CONSTRAINS 此处显示有关此函数的摘要
uniqueLabels = unique(label);
nr = length(label);  % 数据点数量
% p = 1;
p = 0.02;  % 约束比例
numML = round(p * nr);  % Must-Link 对数
numCL = round(p * nr);
% numCL = 0;
% Cannot-Link 对数
% numML = p;
% numCL = p; 

ML = [];
CL = [];
% 构造 Must-Link 约束
for lb1 = uniqueLabels'
    indices = find(label == lb1);  % 获取当前标签的索引
    numIndices = length(indices);
    num = round(numML / (length(uniqueLabels)));
    for i = 1:num
        pair = randperm(numIndices, 2);  % 随机选择两个数据点
        ML = [ML; indices(pair)'];
    end
end

% 构造 Cannot-Link 约束
while size(CL, 1) < numCL
    selectedLabels = randperm(length(uniqueLabels), 2);  % 随机选择两个不同标签
    indices1 = find(label == uniqueLabels(selectedLabels(1)));
    indices2 = find(label == uniqueLabels(selectedLabels(2)));
    point1 = indices1(randi(length(indices1)));  % 从第一个标签选择点
    point2 = indices2(randi(length(indices2)));  % 从第二个标签选择点
    CL = [CL; point1, point2];  % 添加到 Cannot-Link 对
end

end