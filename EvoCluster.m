function [group,T1,T2,T3,T4] = EvoCluster(data,ML,CL,K,z)
colordef white;
data(:,all(data==0, 1))=[];
n=size(data,1);
% data=data_norm(data);%Normalization
k=floor(sqrt(n));   
kf=0;
tic;
%扩充ML和CL
C = -1*ones(n);
for i = 1:length(ML)
    a = ML(i,1);
    b = ML(i,2);
    C(a,b) = 1;
    C(b,a) = 1;
end
for i = 1:length(CL)
    a = CL(i,1);
    b = CL(i,2);
    C(a,b) = 0;
    C(b,a) = 0;
end

while true
    C_before = C;
    for i = 1:n
        for j = i+1:n
            if C(i ,j) == 1
                ml_cons = find(C(j , :) == 1);
                C(i , ml_cons) = 1;
                C(ml_cons , i) = 1;
                ml_cons = find(C(i , :) == 1);
                C(j , ml_cons) = 1;
                C(ml_cons , j) = 1;
            end
        end
    end
    for i = 1:n
        for j = i+1:n
            if C(i,j) == 1
                cl_cons = find(C(i,:)==0);
                C(j , cl_cons) = 0;
                C(cl_cons , j) = 0;
                cl_cons = find(C(j,:)==0);
                C(i , cl_cons) = 0;
                C(cl_cons , i) = 0;
            end
            if C(i,j) ==0
                ml_cons = find(C(i,:)==1);
                C(j, ml_cons) = 0;
                C(ml_cons ,j) = 0;
                ml_cons = find(C(j,:)==1);
                C(i, ml_cons) = 0;
                C(ml_cons, i) = 0;
            end
        end
    end
    if isequal(C, C_before)
        break;
    end
end


%% Construct KNEG
t1=clock;
[knn_neigh,knn_dist] = knnsearch(data,data,'k',k);
knn_neigh0=knn_neigh;%Backup result
knn_oppsite=ones(n,k);
for i=2:k
    for j=1:n
        neigh=knn_neigh(j,i);
        if neigh~=0
            loc=find(knn_neigh(neigh,:)==j);
            if isempty(loc) || loc>i
                knn_neigh(neigh,loc)=0;
                knn_dist(neigh,loc)=inf;
                knn_oppsite(j,i)=0;%op是对方是否指向自己
            end
        end
    end
end
T1 = toc;

%% obtain peak density point
% colordef black;
tic;
n_np_list=[];
is_np=[];
is_np2=[];
is_np_list=[];
np_list=[];
% last_flag=0;
for kk=1:k
    is_np=zeros(n,1);
    knn_oppsite2=~knn_oppsite;
    judge=sum(knn_neigh(:,1:kk).*knn_oppsite2(:,1:kk),2);
    is_np(judge==0)=1;
    is_np_list=[is_np_list,is_np];
    n_np=length(find(is_np==1));
    n_np_list=[n_np_list,n_np];
    if kk~=1
        if n_np_list(end-1)-n_np_list(end)<=n^0.5 %suspensive condition
            kf=kk;
            np_list=(find(is_np==1));
            break;
        end
    end
end
if n_np<K
    is_np=is_np2;
    np_list=(find(is_np==1));
    n_np=length(find(is_np==1));
end




%% Get subclusters(saved in group and np_group)
group=zeros(n,1);
group(is_np==1)=1:length(find(is_np==1));
count=0;
t3=clock;
for i=1:n_np    
    startnp=np_list(i);
    np_around=find(knn_neigh(startnp,1:kf)>0);
    for j=2:size(np_around,2)
        if is_np(knn_neigh(startnp,np_around(j)))==1
            group(knn_neigh(startnp,np_around(j)))=group(startnp);
            count=count+1;
        end
    end
end


% 构建稀疏邻接矩阵
rows = [];
cols = [];
for i = 1:n
    for j = 2:kk
        m = knn_neigh(i, j);
        if m ~= 0
            rows = [rows; m];
            cols = [cols; i];
        end
    end
end
A_reversed_sparse = sparse(rows, cols, 1, n, n);

% 提取反转边列表（m → i）
[rows, cols] = find(A_reversed_sparse); % 行=目标节点，列=源节点
s_reversed = rows;                      % 源节点是m（原始目标）
t_reversed = cols;                      % 目标节点是i（原始源）


% %%识别不可靠点，通过入度和出度来识别
x = 0.6; % 衰减因子 (可调整)
k1 = kf; % 使用的邻居数

% === 步骤1: 计算每个点的权重向量 ===
weights_all = zeros(n, k1-1); % 存储每个点的有效邻居权重
for i = 1:n
    % 获取当前点的有效邻居数 L (排除自身和无效邻居)
    valid_mask = knn_neigh(i, 2:k1) ~= 0 & ~isinf(knn_dist(i, 2:k1));
    L = sum(valid_mask);
    
    % 生成权重向量 (长度为L)
    if L > 0
        m = (1 - x) / (1 - x^L); % 归一化系数
        weights = m * (x).^(0:L-1); % w_j = m * x^{j-1}
    else
        weights = [];
    end
    weights_all(i, 1:L) = weights; % 存储权重
end

% === 步骤2: 计算加权出度总长度 ===
weighted_out_total = zeros(n, 1);
for i = 1:n
    valid_dist = knn_dist(i, 2:k1);
    valid_dist = valid_dist(~isinf(valid_dist));
    L = length(valid_dist);
    
    if L > 0
        w = weights_all(i, 1:L);
        weighted_out_total(i) = sum(w .* valid_dist);
    end
end

% === 步骤3: 计算加权入度总长度 ===
weighted_in_total = zeros(n, 1);
for p = 1:n
    % 遍历p的所有有效邻居
    for idx = 2:k1
        i = knn_neigh(p, idx); % p指向的邻居i
        if i == 0 || isinf(knn_dist(p, idx))
            continue;
        end
        
        % 获取邻居i在p的权重向量中的位置j
        valid_neighs_p = knn_neigh(p, 2:k1);
        valid_neighs_p = valid_neighs_p(valid_neighs_p ~= 0 & ~isinf(knn_dist(p, 2:k1)));
        j = find(valid_neighs_p == i, 1); % 邻居i在p中的排序位置
        
        if ~isempty(j)
            w_p = weights_all(p, j); % 位置权重
            weighted_in_total(i) = weighted_in_total(i) + w_p * knn_dist(p, idx);
        end
    end
end

% === 步骤4: 计算可靠性指标 ===
reliability_score = weighted_out_total - weighted_in_total;

% 后续步骤不变（排序并取前5%作为不可靠点）
[sorted_scores, sorted_indices] = sort(reliability_score, 'descend');
n_top = round(z * n);
unreliable_indices = sorted_indices(1:n_top);
C(unreliable_indices,:)=-1;
C(:,unreliable_indices)=-1;
% 提取扩充后的ML对（仅上三角，且排除对角线）
[new_ML_a, new_ML_b] = find(triu(C == 1, 1));  % 参数1表示从主对角线+1开始
ML = [new_ML_a, new_ML_b];

% 提取扩充后的CL对（仅上三角，且排除对角线）
[new_CL_a, new_CL_b] = find(triu(C == 0, 1));  % 参数1表示从主对角线+1开始
Cl = [new_CL_a, new_CL_b];


unique_groups = unique(group);            % 获取所有唯一标签（包含噪声-1和其他标签）
valid_clusters = unique_groups(unique_groups > 0); % ✅ 只保留大于0的簇标签
cluster_num = length(valid_clusters);     % 有效簇数量
queues = cell(cluster_num, 1);    % 每个簇对应一个队列
visited = false(n, 1);            % 访问标记重置
for i = 1:cluster_num
    current_cluster = valid_clusters(i); % 当前簇标签（如1,3,4...）

    % 找到属于当前簇的所有密度峰值点
    peak_mask = (group(np_list) == current_cluster);
    peak_in_cluster = np_list(peak_mask);
    % 将所有密度峰加入队列
    queues{i} = peak_in_cluster(:).';
    visited(peak_in_cluster) = true; % 标记为已访问
end

current_queue = 1;                  % 当前处理的队列索引
progress = true;                     % 标记是否有进展

% ========== 轮转BFS主循环 ==========
while progress
    progress = false;               % 重置进展标记
    
    % 遍历所有队列一轮
    for c = 1:cluster_num
        queue_idx = mod(current_queue + c - 2, cluster_num) + 1; % 轮转顺序
        
        % 跳过空队列
        if isempty(queues{queue_idx})
            continue;
        end
        current_cluster = valid_clusters(queue_idx);
        % 取出队列首节点
        current_node = queues{queue_idx}(1);
        queues{queue_idx}(1) = [];
        
        % 获取当前节点的邻居（反转邻接矩阵中的边）
        neighbors = find(A_reversed_sparse(current_node, :)); % 列索引为邻居
        
        % 遍历邻居
        for neighbor = neighbors
            if ~visited(neighbor)
                visited(neighbor) = true;
                group(neighbor) = current_cluster;       % 分配簇标签
                queues{queue_idx} = [queues{queue_idx}, neighbor]; % 加入队列
                progress = true;                   % 标记有进展
            end
        end
    end
    
    % 更新当前队列索引（下一轮从下一个队列开始）
    current_queue = mod(current_queue, cluster_num) + 1;
    
    % 终止条件：所有节点已访问
    if all(visited)
        break;
    end
end

% ========== 处理未访问节点（分配到指向的邻居簇） ==========
unvisited = find(~visited);
for i = 1:length(unvisited)
    idx = unvisited(i);
    
    % 获取当前节点在原始KNEG图中指向的邻居（i → m）
    neighbors = knn_neigh(idx, 2:kk); % 跳过自身（假设第1列为自身）
    neighbors = neighbors(neighbors ~= 0); % 过滤无效邻居
    
    % 遍历邻居，寻找第一个已访问的邻居
    assigned = false;
    for m = neighbors
        if visited(m)
            group(idx) = group(m); % 分配到该邻居的簇
            visited(idx) = true;
            assigned = true;
            break;
        end
    end
    
    % 若所有邻居均未访问，标记为噪声（可选）
    if ~assigned
        group(idx) = -1; % -1表示噪声
        
    end
end

% 为数据点分配权重
% ========== 权重分配 ==========
% 初始化权重数组（默认0.5）
point_pri = 0.5 * ones(n, 1); 

% 遍历每个有效簇
for i = 1:cluster_num
    current_cluster = valid_clusters(i); % 当前簇标签
    
    % 找到属于当前簇的所有密度峰
    peaks_in_cluster = np_list(group(np_list) == current_cluster);
    
    % 遍历该簇的每个密度峰
    for p = 1:length(peaks_in_cluster)
        peak = peaks_in_cluster(p); % 当前密度峰索引
        
        % 设置密度峰自身权重（kp+1）
        point_pri(peak) = kf + 1;
        
        % 遍历该密度峰的kf层近邻（从第2列到kf+1列）
        for layer = 2:(kf+1)
            neighbor = knn_neigh(peak, layer);
            
            % 跳过无效邻居或不同簇的邻居
            if neighbor == 0 || group(neighbor) ~= current_cluster
                continue;
            end
            
            % 计算当前层权重（kp - (层号-1) +1）
            current_weight = kf - (layer-1) + 1;
            
            % 更新权重（取最大值）
            point_pri(neighbor) = max(point_pri(neighbor), current_weight);
        end
    end
end

T2  = toc;


tic;
% 创建邻接关系的边集
edges = [];
evolution_step = ones(n, 1) * kf; % 记录每个点的演进步骤
for i = 1:n
    for j = 2:evolution_step(i) % 只考虑初始分区的邻居
        if knn_neigh(i, j) > 0  % 有效的单向边
            edges = [edges; i, knn_neigh(i, j)];
        end
    end
end
% 创建演进图
evolution_graph = digraph(edges(:, 1), edges(:, 2));


edges = [];
evolution_step = ones(n, 1) * kf; % 记录每个点的演进步骤
for i = 1:n
    for j = 2:evolution_step(i) % 只考虑初始分区的邻居
        if knn_neigh(i, j) > 0 && knn_oppsite(i, j) == 0  % 有效的单向边
            edges = [edges; i, knn_neigh(i, j)];
        end
    end
end
evolution_graph_single = digraph(edges(:, 1), edges(:, 2));
in_degree = indegree(evolution_graph_single); % 计算每个点的入度
untrusted_points = find(in_degree == 0); % 入度为 0 的点

% 构建新图，排除不可信点及其相关边
trusted_nodes = setdiff(1:numnodes(evolution_graph), untrusted_points); % 可信点
trusted_edges = table2array(evolution_graph.Edges); % 获取所有边
trusted_edges = trusted_edges(ismember(trusted_edges(:, 1), trusted_nodes) & ...
                              ismember(trusted_edges(:, 2), trusted_nodes), :); % 排除与不可信点相关的边
trusted_graph = digraph(trusted_edges(:, 1), trusted_edges(:, 2)); % 构建新图
unique_groups = unique(group); % 找到所有簇标签
num_clusters = max(unique_groups); % 簇的数量
clustered_indices = cell(num_clusters, 1); % 初始化cell数组，用于存储每个簇的数据点

% 遍历每个簇
for i = 1:num_clusters
     % 当前簇标签
    clustered_indices{i} = find(group == i); % 提取该簇的所有点的索引
end
% 判断最开始得到的簇是否违反了CL
violation = false; % 默认没有违反约束
% 遍历 CL 中的所有点对
for cl_idx = 1:size(CL, 1)
    point1 = CL(cl_idx, 1); % CL 中的第一个点
    point2 = CL(cl_idx, 2); % CL 中的第二个点
    if group(point1) == -1 || group(point2) == -1
        continue; % 跳过噪声点
    end
    
    % 判断两个点是否属于同一簇
    while group(point1) == group(point2)
        violation = true; % 如果属于同一簇，违反约束
        group_vio = group(point1);
        % 提取所有违反约束的点
        points_vioCL = clustered_indices{group(point1)}; %points_vioCL存储了数据点在data中的索引
        % 提取局部的knn_neigh和knn_oppsite2
        step_max = max(evolution_step);
        knn_neigh_cluster = knn_neigh(points_vioCL, 1:step_max); %提取该簇所有点的keng信息
        knn_oppsite_cluster = knn_oppsite(points_vioCL, 1:step_max);%提取该簇所有点的单向边信息
        knn_oppsite2_cluster = knn_oppsite2(points_vioCL, 1:step_max); % 提取该簇所有点的opposite取反的信息
        for i = 1:length(points_vioCL)
            % 获取当前点的索引
            point_idx = points_vioCL(i);
            % 对 knn_neigh_cluster 中的每个元素进行检查
            for j = 1:size(knn_neigh_cluster, 1)
                for k = 1:size(knn_neigh_cluster, 2)
                    % 如果当前的点不在 points_vioCL 中，设置为 0
                    if ~ismember(knn_neigh_cluster(j, k), points_vioCL)
                        knn_neigh_cluster(j, k) = 0;
                        knn_oppsite_cluster(j , k) = 1;
                    end
                end
            end
        end %将所有不在簇内的数据点从knn_neigh_cluster中删除
        for i = 1:length(points_vioCL)
            point_idx = points_vioCL(i);  % 当前点的索引
            % 在 knn_neigh_cluster 中找到所有出现 point_idx 的位置
            knn_neigh_cluster(knn_neigh_cluster == point_idx) = i;  % 将该点的索引替换为序号
        end
        % 将knn_neigh_cluster中在data中的索引修改为在当前簇的索引，以便后续操作
  % 是否不转也可以？
        % 根据局部的knn_neigh和knn_oppsite2重新判断kk= 1：kf-1的密度峰值点
        is_np_cluster = zeros(length(points_vioCL), 1);
        %记录该簇的演进步骤
        kf_cluster = evolution_step(points_vioCL(1));
        for kk = 1:kf_cluster-1
            is_np_cluster = zeros(length(points_vioCL), 1);  % 重置
            judge_cluster = sum(knn_neigh_cluster(:, 1:kk) .* knn_oppsite2_cluster(:, 1:kk), 2);  % 计算是否为密度峰值点
            is_np_cluster(judge_cluster == 0) = 1;  % 如果为0，说明该点为密度峰值
        end
        %记录该簇的演进步骤
        kf_cluster = kf_cluster - 1;
        evolution_step(points_vioCL) = kf_cluster;
        % 退化keng图，检查密度峰值点是否增加。
        if sum(is_np_cluster) > 1
            % 如果有多个密度峰值点，重新分配簇
            np_list_cluster1 = points_vioCL(is_np_cluster == 1);  % 获取所有密度峰值点对应在data中的索引
            np_list_cluster = find(is_np_cluster == 1);%获取所有密度峰值点对应在簇中的索引
            % 为新的密度峰值点分配簇标签，
            group1 = zeros(length(points_vioCL), 1);
            n_np_cluster=length(find(is_np_cluster==1));
            group1(is_np_cluster==1)=1:length(find(is_np_cluster==1));
            count=0;
            for i=1:n_np_cluster
                startnp=np_list_cluster(i);
                np_around=find(knn_neigh_cluster(startnp,1:kf_cluster)>0);
                for j=2:size(np_around,2)
                    if is_np_cluster(knn_neigh_cluster(startnp,np_around(j)))==1
                        group1(knn_neigh_cluster(startnp,np_around(j)))=group1(startnp);
                        count=count+1;
                    end
                end
            end
            % 深度优先分配簇标签
            % knn opposite没修改，出现问题
            for i=1:length(points_vioCL)
                if group1(i)>0
                    continue;
                end
                next_is=i;
                next_i_loc=[];
                loc=find(knn_neigh_cluster(i,:)>0);
                for j=1:size(loc,2)
                    if knn_oppsite_cluster(i,loc(j))==0
                        next_i_loc=loc(j);
                        break;
                    end
                end
                if isempty(next_i_loc)
                    next_i_loc=loc(2);
                end
                next_i=knn_neigh_cluster(i,next_i_loc);
                while group1(next_i)==0
                    next_i0=next_i;
                    next_is=[next_is,next_i];
                    next_i_loc = [];
                    loc=find(knn_neigh_cluster(next_i,:)>0);
                    for j=2:size(loc,2)
                        if knn_oppsite_cluster(next_i,loc(j))==0
                            next_i_loc=loc(j);
                            break;
                        end
                    end
                    if isempty(next_i_loc)
                        next_i_loc=loc(2);
                    end
                    next_i=knn_neigh_cluster(next_i,next_i_loc);
                    trace_back=0;
                    while ~isempty(find(next_is==next_i,1))
                        loc=find(knn_neigh_cluster(next_i,:)>0);
                        flag=0;
                        for j=2:size(loc,2)
                            if isempty(find(next_is==knn_neigh_cluster(next_i,loc(j)),1))
                                next_i_loc=loc(j);
                                flag=1;
                                break;
                            end
                        end
                        if flag==1
                            next_i=knn_neigh_cluster(next_i,next_i_loc);
                            trace_back=0;
                        else
                            if size(next_is,2)>trace_back%backtrack
                                next_i=next_is(end-trace_back);
                                trace_back=trace_back+1;
                            else
                                % can't backtrack
                                is_np(next_is(1))=1;
                                group1(next_is(1))=length(find(is_np==1));
                                group1(next_is)=group1(next_is(1));
                                n_np=n_np+1;
                                np_list=[np_list;next_is(1)];
                                trace_back=0;
                                break;
                            end
                        end
                    end
                end
                group1(next_is)=group1(next_i);
            end
            % 分裂好簇之后，还原到data中的索引，然后重新判断该CL约束是否违反
            max_cluster_idx = max(group);
            group1 = group1 + max_cluster_idx;
            group(points_vioCL) = group1;
            clustered_indices{group_vio} = [];
            max_new_cluster = max(group1);
            clustered_indices{max_new_cluster} = {};
            for i = 1:length(points_vioCL)
                new_cluster = group1(i);  % 获取点 i 在 group1 中的新簇标签
                % 如果簇没有点，初始化一个 cell 数组
                if isempty(clustered_indices{new_cluster})
                    clustered_indices{new_cluster} = points_vioCL(i);  % 使用 cell 数组存储第一个点
                else
                    % 将点 i 添加到对应的新簇，保持为 cell 数组中的一列
                    clustered_indices{new_cluster} = [clustered_indices{new_cluster}; points_vioCL(i)];
                end
            end
        end
        % 判断是否违反CL约束
        if group(point1) == group(point2)%还违反CL约束，那么继续分裂，分裂的是另一个簇
            group_vio = group(point1);
        else
            break;
        end
    end
end

single_cluster_mask = cellfun(@(x) length(x) <= 2, clustered_indices);
% 提取符合条件的元胞内容并展开为列向量
noise_indices = cat(1, cellfun(@(x) x(:), clustered_indices(single_cluster_mask), 'UniformOutput', false));
noise_indices = cell2mat(noise_indices);
[clustered_indices{single_cluster_mask}] = deal([]);
group(noise_indices) = -1;  %或根据需求设置为其他无效标识
% 生成逻辑矩阵标识噪声点位置
noise_mask = ismember(knn_neigh, noise_indices);  
% 通过逻辑索引批量置零
knn_neigh(noise_mask) = 0;  
% 假设knn_neigh为m×n矩阵，noise_indices为p×1或1×p的数值索引向量
knn_neigh(noise_indices, :) = 0;
noise_rows_ML = any(ismember(ML, noise_indices), 2);
ML(noise_rows_ML, :) = [];
noise_rows_CL = any(ismember(CL, noise_indices), 2);
CL(noise_rows_CL, :) = [];


% %根据ML约束合并相邻的簇，且在不能违反cl约束的前提下
% if ~isempty(ML)
%     for i = 1:size(ML(:,1))
%         point1 = ML(i, 1);
%         point2 = ML(i, 2);
% 
%         % 找到这两个点所在的簇
%         cluster1 = group(point1);
%         cluster2 = group(point2);
%         if cluster1 == -1 || cluster2 == -1 || cluster1 == cluster2
%             continue;
%         end
%         % % 调试输出：检查 group 映射
%         % fprintf('Processing ML pair: (%d, %d) | Clusters: %d, %d\n', ...
%         %     point1, point2, cluster1, cluster2);
% 
%         % 检查 CL 约束是否禁止合并
%         cl_cluster1 = group(CL(:, 1));
%         cl_cluster2 = group(CL(:, 2));
% 
%         % % 调试输出：查看 CL 约束下的映射
%         % disp('CL constraints (group mappings):');
%         % disp([CL(:, 1), CL(:, 2), cl_cluster1, cl_cluster2]); % 显示 CL 数据点及其所属簇
% 
%         % 如果它们已经在同一个簇中，跳过
%         if cluster1 == cluster2
%             continue;
%         end
% 
%         % 检查 CL 约束是否禁止合并
%         conflict = any((group(CL(:, 1)) == cluster1 & group(CL(:, 2)) == cluster2) | ...
%             (group(CL(:, 1)) == cluster2 & group(CL(:, 2))== cluster1));
%         % % 输出 conflict 计算结果
%         % fprintf('Conflict check: %d (1 = conflict, 0 = no conflict)\n', conflict);
%         if ~conflict
%             % 需要合并的目标簇编号：选择较小的簇编号作为合并目标
%             new_cluster = min(cluster1, cluster2);
%             old_cluster = max(cluster1, cluster2);
% 
%             % 更新 group，所有原属于 old_cluster 的点都归入 new_cluster
%             group(group == old_cluster) = new_cluster;
% 
%             % 合并 clustered_indices
%             clustered_indices{new_cluster} = [clustered_indices{new_cluster}(:); clustered_indices{old_cluster}(:)];
% 
%             % 清空旧簇的数据
%             clustered_indices{old_cluster} = [];
%         end
%     end
% else
% end

%根据ML约束合并相邻的簇，且在不能违反cl约束的前提下
if ~isempty(ML)
    for i = 1:size(ML(:,1))
        point1 = ML(i, 1);
        point2 = ML(i, 2);

        % 找到这两个点所在的簇
        cluster1 = group(point1);
        cluster2 = group(point2);
        % 跳过无效或已合并的簇
        if cluster1 == -1 || cluster2 == -1 || cluster1 == cluster2
            continue;
        end
        % % 调试输出：检查 group 映射
        % fprintf('Processing ML pair: (%d, %d) | Clusters: %d, %d\n', ...
        %     point1, point2, cluster1, cluster2);


        % 检查 CL 约束是否禁止合并
        conflict = any((group(CL(:, 1)) == cluster1 & group(CL(:, 2)) == cluster2) | ...
            (group(CL(:, 1)) == cluster2 & group(CL(:, 2))== cluster1));
        % % 输出 conflict 计算结果
        % fprintf('Conflict check: %d (1 = conflict, 0 = no conflict)\n', conflict);
        adjacent = false;
        % 获取两簇的成员索引
        cluster1_points = clustered_indices{cluster1};
        cluster2_points = clustered_indices{cluster2};
        % 遍历簇1的所有点，检查其K近邻是否在簇2中
        for p = cluster1_points'
            if any(ismember(knn_neigh(p,2:evolution_step(p)), cluster2_points))
                adjacent = true;
                break;
            end
        end

        % 如果未找到，再检查簇2的点是否在簇1的K近邻中
        if ~adjacent
            for p = cluster2_points'
                if any(ismember(knn_neigh(p,2:evolution_step(p)), cluster1_points))
                    adjacent = true;
                    break;
                end
            end
        end
        if ~conflict && adjacent
            % 需要合并的目标簇编号：选择较小的簇编号作为合并目标
            new_cluster = min(cluster1, cluster2);
            old_cluster = max(cluster1, cluster2);

            % 更新 group，所有原属于 old_cluster 的点都归入 new_cluster
            group(group == old_cluster) = new_cluster;

            % 合并 clustered_indices
            clustered_indices{new_cluster} = [clustered_indices{new_cluster}(:); clustered_indices{old_cluster}(:)];

            % 清空旧簇的数据
            clustered_indices{old_cluster} = [];

            % 获取合并后簇的所有成员
            merged_members = clustered_indices{new_cluster};
            while true
                % 更新演进步骤（若合并后需要延长演进）
                max_step = floor(sqrt(size(data,1)));
                if evolution_step(merged_members)< max_step
                    evolution_step(merged_members) = evolution_step(merged_members) + 1;
                else
                    break;
                end
                is_np = zeros(size(knn_neigh, 1), 1);
                for j = 1:length(merged_members)
                    idx = merged_members(j);
                    k = evolution_step(idx);
                    % 计算是否为密度峰值（无反向边）

                    judge = sum(knn_neigh(idx, 1:k) .* ~knn_oppsite(idx, 1:k), 2);
                    is_np(idx) = (judge == 0);
                end
                num_peaks = sum(is_np(merged_members)==1);
                if num_peaks <= 1
                    % 密度峰值点合理，合并成功
                    break;
                end
            end
        end
    end
else
end

T3 = toc;
tic;
%step 3 初步合并（按照平衡边）
%首次合并去掉低置信度点的可合并区域
% 初始化簇间邻接矩阵
t6 = clock;
num_clusters = size(clustered_indices,1); % 获取当前簇数目
cluster_adjacency = zeros(num_clusters, num_clusters); % 簇间邻接矩阵
% edges = evolution_graph.Edges.EndNodes;
%遍历knn_neigh ，得到所有的边，然后如果两个点属于不同的簇，那么就记录边的权重，累计到簇间邻接矩阵
for i = 1:n
    for j = 2:evolution_step(i)
        if knn_neigh(i,j)>0
            point = knn_neigh(i,j);
        else
            continue
        end
        % 找到两个点所属的簇
        cluster1 = group(i);
        cluster2 = group(point);
        if cluster1 ~= cluster2 && cluster1>0 && cluster2>0
            % 计算边的权重（两个点的权重和的一半）
            edge_weight = (point_pri(i) + point_pri(point)) / 2;
            % 累加权重到簇间邻接矩阵，表示cluster1到cluster2的簇间联系
            cluster_adjacency(cluster1, cluster2) = cluster_adjacency(cluster1, cluster2) + edge_weight;
        end
    end
end

%把cluster_adjacency矩阵重新备份一份，方便后续处理
cluster_adjacency1 = cluster_adjacency;
cluster_adjacency2 = cluster_adjacency;

cluster_adjacency=data_norm(cluster_adjacency);
%计算入和出的比值
% 初始化簇入边和出边的比值矩阵
num_clusters = size(cluster_adjacency, 1);
in_out_ratio = zeros(num_clusters, num_clusters);

% 遍历簇间邻接矩阵，计算入边和出边的权重比值
for i = 1:num_clusters
    for j = 1:num_clusters
        % 排除自身的情况
        if i == j
            continue;
        end
        % 提取簇 i 到簇 j 的出边权重，以及簇 j 到簇 i 的入边权重
        out_weight = cluster_adjacency(i, j);
        in_weight = cluster_adjacency(j, i);
        
        % 如果出边或入边权重为 0，跳过计算
        if out_weight == 0 || in_weight == 0
            in_out_ratio(i, j) = 0; % 比值设为 0 表示无效
        else
            % 计算入边和出边权重的比值
            in_out_ratio(i, j) = out_weight / in_weight;
        end
    end
end


%%%检测是否有双向的连接，如果两个簇有双向链接，称之为环形簇对（可合并簇对）
% 初始化环形簇对集合
% 还有问题，环合并不全。
while true
    unique_groups = unique(group(group ~= -1)); % 统计当前唯一簇标签
    cluster_count = length(unique_groups);
    if cluster_count <=K
        break;
    end
    % 找到入边和出边权重相对平衡的簇对
    valid_indices = find(in_out_ratio(:) > 0 & in_out_ratio(:) <= 1);
    % 从符合条件的值中找到最大的值及其索引
    [max_val, linear_idx] = max(in_out_ratio(valid_indices));

    % 转换线性索引为矩阵的行列索引
    [i, j] = ind2sub(size(in_out_ratio), valid_indices(linear_idx));

    if isempty(valid_indices) % 设定一个阈值，避免不平衡的合并
        break;
    end

    cl_violation = false;
    for cl_idx = 1:size(CL, 1)
        cl_point1 = CL(cl_idx, 1);
        cl_point2 = CL(cl_idx, 2);

        % 获取 CL 点所属的簇
        cluster_cl1 = group(cl_point1);
        cluster_cl2 = group(cl_point2);

        % 如果 CL 约束中的两个点分别属于簇 i 和簇 j，或者属于簇 j 和簇 i，则违反 CL
        if (cluster_cl1 == i && cluster_cl2 == j) || (cluster_cl1 == j && cluster_cl2 == i)
            cl_violation = true; 
            break;
        end
    end
    %如果违反cl约束，那么删除这两个簇之间的边，利用knn_neigh删除
    if cl_violation
        cluster_adjacency(i,j) = 0;
        cluster_adjacency(j,i) = 0;
        cluster_adjacency1(i,j) = 0;
        cluster_adjacency1(j,i) = 0;
    else
        % 更新 group 标签，所有属于簇 j 的点都归属簇 i
        group(group == j) = i;
        % 合并簇 j 的点索引到簇 i
        clustered_indices{i} = [clustered_indices{i}; clustered_indices{j}];
        % 清空簇 j 的元胞内容
        clustered_indices{j} = [];
        %把第j列的cluster_adjacency设为0，然后重新计算第i列的边，其他簇有到第j列的直接更新到第i列
        %cluster_adjacency(i,j)表示i簇指向j簇的连接强度，不用管是怎么归一化的，对归一化之前的处理就可以了
        %cluster_adjacency每一行表示该簇出边的连接强度，每一列表示进入该簇的连接强度
        %j合并到i，那么j簇出边的信息都合并到i簇，j簇入边的信息也都合并到j簇
        cluster_adjacency1(i,:) = cluster_adjacency1(i,:)+cluster_adjacency1(j,:);
        cluster_adjacency1(:,i) = cluster_adjacency1(:,i)+cluster_adjacency1(:,j);
        %重新备份cluster_adjacency2，用于后续操作
        cluster_adjacency2(i,:) = cluster_adjacency2(i,:)+cluster_adjacency2(j,:);
        cluster_adjacency2(:,i) = cluster_adjacency2(:,i)+cluster_adjacency2(:,j);
        cluster_adjacency1(i,i) = 0;
        cluster_adjacency1(j,:) = 0;
        cluster_adjacency1(:,j) = 0;
        cluster_adjacency2(i,i) = 0;
        cluster_adjacency2(j,:) = 0;
        cluster_adjacency2(:,j) = 0;
    end
    
    cluster_adjacency = cluster_adjacency1;
    cluster_adjacency=data_norm(cluster_adjacency);
    num_clusters = size(cluster_adjacency, 1);
    in_out_ratio = zeros(num_clusters, num_clusters);
    for x = 1:num_clusters
        for y = 1:num_clusters
            if x ~= y
                out_weight = cluster_adjacency(x, y);
                in_weight = cluster_adjacency(y, x);
                if out_weight == 0 || in_weight == 0
                    in_out_ratio(x, y) = 0; % 避免除以零
                else
                    in_out_ratio(x, y) = out_weight / in_weight;
                end
            end
        end
    end
end



%step7 继续演进KNEG图，合并双向边
%演进的过程中。可以不删除边，通过记录来进行操作吗？
vio_cl = [];
while true
    unique_groups = unique(group(group ~= -1)); % 统计当前唯一簇标签
    cluster_count = length(unique_groups);
    if cluster_count <=K
        break;
    end
    % 初始化记录新增加的点对边的数组
    new_edges = [];
    
    % 找到入边和出边权重相对平衡的簇对
    valid_indices = find(in_out_ratio(:) > 0 & in_out_ratio(:) <= 1);
    % 从符合条件的值中找到最大的值及其索引
    [max_val, linear_idx] = max(in_out_ratio(valid_indices));
    % 转换线性索引为矩阵的行列索引
    [i, j] = ind2sub(size(in_out_ratio), valid_indices(linear_idx));

    if isempty(valid_indices) 
        evolution_step = evolution_step + 1;
        % kf = kf+1;
        % 检查 kf 是否超出 knn_neigh 的列数
        % if kf > size(knn_neigh, 2)
        if max(evolution_step) > size(knn_neigh, 2)
            break;
        end
        % 遍历所有点，检查新增的第 kf 近邻
        for i = 1:n
            j = knn_neigh(i, evolution_step(i)); % 获取第 kf 近邻
            if j > 0 %多出一条i到j的边，
                cluster_1 = group(i);
                cluster_2 = group(j);
                if cluster_1 == -1 || cluster_2 == -1
                    continue;
                end
                if cluster_1 ~= cluster_2
                    % 计算边的权重（两个点的权重和的一半）
                    edge_weight = (point_pri(i) + point_pri(point)) / 2;
                    % 累加权重到簇间邻接矩阵，表示cluster1到cluster2的簇间联系
                    cluster_adjacency1(cluster_1, cluster_2) = cluster_adjacency1(cluster_1, cluster_2) + edge_weight;
                    cluster_adjacency2(cluster_1, cluster_2) = cluster_adjacency2(cluster_1, cluster_2) + edge_weight;
                end
            end
        end
    else
        cl_violation = false;
        for cl_idx = 1:size(CL, 1)
            cl_point1 = CL(cl_idx, 1);
            cl_point2 = CL(cl_idx, 2);

            % 获取 CL 点所属的簇
            cluster_cl1 = group(cl_point1);
            cluster_cl2 = group(cl_point2);

            % 如果 CL 约束中的两个点分别属于簇 i 和簇 j，或者属于簇 j 和簇 i，则违反 CL
            if (cluster_cl1 == i && cluster_cl2 == j) || (cluster_cl1 == j && cluster_cl2 == i)
                cl_violation = true;
                break;
            end
        end

        if cl_violation
            cluster_adjacency(i,j) = 0;
            cluster_adjacency(j,i) = 0;
            cluster_adjacency1(i,j) = 0;
            cluster_adjacency1(j,i) = 0;
            
        else
         % 更新 group 标签，所有属于簇 j 的点都归属簇 i
         group(group == j) = i;
         % 合并簇 j 的点索引到簇 i
         clustered_indices{i} = [clustered_indices{i}; clustered_indices{j}];
         % 清空簇 j 的元胞内容
         clustered_indices{j} = [];
        cluster_adjacency1(i,:) = cluster_adjacency1(i,:)+cluster_adjacency1(j,:);
        cluster_adjacency1(:,i) = cluster_adjacency1(:,i)+cluster_adjacency1(:,j);
        %重新备份cluster_adjacency2，用于后续操作
        cluster_adjacency2(i,:) = cluster_adjacency2(i,:)+cluster_adjacency2(j,:);
        cluster_adjacency2(:,i) = cluster_adjacency2(:,i)+cluster_adjacency2(:,j);

        cluster_adjacency1(i,i) = 0;
        cluster_adjacency1(j,:) = 0;
        cluster_adjacency1(:,j) = 0;
        cluster_adjacency2(i,i) = 0;
        cluster_adjacency2(j,:) = 0;
        cluster_adjacency2(:,j) = 0;
        end
    end
    
    cluster_adjacency = cluster_adjacency1;
    cluster_adjacency=data_norm(cluster_adjacency);
    num_clusters = size(cluster_adjacency, 1);
    in_out_ratio = zeros(num_clusters, num_clusters);
    for x = 1:num_clusters
        for y = 1:num_clusters
            if x ~= y
                out_weight = cluster_adjacency(x, y);
                in_weight = cluster_adjacency(y, x);
                if out_weight == 0 || in_weight == 0
                    in_out_ratio(x, y) = 0; % 避免除以零
                else
                    in_out_ratio(x, y) = out_weight / in_weight;
                end
            end
        end
    end
end


%统计次数，由大到小合并
sizes = cellfun(@length, clustered_indices); 
adjusted_matrix = cluster_adjacency2 ./ sizes; % 通过广播实现除法
adjusted_matrix(logical(eye(size(adjusted_matrix)))) = 0;

% cluster_adjacency1
while true
    unique_groups = unique(group(group ~= -1)); % 统计当前唯一簇标签
    cluster_count = length(unique_groups);
    [max_val, idx] = max(adjusted_matrix(:));  % 获取最大的连接强度
    if max_val == 0  % 如果没有剩余的连接，停止合并
        break;
    end
    if cluster_count <=K
        break;
    end
    % 获取当前最大连接的簇对的索引
    [i, j] = ind2sub(size(adjusted_matrix), idx);  % 获取对应的簇 i 和 j

    % 合并簇 i 和簇 j
    group(group == j) = i;
    % 合并簇 j 的点索引到簇 i
    clustered_indices{i} = [clustered_indices{i}; clustered_indices{j}];
    % 清空簇 j 的元胞内容
    clustered_indices{j} = [];
    sizes(i) = sizes(i) + sizes(j);
    sizes(j) = 0;
    % 更新 cluster_adjacency1 矩阵
    cluster_adjacency2(i, :) = cluster_adjacency2(i, :) + cluster_adjacency2(j, :);  % 合并行
    cluster_adjacency2(:, i) = cluster_adjacency2(:, i) + cluster_adjacency2(:, j);  % 合并列
    cluster_adjacency2(i,i) = 0;
    cluster_adjacency2(j, :) = 0;  % 清零簇 j 的行
    cluster_adjacency2(:, j) = 0;  % 清零簇 j 的列

    % 局部更新调整矩阵
    adjusted_matrix(i,:) = cluster_adjacency2(i,:) / sizes(i);
    adjusted_matrix(:,i) = cluster_adjacency2(:,i) ./ sizes;
    adjusted_matrix([i,j], j) = 0;
    adjusted_matrix(j, :) = 0;
end
%遍历noise_indices，将该点的group分给knn_neigh0这一行第一个相同的group
% ========== 更新噪声点集合 ==========
% 找出当前group中标记为-1的噪声点
current_noise = find(group == -1);
% 找出新增噪声点（在current_noise中但不在原noise_indices中的点）
new_noise = setdiff(current_noise, noise_indices);
% 合并到噪声点集合中
noise_indices = union(noise_indices, new_noise);
for idx = 1:size(noise_indices,1)
    % 获取当前噪声点的K近邻索引，过滤无效值（假设0为填充值）
    neighbors = knn_neigh0(noise_indices(idx), :);
    valid_neighbors = neighbors(neighbors ~= 0);
    
    % 寻找首个有效簇组（非-1）
    for j = 1:length(valid_neighbors)
        current_neighbor = valid_neighbors(j);
        if group(current_neighbor) ~= -1
            group(noise_indices(idx)) = group(current_neighbor);
            break; % 找到即退出循环
        end
    end
end
T4 = toc;
[~, ~, new_group] = unique(group);
group = new_group;
end

