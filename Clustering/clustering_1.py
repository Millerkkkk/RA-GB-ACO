#  coding: UTF-8  #
'''
@Project     : clustering
@File        : clustering.py
@IDE         : VSCode
@Author      : Yingkai
@Date        : 2025/08/23 16:53
'''


import os
import numpy as np
import math
import random
from utils import EVRPInstance, plot_clusters
from capacity_map import capacity_map




class HierarchicalClusterer:
    """
    容量约束层次聚类（凝聚式）：

    - 初始：每个 customer 自成一个簇
    - 迭代：
        * 在所有“合并后不超 vehicle_capacity”的簇对中
        * 找到几何中心距离最近的一对
        * 将其合并为一个新簇
    - 终止：当不存在任何一对簇可以在不超容量的前提下合并时

    最终得到若干个簇：
        - 每个簇的总 demand <= vehicle_capacity
        - 尽量空间紧凑（用中心间的欧氏距离做准则）
    """

    def __init__(
        self,
        all_nodes,
        distance_matrix,
        customer_ids,
        vehicle_capacity,
        max_merge_distance=None,  # 可选：限制簇间最大合并距离
        random_state=None,
    ):
        """
        :param all_nodes: 节点列表/字典，all_nodes[i].location() -> (x, y), all_nodes[i].demand -> float
        :param distance_matrix: 目前不使用（预留接口，未来可改为用路径距离）
        :param customer_ids: 需要聚类的客户节点 id 列表
        :param vehicle_capacity: 车辆容量约束（每簇总需求不能超过）
        :param max_merge_distance: 若不为 None，则当两簇中心距离 > 该值时，即使容量允许也不合并
        :param random_state: 预留（目前未使用）
        """
        self.all_nodes = all_nodes
        self.distance_matrix = distance_matrix
        self.customer_ids = list(customer_ids)
        self.vehicle_capacity = vehicle_capacity
        self.max_merge_distance = max_merge_distance
        self.random_state = random_state

        # 最终结果：dict[int, set[node_id]]
        self.clusters = {}
        self.demands = {}

    # ========= 对外主入口 =========
    def fit(self):
        """
        运行层次聚类，返回:
            clusters: dict[int, set[node_id]]
        """
        # 1) 初始化：每个 customer 一个簇
        clusters = []           # list[set[node_id]]
        demands = []            # 对应每个簇的总 demand
        centers = []            # 对应每个簇的几何中心 np.array([x, y])

        for cid in self.customer_ids:
            clusters.append({cid})
            d = self.all_nodes[cid].demand
            demands.append(d)
            x, y = self.all_nodes[cid].location()
            centers.append(np.array([x, y], dtype=float))

        # 不需要随机性，这里 random_state 暂时不用

        # 2) 迭代合并
        while True:
            n = len(clusters)
            if n <= 1:
                break  # 只剩一个簇，无法再合并

            best_i = None
            best_j = None
            best_dist = float("inf")

            # 在所有簇对中寻找“最近的一对”，但必须容量可行且距离不超过 max_merge_distance（如果设了）
            for i in range(n):
                for j in range(i + 1, n):
                    # 容量约束：合并后不能超过 vehicle_capacity
                    if demands[i] + demands[j] > self.vehicle_capacity:
                        continue

                    # 计算簇中心距离
                    dist_ij = np.linalg.norm(centers[i] - centers[j])

                    # 若设置了 max_merge_distance，则超过阈值的也不考虑
                    if self.max_merge_distance is not None and dist_ij > self.max_merge_distance:
                        continue

                    if dist_ij < best_dist:
                        best_dist = dist_ij
                        best_i = i
                        best_j = j

            # 如果找不到任何一对可合并的簇，则结束
            if best_i is None or best_j is None:
                break

            # 3) 合并 best_i 和 best_j
            new_cluster = clusters[best_i].union(clusters[best_j])
            new_demand = demands[best_i] + demands[best_j]

            # 新簇中心：按节点几何中心计算
            xs, ys = [], []
            for nid in new_cluster:
                x, y = self.all_nodes[nid].location()
                xs.append(x)
                ys.append(y)
            new_center = np.array([np.mean(xs), np.mean(ys)], dtype=float)

            # 4) 更新列表：先把高索引的删掉，避免 index 混乱
            i_keep = min(best_i, best_j)
            j_del = max(best_i, best_j)

            # 删除 j_del
            clusters.pop(j_del)
            demands.pop(j_del)
            centers.pop(j_del)

            # 更新 i_keep
            clusters[i_keep] = new_cluster
            demands[i_keep] = new_demand
            centers[i_keep] = new_center

            # 继续下一轮 while True

        # 5) 整理输出格式：dict[int, set[node_id]]
        self.clusters = {k: c for k, c in enumerate(clusters)}
        self.demands = {k: c for k, c in enumerate(demands)}
        return self.clusters, self.demands







class DBSCANClusterer:
    """
    基于 DBSCAN 的聚类 + 容量约束后处理：

    1) 使用 DBSCAN 在 (x,y) 空间上对客户进行“密度聚类”
       - 参数 eps, min_samples 控制簇的形状和数量
       - 得到若干地理簇（label >= 0）和噪声点（label = -1）

    2) 对每个地理簇：
       - 若簇内总需求 <= vehicle_capacity：直接作为一个容量可行簇
       - 否则：在簇内按容量做 sweep-like 切割，拆成多个容量可行子簇

    3) 对噪声点（label = -1）：
       - 尝试插入到“最近且还有剩余容量”的簇里
       - 若没有任何簇能容纳，则单独作为一个簇（假定单个客户 demand <= vehicle_capacity）

    最终输出：
        self.clusters: dict[int, set[node_id]]
    """

    def __init__(
        self,
        all_nodes,
        distance_matrix,
        customer_ids,
        vehicle_capacity,
        eps,
        min_samples=3,
        random_state=None,
    ):
        """
        :param all_nodes: 节点容器，满足 all_nodes[i].location() -> (x, y), all_nodes[i].demand -> float
        :param distance_matrix: 目前未使用（可以后续改成用路径距离）
        :param customer_ids: 要聚类的客户节点 id 列表
        :param vehicle_capacity: 车辆容量
        :param eps: DBSCAN 的邻域半径
        :param min_samples: DBSCAN 的最小邻居数（含自身）
        :param random_state: 随机种子（目前仅用于未来扩展，DBSCAN 本身是确定的）
        """
        self.all_nodes = all_nodes
        self.distance_matrix = distance_matrix
        self.customer_ids = list(customer_ids)
        self.vehicle_capacity = vehicle_capacity
        self.eps = eps
        self.min_samples = min_samples
        self.random_state = random_state

        self.clusters = {}  # 最终簇：dict[int, set[node_id]]
        self.demands = {}

    # ================== 对外主入口 ==================
    def fit(self):
        """
        运行 DBSCAN + 容量后处理，返回：
            clusters: dict[int, set[node_id]]
        """
        if self.random_state is not None:
            random.seed(self.random_state)
            np.random.seed(self.random_state)

        # 1) 准备坐标数组 & id 索引映射
        coords = np.array([self.all_nodes[i].location() for i in self.customer_ids], dtype=float)
        id_to_idx = {nid: idx for idx, nid in enumerate(self.customer_ids)}

        # 2) 运行 DBSCAN（自实现，避免 sklearn 依赖）
        labels = self._run_dbscan(coords)

        # 3) 整理地理簇（label >= 0）和噪声点（label = -1）
        spatial_clusters = {}  # label -> list[node_id]
        noise_nodes = []
        for nid, lbl in zip(self.customer_ids, labels):
            if lbl == -1:
                noise_nodes.append(nid)
            else:
                spatial_clusters.setdefault(lbl, []).append(nid)

        # 4) 对每个地理簇做容量切割
        final_clusters = []  # list[list[node_id]]

        for _, nodes in spatial_clusters.items():
            total_demand = self._cluster_demand(nodes)
            if total_demand <= self.vehicle_capacity:
                final_clusters.append(nodes)
            else:
                # 按容量在簇内做 sweep-like 切割
                subs = self._split_cluster_by_capacity(nodes)
                final_clusters.extend(subs)

        # 5) 把噪声点插入到最近且还有容量的簇里
        final_clusters = self._assign_noise_to_nearest_feasible_cluster(
            final_clusters, noise_nodes
        )

        # 6) 整理为 dict[int, set[node_id]]
        self.clusters = {i: set(c) for i, c in enumerate(final_clusters)}
        self.demands = {
            i: self._cluster_demand(list(c)) for i, c in self.clusters.items()
        }
        return self.clusters, self.demands

    # ================== DBSCAN 核心实现 ==================
    def _run_dbscan(self, coords):
        """
        自实现简单 DBSCAN：
        :param coords: shape = (n, 2)
        :return: labels: list[int]，-1 为噪声，其余为簇 label
        """
        n = coords.shape[0]
        labels = [-1] * n   # 初始化全为噪声
        visited = [False] * n
        cluster_id = 0

        # 预先算距离矩阵（O(n^2)）
        dist_matrix = self._pairwise_dist(coords)

        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True

            neighbors = self._region_query(dist_matrix, i)
            if len(neighbors) < self.min_samples:
                # 噪声（暂时标记为 -1；后续可能作为边界点被纳入簇）
                labels[i] = -1
            else:
                # 形成新簇
                self._expand_cluster(
                    i, neighbors, labels, cluster_id, visited, dist_matrix
                )
                cluster_id += 1

        return labels

    def _pairwise_dist(self, coords):
        """
        简单欧氏距离矩阵
        """
        n = coords.shape[0]
        dist_matrix = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(i + 1, n):
                d = np.linalg.norm(coords[i] - coords[j])
                dist_matrix[i, j] = d
                dist_matrix[j, i] = d
        return dist_matrix

    def _region_query(self, dist_matrix, idx):
        """
        返回所有在 eps 邻域内的点索引（包含自身）
        """
        return [j for j, d in enumerate(dist_matrix[idx]) if d <= self.eps]

    def _expand_cluster(self, idx, neighbors, labels, cluster_id, visited, dist_matrix):
        """
        DBSCAN 的簇扩展过程
        """
        labels[idx] = cluster_id
        queue = list(neighbors)  # BFS 队列

        while queue:
            j = queue.pop(0)
            if not visited[j]:
                visited[j] = True
                neighbors_j = self._region_query(dist_matrix, j)
                if len(neighbors_j) >= self.min_samples:
                    # 把新的邻居加入队列（扩张区域）
                    for nj in neighbors_j:
                        if nj not in queue:
                            queue.append(nj)

            # 若此前是噪声或者未分配到簇，则加入当前簇
            if labels[j] == -1:
                labels[j] = cluster_id

    # ================== 容量相关辅助函数 ==================
    def _cluster_demand(self, cluster_nodes):
        return sum(self.all_nodes[nid].demand for nid in cluster_nodes)

    def _cluster_center(self, cluster_nodes):
        xs, ys = [], []
        for nid in cluster_nodes:
            x, y = self.all_nodes[nid].location()
            xs.append(x)
            ys.append(y)
        return np.array([np.mean(xs), np.mean(ys)], dtype=float)

    def _split_cluster_by_capacity(self, cluster_nodes):
        """
        对单个 DBSCAN 得到的空间簇，按容量做 sweep-like 切割。
        目标：得到若干子簇，每个子簇总 demand <= vehicle_capacity。
        """
        # 参考点用簇中心
        center = self._cluster_center(cluster_nodes)
        x_ref, y_ref = center

        def angle(nid):
            x, y = self.all_nodes[nid].location()
            return math.atan2(y - y_ref, x - x_ref)

        # 1) 按极角排序
        sorted_nodes = sorted(cluster_nodes, key=angle)

        # 2) 顺序扫描 + 容量切割
        subclusters = []
        current = []
        load = 0.0

        for nid in sorted_nodes:
            d_i = self.all_nodes[nid].demand
            # current 为空时，先放进去，避免“一个点都装不下”的假问题
            if load + d_i <= self.vehicle_capacity or not current:
                current.append(nid)
                load += d_i
            else:
                subclusters.append(current)
                current = [nid]
                load = d_i

        if current:
            subclusters.append(current)

        return subclusters

    def _assign_noise_to_nearest_feasible_cluster(self, clusters, noise_nodes):
        """
        将噪声点插入到最近且仍有容量的簇里。
        :param clusters: list[list[node_id]] 当前已有的容量可行簇
        :param noise_nodes: list[node_id] DBSCAN 标记为噪声的点
        :return: 更新后的 clusters（list[list[node_id]]）
        """
        if not noise_nodes:
            return clusters

        # 预先计算每个簇的载荷和中心
        loads = [self._cluster_demand(c) for c in clusters]
        centers = [self._cluster_center(c) for c in clusters]

        for nid in noise_nodes:
            d_i = self.all_nodes[nid].demand
            x_i, y_i = self.all_nodes[nid].location()
            p_i = np.array([x_i, y_i], dtype=float)

            best_idx = None
            best_dist = float("inf")

            # 找最近且容量足够的簇
            for k, c in enumerate(clusters):
                if loads[k] + d_i > self.vehicle_capacity:
                    continue
                dist_k = np.linalg.norm(p_i - centers[k])
                if dist_k < best_dist:
                    best_dist = dist_k
                    best_idx = k

            if best_idx is not None:
                # 插入该簇并更新 load & center
                clusters[best_idx].append(nid)
                loads[best_idx] += d_i

                xs, ys = [], []
                for j in clusters[best_idx]:
                    x, y = self.all_nodes[j].location()
                    xs.append(x)
                    ys.append(y)
                centers[best_idx] = np.array([np.mean(xs), np.mean(ys)], dtype=float)
            else:
                # 没有任何簇能容纳它 → 单独成簇（假定 d_i <= vehicle_capacity）
                clusters.append([nid])
                loads.append(d_i)
                centers.append(p_i)

        return clusters








if __name__ == "__main__":
    # c10_: random_state = 5
    # r10_: random_state = 5

    instance_name = 'pr01_evrp'
    base_path = r"D:\02_Research\DataSet\C-mdvrptw-improved"

    # instance_name = 'c204_21'
    # base_path = r"D:\02_Research\DataSet\evrptw_instances_LijunFan\large_instances(100customer21cs_10)"

    file_path = os.path.join(base_path, f"{instance_name}.txt")
    vehicle_capacity = capacity_map[instance_name]


    instance = EVRPInstance(file_path)
    # clustering = HierarchicalClusterer(
    #     instance.nodes,
    #     instance.distance_matrix,
    #     instance.customer_ids,
    #     vehicle_capacity,
    #     max_merge_distance=None,  # 或者设一个数，比如 30.0 控制簇空间大小
    #     random_state=None,
    # )

    clustering = DBSCANClusterer(
        instance.nodes,
        instance.distance_matrix,
        instance.customer_ids,
        vehicle_capacity,
        eps=25.0,       # 你自己根据坐标尺度调
        min_samples=3,  # 至少 3 个点形成密集区域
        random_state=None,
    )
    clusters, demands = clustering.fit()

    print(clusters)
    print(demands)

    plot_clusters(clusters, instance.nodes, instance.depot_ids, instance.cs_ids, instance.customer_ids)
    
    





