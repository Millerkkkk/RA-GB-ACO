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




def run_kmeans(all_nodes, customer_ids, K, max_iter=50, threshold=1e-3):
    # 随机选 K 个初始中心
    init_ids = random.sample(customer_ids, K)
    centers = [np.array(all_nodes[cid].location(), dtype=float) for cid in init_ids]

    for _ in range(max_iter):
        # 分配
        assignments = [[] for _ in range(K)]
        for cid in customer_ids:
            p = np.array(all_nodes[cid].location(), dtype=float)
            dists = [np.linalg.norm(p - centers[j]) for j in range(K)]
            j_best = int(np.argmin(dists))
            assignments[j_best].append(cid)

        # 更新中心
        new_centers = []
        for j in range(K):
            if not assignments[j]:
                # 避免空簇，随便拉一个点
                random_cid = random.choice(customer_ids)
                new_centers.append(np.array(all_nodes[random_cid].location(), dtype=float))
            else:
                coords = np.array([all_nodes[c].location() for c in assignments[j]])
                new_centers.append(coords.mean(axis=0))

        # 判断收敛
        shifted = False
        for c_old, c_new in zip(centers, new_centers):
            if np.linalg.norm(c_new - c_old) > threshold:
                shifted = True
                break
        centers = new_centers
        if not shifted:
            break

    # 返回簇：list[list[node_id]] 和中心
    return assignments, centers


def compute_cluster_demands(clusters, all_nodes):
    demands = []
    for c in clusters:
        d = sum(all_nodes[nid].demand for nid in c)
        demands.append(d)
    return demands


def repair_by_moving_points(clusters, centers, demands, all_nodes, Q):
    """
    尝试通过在簇之间挪客户，降低超载簇的载荷
    clusters: list[list[node_id]]
    centers : list[np.array]
    demands : list[float]
    Q       : vehicle_capacity
    """
    changed = True
    while changed:
        changed = False
        # 找超载簇
        overloaded = [i for i, d in enumerate(demands) if d > Q + 1e-9]
        if not overloaded:
            break

        for i in overloaded:
            cluster = clusters[i]
            # 计算每个点相对其它簇的“转移收益”，这里简单按距离差来
            candidates = []
            for nid in cluster:
                p = np.array(all_nodes[nid].location(), dtype=float)
                # 原簇的距离
                dist_i = np.linalg.norm(p - centers[i])
                # 找可接收它的簇
                for j in range(len(clusters)):
                    if j == i:
                        continue
                    if demands[j] + all_nodes[nid].demand > Q + 1e-9:
                        continue
                    dist_j = np.linalg.norm(p - centers[j])
                    delta = dist_j - dist_i  # 负数表示更近
                    candidates.append((delta, nid, i, j))

            if not candidates:
                # 这个超载簇没有可以搬的点（或者别人没容量），留给后面拆簇
                continue

            # 找“增量距离最小”的转移（delta 最小）
            candidates.sort(key=lambda x: x[0])
            delta, nid, i_src, j_tgt = candidates[0]

            # 执行转移
            clusters[i_src].remove(nid)
            clusters[j_tgt].append(nid)

            # 更新 demand
            d = all_nodes[nid].demand
            demands[i_src] -= d
            demands[j_tgt] += d

            # 更新两个簇的中心
            def recompute_center(c_idx):
                if not clusters[c_idx]:
                    return centers[c_idx]
                xs = [all_nodes[n].location()[0] for n in clusters[c_idx]]
                ys = [all_nodes[n].location()[1] for n in clusters[c_idx]]
                return np.array([np.mean(xs), np.mean(ys)], dtype=float)

            centers[i_src] = recompute_center(i_src)
            centers[j_tgt] = recompute_center(j_tgt)

            changed = True  # 本轮有改变，再检查一次
    return clusters, centers, demands


def repair_by_moving_points_neighbor(clusters, centers, demands, all_nodes, Q, neighbor_k=1):
    """
    尝试通过在簇之间挪客户，降低超载簇的载荷
    只允许把点挪到“相邻簇”（按中心距离最近的若干个簇）中；
    如果这些相邻簇都装不下，就跳过该点。
    
    clusters: list[list[node_id]]
    centers : list[np.array]
    demands : list[float]
    Q       : vehicle_capacity
    neighbor_k : 每个点允许考虑的相邻簇个数（不含原簇）
    """
    changed = True
    while changed:
        changed = False
        # 找超载簇
        overloaded = [i for i, d in enumerate(demands) if d > Q + 1e-9]
        if not overloaded:
            break

        for i in overloaded:
            cluster = clusters[i]
            # 计算每个点相对其它簇的“转移收益”
            candidates = []
            for nid in cluster:
                p = np.array(all_nodes[nid].location(), dtype=float)
                # 原簇的距离
                dist_i = np.linalg.norm(p - centers[i])

                # ---- 先找这个点的“相邻簇”：按中心距离最近的 neighbor_k 个 ----
                center_dists = []
                for j in range(len(clusters)):
                    if j == i:
                        continue
                    # 到簇中心的距离
                    dj = np.linalg.norm(p - centers[j])
                    center_dists.append((dj, j))

                # 按距离排序
                center_dists.sort(key=lambda x: x[0])
                # 取最近的 neighbor_k 个簇（可能少于 neighbor_k，比如簇很少）
                neighbor_indices = [j for _, j in center_dists[:neighbor_k]]

                # 只在这些相邻簇里尝试转移
                for j in neighbor_indices:
                    # 容量约束
                    if demands[j] + all_nodes[nid].demand > Q + 1e-9:
                        continue
                    dist_j = np.linalg.norm(p - centers[j])
                    delta = dist_j - dist_i  # 负数表示更近
                    candidates.append((delta, nid, i, j))

            if not candidates:
                # 这个超载簇在“相邻簇”中没有可以搬的点/目标簇，留给后面拆簇
                continue

            # 找“增量距离最小”的转移（delta 最小）
            candidates.sort(key=lambda x: x[0])
            delta, nid, i_src, j_tgt = candidates[0]

            # 执行转移
            clusters[i_src].remove(nid)
            clusters[j_tgt].append(nid)

            # 更新 demand
            d = all_nodes[nid].demand
            demands[i_src] -= d
            demands[j_tgt] += d

            # 更新两个簇的中心
            def recompute_center(c_idx):
                if not clusters[c_idx]:
                    return centers[c_idx]
                xs = [all_nodes[n].location()[0] for n in clusters[c_idx]]
                ys = [all_nodes[n].location()[1] for n in clusters[c_idx]]
                return np.array([np.mean(xs), np.mean(ys)], dtype=float)

            centers[i_src] = recompute_center(i_src)
            centers[j_tgt] = recompute_center(j_tgt)

            changed = True  # 本轮有改变，再检查一次

    return clusters, centers, demands



def split_overloaded_clusters(clusters, centers, demands, all_nodes, Q, distance_matrix=None):
    """
    使用 MST + DFS 顺序 对仍然超载的簇进行切割：
    - 对于每个簇，如果 demand <= Q，直接保留；
    - 否则：
        1) 在簇内构建 MST（最小生成树）
        2) 从靠近簇中心的节点作为根，做 DFS 得到访问顺序
        3) 按这个顺序进行容量切割，得到多个子簇（每个子簇 demand <= Q）
    """
    new_clusters = []
    new_centers = []
    new_demands = []

    # ---- 辅助函数：在一个簇内部构建 MST 并做 DFS 得到访问顺序 ----
    def mst_dfs_order(cluster_nodes, center):
        """
        :param cluster_nodes: list[node_id]
        :param center: np.array([cx, cy])
        :return: visit_order: list[node_id]，按 MST 的 DFS 顺序
        """
        if len(cluster_nodes) <= 1:
            return list(cluster_nodes)

        # 把节点映射到局部索引 [0, n-1]
        nodes = list(cluster_nodes)
        n = len(nodes)

        # 计算两点间距离的函数
        def dist_idx(i, j):
            nid_i = nodes[i]
            nid_j = nodes[j]
            if distance_matrix is not None:
                return distance_matrix[nid_i, nid_j]
            else:
                x1, y1 = all_nodes[nid_i].location()
                x2, y2 = all_nodes[nid_j].location()
                return math.hypot(x1 - x2, y1 - y2)

        # --- 用 Prim 算法构造 MST ---
        INF = float("inf")
        in_tree = [False] * n
        min_cost = [INF] * n
        parent = [-1] * n

        # 从最接近簇中心的点开始
        cx, cy = center
        start_idx = 0
        best_d = INF
        for idx, nid in enumerate(nodes):
            x, y = all_nodes[nid].location()
            d0 = math.hypot(x - cx, y - cy)
            if d0 < best_d:
                best_d = d0
                start_idx = idx

        min_cost[start_idx] = 0.0

        for _ in range(n):
            # 选出当前不在树中、min_cost 最小的点
            u = -1
            best = INF
            for i in range(n):
                if (not in_tree[i]) and min_cost[i] < best:
                    best = min_cost[i]
                    u = i
            if u == -1:
                break

            in_tree[u] = True

            # 更新其它点到树的最短边
            for v in range(n):
                if in_tree[v]:
                    continue
                w = dist_idx(u, v)
                if w < min_cost[v]:
                    min_cost[v] = w
                    parent[v] = u

        # --- 根据 parent 数组构造 MST 邻接表 ---
        adj = {i: [] for i in range(n)}
        for v in range(n):
            u = parent[v]
            if u != -1:
                adj[u].append(v)
                adj[v].append(u)

        # --- 从 start_idx 做 DFS，得到访问顺序 ---
        visit_order_idx = []
        visited = [False] * n
        stack = [start_idx]

        while stack:
            u = stack.pop()
            if visited[u]:
                continue
            visited[u] = True
            visit_order_idx.append(u)

            # 为了遍历更稳定，可以对邻居排序一下（可选）
            nbrs = sorted(adj[u])
            # 栈是后进先出，所以反序压栈，可以保持从小到大访问
            for v in reversed(nbrs):
                if not visited[v]:
                    stack.append(v)

        # 转回 node_id 顺序
        visit_order = [nodes[i] for i in visit_order_idx]
        return visit_order

    # ---- 对每个簇进行处理 ----
    for c, center, d in zip(clusters, centers, demands):
        if d <= Q + 1e-9:
            # 这个簇已经容量可行，直接保留
            new_clusters.append(c)
            new_centers.append(center)
            new_demands.append(d)
        else:
            # 需要在簇内做 MST-based 切割
            center_arr = np.array(center, dtype=float)
            visit_order = mst_dfs_order(c, center_arr)

            curr = []
            load = 0.0
            for nid in visit_order:
                di = all_nodes[nid].demand
                # curr 为空时必须先放一个，避免“空簇”
                if load + di <= Q or not curr:
                    curr.append(nid)
                    load += di
                else:
                    # 结束当前子簇
                    new_clusters.append(curr)
                    # 计算子簇中心与载荷
                    xs = [all_nodes[n].location()[0] for n in curr]
                    ys = [all_nodes[n].location()[1] for n in curr]
                    new_centers.append(np.array([np.mean(xs), np.mean(ys)], dtype=float))
                    new_demands.append(load)

                    # 以当前点开启新子簇
                    curr = [nid]
                    load = di

            if curr:
                new_clusters.append(curr)
                xs = [all_nodes[n].location()[0] for n in curr]
                ys = [all_nodes[n].location()[1] for n in curr]
                new_centers.append(np.array([np.mean(xs), np.mean(ys)], dtype=float))
                new_demands.append(load)

    return new_clusters, new_centers, new_demands



class KMeansCapacityClusterer:
    def __init__(self, all_nodes, distance_matrix, customer_ids, vehicle_capacity,
                 depot_ids, cs_ids,
                 threshold=1e-3, random_state=None):
        self.all_nodes = all_nodes
        self.distance_matrix = distance_matrix
        self.customer_ids = list(customer_ids)
        self.depot_ids = list(depot_ids)
        self.cs_ids = list(cs_ids)
        self.Q = vehicle_capacity
        self.threshold = threshold
        self.random_state = random_state

        self.clusters = {}
        self.cluster_demands = {}

    def fit(self):
        if self.random_state is not None:
            random.seed(self.random_state)
            np.random.seed(self.random_state)

        # 1) 簇数由容量决定
        total_demand = sum(self.all_nodes[i].demand for i in self.customer_ids)
        K = math.ceil(total_demand / self.Q)

        # 2) 纯 K-Means
        clusters_list, centers = run_kmeans(self.all_nodes, self.customer_ids, K,
                                             max_iter=50, threshold=self.threshold)
        
        plot_clusters(clusters_list, self.all_nodes,
              self.depot_ids, self.cs_ids, self.customer_ids)
        
        # 3) 计算每簇 demand
        demands = compute_cluster_demands(clusters_list, self.all_nodes)

        # 4) 在簇之间挪点
        clusters_list, centers, demands = repair_by_moving_points_neighbor(
            clusters_list, centers, demands, self.all_nodes, self.Q,
            neighbor_k=1
        )

        plot_clusters(clusters_list, self.all_nodes,
              self.depot_ids, self.cs_ids, self.customer_ids)
        
        # 5) 对仍然超载的簇做 MST 切割
        clusters_list, centers, demands = split_overloaded_clusters(
            clusters_list, centers, demands,
            self.all_nodes, self.Q, self.distance_matrix
        )

        plot_clusters(clusters_list, self.all_nodes,
              self.depot_ids, self.cs_ids, self.customer_ids)

        # 6) 转成 dict
        self.clusters = {i: set(c) for i, c in enumerate(clusters_list)}
        self.cluster_demands = {i: d for i, d in enumerate(demands)}

        return self.clusters, self.cluster_demands




if __name__ == "__main__":
    # c10_: random_state = 5
    # r10_: random_state = 5

    instance_name = 'pr02_evrp'
    base_path = r"D:\02_Research\DataSet\C-mdvrptw-improved"

    # instance_name = 'c204_21'
    # base_path = r"D:\02_Research\DataSet\evrptw_instances_LijunFan\large_instances(100customer21cs_10)"

    file_path = os.path.join(base_path, f"{instance_name}.txt")
    vehicle_capacity = capacity_map[instance_name]


    instance = EVRPInstance(file_path)
    clustering = KMeansCapacityClusterer(
        instance.nodes,
        instance.distance_matrix,
        instance.customer_ids,
        vehicle_capacity,
        depot_ids=instance.depot_ids,
        cs_ids=instance.cs_ids,
        threshold=1e-3,
        random_state=None,
    )
    clusters, demands = clustering.fit()
    print(instance_name)
    print('demands=', demands)
    print(clusters)
    

    plot_clusters(clusters, instance.nodes, instance.depot_ids, instance.cs_ids, instance.customer_ids)
    
    





