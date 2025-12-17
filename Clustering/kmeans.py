#  coding: UTF-8  #
'''
@Project     : clustering
@File        : clustering.py
@IDE         : VSCode
@Author      : Yingkai
@Date        : 2025/08/23 16:53
'''

import os
import sys

# kmeans.py 所在目录： .../RA_IGB_ACO/Clustering
CUR_DIR = os.path.dirname(os.path.abspath(__file__))

# 项目根目录： .../RA_IGB_ACO
PROJECT_ROOT = os.path.dirname(CUR_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from utils import EVRPInstance, plot_clusters



import numpy as np
import math
import random
from utils import EVRPInstance, plot_clusters
from capacity_map import capacity_map




def compute_cluster_demands(clusters, all_nodes):
    demands = []
    for c in clusters:
        d = sum(all_nodes[nid].demand for nid in c)
        demands.append(d)
    return demands


class KMeansClusterer:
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

    def run_kmeans(self, K, max_iter=50, threshold=1e-3):
        # 随机选 K 个初始中心
        init_ids = random.sample(self.customer_ids, K)
        centers = [np.array(self.all_nodes[cid].location(), dtype=float) for cid in init_ids]

        for _ in range(max_iter):
            # 分配
            assignments = [[] for _ in range(K)]
            for cid in self.customer_ids:
                p = np.array(self.all_nodes[cid].location(), dtype=float)
                dists = [np.linalg.norm(p - centers[j]) for j in range(K)]
                j_best = int(np.argmin(dists))
                assignments[j_best].append(cid)

            # 更新中心
            new_centers = []
            for j in range(K):
                if not assignments[j]:
                    # 避免空簇，随便拉一个点
                    random_cid = random.choice(self.customer_ids)
                    new_centers.append(np.array(self.all_nodes[random_cid].location(), dtype=float))
                else:
                    coords = np.array([self.all_nodes[c].location() for c in assignments[j]])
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


    def fit1(self):
        if self.random_state is not None:
            random.seed(self.random_state)
            np.random.seed(self.random_state)

        # 1) 簇数由depot数量决定
        K = len(self.depot_ids)

        # 2) 纯 K-Means
        clusters_list, centers = self.run_kmeans(K, max_iter=50, threshold=self.threshold)
        
        # 3) 计算每簇 demand
        demands = compute_cluster_demands(clusters_list, self.all_nodes)

        # 6) 转成 dict
        self.clusters = {i: set(c) for i, c in enumerate(clusters_list)}
        self.cluster_demands = {i: d for i, d in enumerate(demands)}

        return self.clusters, self.cluster_demands
    
    
    



    def run_nearest_depot(self, eps=0.0, balance=False):
        """
        eps: 当两个 depot 距离差 <= eps 时，认为“几乎一样近”
        balance: True 时在几乎一样近的情况下，优先分给当前更小的簇（避免某个 depot 空簇）
        返回：assignments(list[list[cust]]), centers(list[np.array])  # centers 用 depot 坐标
        """
        K = len(self.depot_ids)
        depot_ids = list(self.depot_ids)

        assignments = [[] for _ in range(K)]
        sizes = [0] * K

        # depot 坐标当作“中心”（只是为了输出一致性）
        centers = [np.array(self.all_nodes[d].location(), dtype=float) for d in depot_ids]

        for cid in self.customer_ids:
            # 到每个 depot 的距离（优先用 distance_matrix，保持你项目风格）
            dists = [self.distance_matrix[cid][d] for d in depot_ids]
            order = np.argsort(dists)
            best = int(order[0])

            if eps > 0 and K >= 2:
                second = int(order[1])
                if (dists[second] - dists[best]) <= eps:
                    if balance:
                        # 几乎一样近 -> 分给更小的簇
                        best = best if sizes[best] <= sizes[second] else second
                    # 不 balance 就保持 best（argmin 的确定性 tie-break）

            assignments[best].append(cid)
            sizes[best] += 1

        return assignments, centers


    def fit(self):
        if self.random_state is not None:
            random.seed(self.random_state)
            np.random.seed(self.random_state)

        # 1) 簇数仍然由 depot 数量决定
        K = len(self.depot_ids)

        # 2) 直接按最近 depot 归属（推荐）
        # eps 可以设为 0（严格最近），也可以设一个小值增强稳定性
        clusters_list, centers = self.run_nearest_depot(eps=0.0, balance=True)

        # 3) 计算每簇 demand
        demands = compute_cluster_demands(clusters_list, self.all_nodes)

        # 4) 转 dict（保持你原格式）
        self.clusters = {i: set(c) for i, c in enumerate(clusters_list)}
        self.cluster_demands = {i: d for i, d in enumerate(demands)}

        return self.clusters, self.cluster_demands




if __name__ == "__main__":
    # c10_: random_state = 5
    # r10_: random_state = 5

    instance_name = 'pr20_evrp'
    base_path = r"D:\02_Research\DataSet\C-mdvrptw-improved"

    # instance_name = 'c204_21'
    # base_path = r"D:\02_Research\DataSet\evrptw_instances_LijunFan\large_instances(100customer21cs_10)"

    file_path = os.path.join(base_path, f"{instance_name}.txt")
    vehicle_capacity = capacity_map[instance_name]


    instance = EVRPInstance(file_path)
    clustering = KMeansClusterer(
        instance.nodes,
        instance.distance_matrix,
        instance.customer_ids,
        vehicle_capacity,
        depot_ids=instance.depot_ids,
        cs_ids=instance.cs_ids,
        threshold=1e-3,
        random_state=42,
    )
    clusters, demands = clustering.fit()
    print(instance_name)
    print('demands=', demands)
    # print(clusters)
    

    plot_clusters(clusters, instance.nodes, instance.depot_ids, instance.cs_ids, instance.customer_ids)
    
    





