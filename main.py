#  coding: UTF-8  #
'''
@Project     : running
@File        : main.py
@IDE         : VSCode
@Author      : Yingkai
@Date        : 2025/08/24 19:34
'''

import pandas as pd
from dataclasses import dataclass
import numpy as np
import os
import time
from gbDbscan import GbDbscanCluster
from gbGenerate import generate_gbs
from utils import EVRPInstance, plot_routes, plot_clusters
import clusters_result
from localSearch import LocalSearch
from decoder import EnergyModel, Decoder, calculate_cost

from aca_gbs import GbPlanning 
from aca_customers import CustomersPlanning
from Clustering.kmeans import KMeansClusterer
from capacity_map import capacity_map

from RA_model.RA import RangeAnxietyModel
import matplotlib.pyplot as plt


aca_gb_params = {
        "num_ants": 10,
        "num_iter": 60,
        "alpha": 1,
        "beta": 2,
        "rho": 0.1,
        "epsilon": 0.1,
        }

aca_customer_params = {
        "num_ants": 20,
        "num_iter": 100,
        "alpha": 1,
        "beta": 2,
        "rho": 0.1,
        "epsilon": 0.1,
        }


@dataclass
class CostParams:
    c1: float = 120.0    # fixed dispatch cost
    c2: float = 0.5    # travel cost per minute
    c3: float = 0.3    # service cost per minute
    c4: float = 0.6    # charging cost per minute


def calculate_total_distance(routes, dist_matrix):
    total_distance = 0.0
    for route in routes:
        for i in range(len(route) - 1):
            u, v = route[i], route[i+1]
            total_distance += dist_matrix[u][v]
    return total_distance


def compute_center_and_radius(gb, nodes):
    coords = np.array([nodes[i].location() for i in gb])  # 取 (x,y)
    center = coords.mean(axis=0)  # 均值作为中心
    radius = np.max(np.linalg.norm(coords - center, axis=1))  # 最大欧氏距离
    return center, radius



def plot_ra_log(ra_log, title_prefix="RA Log"):
    """
    ra_log: 你在 decode_backtrack_charging 里积累的 self.ra_log
    每个元素可能是两类：
      1）节点 RA 记录：
          {
              "node": curr_node,
              "Q": Q,
              "load": load,
              "time": departure_time,
              "seg_Qtr": seg_Qtr,
              "seg_Ttr": seg_Ttr,
              "hour": hour_of_day,
              "RA": RA_now,
              "mode": ra_mode_now,
          }
      2）事件记录（回退插桩 / CS 充电）：
          {
              "event": "backtrack_insert" / "cs_charge",
              ...
          }
    """

    # ------- 1. 提取“带 RA 的节点记录” -------
    node_records = [r for r in ra_log if "RA" in r]
    if not node_records:
        print("ra_log 中没有 RA 记录（没有 'RA' key），检查 decode 是否写入了 RA。")
        return

    steps   = list(range(1, len(node_records) + 1))
    ra_vals = [r["RA"]   for r in node_records]
    times   = [r["time"] for r in node_records]
    nodes   = [r["node"] for r in node_records]

    # ------- 2. 提取事件：回退插桩 和 CS 充电 -------
    backtrack_events = [r for r in ra_log if r.get("event") == "backtrack_insert"]
    cs_events        = [r for r in ra_log if r.get("event") == "cs_charge"]

    # 为了在图上标记事件，我们用“事件发生时间”在 time 轴上定位
    bt_times = [e["time"] for e in backtrack_events]
    cs_times = [e["time"] for e in cs_events]

    # 找到这些时间最接近的 RA 点，用来取对应的 RA 值
    def find_ra_at_time(t):
        # 简单做法：找 time 差最小的那个点
        idx = min(range(len(times)), key=lambda i: abs(times[i] - t))
        return steps[idx], ra_vals[idx]   # ←★ 用 step 作为横坐标

    bt_points = [find_ra_at_time(t) for t in bt_times]
    cs_points = [find_ra_at_time(t) for t in cs_times]

    # ------- 3. 画图：RA vs 步数 -------
    plt.figure(figsize=(8, 4))
    plt.plot(steps, ra_vals, marker='o', label='RA (per step)')

    # ✅ 横坐标显示所有 step 序号
    plt.xticks(steps)  # 如果步数很多，这里会比较挤，可以考虑旋转或减少字体

    # 每 5 个 step 画一个 major tick（用来画竖线）
    major_xticks = [s for s in steps if s % 5 == 0]
    plt.gca().set_xticks(major_xticks, minor=False)

    plt.xlabel("Node index in route")
    plt.ylabel("RA value")
    plt.title(f"{title_prefix} - RA Trend Across Route Nodes")

     # ✅ 在每个点旁边写上当前节点的 index（curr_node）
    for x, y, node in zip(steps, ra_vals, nodes):
        # ha/va 控制文字相对于点的位置，fontsize 可以调整大小
        plt.text(x, y+0.02, str(node),
                 ha='center', va='bottom', fontsize=8)
        
    # # 标记回退插桩事件
    # if bt_points:
    #     bt_x = [p[0] for p in bt_points]
    #     bt_y = [p[1] for p in bt_points]
    #     plt.scatter(bt_x, bt_y, marker='v', color='red', s=150, label='backtrack_insert')

    #     # 给每个回退插桩事件单独标注 mode
    #     for (x, y), e in zip(bt_points, backtrack_events):
    #         mode = e.get("mode", "")   # safe_mode / opportunity_mode / risk_mode
    #         plt.text(
    #             x, y + 0.02,           # 往上挪一点，避免盖住点
    #             f"backtrack ({mode})",
    #             ha='center',
    #             va='bottom',
    #             fontsize=7,
    #             color='red'
    #         )

    # # 标记 CS 充电事件
    # if cs_points:
    #     cs_x = [p[0] for p in cs_points]
    #     cs_y = [p[1] for p in cs_points]
    #     plt.scatter(cs_x, cs_y, marker='*', color='red', s=200, label='cs_charge')

    #     for (x, y), e in zip(cs_points, cs_events):
    #         mode = e.get("mode", "")
    #         plt.text(
    #             x, y + 0.02,
    #             f"charge ({mode})",
    #             ha='center',
    #             va='bottom',
    #             fontsize=7,
    #             color='green'
    #         )

    # 在步数图上标出一些关键节点（比如最大 RA）
    max_idx = max(range(len(ra_vals)), key=lambda i: ra_vals[i])
    plt.scatter(steps[max_idx], ra_vals[max_idx], s=150, edgecolor='r',
                facecolor='none', label=f"Max RA @ step {steps[max_idx]} (node {nodes[max_idx]})")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # # ------- 4. 画图：RA vs 时间 -------
    # plt.figure(figsize=(8, 4))
    # plt.plot(times, ra_vals, marker='o', label='RA (per node)')
    # plt.xlabel("Time (minutes)")
    # plt.ylabel("RA value")
    # plt.title(f"{title_prefix} - RA Trend Over Time")

    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()

    plt.show()



class GBACOPlanner:
    def __init__(self, instance_name, file_base_path, clusters_result, vehicle_capacity, soc_max, ra_safe, ra_risk, split_k=0.4, core_ratio=0.93, max_iter=10, removal_ratio=0.3):
        self.instance_name = instance_name
        self.file_path = os.path.join(file_base_path, f"{instance_name}.txt")
        self.instance = EVRPInstance(self.file_path)
        # self.instance_clusters = getattr(clusters_result, instance_name)
        self.instance_clusters = clusters_result
        self.split_k = split_k
        self.core_ratio = core_ratio
        self.max_iter = max_iter
        self.removal_ratio = removal_ratio

        self.vehicle_capacity = vehicle_capacity

        self.energy_model = EnergyModel()
        ra_model = RangeAnxietyModel(soc_max)   # 参数先用默认，后面可以调标定
        self.decoder = Decoder(self.instance.nodes, self.instance.distance_matrix, self.energy_model, 
                               self.instance.cs_ids, self.instance.depot_ids, self.instance.customer_ids,
                               Q_max=soc_max, margin_energy=0.2, radius_km=3.0, 
                               ra_model=ra_model,
                               ra_safe=ra_safe, ra_risk=ra_risk)
        self.localSearch = LocalSearch(self.instance.nodes, self.instance.distance_matrix, self.instance.depot_ids, self.vehicle_capacity, self.removal_ratio, loc_penalty=0.1)

    def _generate_gbs(self, cluster):
        cluster_idx = np.array(list(cluster))
        cluster_coords = np.array([self.instance.nodes[i].location() for i in cluster_idx])

        # # # 1. 聚类 Granular Balls
        gb_model = GbDbscanCluster(cluster_idx, cluster_coords, split_k=self.split_k, core_ratio=self.core_ratio)
        gbs, centers, radii = gb_model.fit()
        
        # df = pd.read_csv(file_path, sep=r'\s+')
        # for i in ['x', 'y', 'demand', 'ready', 'due', 'service']:
        #     df[i] = pd.to_numeric(df[i], errors='coerce')
        # gbs, centers, radii = generate_gbs(df, cluster, k=0.8, merge=1, merge_single_gb=1)
        # # print(gbs, centers, radii)

        # clusters = {idx: set(group) for idx, group in enumerate(gbs)}
        # plot_clusters(clusters, self.instance.nodes, self.instance.depot_ids, self.instance.cs_ids, self.instance.customer_ids)

        gbs_info_list = [
            {"gbs": gbs[i], "center": centers[i], "radius": radii[i]}
            for i in range(len(gbs))
        ]
        return gbs_info_list

    def _plan_gbs_order(self, gbs_info_list):
        # 2. 规划 GB 顺序
        depot_coords = [self.instance.nodes[i].location() for i in self.instance.depot_ids]
        gb_solver = GbPlanning(gbs_info_list, depot_coords, aca_gb_params)
        gbs_route, _, _ = gb_solver.run()

        # # # Because gbs is directionless, set the 0.5 to change the path direction
        # random_number = np.random.rand()
        # if random_number > 0.5:
        #     gbs_route = gbs_route[::-1]
        return gbs_route
    
    def _plan_internal_gbs_order(self, gbs_info_list, gbs_route):
        # Step 1: 调整 gbs 顺序
        gbs_info_list = [gbs_info_list[i] for i in gbs_route]

        if len(gbs_info_list) == 0:
            return []

        routes = []
        # Step 2: 逐个 GB 内部路径规划
        for i in range(len(gbs_info_list)):
            current_gb = gbs_info_list[i]["gbs"]

            if len(current_gb) == 0:
                continue  # 跳过空 GB（可选）

            if len(gbs_info_list) == 1:
                para_depot = 'depart & return'
                prev_last = None
                next_center = None
            elif i == 0:
                para_depot = 'depart'
                prev_last = None
                next_center = gbs_info_list[i + 1]["center"]
            elif i == len(gbs_info_list) - 1:
                para_depot = 'return'
                prev_last = routes[-1][-1]
                next_center = None
            else:
                para_depot = None
                prev_last = routes[-1][-1]
                next_center = gbs_info_list[i + 1]["center"]

            solver = CustomersPlanning(
                self.instance, current_gb, para_depot, prev_last,
                next_center, aca_customer_params
            )
            best_route, _, _ = solver.run()
            routes.append(best_route)

        # 把每个 route[i] 赋值回 gbs_info_list[i]["gbs"]
        for i in range(len(routes)):
            gbs_info_list[i]["gbs"] = routes[i]

        return routes, gbs_info_list

    def _get_nearest_depot(self, customer):
        dist_to_depots = self.instance.distance_matrix[self.instance.depot_ids, customer]
        nearest_depot = self.instance.depot_ids[np.argmin(dist_to_depots)]
        return nearest_depot
    
    def _evaluate1(self, flattened_route_global, demand_scenario):

        route = flattened_route_global.copy()
        route_demand = sum([self.instance.nodes[i].demand for i in route])

        # 插入depot
        start_depot = self._get_nearest_depot([route[0]])
        end_depot = self._get_nearest_depot([route[-1]])
        full_route = [start_depot] + route + [end_depot]
        # print('full_route', full_route)

        # 解码ant_route, 插入充电站
        decode_result = self.decoder.decode_backtrack_charging(full_route, route_demand, demand_scenario)
        # print('decode_result', decode_result)
        # plot_ra_log(self.decoder.ra_log, title_prefix="Vehicle 1")

        (decode_route, travel_dist, travel_time, charging_time, service_time, num_charge,
        updated_Q, updated_departure_time, updated_load) = decode_result

        dispatch_ev = 1
        # 计算 total cost
        costParams = CostParams()
        route_cost, cost_detail = calculate_cost(dispatch_ev, travel_time, charging_time, service_time, costParams)

        return (route_cost, travel_dist, decode_route, num_charge, 
                cost_detail.travel_cost, cost_detail.dispatch_cost, cost_detail.service_cost, cost_detail.charging_cost)


    def _evaluate(self, flattened_route_global, demand_scenario):
        remaining = flattened_route_global.copy()

        total_cost = 0.0
        total_dist = 0.0
        total_num_charge = 0

        travel_cost_sum = 0.0
        dispatch_cost_sum = 0.0
        service_cost_sum = 0.0
        charging_cost_sum = 0.0

        decoded_routes_all = []

        # 防死循环保护
        safety = 0
        SAFETY_MAX = 10_000

        while remaining:
            safety += 1
            if safety > SAFETY_MAX:
                # 兜底，避免极端情况下卡死
                break

            route = remaining.copy()

            # ✅ 用 demand_scenario 计算本车初始载重（比你原来的 deterministic 更一致）
            if demand_scenario is None:
                route_demand = sum(self.instance.nodes[i].demand for i in route)
            else:
                route_demand = sum(demand_scenario.get(i, self.instance.nodes[i].demand) for i in route)

            # 插入depot（外壳），切车回仓由 decoder 内部按“最近depot + due”决定
            start_depot = self._get_nearest_depot([route[0]])
            end_depot = self._get_nearest_depot([route[-1]])
            full_route = [start_depot] + route + [end_depot]

            # 解码：启用 due 切车
            (decode_route, travel_dist, travel_time, charging_time, service_time, num_charge,
            updated_Q, updated_departure_time, updated_load, remaining_customers) = \
                self.decoder.decode_backtrack_charging(
                    full_route, route_demand, demand_scenario,
                    departure_time=0,
                    split_on_due=True
                )

            decoded_routes_all.append(decode_route)

            # 计费（每切出一辆车，都计一次 dispatch）
            dispatch_ev = 1
            costParams = CostParams()
            route_cost, cost_detail = calculate_cost(dispatch_ev, travel_time, charging_time, service_time, costParams)

            total_cost += route_cost
            total_dist += travel_dist
            total_num_charge += num_charge

            travel_cost_sum += cost_detail.travel_cost
            dispatch_cost_sum += cost_detail.dispatch_cost
            service_cost_sum += cost_detail.service_cost
            charging_cost_sum += cost_detail.charging_cost

            # 更新 remaining
            remaining = remaining_customers

            # 如果 decoder 没有推进（remaining 没变），强制去掉一个点避免死循环
            if remaining and remaining == route:
                remaining = remaining[1:]

        return (total_cost, total_dist, decoded_routes_all, total_num_charge,
                travel_cost_sum, dispatch_cost_sum, service_cost_sum, charging_cost_sum)



    def _evaluate_clusters(self, flat_routes, demand_scenario):
        """对每个簇解码+计费，返回聚合结果与分项（包括正向与反向）"""
        total_cost = 0.0
        decoded_routes, routes_cost, routes_dist = [], [], []
        total_num_charge = 0
        travel_cost_list, dispatch_cost_list, service_cost_list, charging_cost_list = [], [], [], []

        for cid, route in flat_routes.items():
            # 正向路径评估
            (cost_fwd, dist_fwd, decode_fwd, num_charge_fwd,
            travel_fwd, dispatch_fwd, service_fwd, charge_fwd) = self._evaluate(route, demand_scenario)
            # 反向路径评估
            reversed_route = list(reversed(route))
            (cost_bwd, dist_bwd, decode_bwd, num_charge_bwd,
            travel_bwd, dispatch_bwd, service_bwd, charge_bwd) = self._evaluate(reversed_route, demand_scenario)

            # 选择成本更低的路径
            if cost_bwd < cost_fwd:
                route_cost, travel_dist = cost_bwd, dist_bwd
                decode_route = decode_bwd
                num_charge = num_charge_bwd
                travel_cost = travel_bwd
                dispatch_cost = dispatch_bwd
                service_cost = service_bwd
                charging_cost = charge_bwd
            else:
                route_cost, travel_dist = cost_fwd, dist_fwd
                decode_route = decode_fwd
                num_charge = num_charge_fwd
                travel_cost = travel_fwd
                dispatch_cost = dispatch_fwd
                service_cost = service_fwd
                charging_cost = charge_fwd

            # 汇总
            decoded_routes.extend(decode_route)   # 因为 decode_route 现在是 list of vehicle routes

            routes_cost.append(route_cost)
            routes_dist.append(travel_dist)
            total_num_charge += num_charge
            travel_cost_list.append(travel_cost)
            dispatch_cost_list.append(dispatch_cost)
            service_cost_list.append(service_cost)
            charging_cost_list.append(charging_cost)
            total_cost += route_cost

        return {
            "decoded_routes": decoded_routes,
            "routes_cost": routes_cost,
            "routes_dist": routes_dist,
            "total_num_charge": total_num_charge,
            "total_cost": total_cost,
            "travel_cost_list": travel_cost_list,
            "dispatch_cost_list": dispatch_cost_list,
            "service_cost_list": service_cost_list,
            "charging_cost_list": charging_cost_list,
        }
    

    def rebuild_gbs_info_list(self, new_gb_routes):
        """
        重建每个 cluster 的 gbs_info_list（gbs + center + radius）

        参数:
            new_gb_routes: dict[int, list[list[int]]]，每个 cluster 下多个 granule，每个 granule 是一个客户编号列表
            customer_data: dict[int, Node]，包含每个客户的位置数据，要求每个 Node 有 .location() 方法

        返回:
            dict[int, list[dict]]，每个 cluster 下的 gbs_info_list
        """
        rebuilt_info = {}
        for cid, gbs in new_gb_routes.items():
            cluster_info_list = []
            for gb in gbs:
                coords = np.array([self.instance.nodes[i].location() for i in gb])
                center = np.mean(coords, axis=0)
                radius = np.max(np.linalg.norm(coords - center, axis=1)) if len(gb) > 1 else 0.0

                cluster_info_list.append({
                    "gbs": gb,
                    "center": center,
                    "radius": radius
                })

            rebuilt_info[cid] = cluster_info_list

        return rebuilt_info

    def _detect_gbs_shift(self, gbs_cache, routes, removed_customers, member_ratio_thresh=0.2):
  
        old_assign = gbs_cache["assign"]  # customer_id → old_cid 映射
        new_assign = {}





        to_rebuild = set()
        for cid in affected_cids:
            prev = gbs_cache.get(cid, {"members": set()})["members"]
            curr = set(flat_routes.get(cid, []))
            if not prev and not curr:
                continue
            change = 1.0 - (len(prev & curr) / max(1, len(prev | curr)))
            if change >= member_ratio_thresh:
                to_rebuild.add(cid)
        return to_rebuild
    
    def _cross_cluster_LS(self, flat_routes, removal_ratio=0.1, alpha=0.1, seed=None):
        """跨簇 LS：各簇内移除一批相关点 → 跨簇全局最小增量插回（含仓库边）"""
        rng = np.random.default_rng(seed)
        M = self.instance.distance_matrix
        depots = self.instance.depot_ids
        nodes = self.instance.nodes

        def nearest_depot(x):
            d = M[depots, x]; return depots[int(np.argmin(d))]

        def delta_insert(route, pos, node):
            # old
            if not route: old = 0.0
            elif pos == 0:
                ds = nearest_depot(route[0]); old = float(M[ds, route[0]])
            elif pos == len(route):
                dt = nearest_depot(route[-1]); old = float(M[route[-1], dt])
            else:
                old = float(M[route[pos-1], route[pos]])
            # new
            if not route:
                d0 = nearest_depot(node); new = float(M[d0, node] + M[node, d0])
            elif pos == 0:
                d0 = nearest_depot(node); new = float(M[d0, node] + M[node, route[0]])
            elif pos == len(route):
                d1 = nearest_depot(node); new = float(M[route[-1], node] + M[node, d1])
            else:
                new = float(M[route[pos-1], node] + M[node, route[pos]])
            L = len(route); pos_pen = (pos/(L+1)) if L>0 else 0.0
            return (new - old) + alpha * pos_pen

        new_routes = {cid: r.copy() for cid, r in flat_routes.items()}
        affected = set()
        to_reinsert = []

        # 全局 d_max 供归一化（仅用于你“相关性”指标）
        all_nodes = [n for r in new_routes.values() for n in r]
        if all_nodes:
            d_max = max(float(M[i, k]) for i in all_nodes for k in all_nodes if i != k)
            d_max = d_max if d_max > 0 else 1.0
        else:
            d_max = 1.0

        def rd(i, j): return float(M[i, j]) / d_max

        # 1) 各簇内移除
        for cid, route in list(new_routes.items()):
            n = len(route)
            if n == 0: continue
            num_removed = max(1, int(np.ceil(n * removal_ratio)))
            order = route.copy(); removed = []

            first_idx = int(rng.integers(low=0, high=len(order)))
            seed_node = order[first_idx]; removed.append(seed_node); order.pop(first_idx)

            while len(removed) < num_removed and order:
                cr = removed[int(rng.integers(low=0, high=len(removed)))]
                # 相关性 = 1/(rd + 1) —— “同段奖”恒为1（簇内）
                sims = [(cand, 1.0/(rd(cr, cand)+1.0)) for cand in order]
                sims.sort(key=lambda x: x[1], reverse=True)
                chosen = sims[0][0]
                removed.append(chosen); order.remove(chosen)

            if removed:
                affected.add(cid)
                S = set(removed)
                new_routes[cid] = [x for x in new_routes[cid] if x not in S]
                for v in removed:
                    to_reinsert.append((cid, v))

        # 2) 跨簇插回（高需求优先）
        to_reinsert.sort(key=lambda t: nodes[t[1]].demand, reverse=True)
        for cid_from, node in to_reinsert:
            best = (float('inf'), None, None)  # gain, cid, pos
            for cid, r in new_routes.items():
                L = len(r)
                for pos in range(L+1):
                    g = delta_insert(r, pos, node)
                    if g < best[0]:
                        best = (g, cid, pos)
            if best[1] is None:
                new_routes[cid_from].append(node); affected.update([cid_from])
            else:
                new_routes[best[1]].insert(best[2], node); affected.update([best[1], cid_from])

        return new_routes, affected

    def _rebuild_gbs_subset(self, flat_routes, cand_cids, run_upper_aco=True, run_lower_aco=True):
        """仅对 cand_cids 重建 GBS，并按需跑 ACO；返回更新后的 flat_routes 与新的 cache 条目"""
        for cid in cand_cids:
            route = flat_routes.get(cid, [])
            if not route:
                continue
            cluster = set(route)
            # ① GBS
            gbs_dict = self._generate_gbs(cluster)                       # GbDbscanCluster.fit():contentReference[oaicite:7]{index=7}
            # ② 上层 ACO（可开关）
            if run_upper_aco:
                gb_seq = self._plan_gbs_order(gbs_dict)                  # GbPlanning.run():contentReference[oaicite:8]{index=8}
            else:
                gb_seq = list(gbs_dict.keys())
            # ③ 下层 ACO（可开关）
            if run_lower_aco:
                routes = self._plan_internal_gbs_order(gbs_dict, gb_seq) # CustomersPlanning.run():contentReference[oaicite:9]{index=9}
            else:
                # 退化到 GBS 内的原始顺序
                routes = [gbs_dict[g]["gbs"] for g in gb_seq]
            flat_routes[cid] = [n for r in routes for n in r]
        return flat_routes



    def run_cross_cluster(self, max_iter=30, patience=5, 
                          demand_scenario=None, seed=None):
        rng = np.random.default_rng(seed)

        best = None
        no_improve = 0

        for iter in range(1, max_iter + 1):
            # === A) 每轮都重新生成 GBS + 两层 ACO ===
            routes_by_clusters = {}
            for cid, cluster in self.instance_clusters.items():
                gbs_dict = self._generate_gbs(cluster)
                gb_seq = self._plan_gbs_order(gbs_dict)
                routes, _ = self._plan_internal_gbs_order(gbs_dict, gb_seq)
                routes_by_clusters[cid] = routes

            flat_routes = {
                cid: [n for r in routes for n in r]
                for cid, routes in routes_by_clusters.items()
            }
            print('flat_routes', flat_routes)

            coordinates = [node.location() for node in self.instance.nodes]
            routes_to_plot = list(flat_routes.values())
            plot_routes(coordinates, routes_to_plot,
                        depot_list=instance.depot_ids,
                        cs_list=instance.cs_ids,
                        customer_list=instance.customer_ids,
                        title="Flat routes by cluster",
                        annotate=False)
            
            print('routes_by_clusters', routes_by_clusters)
            # === B) 局部扰动（跨簇 LS）===
            flat_route, LS_routes, removed_customers, new_gb_routes = \
                self.localSearch.fit_cross_clusters(flat_routes, routes_by_clusters)
            LS_routes = {i: route for i, route in enumerate(LS_routes)}
            print('LS_routes', LS_routes)

            # === C) 评估新解 ===
            cand = self._evaluate_clusters(LS_routes, demand_scenario=demand_scenario)
            cand["flat_routes"] = {cid: r.copy() for cid, r in LS_routes.items()}
            # print('cand["flat_routes"]', cand["flat_routes"])

            if best is None or cand["total_cost"] + 1e-9 < best["total_cost"]:
                best = cand
                no_improve = 0
                # print(no_improve)
            else:
                no_improve += 1
                # print(no_improve)
                if no_improve >= patience:
                    break

        return (best["decoded_routes"], best["routes_cost"], best["routes_dist"],
                best["total_num_charge"], best["travel_cost_list"],
                best["dispatch_cost_list"], best["service_cost_list"],
                best["charging_cost_list"])



# 在这个前提下，仍然可以实现“切车 + 新车继续”，办法是做成一个外层循环：规划一条长路径 → 评估找到停止点 → 固化前缀为一辆车 → 对剩余客户重新规划 → 再评估 → …。
# 这完全符合你说的“得到整体路径，然后评估，看到哪个节点停止，然后派新车”。
 
if __name__ == '__main__':
    # ========== 参数设置 ==========
    soc_max = 60
    ra_safe=0.1
    ra_risk=0.7

    instance_name = 'pr19_evrp'
    base_path = r"D:\02_Research\DataSet\C-mdvrptw-improved"
    
    # instance_name = 'c204_21'
    # base_path = r"D:\02_Research\DataSet\evrptw_instances_LijunFan\large_instances(100customer21cs_10)"
    
    file_path = os.path.join(base_path, f"{instance_name}.txt")

    vehicle_capacity = capacity_map[instance_name]

    # 设置重复运行次数
    N_RUNS = 1

    # ========== 存储结果 ==========
    results = {
        "all_routes": [],
        "routes_dist": [],
        "routes_cost": [],
        "dispatch_cost": [],
        "travel_cost": [],
        "service_cost": [],
        "charging_cost": [],
        "routes_num_charge": [],
        "running_time": []
    }

    # --- 加载实例 ---
    instance = EVRPInstance(file_path)

    # ========= 1) 构造随机需求参数：mu, sigma =========
    rng_global = np.random.default_rng(12345)  # 固定一个全局 seed，方便复现

    customer_ids = instance.customer_ids
    base_demands = {i: instance.nodes[i].demand for i in customer_ids}

    mu = {}     # 均值
    sigma = {}  # 标准差
    for i in customer_ids:
        q_i = base_demands[i]
        mu[i] = q_i
        r_i = rng_global.uniform(0.0, 1.0/3.0)   # 在 [0, 1/3] 之间均匀
        sigma[i] = r_i * q_i
    

    # ========== 多次运行 ==========
    for run_id in range(N_RUNS):
        start_time = time.time()

        # --- 每个 run 单独的随机数发生器（包含算法 + 需求）---
        rng = np.random.default_rng(seed=1000 + run_id)

        # 2) 为这一轮实验采样一份随机需求场景
        demand_scenario = {}
        for i in customer_ids:
            m = mu[i]
            s = sigma[i]

            # 正态采样
            d = rng.normal(loc=m, scale=s)

            # 截断：不允许负数
            d = max(1.0, d)   # 至少 1

            # 四舍五入到整数（如果你的需求是整数）
            d = round(d)

            # 不要超过车辆容量
            d = min(d, vehicle_capacity)

            demand_scenario[i] = d
        # print('demand_scenario', demand_scenario)

        # demand_scenario = {22: 10, 23: 25, 24: 14, 25: 10, 26: 8, 27: 23, 28: 24, 29: 18, 30: 12, 31: 8, 32: 9, 33: 25, 34: 25, 35: 10, 36: 36, 37: 35, 38: 20, 39: 18, 40: 10, 41: 10, 42: 20, 43: 20, 44: 7, 45: 10, 46: 36, 47: 6, 48: 10, 49: 19, 50: 10, 51: 13, 52: 27, 53: 28, 54: 23, 55: 21, 56: 9, 57: 13, 58: 17, 59: 23, 60: 18, 61: 11, 62: 12, 63: 19, 64: 11, 65: 8, 66: 10, 67: 26, 68: 10, 69: 10, 70: 10, 71: 10, 72: 10, 73: 10, 74: 17, 75: 36, 76: 10, 77: 26, 78: 39, 79: 31, 80: 9, 81: 18, 82: 10, 83: 23, 84: 43, 85: 11, 86: 11, 87: 10, 88: 10, 89: 9, 90: 9, 91: 29, 92: 21, 93: 10, 94: 7, 95: 38, 96: 19, 97: 13, 98: 11, 99: 21, 100: 11, 101: 11, 102: 34, 103: 21, 104: 10, 105: 25, 106: 31, 107: 8, 108: 17, 109: 29, 110: 10, 111: 10, 112: 10, 113: 20, 114: 67, 115: 7, 116: 31, 117: 8, 118: 28, 119: 22, 120: 10, 121: 23}


        # 运行 clustering 得到 clusters_result 结果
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
        plot_clusters(clusters, instance.nodes, instance.depot_ids, instance.cs_ids, instance.customer_ids)
        print('clusters', clusters)

        solver = GBACOPlanner(instance_name, base_path, clusters, vehicle_capacity, soc_max, ra_safe, ra_risk)

        # # 直接使用 clusters_result 结果
        # solver = GBACOPlanner(instance_name, base_path, clusters_result, vehicle_capacity, soc_max, ra_safe, ra_risk)
        
        
        routes, routes_cost, routes_dist, routes_num_charge, travel_cost_list, dispatch_cost_list, service_cost_list, charging_cost_list = solver.run_cross_cluster(
            demand_scenario=demand_scenario, seed=1000 + run_id
            ,max_iter=30
            )

        end_time = time.time()
        running_time = end_time - start_time

        print(run_id, sum(routes_cost))
        
        # --- 存储结果（取总和/汇总值） ---
        results["all_routes"].append(routes)
        results["routes_dist"].append(sum(routes_dist))
        results["routes_cost"].append(sum(routes_cost))
        results["dispatch_cost"].append(sum(dispatch_cost_list))
        results["travel_cost"].append(sum(travel_cost_list))
        results["service_cost"].append(sum(service_cost_list))
        results["charging_cost"].append(sum(charging_cost_list))
        results["routes_num_charge"].append(sum(routes_num_charge) if isinstance(routes_num_charge, list) else routes_num_charge)
        results["running_time"].append(running_time)

    # ========== 统计结果 ==========
    print('Instance:', instance_name)
    print(f"\n===== Final Results over {N_RUNS} runs =====")

    # 找到最佳解（以 routes_cost 最小为准）
    best_idx = np.argmin(results["routes_cost"])
    print("Best run index =", best_idx)
    print("Best routes =", results["all_routes"][best_idx])

    # 输出每个指标的统计
    for key, values in results.items():
        if key == "all_routes":
            continue  # 不对路径做统计
        arr = np.array(values)
        print(f"{key:15s} -> mean: {arr.mean():.2f}, best: {arr.min():.2f}, worst: {arr.max():.2f}, std: {arr.std():.2f}")
    

    # ===== 画出最佳路线 =====
    best_routes = results["all_routes"][best_idx]
    coordinates = [node.location() for node in instance.nodes]

    plot_routes(
        coordinates=coordinates,
        routes=best_routes,
        depot_list=instance.depot_ids,
        cs_list=instance.cs_ids,
        customer_list=instance.customer_ids,
        title=f"Best Routes of {instance_name}",
        annotate=False
    )



    # soc_anxiety = [1]

    # for anxiety in soc_anxiety:
    #     print('anxiety', anxiety)
    #     base_path = r"D:\02_Research\DataSet\evrptw_instances_LijunFan\large_instances(100customer21cs_10)\123"
    #     N_RUNS = 20

    #     summary_results = []

    #     for file_name in os.listdir(base_path):
    #         if not file_name.endswith(".txt"):
    #             continue

    #         instance_name = file_name.replace(".txt", "")
    #         file_path = os.path.join(base_path, file_name)

    #         results = {
    #             "all_routes": [],
    #             "routes_dist": [],
    #             "routes_cost": [],
    #             "dispatch_cost": [],
    #             "travel_cost": [],
    #             "service_cost": [],
    #             "charging_cost": [],
    #             "routes_num_charge": [],
    #             "running_time": []
    #         }

    #         for run_id in range(N_RUNS):
    #             start_time = time.time()

    #             instance = EVRPInstance(file_path)
    #             solver = GBACOPlanner(instance_name, base_path, clusters_result, anxiety)
    #             routes, routes_cost, routes_dist, routes_num_charge, travel_cost_list, dispatch_cost_list, service_cost_list, charging_cost_list = solver.run_cross_cluster()

    #             end_time = time.time()
    #             running_time = end_time - start_time
    #             print('run_id', run_id, sum(routes_cost))

    #             results["all_routes"].append(routes)
    #             results["routes_dist"].append(sum(routes_dist))
    #             results["routes_cost"].append(sum(routes_cost))
    #             results["dispatch_cost"].append(sum(dispatch_cost_list))
    #             results["travel_cost"].append(sum(travel_cost_list))
    #             results["service_cost"].append(sum(service_cost_list))
    #             results["charging_cost"].append(sum(charging_cost_list))
    #             results["routes_num_charge"].append(sum(routes_num_charge) if isinstance(routes_num_charge, list) else routes_num_charge)
    #             results["running_time"].append(running_time)

    #         best_idx = np.argmin(results["routes_cost"])
    #         best_routes = results["all_routes"][best_idx]

    #         row = {"instance": instance_name, "Best routes": str(best_routes)}

    #         for key, values in results.items():
    #             if key == "all_routes":
    #                 continue
    #             arr = np.array(values)
    #             row[key] = f"mean: {arr.mean():.2f}, best: {arr.min():.2f}, worst: {arr.max():.2f}, std: {arr.std():.2f}"

    #         summary_results.append(row)

    #         print('file_name', file_name, '完成')

    #     # 保存到单独文件
    #     df = pd.DataFrame(summary_results)
    #     output_path = os.path.join(r"D:\02_Research\DataSet\evrptw_instances_LijunFan", f"final_results_summary_style_anxiety_{anxiety}.xlsx")
    #     df.to_excel(output_path, index=False)

    #     print(f"保存完成 (soc_anxiety={anxiety}):", output_path)
















