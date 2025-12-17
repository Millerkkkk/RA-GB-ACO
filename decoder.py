#  coding: UTF-8  #
'''
@Project     : decoder
@File        : evaluate.py
@IDE         : VSCode
@Author      : Yingkai
@Date        : 2025/08/08 15:29
'''



import numpy as np
from collections import namedtuple

from RA_model.RA import RangeAnxietyModel



# =========================
# 能耗模型
# =========================
class EnergyModel:
    def __init__(self, phi_motor=1.184692, phi_battery=1.112434, g=9.8, theta_ij = 0,
                 C_r=0.012, L=3000, R=0.7, A=3.8, rho=1.2041):
        """
        初始化能耗模型参数
        :param phi_motor: 驱动电机输出效率系数 (φ^d)
        :param phi_battery: 电池输出效率系数 (φ^a)
        :param g: 重力加速度 (m/s^2)
        :param theta_ij: 路段坡度 (弧度)
        :param C_r: 滚动阻力系数
        :param L: 车辆自重 (kg)
        :param R: 空气阻力系数 (Cd)
        :param A: 车辆正面迎风面积 (m^2)
        :param rho: 空气密度 (kg/m^3)
        """
        self.phi_motor = phi_motor
        self.phi_battery = phi_battery
        self.g = g
        self.theta_ij = theta_ij
        self.C_r = C_r
        self.L = L
        self.R = R
        self.A = A
        self.rho = rho

    def calculate_energy_consumption(self, u_ijk, v_ijk_R, t_ijk_R):
        """
        计算电动车在路段 (i,j) 上的能量消耗
        Args:
            u_ijk (float): 电动车在路段 (i,j) 上的实时载荷, kg
            v_ijk_R (float): 电动车在路段 (i,j) 上的行驶速度, km/h
            t_ijk_R (float): 电动车在路段 (i,j) 上的行驶时间, h
        Returns:
            float: 消耗的能量
        """
        # The rolling and air resistance components of energy consumption 滚动阻力 + 坡度阻力
        resistance_energy = (self.g * np.sin(self.theta_ij) + self.C_r * self.g * np.cos(self.theta_ij)) * (self.L + u_ijk) / 3600.0
        # The aerodynamic drag component of energy consumption 空气阻力
        aerodynamic_drag_energy = (self.R * self.A * self.rho * (v_ijk_R ** 2)) / 76140.0
        # Total energy consumption for the EV 总能耗
        e_ijk_R = self.phi_motor * self.phi_battery * (resistance_energy + aerodynamic_drag_energy) * v_ijk_R * t_ijk_R
        return e_ijk_R
    
    def calculate_one_node_energy_time(self, distance, departure_time, u_ijk):
        max_minutes = 1440  # 一天 = 1440 分钟
        period_length = 60  # 每段 60 分钟（1 小时）
        total_energy = 0.0
        total_travel_time = 0.0
        remaining_distance = distance
        travel_speed = 0

        while remaining_distance > 0:
            # Converting time to 24-hour format
            current_time = departure_time % max_minutes
            period = int(current_time // period_length)
            period_end = (period + 1) * period_length

            current_hour = (departure_time / 60) % 24
            if 0 <= current_hour <= 2 or 10 <= current_hour <= 12:
                travel_speed = 30
            else:
                travel_speed = 60

            # Calculates the travel time in the current time period
            time_available = period_end - current_time
            max_travel_time = remaining_distance / travel_speed * 60.0  # → 以分钟计算
            t_ijk_R = min(time_available, max_travel_time)  # 本段行驶时间（分钟）

            # Calculate the energy consumption in the current time period
            energy_this_period = self.calculate_energy_consumption(u_ijk, travel_speed, t_ijk_R / 60.0)  # 转为小时

            # Update
            total_energy += energy_this_period
            total_travel_time += t_ijk_R
            remaining_distance -= travel_speed * (t_ijk_R / 60.0)
            departure_time += t_ijk_R

        return total_energy, total_travel_time, travel_speed

    def calculate_charging_time(self, q_ik):
        charging_time = max(q_ik, 0.0)     # 防止负值
        return charging_time * 60 / (0.9 * 60)  # 分钟



# =========================
# Decoder 解码器 (把ant_route 解码为插入cs后的完整route)
# =========================
class Decoder:
    def __init__(self, all_nodes, dist_matrix, energy_model, 
                 cs_ids, depot_ids, customer_ids,
                 Q_max=60, margin_energy=0.5, radius_km=3.0,
                 ra_model: RangeAnxietyModel | None = None,
                 ra_safe=0.3, ra_risk=0.7):
        self.all_nodes = all_nodes
        self.dist_matrix = dist_matrix
        self.energy_model = energy_model
        self.cs_ids = cs_ids
        self.depot_ids = depot_ids
        self.customer_ids = customer_ids
        self.Q_max = Q_max
        self.margin_energy = margin_energy
        self.radius_km = radius_km
        # self.low_soc = self.Q_max * soc_anxiety
        self.EPS = 1e-9  # 浮点容差，避免边界抖动

        self.node_to_nearest_cs = self._build_all_nearest_cs_map()

        # === RA 相关 ===
        self.ra_model = ra_model        # 续航焦虑模型（RangeAnxietyModel）
        self.ra_safe = ra_safe          # R < ra_safe：安全区
        self.ra_risk = ra_risk          # R >= ra_risk：风险区
        self.ra_log = []                # 每次解码记录一条 RA 轨迹
    
    def _build_all_nearest_cs_map(self):
        """
        为每个节点（客户 + depot）找到最近的充电站 CS，返回映射字典：
        {node_id: nearest_cs_id}
        """
        nearest_cs_map = {}
        for node in range(len(self.all_nodes)):
            min_dist = float('inf')
            closest_cs = None
            for cs in self.cs_ids:
                d = self.dist_matrix[node, cs]
                if d < min_dist:
                    min_dist = d
                    closest_cs = cs
            nearest_cs_map[node] = closest_cs
        return nearest_cs_map

    def _get_nearest_cs(self, customer):
        dist_to_css = self.dist_matrix[self.cs_ids, customer]
        nearest_cs = self.cs_ids[np.argmin(dist_to_css)]
        return nearest_cs
    
    def _estimate_partial_charge(self, cs_index_in_route, route, Q_remain, departure_time, load):
        """
        预测从当前充电站 curr_cs 出发，到达最终 depot 的整段路径能耗。
        如果预计能耗 > Q_max，则充满；
        否则按需充电，返回 required_charge 和 charge_time。
        """
        # print('0000000000000000000000000000000000000000000000000000000000000000000000000')
        # print('cs_index_in_route', cs_index_in_route, route)
        Q_max = self.Q_max
        margin = self.margin_energy      # 安全余量（若你的业务允许“刚好到达”即可，可将 margin 设为 0）

        total_energy_needed = 0.0
        temp_departure = departure_time
        temp_load = load

        # 从 curr_cs 出发，到达 route[i+1:] 全部节点，包括终点
        for j in range(cs_index_in_route, len(route)-1):
            prev_node = route[j]
            curr_node = route[j+1]

            dist = self.dist_matrix[prev_node, curr_node]
            energy, travel_time, _ = self.energy_model.calculate_one_node_energy_time(
                dist, temp_departure, temp_load
            )

            total_energy_needed += energy
            temp_departure += travel_time

            # 到客户点服务 + 卸货
            service_time = self.all_nodes[curr_node].service_time
            demand = self.all_nodes[curr_node].demand

            temp_departure += service_time
            temp_load -= demand

        total_energy_needed += margin

        # 计算所需充电量
        theoretical_required = max(0.0, total_energy_needed - Q_remain)
        required_charge = min(Q_max - Q_remain, theoretical_required)

        charge_time = self.energy_model.calculate_charging_time(required_charge)

        return required_charge, charge_time

    def _build_anchor_cs_map(self, route):
        """
        为每个节点找一个 3km 内的 CS（取最近/能量最小的一个），形成 {node: cs} 映射。
        """
        anchor_cs = {}
        for n in route:
            best = None
            best_d = float('inf')
            for cs in self.cs_ids:
                d = self.dist_matrix[n, cs]
                if d <= self.radius_km and d < best_d:
                    best = cs
                    best_d = d
            if best is not None:
                anchor_cs[n] = best
        return anchor_cs

    def _insert_nearest_cs(self, prev_idx, prev_node, route, Q, departure_time, load):
        """
        在路径中某个节点后面插入一个可达的最近充电站（CS），并返回插入后的相关状态（到达时间、剩余电量等）。这是为了避免因为电量不足导致的路径中断或死循环。
        """
        best = float('inf')
        selected_cs = None
        for cs in self.cs_ids:
            to_cs_dist = self.dist_matrix[prev_node, cs]
            to_cs_energy, to_cs_time, _ = self.energy_model.calculate_one_node_energy_time(to_cs_dist, departure_time, load)
            if Q + self.EPS >= to_cs_energy and to_cs_dist < best:
                best = to_cs_dist
                selected_cs = (cs, to_cs_time, to_cs_energy, to_cs_dist)
        if not selected_cs:
            return None
        cs, time_to_cs, energy_to_cs, dist_to_cs = selected_cs
        # 插 cs
        route.insert(prev_idx, cs)
        time_arrival_cs = departure_time + time_to_cs
        Q_arrival_cs = Q - energy_to_cs
        return (cs, time_arrival_cs, Q_arrival_cs, dist_to_cs, time_to_cs)

    def _can_reach_final_depot(self, cs_index_in_route, route, Q_after_charge, departure_time, load):
        "判断从某个充电站出发，在当前路径结构下，是否可以不再进桩直接完成剩余路径直到终点 depot。"
        "用于判断是否可以安全启用 “锁定直奔终点模式”，从而跳过之后 curr → CS 的路径检查"
        Q = Q_after_charge
        t = departure_time
        l = load
        for i in range(cs_index_in_route, len(route) - 1):
            u, v = route[i], route[i + 1]
            dist = self.dist_matrix[u, v]
            e, dt, _ = self.energy_model.calculate_one_node_energy_time(dist, t, l)
            if Q + self.EPS < e:
                return False
            Q -= e
            t += dt
            t += self.all_nodes[v].service_time
            l -= self.all_nodes[v].demand
        return True

    def _to_nearest_cs(self, prev_node, Q_at_prev, t_depart_prev, load_prev):
            nearest_cs = self.node_to_nearest_cs[prev_node]
            d = self.dist_matrix[prev_node, nearest_cs]
            e, dt, _ = self.energy_model.calculate_one_node_energy_time(d, t_depart_prev, load_prev)
            if Q_at_prev + self.EPS >= e:
                return (nearest_cs, d, e, dt)
            return None

    def _ra_mode(self, ra):
        """根据当前 RA 值把状态分成三类：safe / opportunity / risk。"""
        if self.ra_model is None:
            return "safe_mode"  # 没有模型就当作不焦虑

        if ra >= self.ra_risk:
            return "risk_mode"
        elif ra < self.ra_safe:
            return "safe_mode"
        else:
            return "opportunity_mode"

    def decode_backtrack_charging3(self, route, load, departure_time=0):
        """
        EV 路径解码（前瞻 + 回退插桩策略）+ low_soc_mode 模式调试输出
        """
        print('111111111111111111111111111111111111111111111111111111111111111111')
        print(route)
        Q = self.Q_max
        EPS = self.EPS
        INF = float("inf")
        # 是否锁定“直奔终点模式”
        lock_to_depot = False
        # 查找cs附近的客户节点
        self.cs_in_3km_node = self._build_anchor_cs_map(route[1:-1])  # {node: nearest_cs}， route[1:-1]：去掉首尾depot
        # print('self.cs_in_3km_node', self.cs_in_3km_node)

        # 判断是否多次在同一个位置插入同一个cs，说明路径不可行
        cs_insert_counter = {}  # key: (prev_node, cs_id), value: 次数
        MAX_SAME_CS_PER_POS = 1  # 在同一个 prev_node 后面插同一个 CS 超过 1 次就判不可行
        
        total_charging_time = 0.0
        total_travel_time = 0.0
        total_service_time = 0.0
        total_dist = 0.0
        num_charge = 0

        self.ra_log = []
        # 初始 RA
        seg_Qtr = 0.0          # 从“上次充电”以来累计消耗的电量
        seg_Ttr = 0.0          # 从“上次充电”以来累计行驶时间（分钟）
        ra = 0.0               # 当前 RA 值（基于 seg_Qtr / seg_Ttr）
        

        state_log = []
        i = 1
        while i < len(route):
            prev_node = route[i - 1]
            curr_node = route[i]
            print(f"\n[{i}] 当前处理: {prev_node} → {curr_node}, 当前电量: {Q:.2f}, 负载: {load}, 出发时间: {departure_time:.2f}")
            print(route)
            # 记录快照（用于回退）
            state_log.append({
                "prev_i": i - 1,
                "route": route[:],
                "Q": Q,
                "departure_time": departure_time,
                "load": load,
                'total_travel_time': total_travel_time, 
                'total_service_time': total_service_time, 
                'total_charging_time': total_charging_time, 
                'total_dist': total_dist,
                'seg_Qtr': seg_Qtr,
                'seg_Ttr': seg_Ttr
            })

            # === 1) 根据当前 RA 值判定模式 ===
            ra_mode = self._ra_mode(ra)

            # === 2) risk_mode：直接去最近 CS 充电 ===
            if (not lock_to_depot) and (ra_mode == 'risk_mode') and (prev_node not in self.cs_ids):
                cs_result = self._to_nearest_cs(prev_node, Q, departure_time, load)
                # _to_nearest_cs: 返回 (cs_id, dist, energy, time) 或 None
                if cs_result is not None:
                    cs_id, to_cs_dist, to_cs_energy, to_cs_time = cs_result

                    # 同一位置多次插入同一个 CS 的检测，避免死循环
                    key = (prev_node, cs_id)
                    cs_insert_counter[key] = cs_insert_counter.get(key, 0) + 1
                    if cs_insert_counter[key] > MAX_SAME_CS_PER_POS:
                        # 认为这条路径在当前策略下不可行
                        return (
                            route, INF, INF, INF, INF, INF, INF, INF, INF
                        )

                    # 在 prev_node 后插入 CS：route ... prev_node, cs_id, curr_node, ...
                    route.insert(i, cs_id)

                    # 这里只是“改路径”，不立刻更新 Q / 时间；
                    # 下一轮 while 会处理 prev_node -> cs_id 的行驶和在 CS 上的充电
                    self.ra_log.append({
                        "event": "risk_insert",
                        "insert_node": cs_id,
                        "after_node": prev_node,
                        "target_node": curr_node,
                        "Q": Q,
                        "time": departure_time,
                        "mode": ra_mode
                    })

                    print(f"⚠️ risk_mode：在 {prev_node} 后主动插入 CS[{cs_id}] 准备充电（RA={ra:.3f}）")

                    # 插完就重新进入下一轮（从同一个 i 开始，但 curr_node 变成 cs_id）
                    continue

            # === 3) 焦虑插桩：只做“位置选择 + 插入”，不做任何状态更新 ----------------
            if (not lock_to_depot) and ra_mode == 'opportunity_mode' and (curr_node in self.cs_in_3km_node):
                cs_id = self.cs_in_3km_node[curr_node]
                # print(f"💡 当前节点 {curr_node} 附近有焦虑插桩可用 CS: {cs_id}")

                # 邻接去重：若已经是 [prev, cs, curr] 或 [prev, curr, cs]，则不重复插
                already_before = (route[i-1] == cs_id) if i-1 >= 0 else False
                already_after  = (i+1 < len(route) and route[i+1] == cs_id)

                inserted_now = False
                if (not already_before) and (not already_after):
                    next_node = route[i+1] if i+1 < len(route) else None
                    # 以距离增量选择前插/后插
                    d_prev_cs   = self.dist_matrix[prev_node, cs_id]
                    d_cs_curr   = self.dist_matrix[cs_id,   curr_node]

                    d_prev_curr = self.dist_matrix[prev_node, curr_node]
                    d_curr_cs   = self.dist_matrix[curr_node, cs_id]

                    if next_node is not None:
                        d_curr_next = self.dist_matrix[curr_node, next_node]
                        d_cs_next   = self.dist_matrix[cs_id,    next_node]
                        # 比较四段：prev-cs-curr-next vs prev-curr-cs-next
                        insert_before_cost = d_prev_cs + d_cs_curr + d_curr_next
                        insert_after_cost  = d_prev_curr + d_curr_cs + d_cs_next
                    else:
                        # 没有 next：退化成三段比较
                        insert_before_cost = d_prev_cs + d_cs_curr
                        insert_after_cost  = d_prev_curr + d_curr_cs

                    if insert_before_cost  + self.EPS < insert_after_cost:
                        route.insert(i, cs_id)
                        inserted_now = True
                        # print("前插 CS", cs_id)
                    else:
                        route.insert(i+1, cs_id)
                        inserted_now = True
                        # print("后插 CS", cs_id)

                # 只插不算：回到同一 prev（i 不变），下一轮再统一推进
                if inserted_now:
                    continue

            # === 4) 常规前进 prev → curr ===
            dist = self.dist_matrix[prev_node, curr_node]
            energy_needed, travel_time, _ = self.energy_model.calculate_one_node_energy_time(dist, departure_time, load)
            # print(f"➡️ 前往 {curr_node}，需要能量: {energy_needed:.2f}, 当前电量: {Q:.2f}")
            # print('   需要时间：', travel_time, "服务时间", self.all_nodes[curr_node].service_time)

            # 3.1 不可达：需要回退插桩
            if Q + EPS < energy_needed:
                # print(f"⛔ 无法前往 {curr_node}，开始回退寻找可达 CS 插桩点")
                inserted = False
                while state_log:
                    snap = state_log.pop()
                    prev_i = snap["prev_i"]
                    snap_route = snap["route"]
                    snap_Q = snap["Q"]
                    snap_t = snap["departure_time"]
                    snap_load = snap["load"]
                    snap_tt = snap["total_travel_time"]
                    snap_st = snap["total_service_time"]
                    snap_ct = snap["total_charging_time"]
                    snap_dist = snap["total_dist"]
                    seg_Qtr = snap["seg_Qtr"]
                    seg_Ttr = snap["seg_Ttr"]

                    prev_node2 = snap_route[prev_i]
                    cs_result = self._to_nearest_cs(prev_node2, snap_Q, snap_t, snap_load)
                    if cs_result is None:
                        continue

                    cs_id, to_cs_dist, to_cs_energy, to_cs_time = cs_result
                    print(f"🔁 在回退点 {prev_node2} 后插入 CS[{cs_id}]")

                    # 同一 prev_node2 后不能反复插入同一个 CS
                    # 在同一个 prev_node2 后面，已经插过同一个 cs_id 多次
                    # 说明这条路径在当前策略下很难救，直接判不可行
                    key = (prev_node2, cs_id)
                    cs_insert_counter[key] = cs_insert_counter.get(key, 0) + 1
                    if cs_insert_counter[key] > MAX_SAME_CS_PER_POS:
                        return (
                            snap_route, INF, INF, INF, INF, INF, INF, INF, INF
                        )
                    
                    # 在 prev_node2 之后插入 CS
                    snap_route.insert(prev_i + 1, cs_id)

                    t_arrive_cs = snap_t + to_cs_time
                    Q_arrive_cs = snap_Q - to_cs_energy
                    required_charge, charge_time = self._estimate_partial_charge(prev_i + 1, snap_route, Q_arrive_cs, t_arrive_cs, snap_load)

                    Q = min(self.Q_max, Q_arrive_cs + required_charge)
                    departure_time = t_arrive_cs + charge_time
                    load = snap_load
                    total_travel_time = snap_tt + to_cs_time
                    total_service_time = snap_st
                    total_charging_time = snap_ct + charge_time
                    total_dist = snap_dist + to_cs_dist
                    num_charge += 1

                    # === 回退插桩后，进行了充电，重置RA ===
                    seg_Qtr = 0.0
                    seg_Ttr = 0.0
                    ra = 0.0
                    self.ra_log.append({
                        "event": "backtrack_insert",
                        "insert_node": cs_id,
                        "after_node": prev_node2,   # 更贴近实际
                        "target_node": curr_node,   # 这次本来想去的点
                        "Q": Q,
                        "time": departure_time,
                        "mode": ra_mode
                    })



                    if self._can_reach_final_depot(prev_i + 1, snap_route, Q, departure_time, load):
                        lock_to_depot = True

                    print(f"🔁 插入回退充电桩 CS[{cs_id}] 于 {prev_node2} 之后，恢复 Q = {Q:.2f}，继续主路径")

                    route = snap_route
                    i = prev_i + 2
                    state_log = state_log[:prev_i + 1]
                    inserted = True
                    break

                # 可能存在 两点之间距离太远，即使充电也不能到达的情况
                if not inserted:
                    # raise RuntimeError(
                    #     f"❌ 无法从 {prev_node} 到 {curr_node}，回退也无法插桩，Q={Q:.2f}, 需={energy_needed:.2f}"
                    # )
                    return (
                        route, INF, INF, INF, INF, INF, INF, INF, INF
                    )
                continue

            # 可达：推进 prev→curr（含服务）
            arrival_time = departure_time + travel_time
            service_time = self.all_nodes[curr_node].service_time
            departure_time = arrival_time + service_time
            Q -= energy_needed

            
            load -= self.all_nodes[curr_node].demand

            total_travel_time += travel_time
            total_service_time += service_time
            total_dist += dist
            print(f"✅ 到达 {curr_node}：Q={Q:.2f}, t={departure_time:.2f}")

            # 分段量累积（只按行驶时间 & 行驶消耗）
            seg_Qtr += energy_needed
            seg_Ttr += travel_time

            # ---------- 5. 若 curr 是 CS，则在此刻充电，并重置RA ----------
            if curr_node in self.cs_ids:
                required_charge, charge_time = self._estimate_partial_charge(
                    i, route, Q, departure_time, load
                )

                Q = min(self.Q_max, Q + required_charge)
                departure_time += charge_time
                total_charging_time += charge_time
                num_charge += 1

                if self._can_reach_final_depot(i, route, Q, departure_time, load):
                    lock_to_depot = True

                # 在 CS 完成充电后，视作新一段开始 → 重置 seg_Qtr / seg_Ttr / ra
                seg_Qtr = 0.0
                seg_Ttr = 0.0
                ra = 0.0
                self.ra_log.append({
                    "event": "cs_charge",
                    "node": curr_node,
                    "Q": Q,
                    "time": departure_time,
                    "mode": ra_mode
                })


            # ---------- 6. 完成“到达 curr 节点 + 可能充电”后，计算当前 RA 并记录 ----------
            if self.ra_model is not None:
                hour_of_day = (departure_time / 60.0) % 24.0
                # 使用分段量 seg_Qtr / seg_Ttr 来计算当前段的 RA
                RA_now = self.ra_model.R_instant(Qtr=seg_Qtr, Ttr=seg_Ttr, hour_of_day=hour_of_day)
                ra = RA_now

                ra_mode_now = self._ra_mode(ra)  # 用新的 ra 判断模式

                # 记录 RA 日志
                self.ra_log.append({
                    "node": curr_node,
                    "Q": Q,
                    "load": load,
                    "time": departure_time,
                    "seg_Qtr": seg_Qtr,
                    "seg_Ttr": seg_Ttr,
                    "hour": hour_of_day,
                    "RA": RA_now,
                    "mode": ra_mode_now,    # safe / opportunity / risk
                })
                print('ra',ra)


            i += 1

        # print(f"\n🔚 解码完成，总充电次数: {num_charge}, 总距离: {total_dist:.2f}, 总行驶时间: {total_travel_time:.2f}, 剩余电量: {Q:.2f}")
        return (
            route, total_dist, total_travel_time,
            total_charging_time, total_service_time,
            num_charge, Q, departure_time, load
        )
    

    def decode_backtrack_charging2(self, route, load, departure_time=0, demand_scenario=None):
        """
        EV 路径解码（前瞻 + 回退插桩策略）+ low_soc_mode 模式调试输出
        """
        print('111111111111111111111111111111111111111111111111111111111111111111')
        print(route)
        Q = self.Q_max
        EPS = self.EPS
        INF = float("inf")
        # 是否锁定“直奔终点模式”
        lock_to_depot = False
        # 查找cs附近的客户节点
        self.cs_in_3km_node = self._build_anchor_cs_map(route[1:-1])  # {node: nearest_cs}， route[1:-1]：去掉首尾depot
        # print('self.cs_in_3km_node', self.cs_in_3km_node)

        # 判断是否多次在同一个位置插入同一个cs，说明路径不可行
        cs_insert_counter = {}  # key: (prev_node, cs_id), value: 次数
        MAX_SAME_CS_PER_POS = 1  # 在同一个 prev_node 后面插同一个 CS 超过 1 次就判不可行
        
        total_charging_time = 0.0
        total_travel_time = 0.0
        total_service_time = 0.0
        total_dist = 0.0
        num_charge = 0

        self.ra_log = []
        # 初始 RA
        seg_Qtr = 0.0          # 从“上次充电”以来累计消耗的电量
        seg_Ttr = 0.0          # 从“上次充电”以来累计行驶时间（分钟）
        ra = 0.0               # 当前 RA 值（基于 seg_Qtr / seg_Ttr）
        

        state_log = []
        i = 1
        while i < len(route):
            prev_node = route[i - 1]
            curr_node = route[i]
            print(f"\n[{i}] 当前处理: {prev_node} → {curr_node}, 当前电量: {Q:.2f}, 负载: {load}, 出发时间: {departure_time:.2f}")
            print(route)
            # 记录快照（用于回退）
            state_log.append({
                "prev_i": i - 1,
                "route": route[:],
                "Q": Q,
                "departure_time": departure_time,
                "load": load,
                'total_travel_time': total_travel_time, 
                'total_service_time': total_service_time, 
                'total_charging_time': total_charging_time, 
                'total_dist': total_dist,
                'seg_Qtr': seg_Qtr,
                'seg_Ttr': seg_Ttr
            })

            ## -------------------- 1) 判断RA模式 ---------------------
            ra_mode = self._ra_mode(ra)

            # === 1.1) risk_mode：直接去最近CS充电, 只插入CS 不更新状态 ===
            if (ra_mode == 'risk_mode') and (prev_node not in self.cs_ids) and (not lock_to_depot) :
                cs_result = self._to_nearest_cs(prev_node, Q, departure_time, load)
                if cs_result is not None:
                    cs_id, to_cs_dist, to_cs_energy, to_cs_time = cs_result

                    # 同一位置多次插入同一个 CS 的检测，避免死循环
                    key = (prev_node, cs_id)
                    cs_insert_counter[key] = cs_insert_counter.get(key, 0) + 1
                    if cs_insert_counter[key] > MAX_SAME_CS_PER_POS:
                        # 认为这条路径在当前策略下不可行
                        return (
                            route, INF, INF, INF, INF, INF, INF, INF, INF
                        )

                    # 在 prev_node 后插入 CS: prev_node, cs_id, curr_node
                    route.insert(i, cs_id)

                    # # 这里只是“改路径”，不立刻更新 Q / 时间；
                    # # 下一轮 while 会处理 prev_node -> cs_id 的行驶和在 CS 上的充电
                    self.ra_log.append({
                        "event": "risk_insert",
                        "insert_node": cs_id,
                        "after_node": prev_node,
                        "target_node": curr_node,
                        "Q": Q,
                        "time": departure_time,
                        "mode": ra_mode
                    })
                    # # print(f"⚠️ risk_mode：在 {prev_node} 后主动插入 CS[{cs_id}] 准备充电（RA={ra:.3f}）")

                    # 插完就重新进入下一轮（从同一个 i 开始，但 curr_node 变成 cs_id）
                    continue

            # === 1.2) opportunity_mode：去顺路的CS充电, 只插入CS 不更新状态 ----------------
            if ra_mode == 'opportunity_mode' and (curr_node in self.cs_in_3km_node) and  (not lock_to_depot) :
                cs_id = self.cs_in_3km_node[curr_node]
                # print(f"💡 当前节点 {curr_node} 附近有焦虑插桩可用 CS: {cs_id}")

                # 邻接去重：若已经是 [prev, cs, curr] 或 [prev, curr, cs]，则不重复插
                already_before = (route[i-1] == cs_id) if i-1 >= 0 else False
                already_after  = (i+1 < len(route) and route[i+1] == cs_id)

                inserted_now = False
                if (not already_before) and (not already_after):
                    next_node = route[i+1] if i+1 < len(route) else None
                    # 以距离增量选择前插/后插
                    d_prev_cs   = self.dist_matrix[prev_node, cs_id]
                    d_cs_curr   = self.dist_matrix[cs_id,   curr_node]

                    d_prev_curr = self.dist_matrix[prev_node, curr_node]
                    d_curr_cs   = self.dist_matrix[curr_node, cs_id]

                    if next_node is not None:
                        d_curr_next = self.dist_matrix[curr_node, next_node]
                        d_cs_next   = self.dist_matrix[cs_id,    next_node]
                        # 比较四段：prev-cs-curr-next vs prev-curr-cs-next
                        insert_before_cost = d_prev_cs + d_cs_curr + d_curr_next
                        insert_after_cost  = d_prev_curr + d_curr_cs + d_cs_next
                    else:
                        # 没有 next：退化成三段比较
                        insert_before_cost = d_prev_cs + d_cs_curr
                        insert_after_cost  = d_prev_curr + d_curr_cs

                    if insert_before_cost  + self.EPS < insert_after_cost:
                        route.insert(i, cs_id)
                        inserted_now = True
                        self.ra_log.append({
                            "event": "opportunity_mode",
                            "insert_node": cs_id,
                            "after_node": prev_node,
                            "target_node": curr_node,
                            "Q": Q,
                            "time": departure_time,
                            "mode": ra_mode
                        })
                        # print("前插 CS", cs_id)
                    else:
                        route.insert(i+1, cs_id)
                        inserted_now = True
                        self.ra_log.append({
                            "event": "opportunity_mode",
                            "insert_node": cs_id,
                            "after_node": prev_node,
                            "target_node": curr_node,
                            "Q": Q,
                            "time": departure_time,
                            "mode": ra_mode
                        })
                        # print("后插 CS", cs_id)

                # 只插不算：回到同一 prev（i 不变），下一轮再统一推进
                if inserted_now:
                    continue

            ## --------------------  2) 常规前进 prev → curr -------------------- 
            dist = self.dist_matrix[prev_node, curr_node]
            energy_needed, travel_time, _ = self.energy_model.calculate_one_node_energy_time(dist, departure_time, load)
            # print(f"➡️ 前往 {curr_node}，需要能量: {energy_needed:.2f}, 当前电量: {Q:.2f}")
            # print('   需要时间：', travel_time, "服务时间", self.all_nodes[curr_node].service_time)

            # === 2.1) 不可达：需要回退插桩 ===
            if Q + EPS < energy_needed:
                # print(f"⛔ 无法前往 {curr_node}，开始回退寻找可达 CS 插桩点")
                inserted = False
                while state_log:
                    snap = state_log.pop()
                    prev_i = snap["prev_i"]
                    snap_route = snap["route"]
                    snap_Q = snap["Q"]
                    snap_t = snap["departure_time"]
                    snap_load = snap["load"]
                    snap_tt = snap["total_travel_time"]
                    snap_st = snap["total_service_time"]
                    snap_ct = snap["total_charging_time"]
                    snap_dist = snap["total_dist"]
                    seg_Qtr = snap["seg_Qtr"]
                    seg_Ttr = snap["seg_Ttr"]

                    prev_node2 = snap_route[prev_i]
                    cs_result = self._to_nearest_cs(prev_node2, snap_Q, snap_t, snap_load)
                    if cs_result is None:
                        continue

                    cs_id, to_cs_dist, to_cs_energy, to_cs_time = cs_result
                    # print(f"🔁 在回退点 {prev_node2} 后插入 CS[{cs_id}]")

                    # 同一 prev_node2 后不能反复插入同一个 CS
                    # 在同一个 prev_node2 后面，已经插过同一个 cs_id 多次
                    # 说明这条路径在当前策略下很难救，直接判不可行
                    key = (prev_node2, cs_id)
                    cs_insert_counter[key] = cs_insert_counter.get(key, 0) + 1
                    if cs_insert_counter[key] > MAX_SAME_CS_PER_POS:
                        return (
                            snap_route, INF, INF, INF, INF, INF, INF, INF, INF
                        )
                    
                    # 在 prev_node2 之后插入 CS
                    snap_route.insert(prev_i + 1, cs_id)

                    t_arrive_cs = snap_t + to_cs_time
                    Q_arrive_cs = snap_Q - to_cs_energy
                    required_charge, charge_time = self._estimate_partial_charge(prev_i + 1, snap_route, Q_arrive_cs, t_arrive_cs, snap_load)

                    Q = min(self.Q_max, Q_arrive_cs + required_charge)
                    departure_time = t_arrive_cs + charge_time
                    load = snap_load
                    total_travel_time = snap_tt + to_cs_time
                    total_service_time = snap_st
                    total_charging_time = snap_ct + charge_time
                    total_dist = snap_dist + to_cs_dist
                    num_charge += 1

                    # === 回退插桩后，进行了充电，重置RA ===
                    seg_Qtr = 0.0
                    seg_Ttr = 0.0
                    ra = 0.0
                    self.ra_log.append({
                        "event": "backtrack_insert",
                        "insert_node": cs_id,
                        "after_node": prev_node2,   # 更贴近实际
                        "target_node": curr_node,   # 这次本来想去的点
                        "Q": Q,
                        "time": departure_time,
                        "mode": ra_mode
                    })



                    if self._can_reach_final_depot(prev_i + 1, snap_route, Q, departure_time, load):
                        lock_to_depot = True

                    # print(f"🔁 插入回退充电桩 CS[{cs_id}] 于 {prev_node2} 之后，恢复 Q = {Q:.2f}，继续主路径")

                    route = snap_route
                    i = prev_i + 2
                    state_log = state_log[:prev_i + 1]
                    inserted = True
                    break

                # 可能存在 两点之间距离太远，即使充电也不能到达的情况
                if not inserted:
                    # raise RuntimeError(
                    #     f"❌ 无法从 {prev_node} 到 {curr_node}，回退也无法插桩，Q={Q:.2f}, 需={energy_needed:.2f}"
                    # )
                    return (
                        route, INF, INF, INF, INF, INF, INF, INF, INF
                    )
                continue
            
            # === 2.2) 可达：推进 prev→curr（含服务） ===
            arrival_time = departure_time + travel_time
            service_time = self.all_nodes[curr_node].service_time
            departure_time = arrival_time + service_time
            Q -= energy_needed

            total_travel_time += travel_time
            total_service_time += service_time
            total_dist += dist
            # print(f"✅ 到达 {curr_node}：Q={Q:.2f}, t={departure_time:.2f}")

            # 分段量累积（只按行驶时间 & 行驶消耗）
            seg_Qtr += energy_needed
            seg_Ttr += travel_time

            ## --------------------  3) 常规前进时计算需求 -------------------- 
            if demand_scenario is not None:
                demand_curr = demand_scenario[curr_node]
            else:
                demand_curr = self.all_nodes[curr_node].demand

            # 只有 customer 节点才有需求（depot、CS 通常没有需求）
            if curr_node in self.customer_ids and demand_curr > 0:
                # ---------- ROUTE FAILURE 判断 ----------
                if load + EPS < demand_curr:
                    # 发生 route failure: 当前车上只有 load，需求是 demand_curr
                    delivered = max(0.0, load)              # 本次先送掉剩余的这些货
                    shortage = demand_curr - delivered      # 还差多少没送够

                    # 本次服务结束后，车上货物清空
                    load = 0.0

                    # print(f"⚠️ ROUTE FAILURE at {curr_node}: 剩余货物不足以满足需求，需要回 depot 取货，shortage={shortage:.2f}")

                    # 调用一次“回 depot 补货再回来”的框架
                    (
                        Q,
                        departure_time,
                        load,
                        total_travel_time,
                        total_service_time,
                        total_charging_time,
                        total_dist,
                        seg_Qtr,
                        seg_Ttr,
                    ) = self._handle_route_failure_once(
                        curr_node=curr_node,
                        shortage=shortage,
                        Q=Q,
                        departure_time=departure_time,
                        load=load,
                        total_travel_time=total_travel_time,
                        total_service_time=total_service_time,
                        total_charging_time=total_charging_time,
                        total_dist=total_dist,
                        seg_Qtr=seg_Qtr,
                        seg_Ttr=seg_Ttr,
                    )

                    # 如果在补货过程中返回了 INF，说明这条路线在当前策略下不可行
                    if Q == float("inf"):
                        return (
                            route, float("inf"), float("inf"),
                            float("inf"), float("inf"),
                            float("inf"), float("inf"),
                            float("inf"), float("inf")
                        )

                    # 注意：到这里为止，“这一位客户的完整需求已经被满足”，
                    # load 也已经在 _handle_route_failure_once 里减掉 shortage（回到 0）
                else:
                    # 正常满足当前客户需求
                    load -= demand_curr
            else:
                # 非 customer 节点（depot/CS），不更新 load
                pass

            ## --------------------  4) 若 curr 是 CS，则在此刻充电，并重置RA -------------------- 
            if curr_node in self.cs_ids:
                required_charge, charge_time = self._estimate_partial_charge(
                    i, route, Q, departure_time, load
                )

                Q = min(self.Q_max, Q + required_charge)
                departure_time += charge_time
                total_charging_time += charge_time
                num_charge += 1

                if self._can_reach_final_depot(i, route, Q, departure_time, load):
                    lock_to_depot = True

                # 在 CS 完成充电后，视作新一段开始 → 重置 seg_Qtr / seg_Ttr / ra
                seg_Qtr = 0.0
                seg_Ttr = 0.0
                ra = 0.0
                self.ra_log.append({
                    "event": "cs_charge",
                    "node": curr_node,
                    "Q": Q,
                    "time": departure_time,
                    "mode": ra_mode
                })

            ## --------------------  5) 计算当前 RA 并记录 -------------------- 
            if self.ra_model is not None:
                hour_of_day = (departure_time / 60.0) % 24.0
                # 使用分段量 seg_Qtr / seg_Ttr 来计算当前段的 RA
                RA_now = self.ra_model.R_instant(Qtr=seg_Qtr, Ttr=seg_Ttr, hour_of_day=hour_of_day)
                ra = RA_now

                ra_mode_now = self._ra_mode(ra)  # 用新的 ra 判断模式

                # 记录 RA 日志
                self.ra_log.append({
                    "node": curr_node,
                    "Q": Q,
                    "load": load,
                    "time": departure_time,
                    "seg_Qtr": seg_Qtr,
                    "seg_Ttr": seg_Ttr,
                    "hour": hour_of_day,
                    "RA": RA_now,
                    "mode": ra_mode_now,    # safe / opportunity / risk
                })
                print('ra',ra)


            i += 1

        # print(f"\n🔚 解码完成，总充电次数: {num_charge}, 总距离: {total_dist:.2f}, 总行驶时间: {total_travel_time:.2f}, 剩余电量: {Q:.2f}")
        return (
            route, total_dist, total_travel_time,
            total_charging_time, total_service_time,
            num_charge, Q, departure_time, load
        )


    def decode_backtrack_charging3(self, route, load, departure_time=0, demand_scenario=None):
        """
        EV 路径解码（前瞻 + 回退插桩策略）+ low_soc_mode 模式调试输出
        """
        # print('111111111111111111111111111111111111111111111111111111111111111111')
        # print(route)
        Q = self.Q_max
        EPS = self.EPS
        INF = float("inf")
        # 是否锁定“直奔终点模式”
        lock_to_depot = False
        # 查找cs附近的客户节点
        self.cs_in_3km_node = self._build_anchor_cs_map(route[1:-1])  # {node: nearest_cs}， route[1:-1]：去掉首尾depot
        # print('self.cs_in_3km_node', self.cs_in_3km_node)

        # 判断是否多次在同一个位置插入同一个cs，说明路径不可行
        cs_insert_counter = {}  # key: (prev_node, cs_id), value: 次数
        MAX_SAME_CS_PER_POS = 1  # 在同一个 prev_node 后面插同一个 CS 超过 1 次就判不可行
        
        total_charging_time = 0.0
        total_travel_time = 0.0
        total_service_time = 0.0
        total_dist = 0.0
        num_charge = 0

        self.ra_log = []
        # 初始 RA
        seg_Qtr = 0.0          # 从“上次充电”以来累计消耗的电量
        seg_Ttr = 0.0          # 从“上次充电”以来累计行驶时间（分钟）
        ra = 0.0               # 当前 RA 值（基于 seg_Qtr / seg_Ttr）
        

        state_log = []
        i = 1
        while i < len(route):
            prev_node = route[i - 1]
            curr_node = route[i]
            # print(f"\n[{i}] 当前处理: {prev_node} → {curr_node}, 当前电量: {Q:.2f}, 负载: {load}, 出发时间: {departure_time:.2f}")
            # print(route)
            # 记录快照（用于回退）
            state_log.append({
                "prev_i": i - 1,
                "route": route[:],
                "Q": Q,
                "departure_time": departure_time,
                "load": load,
                'total_travel_time': total_travel_time, 
                'total_service_time': total_service_time, 
                'total_charging_time': total_charging_time, 
                'total_dist': total_dist,
                'seg_Qtr': seg_Qtr,
                'seg_Ttr': seg_Ttr,
                "ra": ra
            })

            ## -------------------- 1) 判断RA模式 ---------------------
            ra_mode = self._ra_mode(ra)

            # === 1.1) risk_mode：直接去最近CS充电, 只插入CS 不更新状态 ===
            if (ra_mode == 'risk_mode') and (prev_node not in self.cs_ids) and (not lock_to_depot) :
                cs_result = self._to_nearest_cs(prev_node, Q, departure_time, load)
                if cs_result is not None:
                    cs_id, to_cs_dist, to_cs_energy, to_cs_time = cs_result

                    # 同一位置多次插入同一个 CS 的检测，避免死循环
                    key = (prev_node, cs_id)
                    cs_insert_counter[key] = cs_insert_counter.get(key, 0) + 1
                    if cs_insert_counter[key] > MAX_SAME_CS_PER_POS:
                        # 认为这条路径在当前策略下不可行
                        return (
                            route, INF, INF, INF, INF, INF, INF, INF, INF
                        )

                    # 在 prev_node 后插入 CS: prev_node, cs_id, curr_node
                    route.insert(i, cs_id)

                    # # 这里只是“改路径”，不立刻更新 Q / 时间；
                    # # 下一轮 while 会处理 prev_node -> cs_id 的行驶和在 CS 上的充电
                    self.ra_log.append({
                        "event": "risk_insert",
                        "insert_node": cs_id,
                        "after_node": prev_node,
                        "target_node": curr_node,
                        "Q": Q,
                        "time": departure_time,
                        "mode": ra_mode
                    })
                    # # print(f"⚠️ risk_mode：在 {prev_node} 后主动插入 CS[{cs_id}] 准备充电（RA={ra:.3f}）")

                    # 插完就重新进入下一轮（从同一个 i 开始，但 curr_node 变成 cs_id）
                    continue

            # === 1.2) opportunity_mode：去顺路的CS充电, 只插入CS 不更新状态 ----------------
            if ra_mode == 'opportunity_mode' and (curr_node in self.cs_in_3km_node) and  (not lock_to_depot) :
                cs_id = self.cs_in_3km_node[curr_node]
                # print(f"💡 当前节点 {curr_node} 附近有焦虑插桩可用 CS: {cs_id}")

                # 邻接去重：若已经是 [prev, cs, curr] 或 [prev, curr, cs]，则不重复插
                already_before = (route[i-1] == cs_id) if i-1 >= 0 else False
                already_after  = (i+1 < len(route) and route[i+1] == cs_id)

                inserted_now = False
                if (not already_before) and (not already_after):
                    next_node = route[i+1] if i+1 < len(route) else None
                    # 以距离增量选择前插/后插
                    d_prev_cs   = self.dist_matrix[prev_node, cs_id]
                    d_cs_curr   = self.dist_matrix[cs_id,   curr_node]

                    d_prev_curr = self.dist_matrix[prev_node, curr_node]
                    d_curr_cs   = self.dist_matrix[curr_node, cs_id]

                    if next_node is not None:
                        d_curr_next = self.dist_matrix[curr_node, next_node]
                        d_cs_next   = self.dist_matrix[cs_id,    next_node]
                        # 比较四段：prev-cs-curr-next vs prev-curr-cs-next
                        insert_before_cost = d_prev_cs + d_cs_curr + d_curr_next
                        insert_after_cost  = d_prev_curr + d_curr_cs + d_cs_next
                    else:
                        # 没有 next：退化成三段比较
                        insert_before_cost = d_prev_cs + d_cs_curr
                        insert_after_cost  = d_prev_curr + d_curr_cs

                    if insert_before_cost  + self.EPS < insert_after_cost:
                        route.insert(i, cs_id)
                        inserted_now = True
                        self.ra_log.append({
                            "event": "opportunity_mode",
                            "insert_node": cs_id,
                            "after_node": prev_node,
                            "target_node": curr_node,
                            "Q": Q,
                            "time": departure_time,
                            "mode": ra_mode
                        })
                        # print("前插 CS", cs_id)
                    else:
                        route.insert(i+1, cs_id)
                        inserted_now = True
                        self.ra_log.append({
                            "event": "opportunity_mode",
                            "insert_node": cs_id,
                            "after_node": prev_node,
                            "target_node": curr_node,
                            "Q": Q,
                            "time": departure_time,
                            "mode": ra_mode
                        })
                        # print("后插 CS", cs_id)

                # 只插不算：回到同一 prev（i 不变），下一轮再统一推进
                if inserted_now:
                    continue

            ## --------------------  2) 常规前进 prev → curr -------------------- 
            dist = self.dist_matrix[prev_node, curr_node]
            energy_needed, travel_time, _ = self.energy_model.calculate_one_node_energy_time(dist, departure_time, load)
            # print(f"➡️ 前往 {curr_node}，需要能量: {energy_needed:.2f}, 当前电量: {Q:.2f}")
            # print('   需要时间：', travel_time, "服务时间", self.all_nodes[curr_node].service_time)

            # === 2.1) 不可达：需要回退插桩, 只插入CS 不更新状态 ===
            if Q + EPS < energy_needed:
                # print(f"⛔ 无法前往 {curr_node}，开始回退寻找可达 CS 插桩点")
                inserted = False
                while state_log:
                    snap = state_log.pop()
                    prev_i = snap["prev_i"]
                    snap_route = snap["route"]
                    snap_Q = snap["Q"]
                    snap_t = snap["departure_time"]
                    snap_load = snap["load"]
                    snap_tt = snap["total_travel_time"]
                    snap_st = snap["total_service_time"]
                    snap_ct = snap["total_charging_time"]
                    snap_dist = snap["total_dist"]
                    seg_Qtr = snap["seg_Qtr"]
                    seg_Ttr = snap["seg_Ttr"]
                    ra = snap["ra"]

                    prev_node2 = snap_route[prev_i]
                    cs_result = self._to_nearest_cs(prev_node2, snap_Q, snap_t, snap_load)
                    if cs_result is None:
                        continue

                    cs_id, to_cs_dist, to_cs_energy, to_cs_time = cs_result
                    # print(f"🔁 在回退点 {prev_node2} 后插入 CS[{cs_id}]")

                    # 同一 prev_node2 后不能反复插入同一个 CS
                    # 在同一个 prev_node2 后面，已经插过同一个 cs_id 多次
                    # 说明这条路径在当前策略下很难救，直接判不可行
                    key = (prev_node2, cs_id)
                    cs_insert_counter[key] = cs_insert_counter.get(key, 0) + 1
                    if cs_insert_counter[key] > MAX_SAME_CS_PER_POS:
                        return (
                            snap_route, INF, INF, INF, INF, INF, INF, INF, INF
                        )
                    
                    # 在 prev_node2 之后插入 CS
                    snap_route.insert(prev_i + 1, cs_id)

                    # 回滚到 snap 的物理状态（Q / 时间 / dist / load 等）
                    route = snap_route
                    Q = snap_Q
                    departure_time = snap_t
                    load = snap_load
                    total_travel_time = snap_tt
                    total_service_time = snap_st
                    total_charging_time = snap_ct
                    total_dist = snap_dist
                    # seg_Qtr / seg_Ttr / ra 回到当时的状态
                    # 如需改为“回退后重算 ra”，可以在这里用 ra_model.R_instant(...) 再算一次


                    # 4) 修剪 state_log，只保留回退点之前的快照
                    state_log = state_log[:prev_i + 1]

                    # 5) 下一轮 while 从 prev_node2 → cs_id 开始
                    #    也就是：prev_node = route[prev_i], curr_node = route[prev_i+1] = cs_id
                    i = prev_i + 1

                    inserted = True
                    mode_at_snap = self._ra_mode(ra)
                    self.ra_log.append({
                        "event": "backtrack_insert",
                        "insert_node": cs_id,
                        "after_node": prev_node2,   # 更贴近实际
                        "target_node": curr_node,   # 这次本来想去的点
                        "Q": Q,
                        "time": departure_time,
                        "mode": mode_at_snap
                    })
                    break

                # 可能存在 两点之间距离太远，即使充电也不能到达的情况
                if not inserted:
                    # raise RuntimeError(
                    #     f"❌ 无法从 {prev_node} 到 {curr_node}，回退也无法插桩，Q={Q:.2f}, 需={energy_needed:.2f}"
                    # )
                    return (
                        route, INF, INF, INF, INF, INF, INF, INF, INF
                    )
                continue
            
            # === 2.2) 可达：推进 prev→curr（含服务） ===
            arrival_time = departure_time + travel_time
            service_time = self.all_nodes[curr_node].service_time
            departure_time = arrival_time + service_time
            Q -= energy_needed

            total_travel_time += travel_time
            total_service_time += service_time
            total_dist += dist
            # print(f"✅ 到达 {curr_node}：Q={Q:.2f}, t={departure_time:.2f}")

            # 分段量累积（只按行驶时间 & 行驶消耗）
            seg_Qtr += energy_needed
            seg_Ttr += travel_time

            ## --------------------  3) 常规前进时计算需求 -------------------- 
            if demand_scenario is not None:
                demand_curr = demand_scenario[curr_node]
            else:
                demand_curr = self.all_nodes[curr_node].demand

            # 只有 customer 节点才有需求（depot、CS 通常没有需求）
            if curr_node in self.customer_ids and demand_curr > 0:
                # ---------- ROUTE FAILURE 判断 ----------
                if load + EPS < demand_curr:
                    # 发生 route failure: 当前车上只有 load，需求是 demand_curr
                    delivered = max(0.0, load)              # 本次先送掉剩余的这些货
                    shortage = demand_curr - delivered      # 还差多少没送够

                    # 本次服务结束后，车上货物清空
                    load = 0.0

                    # print(f"⚠️ ROUTE FAILURE at {curr_node}: 剩余货物不足以满足需求，需要回 depot 取货，shortage={shortage:.2f}")

                    # 调用一次“回 depot 补货再回来”的框架
                    (
                        Q,
                        departure_time,
                        load,
                        total_travel_time,
                        total_service_time,
                        total_charging_time,
                        total_dist,
                        seg_Qtr,
                        seg_Ttr,
                    ) = self._handle_route_failure_once(
                        curr_node=curr_node,
                        shortage=shortage,
                        Q=Q,
                        departure_time=departure_time,
                        load=load,
                        total_travel_time=total_travel_time,
                        total_service_time=total_service_time,
                        total_charging_time=total_charging_time,
                        total_dist=total_dist,
                        seg_Qtr=seg_Qtr,
                        seg_Ttr=seg_Ttr,
                    )

                    # 如果在补货过程中返回了 INF，说明这条路线在当前策略下不可行
                    if Q == float("inf"):
                        return (
                            route, float("inf"), float("inf"),
                            float("inf"), float("inf"),
                            float("inf"), float("inf"),
                            float("inf"), float("inf")
                        )

                    # 注意：到这里为止，“这一位客户的完整需求已经被满足”，
                    # load 也已经在 _handle_route_failure_once 里减掉 shortage（回到 0）
                else:
                    # 正常满足当前客户需求
                    load -= demand_curr
            else:
                # 非 customer 节点（depot/CS），不更新 load
                pass

            ## --------------------  4) 若 curr 是 CS，则在此刻充电，并重置RA -------------------- 
            if curr_node in self.cs_ids:
                required_charge, charge_time = self._estimate_partial_charge(
                    i, route, Q, departure_time, load
                )

                Q = min(self.Q_max, Q + required_charge)
                departure_time += charge_time
                total_charging_time += charge_time
                num_charge += 1

                if self._can_reach_final_depot(i, route, Q, departure_time, load):
                    lock_to_depot = True

                # 在 CS 完成充电后，视作新一段开始 → 重置 seg_Qtr / seg_Ttr / ra
                seg_Qtr = 0.0
                seg_Ttr = 0.0
                ra = 0.0
                self.ra_log.append({
                    "event": "cs_charge",
                    "node": curr_node,
                    "Q": Q,
                    "time": departure_time,
                    "mode": ra_mode
                })

            ## --------------------  5) 计算当前 RA 并记录 -------------------- 
            if self.ra_model is not None:
                hour_of_day = (departure_time / 60.0) % 24.0
                # 使用分段量 seg_Qtr / seg_Ttr 来计算当前段的 RA
                RA_now = self.ra_model.R_instant(Qtr=seg_Qtr, Ttr=seg_Ttr, hour_of_day=hour_of_day)
                ra = RA_now

                ra_mode_now = self._ra_mode(ra)  # 用新的 ra 判断模式

                # 记录 RA 日志
                self.ra_log.append({
                    "node": curr_node,
                    "Q": Q,
                    "load": load,
                    "time": departure_time,
                    "seg_Qtr": seg_Qtr,
                    "seg_Ttr": seg_Ttr,
                    "hour": hour_of_day,
                    "RA": RA_now,
                    "mode": ra_mode_now,    # safe / opportunity / risk
                })
                print('ra',ra)


            i += 1

        # print(f"\n🔚 解码完成，总充电次数: {num_charge}, 总距离: {total_dist:.2f}, 总行驶时间: {total_travel_time:.2f}, 剩余电量: {Q:.2f}")
        return (
            route, total_dist, total_travel_time,
            total_charging_time, total_service_time,
            num_charge, Q, departure_time, load
        )


    def decode_backtrack_charging_final(self, route, load, departure_time=0): 
        """
        与 decode_backtrack_charging 类似，（前瞻 + 回退插桩策略）+ low_soc_mode 模式调试输出
        区别是：存在两个节点之间距离过于长从而不可达，在检测到不可达并回退插桩后，若依然无法到达下一个目标，
        此时直接返回一个“大惩罚解”，而不是无限尝试或报错。
        """
        print(route)
        Q = self.Q_max
        EPS = self.EPS
        lock_to_depot = False   # 是否锁定“直奔终点模式”
        low_soc_mode = False

        self.cs_in_3km_node = self._build_anchor_cs_map(route[1:-1])  # {node: nearest_cs}， route[1:-1]：去掉首尾depot
        # print('self.cs_in_3km_node', self.cs_in_3km_node)

        total_charging_time = 0.0
        total_travel_time = 0.0
        total_service_time = 0.0
        total_dist = 0.0
        num_charge = 0

        state_log = []
        i = 1

        BIG_PENALTY = 1e6           # 无解惩罚
        WATCHDOG_LIMIT = 200        # 看门狗阈值，防死循环
        watchdog = 0
        tried_pairs = set()  # 记录 (prev_i, cs_id) 已尝试过的回退插桩，防止反复
        # 统一的惩罚返回
        def penalty_exit():
            return (
                route,          # 当前（可能已修改）路径
                BIG_PENALTY,    # total_dist
                BIG_PENALTY,    # total_travel_time
                BIG_PENALTY,    # total_charging_time
                BIG_PENALTY,    # total_service_time
                999,            # num_charge 标识异常
                0.0,            # Q
                departure_time, # 到达/离开时间，维持当前
                load            # 剩余负载
            )

        while i < len(route):
            watchdog += 1
            if watchdog > WATCHDOG_LIMIT:
                # print("⚠️ 看门狗触发 → 直接惩罚退出")
                return penalty_exit()

            prev_node = route[i - 1]
            curr_node = route[i]
            print(f"\n[{i}] 当前处理: {prev_node} → {curr_node}, 当前电量: {Q:.2f}, 负载: {load}, 出发时间: {departure_time:.2f}")
            # print(route)
            # 记录快照（用于回退）
            state_log.append({
                "prev_i": i - 1,
                "route": route[:],
                "Q": Q,
                "departure_time": departure_time,
                "load": load,
                'total_travel_time': total_travel_time, 
                'total_service_time': total_service_time, 
                'total_charging_time': total_charging_time, 
                'total_dist': total_dist
            })

            # 进入 low_soc 模式（仅根据当前 Q 判断，不在焦虑分支中修改 Q）
            # if (not lock_to_depot) and Q <= self.low_soc:
            #     low_soc_mode = True

            new_low_soc = (not lock_to_depot) and (Q <= self.low_soc)
            low_soc_mode = new_low_soc

            # ---------------- 焦虑插桩：只做“位置选择 + 插入”，不做任何状态更新 ----------------
            if (not lock_to_depot) and low_soc_mode and (curr_node in self.cs_in_3km_node):
                cs_id = self.cs_in_3km_node[curr_node]
                # print(f"💡 当前节点 {curr_node} 附近有焦虑插桩可用 CS: {cs_id}")

                # 邻接去重：若已经是 [prev, cs, curr] 或 [prev, curr, cs]，则不重复插
                already_before = (route[i-1] == cs_id) if i-1 >= 0 else False
                already_after  = (i+1 < len(route) and route[i+1] == cs_id)

                inserted_now = False
                if (not already_before) and (not already_after):
                    next_node = route[i+1] if i+1 < len(route) else None
                    # 以距离增量选择前插/后插
                    d_prev_cs   = self.dist_matrix[prev_node, cs_id]
                    d_cs_curr   = self.dist_matrix[cs_id,   curr_node]

                    d_prev_curr = self.dist_matrix[prev_node, curr_node]
                    d_curr_cs   = self.dist_matrix[curr_node, cs_id]

                    if next_node is not None:
                        d_curr_next = self.dist_matrix[curr_node, next_node]
                        d_cs_next   = self.dist_matrix[cs_id,    next_node]
                        # 比较四段：prev-cs-curr-next vs prev-curr-cs-next
                        insert_before_cost = d_prev_cs + d_cs_curr + d_curr_next
                        insert_after_cost  = d_prev_curr + d_curr_cs + d_cs_next
                    else:
                        # 没有 next：退化成三段比较
                        insert_before_cost = d_prev_cs + d_cs_curr
                        insert_after_cost  = d_prev_curr + d_curr_cs

                    if insert_before_cost  + self.EPS < insert_after_cost:
                        route.insert(i, cs_id)
                        inserted_now = True
                        # print("前插 CS", cs_id)
                    else:
                        route.insert(i+1, cs_id)
                        inserted_now = True
                        # print("后插 CS", cs_id)

                # 只插不算：回到同一 prev（i 不变），下一轮再统一推进
                if inserted_now:
                    continue

            # ---------- 常规前进 prev → curr ----------
            dist = self.dist_matrix[prev_node, curr_node]
            energy_needed, travel_time, _ = self.energy_model.calculate_one_node_energy_time(dist, departure_time, load)
            print(f"➡️ 前往 {curr_node}，需要能量: {energy_needed:.2f}, 当前电量: {Q:.2f}")
            print('   需要时间：', travel_time, "服务时间", self.all_nodes[curr_node].service_time)

            # 不可达则回退
            if Q + EPS < energy_needed:
                # print(f"⛔ 无法前往 {curr_node}，开始回退寻找可达 CS 插桩点")
                inserted = False
                while state_log:
                    snap = state_log.pop()
                    prev_i = snap["prev_i"]
                    snap_route = snap["route"]
                    snap_Q = snap["Q"]
                    snap_t = snap["departure_time"]
                    snap_load = snap["load"]
                    snap_tt = snap["total_travel_time"]
                    snap_st = snap["total_service_time"]
                    snap_ct = snap["total_charging_time"]
                    snap_dist = snap["total_dist"]

                    prev_node2 = snap_route[prev_i]
                    cs_result = self._to_nearest_cs(prev_node2, snap_Q, snap_t, snap_load)
                    if cs_result is None:
                        # print(f"🔄 回退点 {prev_node2} 无法到达任何 CS，继续回退...")
                        continue

                    cs_id, to_cs_dist, to_cs_energy, to_cs_time = cs_result
                    # print(f"🔁 在回退点 {prev_node2} 后插入 CS[{cs_id}]")

                    # 保险：避免将客户节点当成 CS；避免重复相邻插桩
                    if cs_id == prev_node2:
                        # print(f"⚠️ 最近CS {cs_id} 与回退点相同，跳过该回退点")
                        continue
                    if prev_i + 1 < len(snap_route) and snap_route[prev_i + 1] == cs_id:
                        # print(f"⚠️ CS[{cs_id}] 已经在 {prev_node2} 后面，跳过插入")
                        continue
                    # 防回绕：同一 (prev_i, cs_id) 不重复尝试
                    if (prev_i, cs_id) in tried_pairs:
                        # print(f"⚠️ (prev_i={prev_i}, cs={cs_id}) 已尝试过，仍走回到此状态 → 直接惩罚退出")
                        return penalty_exit()
                    tried_pairs.add((prev_i, cs_id))

                    # 执行插入 + 充电估计
                    snap_route.insert(prev_i + 1, cs_id)

                    t_arrive_cs = snap_t + to_cs_time
                    Q_arrive_cs = snap_Q - to_cs_energy
                    required_charge, charge_time = self._estimate_partial_charge(prev_i + 1, snap_route, Q_arrive_cs, t_arrive_cs, snap_load)

                    Q = min(self.Q_max, Q_arrive_cs + required_charge)
                    departure_time = t_arrive_cs + charge_time
                    load = snap_load
                    total_travel_time = snap_tt + to_cs_time
                    total_service_time = snap_st
                    total_charging_time = snap_ct + charge_time
                    total_dist = snap_dist + to_cs_dist
                    num_charge += 1

                    if self._can_reach_final_depot(prev_i + 1, snap_route, Q, departure_time, load):
                        lock_to_depot = True

                    # print(f"🔁 插入回退充电桩 CS[{cs_id}] 于 {prev_node2} 之后，恢复 Q = {Q:.2f}，继续主路径")

                    route = snap_route
                    i = prev_i + 2
                    state_log = state_log[:prev_i + 1]
                    inserted = True

                    # ⭐ 插完就立刻检查“下一跳”是否可达；不可达则直接惩罚退出
                    if i < len(route):
                        next_node = route[i]
                        dist2 = self.dist_matrix[route[i - 1], next_node]
                        energy2, _, _ = self.energy_model.calculate_one_node_energy_time(
                            dist2, departure_time, load
                        )
                        if Q + EPS < energy2:
                            # print(f"⚠️ 插了 CS[{cs_id}] 后依然到不了 {next_node}，直接返回惩罚")
                            return penalty_exit()
                    
                    break

                # 可能存在 两点之间距离太远，即使充电也不能到达的情况
                if not inserted:
                    # print("⚠️ 回退点用尽仍不可达 → 直接惩罚退出")
                    return penalty_exit()
                
                # 成功插入后，继续主 while
                continue

            # 可达：推进 prev→curr（含服务）
            arrival_time = departure_time + travel_time
            service_time = self.all_nodes[curr_node].service_time
            departure_time = arrival_time + service_time
            Q -= energy_needed
            load -= self.all_nodes[curr_node].demand

            total_travel_time += travel_time
            total_service_time += service_time
            total_dist += dist
            # print(f"✅ 到达 {curr_node}：Q={Q:.2f}, t={departure_time:.2f}")

            # ---------- 新增：如果“当前节点就是 CS”，在此刻执行充电 ----------
            if curr_node in self.cs_ids:
                # 在 CS 处估算后续所需补能（从 i 开始的剩余路径）
                required_charge, charge_time = self._estimate_partial_charge(
                    i, route, Q, departure_time, load
                )

                Q = min(self.Q_max, Q + required_charge)
                departure_time += charge_time
                total_charging_time += charge_time
                num_charge += 1
                # print(f"🔋 在 CS[{curr_node}] 充电：ΔQ={required_charge:.2f}，Q={Q:.2f}，t={departure_time:.2f}")

                # 若一充电即能直奔终点，则锁定直奔终点模式（可选）
                if self._can_reach_final_depot(i, route, Q, departure_time, load):
                    lock_to_depot = True
                    # print("🚀 锁定直奔终点模式")

            i += 1

        # print(f"\n🔚 解码完成，总充电次数: {num_charge}, 总距离: {total_dist:.2f}, 总行驶时间: {total_travel_time:.2f}, 剩余电量: {Q:.2f}")
        return (
            route, total_dist, total_travel_time,
            total_charging_time, total_service_time,
            num_charge, Q, departure_time, load
        )



    def _to_nearest_recharge_node(self, from_node, Q, departure_time, load):
        """
        在 CS ∪ depot 中，找一个
            1) 从 from_node 出发“电量够到达”的节点
            2) 距离最近
        返回: (node_id, dist, energy, travel_time) 或 None
        """
        INF = float("inf")
        best_node = None
        best_dist = INF
        best_energy = INF
        best_time = INF

        # 可充电集合：CS ∪ depot
        candidate_nodes = list(self.cs_ids) + list(self.depot_ids)

        for nid in candidate_nodes:
            # 如果愿意，也可以允许 nid == from_node，这样 backtrack 时可以插一个“重复 depot/CS”
            dist = self.dist_matrix[from_node, nid]
            energy, t_travel, _ = self.energy_model.calculate_one_node_energy_time(
                dist, departure_time, load
            )

            # 要求：当前电量 Q 能到达
            if Q + self.EPS < energy:
                continue

            if dist < best_dist:
                best_dist = dist
                best_node = nid
                best_energy = energy
                best_time = t_travel

        if best_node is None:
            return None

        return best_node, best_dist, best_energy, best_time


    def _handle_preventive_restock(
        self, route, i, curr_node, Q, departure_time, load, rem_demand
        ):
        """
        预防式补货（pre-emptive restock）

        场景：
            在 curr_node（通常是客户）完成服务后，发现当前载重 load ≈ 0，
            但后续还有 rem_demand > 0（剩余客户总需求），
            此时从 curr_node 直接掉头去最近的 depot 补货，
            再从 depot 继续去后续节点（不再回到 curr_node）。

        效果：
            只修改 route：
              - Q / 时间 / 载重统统不在这里更新
              - 由外层解码循环在之后的迭代中推进物理状态
        """
        # 1) 选一个补货 depot（最近 depot）
        restock_depot, dist_to_depot = self._select_restock_depot(curr_node)
        if restock_depot is None:
            return False, True
        
        # 2) curr_node -> depot：空车回仓（此时 load 应该≈0）
        energy_to_depot, time_to_depot, _ = self.energy_model.calculate_one_node_energy_time(
            dist_to_depot, departure_time, load
        )

        # --- 情况 A：电量够，直接 curr -> depot，再继续后续路线 ---
        if Q + self.EPS >= energy_to_depot:
            # 不需要再返回curr
            route.insert(i + 1, restock_depot)
            return True, False
        
        # --- 情况 B：电量不足 curr->depot，尝试插入一个 CS ---
        cs_result = self._to_nearest_recharge_node(curr_node, Q, departure_time, load)
        if cs_result is None:
            # 没有可达 CS，预防补货也做不了 -> 判不可行
            return False, True

        cs_id, to_cs_dist, to_cs_energy, to_cs_time = cs_result

        # 防御性再检查一下 curr->cs
        if Q + self.EPS < to_cs_energy:
            return False, True
        
        route.insert(i + 1, cs_id)
        route.insert(i + 2, restock_depot)

        return True, False


    def _select_restock_depot(self, curr_node):
        """
        从所有 depot 中选一个“距离当前节点最近”的作为补货 depot。
        你自己的类里应该有 self.depot_ids, self.dist_matrix。
        """
        best_depot = None
        best_dist = float("inf")
        for d in self.depot_ids:
            dist_cd = self.dist_matrix[curr_node, d]
            if dist_cd < best_dist:
                best_dist = dist_cd
                best_depot = d
        return best_depot, best_dist


    def _handle_route_failure(
        self,
        route, i, curr_node,
        Q, departure_time, load,
        state_log,
        cs_insert_counter, MAX_SAME_CS_PER_POS,
        total_travel_time, total_service_time,
        total_charging_time, total_dist,
        seg_Qtr, seg_Ttr, ra,
        EPS, INF,
    ):
        """
        处理“一次客户需求导致的 route failure”：

        场景：
            在 decode_backtrack_charging 里，已经从 prev -> curr 成功到达 curr，
            此时尚未服务 curr（还没减 load，也没加 service_time），
            发现 load < demand_curr 且模型不允许分批配送，
            于是需要：
                - 要么：在 curr 处插入 curr -> depot -> curr 的补货 detour；
                - 要么：如果电量不足以从 curr 到 depot，则尝试“像能量回退一样”：
                        回退到更早的 prev_node2，在那里插入 CS，回滚状态，
                        交给外层循环重新推进。

        返回：
            (applied, infeasible,
            route, i,
            Q, departure_time, load,
            total_travel_time, total_service_time,
            total_charging_time, total_dist,
            seg_Qtr, seg_Ttr, ra,
            state_log)
        """

        # ---------- 1) 先选最近 depot ----------
        restock_depot, dist_to_depot = self._select_restock_depot(curr_node)
        if restock_depot is None:
            # 没有 depot，直接不可行
            return (False, True,
                    route, i,
                    Q, departure_time, load,
                    total_travel_time, total_service_time,
                    total_charging_time, total_dist,
                    seg_Qtr, seg_Ttr, ra,
                    state_log)

        # 计算 curr -> depot 所需能量（这里用当前 load，严格一点你也可以用 0）
        energy_to_depot, time_to_depot, _ = self.energy_model.calculate_one_node_energy_time(
            dist_to_depot, departure_time, load
        )

        # ---------- 2) 情况 A：在 curr 处电量足够 curr -> depot ----------
        if Q + EPS >= energy_to_depot:
            # route: ..., prev, curr(i), next, ...
            # 插成:  ..., prev, curr, depot, curr, next, ...
            route.insert(i + 1, restock_depot)
            route.insert(i + 2, curr_node)

            # 为了让外层 while 直接从 curr -> depot 开始推进，
            # 我们把 i 移到 depot 所在位置（即原来的 i+1）
            i = i + 1

            return (True, False,
                    route, i,
                    Q, departure_time, load,
                    total_travel_time, total_service_time,
                    total_charging_time, total_dist,
                    seg_Qtr, seg_Ttr, ra,
                    state_log)

        # ---------- 3) 情况 B：在 curr 处电量不够 curr -> depot，尝试“回退插桩” ----------
        # 思路：
        #   完全照搬 _apply_backtrack_insert 的套路：
        #     - 从最近的快照开始 state_log.pop()
        #     - 在 prev_node2 处尝试插一个可达 CS
        #     - 若成功：回滚状态到该快照，i 定位到新插入的 CS，交给外层循环继续推进
        #     - 若所有快照都找不到 CS，则判整条路径不可行

        inserted_cs = False

        while state_log:
            snap = state_log.pop()

            prev_i       = snap["prev_i"]
            snap_route   = snap["route"]
            snap_Q       = snap["Q"]
            snap_t       = snap["departure_time"]
            snap_load    = snap["load"]
            snap_tt      = snap["total_travel_time"]
            snap_st      = snap["total_service_time"]
            snap_ct      = snap["total_charging_time"]
            snap_dist    = snap["total_dist"]
            snap_seg_Qtr = snap["seg_Qtr"]
            snap_seg_Ttr = snap["seg_Ttr"]
            snap_ra      = snap["ra"]

            prev_node2 = snap_route[prev_i]

            # 尝试在 prev_node2 处找一个可达 CS
            cs_result = self._to_nearest_recharge_node(prev_node2, snap_Q, snap_t, snap_load)
            if cs_result is None:
                # 这个回退点不能去任何 CS，继续往前回退
                continue

            cs_id, to_cs_dist, to_cs_energy, to_cs_time = cs_result

            # 防止在同一个 prev_node2 后多次插同一个 CS 造成死循环
            key = (prev_node2, cs_id)
            cs_insert_counter[key] = cs_insert_counter.get(key, 0) + 1
            if cs_insert_counter[key] > MAX_SAME_CS_PER_POS:
                # 在这个点插这个 CS 的次数太多，认为当前策略下不可行
                return (False, True,
                        snap_route, i,
                        Q, departure_time, load,
                        total_travel_time, total_service_time,
                        total_charging_time, total_dist,
                        seg_Qtr, seg_Ttr, ra,
                        state_log)

            # 在 prev_node2 之后插入 CS（纯改 route，不推进）
            snap_route.insert(prev_i + 1, cs_id)

            # ===== 状态回滚到快照 =====
            route              = snap_route
            Q                  = snap_Q
            departure_time     = snap_t
            load               = snap_load
            total_travel_time  = snap_tt
            total_service_time = snap_st
            total_charging_time= snap_ct
            total_dist         = snap_dist
            seg_Qtr            = snap_seg_Qtr
            seg_Ttr            = snap_seg_Ttr
            ra                 = snap_ra

            # 只保留回退点之前的快照，防止乱跳
            state_log = state_log[:prev_i + 1]

            # 下一轮 while 外层循环，从 prev_node2 -> cs_id 开始推进
            i = prev_i + 1

            mode_at_snap = self._ra_mode(ra)
            self.ra_log.append({
                "event": "backtrack_insert_for_route_failure",
                "insert_node": cs_id,
                "after_node": prev_node2,
                "target_node": curr_node,  # 原本想服务但 load 不足的客户
                "Q": Q,
                "time": departure_time,
                "mode": mode_at_snap
            })

            inserted_cs = True
            break

        if not inserted_cs:
            # 回退到头都找不到可插的 CS，说明从上次充电开始整段就设计得太猛了
            return (False, True,
                    route, i,
                    Q, departure_time, load,
                    total_travel_time, total_service_time,
                    total_charging_time, total_dist,
                    seg_Qtr, seg_Ttr, ra,
                    state_log)

        # 成功插入 CS 并回滚到某个早期点，
        # 外层 while 会从新的 (route, i, Q, ...) 继续解码。
        return (True, False,
                route, i,
                Q, departure_time, load,
                total_travel_time, total_service_time,
                total_charging_time, total_dist,
                seg_Qtr, seg_Ttr, ra,
                state_log)


    def _apply_cs_insert_ra_risk(
        self,
        route, i,
        prev_node, curr_node,
        Q, departure_time, load,
        ra_mode, lock_to_depot,
        cs_insert_counter, MAX_SAME_CS_PER_POS,
        state_log,
        total_travel_time, total_service_time,
        total_charging_time, total_dist,
        seg_Qtr, seg_Ttr, ra,
        EPS, INF,
    ):
        """
        risk_mode 插桩（支持回退版本）：
        - 优先在“当前 prev_node” 后插入最近 CS；
        - 若当前点插不了（找不到 CS / 电量不够），
        则像回退插桩一样，从 state_log 中回退到早期 prev_node2，
        在那里插入 CS，并回滚状态。

        返回：
            (applied, infeasible,
            route, i,
            Q, departure_time, load,
            total_travel_time, total_service_time,
            total_charging_time, total_dist,
            seg_Qtr, seg_Ttr, ra,
            state_log)
        """

        # ---- 0) 模式和简单过滤 ----
        if ra_mode != 'risk_mode':
            return (False, False,
                    route, i,
                    Q, departure_time, load,
                    total_travel_time, total_service_time,
                    total_charging_time, total_dist,
                    seg_Qtr, seg_Ttr, ra,
                    state_log)

        if prev_node in self.cs_ids:
            # 已经在 CS，就不要再在后面插 CS 了
            return (False, False,
                    route, i,
                    Q, departure_time, load,
                    total_travel_time, total_service_time,
                    total_charging_time, total_dist,
                    seg_Qtr, seg_Ttr, ra,
                    state_log)

        if lock_to_depot:
            # 已经锁定“直奔终点”，不再插风险 CS
            return (False, False,
                    route, i,
                    Q, departure_time, load,
                    total_travel_time, total_service_time,
                    total_charging_time, total_dist,
                    seg_Qtr, seg_Ttr, ra,
                    state_log)

        # ==========================================================
        # 1) 尝试“就地插 CS”：在 prev_node 后插入最近可达 CS
        # ==========================================================
        cs_result = self._to_nearest_recharge_node(prev_node, Q, departure_time, load)
        if cs_result is not None:
            cs_id, to_cs_dist, to_cs_energy, to_cs_time = cs_result

            # 如果连 prev->cs 的能量都不够，就不能在这里插
            if Q + EPS >= to_cs_energy:
                # 同一位置多次插同一个 CS 的检测，避免死循环
                key = (prev_node, cs_id)
                cs_insert_counter[key] = cs_insert_counter.get(key, 0) + 1
                if cs_insert_counter[key] > MAX_SAME_CS_PER_POS:
                    # 认为在这个 prev_node 后插这个 CS 已经尝试太多次，不可行
                    return (False, True,
                            route, i,
                            Q, departure_time, load,
                            total_travel_time, total_service_time,
                            total_charging_time, total_dist,
                            seg_Qtr, seg_Ttr, ra,
                            state_log)

                # 在 prev_node 后插入 CS: prev_node, cs_id, curr_node
                route.insert(i, cs_id)

                self.ra_log.append({
                    "event": "risk_insert_local",
                    "insert_node": cs_id,
                    "after_node": prev_node,
                    "target_node": curr_node,
                    "Q": Q,
                    "time": departure_time,
                    "mode": ra_mode
                })

                # 不改 i（外层 while 会用当前 i 再跑一轮，此时 route[i] 就是 cs）
                return (True, False,
                        route, i,
                        Q, departure_time, load,
                        total_travel_time, total_service_time,
                        total_charging_time, total_dist,
                        seg_Qtr, seg_Ttr, ra,
                        state_log)

        # 走到这里说明：要么找不到 CS，要么 prev->cs 电量不够
        # ==========================================================
        # 2) risk_mode 下“回退插桩”：从 state_log 回退到更早 prev_node2 插 CS
        # ==========================================================
        inserted = False

        while state_log:
            snap = state_log.pop()

            prev_i       = snap["prev_i"]
            snap_route   = snap["route"]
            snap_Q       = snap["Q"]
            snap_t       = snap["departure_time"]
            snap_load    = snap["load"]
            snap_tt      = snap["total_travel_time"]
            snap_st      = snap["total_service_time"]
            snap_ct      = snap["total_charging_time"]
            snap_dist    = snap["total_dist"]
            snap_seg_Qtr = snap["seg_Qtr"]
            snap_seg_Ttr = snap["seg_Ttr"]
            snap_ra      = snap["ra"]

            prev_node2 = snap_route[prev_i]

            cs_result2 = self._to_nearest_cs(prev_node2, snap_Q, snap_t, snap_load)
            if cs_result2 is None:
                # 这个回退点没有可达 CS，继续再往前回退
                continue

            cs_id2, to_cs_dist2, to_cs_energy2, to_cs_time2 = cs_result2

            if snap_Q + EPS < to_cs_energy2:
                # 在这个回退点能量也不够去最近 CS，再往前找
                continue

            # 同一位置多次插同一个 CS 的检测
            key2 = (prev_node2, cs_id2)
            cs_insert_counter[key2] = cs_insert_counter.get(key2, 0) + 1
            if cs_insert_counter[key2] > MAX_SAME_CS_PER_POS:
                # 在这个 prev_node2 后多次插同一个 CS，认为不可行
                return (False, True,
                        snap_route, i,
                        Q, departure_time, load,
                        total_travel_time, total_service_time,
                        total_charging_time, total_dist,
                        seg_Qtr, seg_Ttr, ra,
                        state_log)

            # ===== 在 prev_node2 之后插入 CS（纯插桩）=====
            snap_route.insert(prev_i + 1, cs_id2)

            # ===== 回滚状态到快照 =====
            route              = snap_route
            Q                  = snap_Q
            departure_time     = snap_t
            load               = snap_load
            total_travel_time  = snap_tt
            total_service_time = snap_st
            total_charging_time= snap_ct
            total_dist         = snap_dist
            seg_Qtr            = snap_seg_Qtr
            seg_Ttr            = snap_seg_Ttr
            ra                 = snap_ra

            # 修剪 state_log：只保留回退点之前的快照
            state_log = state_log[:prev_i + 1]

            # 下一轮外层 while，从 prev_node2 -> cs_id2 开始推进
            i = prev_i + 1

            mode_at_snap = self._ra_mode(ra)
            self.ra_log.append({
                "event": "risk_backtrack_insert",
                "insert_node": cs_id2,
                "after_node": prev_node2,
                "target_node": curr_node,  # 当前这轮想去的 curr_node
                "Q": Q,
                "time": departure_time,
                "mode": mode_at_snap
            })

            inserted = True
            break

        if not inserted:
            # 回退到头都找不到可插的 CS，risk_mode 也无能为力了
            return (False, True,
                    route, i,
                    Q, departure_time, load,
                    total_travel_time, total_service_time,
                    total_charging_time, total_dist,
                    seg_Qtr, seg_Ttr, ra,
                    state_log)

        # 成功插入 CS，回滚完成，交给外层 while 继续推进
        return (True, False,
                route, i,
                Q, departure_time, load,
                total_travel_time, total_service_time,
                total_charging_time, total_dist,
                seg_Qtr, seg_Ttr, ra,
                state_log)

    def _apply_cs_insert_ra_opportunity(
        self,
        route, i,
        prev_node, curr_node,
        Q, departure_time, load,
        ra_mode, lock_to_depot,
    ):
        """
        opportunity_mode 插桩：围绕 curr_node 选择前插/后插 CS，只改 route
        返回:
            applied: bool
        """
        if ra_mode != 'opportunity_mode':
            return False
        if curr_node not in self.cs_in_3km_node:
            return False
        if lock_to_depot:
            return False
        
        cs_id = self.cs_in_3km_node[curr_node]

        # 邻接去重：若已经是 [prev, cs, curr] 或 [prev, curr, cs]，则不重复插
        already_before = (route[i-1] == cs_id) if i-1 >= 0 else False
        already_after  = (i+1 < len(route) and route[i+1] == cs_id)

        if already_before or already_after:
            return False

        next_node = route[i+1] if i+1 < len(route) else None

        # 以距离增量选择前插/后插
        d_prev_cs   = self.dist_matrix[prev_node, cs_id]
        d_cs_curr   = self.dist_matrix[cs_id,   curr_node]
        d_prev_curr = self.dist_matrix[prev_node, curr_node]
        d_curr_cs   = self.dist_matrix[curr_node, cs_id]

        if next_node is not None:
            d_curr_next = self.dist_matrix[curr_node, next_node]
            d_cs_next   = self.dist_matrix[cs_id,    next_node]
            # 比较四段：prev-cs-curr-next vs prev-curr-cs-next
            insert_before_cost = d_prev_cs + d_cs_curr + d_curr_next
            insert_after_cost  = d_prev_curr + d_curr_cs + d_cs_next
        else:
            # 没有 next：退化成三段比较
            insert_before_cost = d_prev_cs + d_cs_curr
            insert_after_cost  = d_prev_curr + d_curr_cs

        if insert_before_cost + self.EPS < insert_after_cost:
            route.insert(i, cs_id)
        else:
            route.insert(i+1, cs_id)

        self.ra_log.append({
            "event": "opportunity_mode",
            "insert_node": cs_id,
            "after_node": prev_node,
            "target_node": curr_node,
            "Q": Q,
            "time": departure_time,
            "mode": ra_mode
        })

        return True

    def _apply_backtrack_insert(
        self,
        route, i, prev_node, curr_node,
        Q, departure_time, load,
        energy_needed, EPS, INF,
        state_log,
        cs_insert_counter, MAX_SAME_CS_PER_POS,
        total_travel_time, total_service_time,
        total_charging_time, total_dist,
        seg_Qtr, seg_Ttr, ra,
    ):
        """
        能量不足时回退插桩（纯插桩 + 状态回滚），不在这里推进 prev->cs。
        返回:
            applied: bool      是否执行了回退插桩
            infeasible: bool   是否判定整条路径不可行
            以及更新后的 route, i, Q, departure_time, load,
                        total_travel_time, total_service_time,
                        total_charging_time, total_dist,
                        seg_Qtr, seg_Ttr, ra, state_log
        """
        # 先看是否真的能量不足；如果可达，则什么都不做
        if Q + EPS >= energy_needed:
            return (False, False,
                    route, i,
                    Q, departure_time, load,
                    total_travel_time, total_service_time,
                    total_charging_time, total_dist,
                    seg_Qtr, seg_Ttr, ra,
                    state_log)
        # print('**********************************回退插桩*****************************')
        inserted = False
        # 尝试从最近的快照开始回退
        while state_log:
            snap = state_log.pop()

            prev_i   = snap["prev_i"]
            snap_route = snap["route"]
            snap_Q   = snap["Q"]
            snap_t   = snap["departure_time"]
            snap_load= snap["load"]
            snap_tt  = snap["total_travel_time"]
            snap_st  = snap["total_service_time"]
            snap_ct  = snap["total_charging_time"]
            snap_dist= snap["total_dist"]
            snap_seg_Qtr = snap["seg_Qtr"]
            snap_seg_Ttr = snap["seg_Ttr"]
            snap_ra      = snap["ra"]

            prev_node2 = snap_route[prev_i]
            cs_result = self._to_nearest_recharge_node(prev_node2, snap_Q, snap_t, snap_load)
            if cs_result is None:
                # 这个回退点没有可达 CS，继续再往前回退
                continue

            cs_id, to_cs_dist, to_cs_energy, to_cs_time = cs_result

            key = (prev_node2, cs_id)
            cs_insert_counter[key] = cs_insert_counter.get(key, 0) + 1
            if cs_insert_counter[key] > MAX_SAME_CS_PER_POS:
                # 在这个 prev_node2 后多次插同一个 CS，直接判不可行
                return (False, True,
                        snap_route, i,
                        Q, departure_time, load,
                        total_travel_time, total_service_time,
                        total_charging_time, total_dist,
                        seg_Qtr, seg_Ttr, ra,
                        state_log)

            # 在 prev_node2 之后插入 CS（纯插桩）
            snap_route.insert(prev_i + 1, cs_id)

            # 回滚状态到 snap
            route = snap_route
            Q = snap_Q
            departure_time = snap_t
            load = snap_load
            total_travel_time = snap_tt
            total_service_time = snap_st
            total_charging_time = snap_ct
            total_dist = snap_dist
            seg_Qtr = snap_seg_Qtr
            seg_Ttr = snap_seg_Ttr
            ra = snap_ra

            # 修剪 state_log：只保留回退点之前的快照
            state_log = state_log[:prev_i + 1]

            # 下一轮 while 从 prev_node2 -> cs_id 开始
            i = prev_i + 1

            mode_at_snap = self._ra_mode(ra)
            self.ra_log.append({
                "event": "backtrack_insert",
                "insert_node": cs_id,
                "after_node": prev_node2,
                "target_node": curr_node,  # 这次本来想去的点
                "Q": Q,
                "time": departure_time,
                "mode": mode_at_snap
            })

            inserted = True
            break

        if not inserted:
            # 回退到头都找不到可插的 CS，判不可行
            return (False, True,
                    route, i,
                    Q, departure_time, load,
                    total_travel_time, total_service_time,
                    total_charging_time, total_dist,
                    seg_Qtr, seg_Ttr, ra,
                    state_log)

        # 成功插入 CS，并回滚到回退点，交给下一轮循环推进
        return (True, False,
                route, i,
                Q, departure_time, load,
                total_travel_time, total_service_time,
                total_charging_time, total_dist,
                seg_Qtr, seg_Ttr, ra,
                state_log)



    def decode_backtrack_charging1(self, route, load, demand_scenario=None, departure_time=0):
        """
        EV 路径解码（前瞻 + 回退插桩策略）+ low_soc_mode 模式调试输出
        """
        print('111111111111111111111111111111111111111111111111111111111111111111')
        print(route)
        Q = self.Q_max
        EPS = self.EPS
        INF = float("inf")
        # 是否锁定“直奔终点模式”
        lock_to_depot = False
        # 查找cs附近的客户节点
        self.cs_in_3km_node = self._build_anchor_cs_map(route[1:-1])  # {node: nearest_cs}， route[1:-1]：去掉首尾depot
        # print('self.cs_in_3km_node', self.cs_in_3km_node)

        # 判断是否多次在同一个位置插入同一个cs，说明路径不可行
        cs_insert_counter = {}  # key: (prev_node, cs_id), value: 次数
        MAX_SAME_CS_PER_POS = 2  # 在同一个 prev_node 后面插同一个 CS 超过 1 次就判不可行
        
        total_charging_time = 0.0
        total_travel_time = 0.0
        total_service_time = 0.0
        total_dist = 0.0
        num_charge = 0

        self.ra_log = []
        # 初始 RA
        seg_Qtr = 0.0          # 从“上次充电”以来累计消耗的电量
        seg_Ttr = 0.0          # 从“上次充电”以来累计行驶时间（分钟）
        ra = 0.0               # 当前 RA 值（基于 seg_Qtr / seg_Ttr）
        
        # 记录起点 depot 的 RA
        if self.ra_model is not None:
            hour_of_day = (departure_time / 60.0) % 24.0
            RA0 = self.ra_model.R_instant(Qtr=0, Ttr=0, hour_of_day=hour_of_day)
            self.ra_log.append({
                "node": route[0],
                "Q": Q,
                "load": load,
                "time": departure_time,
                "seg_Qtr": 0,
                "seg_Ttr": 0,
                "hour": hour_of_day,
                "RA": RA0,
                "mode": self._ra_mode(RA0)
            })
        
        state_log = []
        i = 1
        while i < len(route):
            prev_node = route[i - 1]
            curr_node = route[i]
            print(f"\n[{i}] 当前处理: {prev_node} → {curr_node}, 当前电量: {Q:.2f}, 负载: {load}, 出发时间: {departure_time:.2f}")
            # print(route)
            # 记录快照（用于回退）
            state_log.append({
                "prev_i": i - 1,
                "route": route[:],
                "Q": Q,
                "departure_time": departure_time,
                "load": load,
                'total_travel_time': total_travel_time, 
                'total_service_time': total_service_time, 
                'total_charging_time': total_charging_time, 
                'total_dist': total_dist,
                'seg_Qtr': seg_Qtr,
                'seg_Ttr': seg_Ttr,
                "ra": ra
            })

            ## -------------------- 1) 判断RA模式 ---------------------
            ra_mode = self._ra_mode(ra)
            print('ra', ra, ra_mode)

            # === 1.1) risk_mode：直接去最近CS充电, 只插入CS 不更新状态 ===
            (applied, route_infeasible,
            route, i,
            Q, departure_time, load,
            total_travel_time, total_service_time,
            total_charging_time, total_dist,
            seg_Qtr, seg_Ttr, ra,
            state_log) = self._apply_cs_insert_ra_risk(
                route, i,
                prev_node, curr_node,
                Q, departure_time, load,
                ra_mode, lock_to_depot,
                cs_insert_counter, MAX_SAME_CS_PER_POS,
                state_log,
                total_travel_time, total_service_time,
                total_charging_time, total_dist,
                seg_Qtr, seg_Ttr, ra,
                EPS, INF,
            )
            if route_infeasible:
                # print("risk_mode，不能到达最近充电站")
                return (route, INF, INF, INF, INF, INF, INF, INF, INF)
            if applied:
                # 只改了 route，其他状态保持不变，从同一个 i 再来
                continue


            # === 1.2) opportunity_mode：去顺路的CS充电, 只插入CS 不更新状态 ----------------
            applied = self._apply_cs_insert_ra_opportunity(
                route, i, prev_node, curr_node,
                Q, departure_time, load,
                ra_mode, lock_to_depot
            )
            if applied:
                # 只改了 route，其他状态保持不变，从同一个 i 再来
                continue

            ## --------------------  2) 常规前进 prev → curr -------------------- 
            dist = self.dist_matrix[prev_node, curr_node]
            energy_needed, travel_time, _ = self.energy_model.calculate_one_node_energy_time(dist, departure_time, load)
            # print(f"➡️ 前往 {curr_node}，需要能量: {energy_needed:.2f}, 当前电量: {Q:.2f}")
            # print('   需要时间：', travel_time, "服务时间", self.all_nodes[curr_node].service_time)

            # === 2.1) 不可达：需要回退插桩, 只插入CS 不更新状态 ===
            (applied, route_infeasible, route, i, Q, departure_time, load,
            total_travel_time, total_service_time, total_charging_time, total_dist,
            seg_Qtr, seg_Ttr, ra, state_log) = self._apply_backtrack_insert(
                route, i, prev_node, curr_node,
                Q, departure_time, load,
                energy_needed, EPS, INF,
                state_log,
                cs_insert_counter, MAX_SAME_CS_PER_POS,
                total_travel_time, total_service_time,
                total_charging_time, total_dist,
                seg_Qtr, seg_Ttr, ra
            )

            if route_infeasible:
                # print("回退插桩不可行")
                return (route, INF, INF, INF, INF, INF, INF, INF, INF)
            if applied:
                # 已经回退并插入 CS，下一轮从新的 i / route 开始
                continue

            # === 2.2) 可达：推进 prev→curr（含服务） ===
            arrival_time = departure_time + travel_time
            departure_time = arrival_time          # 先只到达,判断demand后再进行服务
            Q -= energy_needed

            total_travel_time += travel_time
            total_dist        += dist

            # 分段量累积（只按行驶时间 & 行驶消耗）
            seg_Qtr += energy_needed
            seg_Ttr += travel_time

            ## --------------------  3) 常规前进时计算需求 -------------------- 
            if curr_node in self.customer_ids:
                if demand_scenario is not None:
                    demand_curr = demand_scenario[curr_node]
                else:
                    demand_curr = self.all_nodes[curr_node].demand
            else:
                demand_curr = 0.0

            # 只有 customer 节点才有需求（depot、CS 通常没有需求）
            if curr_node in self.customer_ids and demand_curr > 0:
                # 这里模型要求：不能分批配送
                # 如果当前载重不够，就先去 depot 装货，再回来一次性服务
                if load + EPS < demand_curr:
                    # 这里选择“不部分服务”，而是直接插入 curr -> depot -> curr 的 detour
                    (applied, infeasible,
                    route, i,
                    Q, departure_time, load,
                    total_travel_time, total_service_time,
                    total_charging_time, total_dist,
                    seg_Qtr, seg_Ttr, ra,
                    state_log) = self._handle_route_failure(
                        route=route,
                        i=i,
                        curr_node=curr_node,
                        Q=Q,
                        departure_time=departure_time,
                        load=load,
                        state_log=state_log,
                        cs_insert_counter=cs_insert_counter,
                        MAX_SAME_CS_PER_POS=MAX_SAME_CS_PER_POS,
                        total_travel_time=total_travel_time,
                        total_service_time=total_service_time,
                        total_charging_time=total_charging_time,
                        total_dist=total_dist,
                        seg_Qtr=seg_Qtr,
                        seg_Ttr=seg_Ttr,
                        ra=ra,
                        EPS=EPS,
                        INF=INF,
                    )

                    if infeasible:
                        # print("不能到达最近depot")
                        return (route, INF, INF, INF, INF, INF, INF, INF, INF)
                    if applied:
                        # 不要在这里更新 load（也不要服务 curr_node）
                        # print('需求不够，插入depot',route)
                        # print(i, route[i], curr_node)
                        continue

                # 运行到这里：说明 load 足够，可以一次性完成当前客户的全部需求
                service_time = self.all_nodes[curr_node].service_time
                departure_time += service_time
                total_service_time += service_time

                load -= demand_curr
            
            else:
                # 非 customer 节点（depot / CS / 其他），只考虑服务时间，不处理载重
                service_time = self.all_nodes[curr_node].service_time
                if service_time > 0:
                    departure_time      += service_time
                    total_service_time  += service_time


            # ---- 服务 curr_node 后 load≈0 ----
            if (curr_node in self.customer_ids) and (load <= self.EPS):
                # 查看后面还有哪些 customer
                remaining_nodes = route[i+1:-1]  # 去掉最后的终点 depot
                remaining_customers = [j for j in remaining_nodes if j in self.customer_ids]

                if remaining_customers:
                    # 计算“后续剩余总需求”
                    rem_demand = sum(self.all_nodes[j].demand for j in remaining_customers)
                    # 如果你在 main 里已经算好了 mu[j]，期望demand，也可以改成 rem_demand = sum(mu[j] for j in remaining_customers)

                    if rem_demand > self.EPS:
                        # ① load=0 且后续还有需求 -> 触发预防补货
                        applied, infeasible = self._handle_preventive_restock(
                            route=route,
                            i=i,
                            curr_node=curr_node,
                            Q=Q,
                            departure_time=departure_time,
                            load=load,
                            rem_demand=rem_demand,
                        )

                        if infeasible:
                            # print("不能到达最近depot")
                            return (route, INF, INF, INF, INF, INF, INF, INF, INF)
                        if applied:
                            # route 原来是: ..., curr(i), next, ...
                            # 现在变成:
                            #   A: ..., curr, depot, next, ...
                            #   B: ..., curr, cs, depot, next, ...
                            # 下一步要从 curr -> depot or curr -> cs
                            i += 1
                            continue

            ## --------------------  4) 若 curr 是 CS，则在此刻充电，并重置RA -------------------- 
            if curr_node in self.cs_ids:
                required_charge, charge_time = self._estimate_partial_charge(
                    i, route, Q, departure_time, load
                )

                Q = min(self.Q_max, Q + required_charge)
                departure_time += charge_time
                total_charging_time += charge_time
                num_charge += 1

                if self._can_reach_final_depot(i, route, Q, departure_time, load):
                    lock_to_depot = True

                # 在 CS 完成充电后，视作新一段开始 → 重置 seg_Qtr / seg_Ttr / ra
                seg_Qtr = 0.0
                seg_Ttr = 0.0
                ra = 0.0
                self.ra_log.append({
                    "event": "cs_charge",
                    "node": curr_node,
                    "Q": Q,
                    "time": departure_time,
                    "mode": ra_mode
                })

            ## --------------------  5) 若 curr 是 depot，则在此刻补货 --------------------
            if curr_node in self.depot_ids:
                # 1) 计算从当前下标 i 之后，所有“剩余客户”的总需求 rem_demand
                remaining_nodes = route[i+1:-1]  # 一般最后一个节点是终点 depot，这里不算进去

                # 过滤出后续的 customer
                remaining_customers = [nid for nid in remaining_nodes
                                    if nid in self.customer_ids]

                if not remaining_customers:
                    # 后面没有客户了，不用补货
                    pass
                else:
                    rem_demand = 0.0

                    # 2.1) 下一个客户：随机场景，用真实的 demand_scenario
                    next_customer = remaining_customers[0]
                    q_next = demand_scenario[next_customer]
                
                    rem_demand += q_next

                    # 2.2) 后续其他客户：只用平均需求（原始 deterministic demand）
                    for nid in remaining_customers[1:]:
                        rem_demand += self.all_nodes[nid].demand

                    # 3) 如果估计的剩余总需求 > 0，就按 rem_demand 来补货
                    if rem_demand > EPS:
                        load_capacity = getattr(self, "load_capacity", None)

                        # 你当前车上已经有 load，那么还需要补的量：
                        need_topup = max(0.0, rem_demand - load)

                        if load_capacity is not None:
                            # 补完之后载重不能超过容量
                            load = min(load_capacity, load + need_topup)
                        else:
                            load = load + need_topup


                # 3) 再在 depot 充电：把 depot 当作“带充电桩的仓库”
                #    充多少电，沿用你在 CS 里的 _estimate_partial_charge 策略
                required_charge, charge_time = self._estimate_partial_charge(
                    i, route, Q, departure_time, load
                )
                # print("路径货物不够，进入depot")
                # print(required_charge)

                if required_charge > 0:
                    Q = min(self.Q_max, Q + required_charge)
                    departure_time += charge_time
                    total_charging_time += charge_time
                    num_charge += 1

                    # 如果充完电之后已经能直接回终点 depot，则锁定“直奔终点模式”
                    if self._can_reach_final_depot(i, route, Q, departure_time, load):
                        lock_to_depot = True

                    # 在 depot 完成充电后，视作新一段开始 → 重置 seg_Qtr / seg_Ttr / ra
                    seg_Qtr = 0.0
                    seg_Ttr = 0.0
                    ra = 0.0

                    self.ra_log.append({
                        "event": "depot_charge",
                        "node": curr_node,
                        "Q": Q,
                        "time": departure_time,
                        "mode": self._ra_mode(ra)
                    })


            ## --------------------  6) 计算当前 RA 并记录 -------------------- 
            if self.ra_model is not None:
                hour_of_day = (departure_time / 60.0) % 24.0
                # 使用分段量 seg_Qtr / seg_Ttr 来计算当前段的 RA
                RA_now = self.ra_model.R_instant(Qtr=seg_Qtr, Ttr=seg_Ttr, hour_of_day=hour_of_day)
                ra = RA_now

                ra_mode_now = self._ra_mode(ra)  # 用新的 ra 判断模式

                # 记录 RA 日志
                self.ra_log.append({
                    "node": curr_node,
                    "Q": Q,
                    "load": load,
                    "time": departure_time,
                    "seg_Qtr": seg_Qtr,
                    "seg_Ttr": seg_Ttr,
                    "hour": hour_of_day,
                    "RA": RA_now,
                    "mode": ra_mode_now,    # safe / opportunity / risk
                })
                # print('ra',ra)


            i += 1

        # print(f"\n🔚 解码完成，总充电次数: {num_charge}, 总距离: {total_dist:.2f}, 总行驶时间: {total_travel_time:.2f}, 剩余电量: {Q:.2f}")
        return (
            route, total_dist, total_travel_time,
            total_charging_time, total_service_time,
            num_charge, Q, departure_time, load
        )

    

    def decode_backtrack_charging(self, route, load, demand_scenario=None, departure_time=0,
                                split_on_due=False):
        """
        EV 路径解码（前瞻 + 回退插桩策略）+ low_soc_mode 模式调试输出
        """
        print('111111111111111111111111111111111111111111111111111111111111111111')
        print(route)
        Q = self.Q_max
        EPS = self.EPS
        INF = float("inf")
        # 是否锁定“直奔终点模式”
        lock_to_depot = False
        # 查找cs附近的客户节点
        self.cs_in_3km_node = self._build_anchor_cs_map(route[1:-1])  # {node: nearest_cs}， route[1:-1]：去掉首尾depot
        # print('self.cs_in_3km_node', self.cs_in_3km_node)

        # 判断是否多次在同一个位置插入同一个cs，说明路径不可行
        cs_insert_counter = {}  # key: (prev_node, cs_id), value: 次数
        MAX_SAME_CS_PER_POS = 2  # 在同一个 prev_node 后面插同一个 CS 超过 1 次就判不可行
        
        total_charging_time = 0.0
        total_travel_time = 0.0
        total_service_time = 0.0
        total_dist = 0.0
        num_charge = 0

        self.ra_log = []
        # 初始 RA
        seg_Qtr = 0.0          # 从“上次充电”以来累计消耗的电量
        seg_Ttr = 0.0          # 从“上次充电”以来累计行驶时间（分钟）
        ra = 0.0               # 当前 RA 值（基于 seg_Qtr / seg_Ttr）
        
        # 记录起点 depot 的 RA
        if self.ra_model is not None:
            hour_of_day = (departure_time / 60.0) % 24.0
            RA0 = self.ra_model.R_instant(Qtr=0, Ttr=0, hour_of_day=hour_of_day)
            self.ra_log.append({
                "node": route[0],
                "Q": Q,
                "load": load,
                "time": departure_time,
                "seg_Qtr": 0,
                "seg_Ttr": 0,
                "hour": hour_of_day,
                "RA": RA0,
                "mode": self._ra_mode(RA0)
            })
        
        state_log = []
        i = 1
        while i < len(route):
            prev_node = route[i - 1]
            curr_node = route[i]
            print(f"\n[{i}] 当前处理: {prev_node} → {curr_node}, 当前电量: {Q:.2f}, 负载: {load}, 出发时间: {departure_time:.2f}")
            # print(route)
            # 记录快照（用于回退）
            state_log.append({
                "prev_i": i - 1,
                "route": route[:],
                "Q": Q,
                "departure_time": departure_time,
                "load": load,
                'total_travel_time': total_travel_time, 
                'total_service_time': total_service_time, 
                'total_charging_time': total_charging_time, 
                'total_dist': total_dist,
                'seg_Qtr': seg_Qtr,
                'seg_Ttr': seg_Ttr,
                "ra": ra
            })

            ## -------------------- 1) 判断RA模式 ---------------------
            ra_mode = self._ra_mode(ra)
            print('ra', ra, ra_mode)

            # === 1.1) risk_mode：直接去最近CS充电, 只插入CS 不更新状态 ===
            (applied, route_infeasible,
            route, i,
            Q, departure_time, load,
            total_travel_time, total_service_time,
            total_charging_time, total_dist,
            seg_Qtr, seg_Ttr, ra,
            state_log) = self._apply_cs_insert_ra_risk(
                route, i,
                prev_node, curr_node,
                Q, departure_time, load,
                ra_mode, lock_to_depot,
                cs_insert_counter, MAX_SAME_CS_PER_POS,
                state_log,
                total_travel_time, total_service_time,
                total_charging_time, total_dist,
                seg_Qtr, seg_Ttr, ra,
                EPS, INF,
            )
            if route_infeasible:
                # print("risk_mode，不能到达最近充电站")
                return (route, INF, INF, INF, INF, INF, INF, INF, INF, [])
            if applied:
                # 只改了 route，其他状态保持不变，从同一个 i 再来
                continue


            # === 1.2) opportunity_mode：去顺路的CS充电, 只插入CS 不更新状态 ----------------
            applied = self._apply_cs_insert_ra_opportunity(
                route, i, prev_node, curr_node,
                Q, departure_time, load,
                ra_mode, lock_to_depot
            )
            if applied:
                # 只改了 route，其他状态保持不变，从同一个 i 再来
                continue

            ## --------------------  2) 常规前进 prev → curr -------------------- 
            dist = self.dist_matrix[prev_node, curr_node]
            energy_needed, travel_time, _ = self.energy_model.calculate_one_node_energy_time(dist, departure_time, load)
            # print(f"➡️ 前往 {curr_node}，需要能量: {energy_needed:.2f}, 当前电量: {Q:.2f}")
            # print('   需要时间：', travel_time, "服务时间", self.all_nodes[curr_node].service_time)

            # === 2.1) 不可达：需要回退插桩, 只插入CS 不更新状态 ===
            (applied, route_infeasible, route, i, Q, departure_time, load,
            total_travel_time, total_service_time, total_charging_time, total_dist,
            seg_Qtr, seg_Ttr, ra, state_log) = self._apply_backtrack_insert(
                route, i, prev_node, curr_node,
                Q, departure_time, load,
                energy_needed, EPS, INF,
                state_log,
                cs_insert_counter, MAX_SAME_CS_PER_POS,
                total_travel_time, total_service_time,
                total_charging_time, total_dist,
                seg_Qtr, seg_Ttr, ra
            )

            if route_infeasible:
                # print("回退插桩不可行")
                return (route, INF, INF, INF, INF, INF, INF, INF, INF, [])
            if applied:
                # 已经回退并插入 CS，下一轮从新的 i / route 开始
                continue

            # === 2.2) 可达：推进 prev→curr（含服务） ===
            arrival_time = departure_time + travel_time
            departure_time = arrival_time          # 先只到达,判断demand后再进行服务
            Q -= energy_needed

            total_travel_time += travel_time
            total_dist        += dist

            # 分段量累积（只按行驶时间 & 行驶消耗）
            seg_Qtr += energy_needed
            seg_Ttr += travel_time

            ## --------------------  3) 常规前进时计算需求 -------------------- 
            if curr_node in self.customer_ids:
                if demand_scenario is not None:
                    demand_curr = demand_scenario[curr_node]
                else:
                    demand_curr = self.all_nodes[curr_node].demand
            else:
                demand_curr = 0.0

            # 只有 customer 节点才有需求（depot、CS 通常没有需求）
            if curr_node in self.customer_ids and demand_curr > 0:
                # 这里模型要求：不能分批配送
                # 如果当前载重不够，就先去 depot 装货，再回来一次性服务
                if load + EPS < demand_curr:
                    # 这里选择“不部分服务”，而是直接插入 curr -> depot -> curr 的 detour
                    (applied, infeasible,
                    route, i,
                    Q, departure_time, load,
                    total_travel_time, total_service_time,
                    total_charging_time, total_dist,
                    seg_Qtr, seg_Ttr, ra,
                    state_log) = self._handle_route_failure(
                        route=route,
                        i=i,
                        curr_node=curr_node,
                        Q=Q,
                        departure_time=departure_time,
                        load=load,
                        state_log=state_log,
                        cs_insert_counter=cs_insert_counter,
                        MAX_SAME_CS_PER_POS=MAX_SAME_CS_PER_POS,
                        total_travel_time=total_travel_time,
                        total_service_time=total_service_time,
                        total_charging_time=total_charging_time,
                        total_dist=total_dist,
                        seg_Qtr=seg_Qtr,
                        seg_Ttr=seg_Ttr,
                        ra=ra,
                        EPS=EPS,
                        INF=INF,
                    )

                    if infeasible:
                        # print("不能到达最近depot")
                        return (route, INF, INF, INF, INF, INF, INF, INF, INF, [])
                    if applied:
                        # 不要在这里更新 load（也不要服务 curr_node）
                        # print('需求不够，插入depot',route)
                        # print(i, route[i], curr_node)
                        continue

                # 运行到这里：说明 load 足够，可以一次性完成当前客户的全部需求
                service_time = self.all_nodes[curr_node].service_time
                departure_time += service_time
                total_service_time += service_time

                load -= demand_curr
            
            else:
                # 非 customer 节点（depot / CS / 其他），只考虑服务时间，不处理载重
                service_time = self.all_nodes[curr_node].service_time
                if service_time > 0:
                    departure_time      += service_time
                    total_service_time  += service_time


            # ---- 服务 curr_node 后 load≈0 ----
            if (curr_node in self.customer_ids) and (load <= self.EPS):
                # 查看后面还有哪些 customer
                remaining_nodes = route[i+1:-1]  # 去掉最后的终点 depot
                remaining_customers = [j for j in remaining_nodes if j in self.customer_ids]

                if remaining_customers:
                    # 计算“后续剩余总需求”
                    rem_demand = sum(self.all_nodes[j].demand for j in remaining_customers)
                    # 如果你在 main 里已经算好了 mu[j]，期望demand，也可以改成 rem_demand = sum(mu[j] for j in remaining_customers)

                    if rem_demand > self.EPS:
                        # ① load=0 且后续还有需求 -> 触发预防补货
                        applied, infeasible = self._handle_preventive_restock(
                            route=route,
                            i=i,
                            curr_node=curr_node,
                            Q=Q,
                            departure_time=departure_time,
                            load=load,
                            rem_demand=rem_demand,
                        )

                        if infeasible:
                            # print("不能到达最近depot")
                            return (route, INF, INF, INF, INF, INF, INF, INF, INF, [])
                        if applied:
                            # route 原来是: ..., curr(i), next, ...
                            # 现在变成:
                            #   A: ..., curr, depot, next, ...
                            #   B: ..., curr, cs, depot, next, ...
                            # 下一步要从 curr -> depot or curr -> cs
                            i += 1
                            continue

            ## --------------------  4) 若 curr 是 CS，则在此刻充电，并重置RA -------------------- 
            if curr_node in self.cs_ids:
                required_charge, charge_time = self._estimate_partial_charge(
                    i, route, Q, departure_time, load
                )

                Q = min(self.Q_max, Q + required_charge)
                departure_time += charge_time
                total_charging_time += charge_time
                num_charge += 1

                if self._can_reach_final_depot(i, route, Q, departure_time, load):
                    lock_to_depot = True

                # 在 CS 完成充电后，视作新一段开始 → 重置 seg_Qtr / seg_Ttr / ra
                seg_Qtr = 0.0
                seg_Ttr = 0.0
                ra = 0.0
                self.ra_log.append({
                    "event": "cs_charge",
                    "node": curr_node,
                    "Q": Q,
                    "time": departure_time,
                    "mode": ra_mode
                })

            ## --------------------  5) 若 curr 是 depot，则在此刻补货 --------------------
            if curr_node in self.depot_ids:
                # 1) 计算从当前下标 i 之后，所有“剩余客户”的总需求 rem_demand
                remaining_nodes = route[i+1:-1]  # 一般最后一个节点是终点 depot，这里不算进去

                # 过滤出后续的 customer
                remaining_customers = [nid for nid in remaining_nodes
                                    if nid in self.customer_ids]

                if not remaining_customers:
                    # 后面没有客户了，不用补货
                    pass
                else:
                    rem_demand = 0.0

                    # 2.1) 下一个客户：随机场景，用真实的 demand_scenario
                    next_customer = remaining_customers[0]
                    q_next = demand_scenario[next_customer]
                
                    rem_demand += q_next

                    # 2.2) 后续其他客户：只用平均需求（原始 deterministic demand）
                    for nid in remaining_customers[1:]:
                        rem_demand += self.all_nodes[nid].demand

                    # 3) 如果估计的剩余总需求 > 0，就按 rem_demand 来补货
                    if rem_demand > EPS:
                        load_capacity = getattr(self, "load_capacity", None)

                        # 你当前车上已经有 load，那么还需要补的量：
                        need_topup = max(0.0, rem_demand - load)

                        if load_capacity is not None:
                            # 补完之后载重不能超过容量
                            load = min(load_capacity, load + need_topup)
                        else:
                            load = load + need_topup


                # 3) 再在 depot 充电：把 depot 当作“带充电桩的仓库”
                #    充多少电，沿用你在 CS 里的 _estimate_partial_charge 策略
                required_charge, charge_time = self._estimate_partial_charge(
                    i, route, Q, departure_time, load
                )
                # print("路径货物不够，进入depot")
                # print(required_charge)

                if required_charge > 0:
                    Q = min(self.Q_max, Q + required_charge)
                    departure_time += charge_time
                    total_charging_time += charge_time
                    num_charge += 1

                    # 如果充完电之后已经能直接回终点 depot，则锁定“直奔终点模式”
                    if self._can_reach_final_depot(i, route, Q, departure_time, load):
                        lock_to_depot = True

                    # 在 depot 完成充电后，视作新一段开始 → 重置 seg_Qtr / seg_Ttr / ra
                    seg_Qtr = 0.0
                    seg_Ttr = 0.0
                    ra = 0.0

                    self.ra_log.append({
                        "event": "depot_charge",
                        "node": curr_node,
                        "Q": Q,
                        "time": departure_time,
                        "mode": self._ra_mode(ra)
                    })


            ## --------------------  6) 计算当前 RA 并记录 -------------------- 
            if self.ra_model is not None:
                hour_of_day = (departure_time / 60.0) % 24.0
                # 使用分段量 seg_Qtr / seg_Ttr 来计算当前段的 RA
                RA_now = self.ra_model.R_instant(Qtr=seg_Qtr, Ttr=seg_Ttr, hour_of_day=hour_of_day)
                ra = RA_now

                ra_mode_now = self._ra_mode(ra)  # 用新的 ra 判断模式

                # 记录 RA 日志
                self.ra_log.append({
                    "node": curr_node,
                    "Q": Q,
                    "load": load,
                    "time": departure_time,
                    "seg_Qtr": seg_Qtr,
                    "seg_Ttr": seg_Ttr,
                    "hour": hour_of_day,
                    "RA": RA_now,
                    "mode": ra_mode_now,    # safe / opportunity / risk
                })
                # print('ra',ra)

            # ==================== 7) depot 时间窗切车判定（最近depot，due字段） ====================
            if split_on_due:
                # 如果后面还有节点（不是最后一个），才考虑“去 next 会不会走死”
                if i < len(route) - 1:
                    next_node = route[i + 1]

                    # 终点 depot 不需要再检查
                    if next_node not in self.depot_ids:
                        # 选择“回最近depot”（以 next 为参更合理：因为你是判断去 next 之后能否回仓）
                        dist_to_depots = self.dist_matrix[self.depot_ids, next_node]
                        nearest_depot = self.depot_ids[np.argmin(dist_to_depots)]

                        depot_due = getattr(self.all_nodes[nearest_depot], "due_time", None)
                        if depot_due is None:
                            raise AttributeError("Depot node has no 'due_time' field.")

                        # --- 最乐观估计：curr -> next -> nearest_depot 的最早回仓时间 ---
                        dist1 = self.dist_matrix[curr_node, next_node]
                        _, t1, _ = self.energy_model.calculate_one_node_energy_time(dist1, departure_time, load)

                        st_next = self.all_nodes[next_node].service_time

                        dist2 = self.dist_matrix[next_node, nearest_depot]
                        _, t2, _ = self.energy_model.calculate_one_node_energy_time(
                            dist2, departure_time + t1 + st_next, load
                        )

                        earliest_back = departure_time + t1 + st_next + t2

                        # 连“最乐观直达”都超窗：必须在 curr 结束本车（不再去 next）
                        if earliest_back > depot_due + EPS:
                            # 当前车路线：从起点到 curr，然后回最近depot
                            served_route = route[:i+1] + [nearest_depot]

                            # 剩余节点（原route里 curr 后面的部分，去掉原终点depot）
                            remaining_nodes = route[i+1:-1]
                            remaining_customers = [nid for nid in remaining_nodes if nid in self.customer_ids]

                            return (
                                served_route, total_dist, total_travel_time,
                                total_charging_time, total_service_time,
                                num_charge, Q, departure_time, load,
                                remaining_customers
                            )
            # =======================================================================


            i += 1

        # print(f"\n🔚 解码完成，总充电次数: {num_charge}, 总距离: {total_dist:.2f}, 总行驶时间: {total_travel_time:.2f}, 剩余电量: {Q:.2f}")
        return (
            route, total_dist, total_travel_time,
            total_charging_time, total_service_time,
            num_charge, Q, departure_time, load,
            []
        )





def calculate_cost(ev_number, travel_time, charging_time, service_time, params):

    CostDetail = namedtuple("CostDetail", [
        "dispatch_cost",
        "travel_cost",
        "service_cost",
        "charging_cost",
        # "wait_cost",
        # "delay_cost"
    ])

    dispatch_cost = params.c1 * ev_number
    travel_cost = params.c2 * travel_time
    service_cost = params.c3 * service_time
    charging_cost = params.c4 * charging_time

    cost_detail = CostDetail(dispatch_cost, travel_cost, service_cost, charging_cost)
    total_cost = sum(cost_detail)
    return total_cost, cost_detail







