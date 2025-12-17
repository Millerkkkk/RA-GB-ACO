import os
import numpy as np
import pandas as pd

# =========================
# 参数区：根据你的问题自己设
# =========================

# 车辆最大单程续航距离（你自己填，比如 100）
EV_RANGE = 100.0

# 安全半径系数；R_safe = SAFE_FACTOR * EV_RANGE
# 0.5 ~ 0.7 比较常见
SAFE_FACTOR = 0.5  

# 至多从 c 中新增多少个充电站（防止无限加）
MAX_NEW_STATIONS = 50


# =========================
# 读取实例
# =========================
def load_instance_as_df(path: str) -> pd.DataFrame:
    """
    假设 txt 是空格分隔，并且格式和你贴出来的 DataFrame 一致：
    id     type       x      y      demand   ready   due   service
    如果你的文件本身没有表头，可以在 read_csv 之后手动加上 columns。
    """
    df = pd.read_csv(path, delim_whitespace=True)

    # 如果没有列名，这里给一份默认的（你可以按实际情况改）
    expected_cols = ['id', 'type', 'x', 'y', 'demand', 'ready', 'due', 'service']
    if len(df.columns) == len(expected_cols) and df.columns[0] != 'id':
        df.columns = expected_cols

    # 确保有 id 列，如果没有，就把当前 index 当成 id
    if 'id' not in df.columns:
        df['id'] = df.index

    # 为了方便，把 id 设为 index（可选）
    df = df.set_index('id', drop=False)
    return df


# =========================
# 贪心选充电站算法
# =========================
def select_station_locations_fixed_K(df: pd.DataFrame,
                                     ev_range: float,
                                     K: int):
    """
    在 type='c' 的客户节点中选择 K 个节点作为“充电站位置”。
    depot 视为已有的充电点。
    
    算法：最远点贪心（k-center 近似）
      1. S = {所有 depot }
      2. 重复 K 次：
         - 对每个客户，计算到 S 中最近点的距离
         - 找到最远的那个客户 i*
         - 把 i* 加入 S，作为新的 station 位置

    返回：
      station_customer_ids: 长度为 K 的客户 id 列表（推荐作为充电站位置）
      max_dist: 选完后的“客户到最近充电点”的最大距离
    """
    df = df.copy()

    depot_ids = df.loc[df['type'] == 'd', 'id'].to_numpy()
    customer_ids = df.loc[df['type'] == 'c', 'id'].to_numpy()

    if len(depot_ids) == 0:
        raise ValueError("数据中没有 depot (type='d')，请检查输入。")
    if len(customer_ids) == 0:
        raise ValueError("数据中没有 customer (type='c')，请检查输入。")
    if K <= 0:
        raise ValueError("K 必须 > 0。")
    if K > len(customer_ids):
        raise ValueError(f"K={K} 大于客户数量 {len(customer_ids)}，不合理。")

    # 预计算距离矩阵
    coords = df[['x', 'y']].to_numpy()
    id_list = df['id'].to_list()
    id_to_pos = {nid: i for i, nid in enumerate(id_list)}

    diff = coords[:, None, :] - coords[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1)

    # 初始充电点集合：所有 depot
    current_centers = list(depot_ids)
    station_customer_ids = []

    def compute_dist_to_centers():
        """返回每个 customer 到最近 center 的距离数组 dist_to_center"""
        center_pos = np.array([id_to_pos[nid] for nid in current_centers], dtype=int)
        cust_pos = np.array([id_to_pos[nid] for nid in customer_ids], dtype=int)
        dist_to_center = dist_mat[np.ix_(cust_pos, center_pos)].min(axis=1)
        return dist_to_center

    for step in range(K):
        dist_to_center = compute_dist_to_centers()
        # 找到当前最远的客户
        worst_idx = dist_to_center.argmax()
        worst_c_id = customer_ids[worst_idx]
        worst_dist = dist_to_center[worst_idx]

        print(f"[Step {step+1}/{K}] 选择客户 {worst_c_id} 作为 station，当前最远距离 = {worst_dist:.2f}")

        station_customer_ids.append(worst_c_id)
        current_centers.append(worst_c_id)

    # 最终的覆盖情况
    dist_to_center = compute_dist_to_centers()
    max_dist = dist_to_center.max()
    print(f"\n最终：所有客户到最近 {{depot + station}} 的最大距离 = {max_dist:.2f}")
    print(f"（相对于最大续航 {ev_range:.2f}，占比 {max_dist / ev_range:.2f}）")

    # 如果你想用 SAFE_FACTOR 看看是否足够安全，可以这里判断一下：
    R_safe = SAFE_FACTOR * ev_range
    print(f"安全半径 R_safe = {R_safe:.2f}，是否满足：max_dist <= R_safe ? {max_dist <= R_safe}")

    return station_customer_ids, max_dist



def rebuild_stations_with_selected_customers(df: pd.DataFrame,
                                             station_customer_ids: list) -> pd.DataFrame:
    """
    使用 station_customer_ids 这 K 个客户的坐标，来重新布置原有的 K 个 f 节点。

    做法：
      - 取出当前所有 f 的 id：f_ids
      - 假设 len(f_ids) == len(station_customer_ids) == K
      - 把第 i 个 f 的 (x, y) 设为第 i 个 station_customer 的 (x, y)
      - 其它字段（demand/ready/due/service）保持原 f 的值不变
      - 所有 c、d 的行完全不变

    返回：新的 df（副本）
    """
    df_new = df.copy()

    f_ids = df_new.loc[df_new['type'] == 'f', 'id'].to_numpy()
    if len(f_ids) != len(station_customer_ids):
        raise ValueError(f"f 的数量 {len(f_ids)} 与 station_customer_ids 数量 {len(station_customer_ids)} 不一致。")

    # 为了稳定，对 id 排个序再一一对应（可选）
    f_ids_sorted = np.sort(f_ids)
    station_ids_sorted = np.sort(np.array(station_customer_ids))

    for f_id, c_id in zip(f_ids_sorted, station_ids_sorted):
        df_new.loc[f_id, ['x', 'y']] = df_new.loc[c_id, ['x', 'y']].values
        # 确认类型仍然是 'f'
        df_new.loc[f_id, 'type'] = 'f'

    return df_new


# =========================
# 主程序示例
# =========================
if __name__ == "__main__":
    instance_name = 'pr07_evrp'
    base_path = r"D:\02_Research\DataSet\C-mdvrptw-improved"
    file_path = os.path.join(base_path, f"{instance_name}.txt")

    df = load_instance_as_df(file_path)
    print(f"读入节点数：{len(df)}")

    # 把“目标充电站数量 K”设为当前数据里已有的 f 的数量
    current_f_ids = df.loc[df['type'] == 'f', 'id'].to_numpy()
    K = len(current_f_ids)
    print(f"当前数据中已有充电站数量（type='f'）：{K}")

    # 1) 用 k-center 贪心，在所有 c 中选 K 个“站点位置参考”
    station_ids, max_dist = select_station_locations_fixed_K(
        df,
        ev_range=EV_RANGE,
        K=K
    )

    print("\n推荐的充电站位置（客户节点 id）：")
    print(station_ids)

    # # 如果你希望把修改后的实例写回文件，可以这样做（可选）：
    # out_path = os.path.join(base_path, f"{instance_name}_with_stations.txt")
    # df_new.to_csv(out_path, sep='\t', index=False)
    # print(f"\n带推荐充电站的实例已保存到：{out_path}")
