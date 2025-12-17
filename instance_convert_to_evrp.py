import os
import random
from matplotlib import cm, pyplot as plt
import numpy as np  # 你后面 EVRPInstance 会用到


with open(r"D:\02_Research\DataSet\C-mdvrptw\pr20", "r") as f:
    for i in range(20):
        line = f.readline()
        if not line:    # 文件不够20行时避免报错
            break
        print(line, end="")








# =========================
# Node 节点类
# =========================
class Node:
    def __init__(self, idx: int, node_type: str, x: float, y: float,
                 demand: float, ready_time: float, due_time: float, service_time: float):
        self.idx = idx
        self.node_type = node_type  # 'd' = depot, 'c' = customer, 'f' = charging station
        self.x = x
        self.y = y
        self.demand = demand
        self.ready_time = ready_time
        self.due_time = due_time
        self.service_time = service_time
        self.nearest_depot: int = -1
        self.nearest_cs: int = -1

    def is_depot(self):
        return self.node_type == 'd'

    def is_customer(self):
        return self.node_type == 'c'

    def is_charging_station(self):
        return self.node_type == 'f'

    def location(self):
        return (self.x, self.y)

    def __repr__(self):
        return f"<Node {self.idx}: type={self.node_type}, ({self.x},{self.y}), demand={self.demand}>"


# =========================
# 实例载入（加载数据类 + 最近depot/CS写入到 Node 属性）
# =========================
class EVRPInstance:
    def __init__(self, file_path):
        """
        将 file_path 转为具体的实例数据
        """
        self.nodes = []          # List[Node]
        self.customer_ids = []   # List[int]
        self.depot_ids = []      # List[int]
        self.cs_ids = []         # List[int]
        self.distance_matrix: np.ndarray

        self.load_data(file_path)

    def load_data(self, file_path):
        nodes = []
        depot_ids = []
        cs_ids = []
        customer_ids = []

        with open(file_path, 'r') as f:
            lines = f.readlines()

        for idx, line in enumerate(lines):
            if idx == 0:
                continue  # Skip header
            line = line.strip()
            if not line:
                continue
            items = line.split()
            if len(items) < 8:
                continue
            try:
                node_type    = items[1]
                x, y         = float(items[2]), float(items[3])
                demand       = float(items[4])
                ready_time   = float(items[5])
                due_time     = float(items[6])
                service_time = float(items[7])
            except (ValueError, IndexError):
                continue

            node = Node(idx-1, node_type, x, y, demand, ready_time, due_time, service_time)
            nodes.append(node)

            if node_type == 'd':
                depot_ids.append(idx - 1)
            elif node_type == 'f':
                cs_ids.append(idx - 1)
            elif node_type == 'c':
                customer_ids.append(idx - 1)

        node_count = len(nodes)
        distance_matrix = np.zeros((node_count, node_count))
        for i in range(node_count):
            for j in range(node_count):
                distance_matrix[i, j] = np.linalg.norm(
                    np.array(nodes[i].location()) - np.array(nodes[j].location())
                )

        # 设置类属性
        self.nodes = nodes
        self.customer_ids = customer_ids
        self.depot_ids = depot_ids
        self.cs_ids = cs_ids
        self.distance_matrix = distance_matrix






def plot_evrp_instance(instance: EVRPInstance,
                       show_index: bool = False,
                       title: str = None,
                       save_path: str = None):
    """
    可视化一个 EVRPInstance 中 depot / CS / customer 的分布
    """
    nodes = instance.nodes
    depot_ids = instance.depot_ids
    cs_ids = instance.cs_ids
    customer_ids = instance.customer_ids

    coords = np.array([n.location() for n in nodes])

    fig, ax = plt.subplots(figsize=(8, 7))

    # 仓库：红色三角形
    if depot_ids:
        d_xy = coords[depot_ids]
        ax.scatter(
            d_xy[:, 0], d_xy[:, 1],
            s=80, marker='^', c='#D02C1B',
            label='Depot', zorder=3
        )

    # 充电站：绿色方形
    if cs_ids:
        cs_xy = coords[cs_ids]
        ax.scatter(
            cs_xy[:, 0], cs_xy[:, 1],
            s=60, marker='s', c='#25A61F',
            label='CS', zorder=3
        )

    # 客户：蓝色圆点
    if customer_ids:
        c_xy = coords[customer_ids]
        ax.scatter(
            c_xy[:, 0], c_xy[:, 1],
            s=30, marker='o', c='#3179B5',
            label='Customer', alpha=0.7, zorder=2
        )

    # 可选：在每个点旁边标 index
    if show_index:
        for nid, node in enumerate(nodes):
            x, y = node.location()

            # --- 判断节点类型 ---
            if nid in cs_ids:
                # CS：右侧中间（x+偏移，y 不动）
                ax.text(x + 0.4, y, str(nid),
                        fontsize=6, color='red', alpha=0.9,
                        ha='left', va='center')
            elif nid in depot_ids:
                # Depot：略偏上
                ax.text(x, y + 0.4, str(nid),
                        fontsize=6, color='red', alpha=0.9,
                        ha='center', va='bottom')
            else:
                # Customer：右上角
                ax.text(x + 0.2, y + 0.2, str(nid),
                        fontsize=6, alpha=0.8,
                        ha='left', va='bottom')


    if title is None:
        title = "EVRP Instance (Depot / CS / Customer)"

    ax.set_title(title)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=9)

    # 边界稍微留点边距
    xmn, xmx = np.nanmin(coords[:, 0]), np.nanmax(coords[:, 0])
    ymn, ymx = np.nanmin(coords[:, 1]), np.nanmax(coords[:, 1])
    dx = max((xmx - xmn) * 0.05, 1e-6)
    dy = max((ymx - ymn) * 0.05, 1e-6)
    ax.set_xlim(xmn - dx, xmx + dx)
    ax.set_ylim(ymn - dy, ymx + dy)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300)
    plt.show()
    return fig, ax




# -------------------------
# 解析 Cordeau MDVRP/MDVRPTW
# -------------------------
def parse_cordeau_mdvrp(path):
    """
    解析 Cordeau MDVRP/MDVRPTW 实例
    返回:
        info: 基本信息字典
        customers: {id: {"x","y","d","q","e","l"}}
        depots: {id: {"x","y","d"}}
    """
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    # 第一行: type m n t
    type_, m, n, t = map(int, lines[0].split())
    info = {
        "type": type_,
        "vehicles": m,
        "customers": n,
        "depots": t,
    }

    # 接下来 t 行: D Q
    D_list = []
    Q_list = []
    for i in range(1, 1 + t):
        D, Q = map(float, lines[i].split())
        D_list.append(D)
        Q_list.append(Q)
    info["D_list"] = D_list
    info["Q_list"] = Q_list

    # 后面 n + t 行: 节点
    node_lines = lines[1 + t : 1 + t + n + t]

    customers = {}
    depots = {}

    # 前 n 行是客户
    for line in node_lines[:n]:
        parts = line.split()
        i = int(parts[0])
        x = float(parts[1])
        y = float(parts[2])
        d = float(parts[3])   # service time
        q = float(parts[4])   # demand

        # 可能有时间窗 e, l（MDVRPTW）
        if len(parts) >= 9:
            e = float(parts[-2])
            l = float(parts[-1])
        else:
            e = 0.0
            l = 1e9  # 相当于“无限大时间窗”

        customers[i] = {"x": x, "y": y, "d": d, "q": q, "e": e, "l": l}

    # 后 t 行是仓库
    for line in node_lines[n:]:
        parts = line.split()
        i = int(parts[0])
        x = float(parts[1])
        y = float(parts[2])
        d = float(parts[3])
        q = float(parts[4])  
        e = float(parts[-2])
        l = float(parts[-1])
        depots[i] = {"x": x, "y": y, "d": d, "q": q, "e": e, "l": l}

    return info, customers, depots


# -------------------------
# 构造你的 Node 文件（带随机 CS）
# -------------------------
def build_node_file_from_cordeau(
    in_path,
    out_path,
    seed=None,
):
    """
    将 Cordeau MDVRP/MDVRPTW 实例转换成你的 Node/EVRPInstance 使用的数据格式：
        id  node_type  x  y  demand  ready_time  due_time  service_time

    规则：
    - 仓库 -> node_type 'd', demand = 0, time window [0, INF]
    - 客户 -> node_type 'c', demand = q, time window [e, l], service_time = d
    - 从客户中随机选 num_cs 个作为 CS：
        * 额外增加 node_type 'f' 的节点
        * 坐标 = 对应客户坐标
        * demand = 0（作为纯充电站，不再有需求）
        * 时间窗沿用客户的 e, l
    """
    # 只有给 seed 才固定随机数
    if seed is not None:
        random.seed(seed)

    info, customers, depots = parse_cordeau_mdvrp(in_path)
    # print(info)
    # print(customers)
    # print(depots)

    if len(depots) == 4:
        num_cs = 10
    elif len(depots) == 6:
        num_cs = 14

    random.seed(seed)
    cs_orig_ids = sorted(random.sample(list(customers.keys()), num_cs))
    print(f"从客户中随机选出的 CS 原始 id: {cs_orig_ids}")

    lines_out = []

    # 第 0 行 header（你的 EVRPInstance 会跳过这一行）
    header = (
        f"{'id':<6s} "
        f"{'type':<10s} "
        f"{'x':<12s} "
        f"{'y':<12s} "
        f"{'demand':<12s} "
        f"{'ready':<12s} "
        f"{'due':<12s} "
        f"{'service':<12s}"
    )
    lines_out.append(header)


    node_idx = 0

    # 取第一个 depot 的时间窗（给 CS 用）
    first_depot = sorted(depots.items())[0][1]

    # 1) 写 depot 节点
    #    node_type = 'd', demand = 0, 时间窗给宽一点
    for did, d in sorted(depots.items()):
        x = d["x"]
        y = d["y"]
        demand = 0.0
        service_time = d["d"]
        ready_time = d["e"]
        due_time = d["l"]

        node_type = 'd'
        line = f"{node_idx:<8d} {node_type:<6s} {x:<10.3f} {y:<14.3f} {demand:<16.1f} {ready_time:<10.1f} {due_time:<16.1f} {service_time:<10.1f}"
        lines_out.append(line)
        node_idx += 1

    # 2) 写 CS 节点（额外节点）
    #    node_type = 'f'，坐标同对应客户，demand=0
    for cid in cs_orig_ids:
        c = customers[cid]
        x = c["x"]
        y = c["y"]
        demand = 0.0          # 作为纯充电站，不再有客户需求
        service_time = 0.0    # 充电时间在模型里单独处理，这里可设 0 或一个固定值
        ready_time = first_depot["e"]
        due_time = first_depot["l"]

        node_type = 'f'
        line = f"{node_idx:<8d} {node_type:<6s} {x:<10.3f} {y:<14.3f} {demand:<16.1f} {ready_time:<10.1f} {due_time:<16.1f} {service_time:<10.1f}"
        lines_out.append(line)
        node_idx += 1

    # 3) 写 customer 节点
    #    node_type = 'c'
    for cid, c in sorted(customers.items()):
        x = c["x"]
        y = c["y"]
        demand = c["q"]
        service_time = c["d"]
        ready_time = c["e"]
        due_time = c["l"]

        node_type = 'c'
        line = f"{node_idx:<8d} {node_type:<6s} {x:<10.3f} {y:<14.3f} {demand:<16.1f} {ready_time:<10.1f} {due_time:<16.1f} {service_time:<10.1f}"
        lines_out.append(line)
        node_idx += 1


    # 写入文件
    with open(out_path, "w") as f:
        for line in lines_out:
            f.write(line + "\n")

    print(f"已生成 Node 格式文件: {out_path}")
    print(f"总节点数（depot + customer + cs）= {node_idx}")







# -------------------------
# 示例：直接转换一个 pr01
# -------------------------
if __name__ == "__main__":
    # 单个文件
    in_file = r"D:\02_Research\DataSet\C-mdvrptw\pr07"   # 原始 Cordeau 实例
    out_file = r"D:\02_Research\DataSet\C-mdvrptw-improved\pr10_evrp.txt"  # 你模型用的 Node 文件

    # build_node_file_from_cordeau(
    #     in_path=in_file,
    #     out_path=out_file,
    #     # seed=42,     # 固定随机种子，结果可复现
    # )

    # 之后你就可以这样用了：
    # from your_module import EVRPInstance
    inst = EVRPInstance(out_file)
    print(len(inst.nodes), inst.depot_ids, inst.customer_ids, inst.cs_ids)

    plot_evrp_instance(inst, show_index=True, title="pr01 with random CS")


    # ## 文件夹，多个文件
    # # 1. 设置输入文件夹与输出文件夹
    # input_dir  = r"D:\02_Research\DataSet\C-mdvrptw"
    # output_dir = r"D:\02_Research\DataSet\C-mdvrptw-improved"

    # # 如果输出目录不存在——自动创建
    # os.makedirs(output_dir, exist_ok=True)

    # # 2. 遍历所有文件
    # for filename in os.listdir(input_dir):
    #     in_path = os.path.join(input_dir, filename)

    #     # 跳过非文件
    #     if not os.path.isfile(in_path):
    #         continue
        
    #     # 你可以限制只转换 pr 开头的数据：
    #     if not filename.startswith("pr"):
    #         continue

    #     # 生成输出文件名，例如： pr01 → pr01_evrp.txt
    #     name_without_ext = filename
    #     out_name = f"{name_without_ext}_evrp.txt"
    #     out_path = os.path.join(output_dir, out_name)

    #     print(f"正在处理：{filename} → {out_name}")

    #     # 3. 调用转换函数
    #     build_node_file_from_cordeau(
    #         in_path=in_path,
    #         out_path=out_path,
    #         seed=42,   # 保证随机 CS 可复现
    #     )

    #     # 4. 可选：读取并验证
    #     try:
    #         inst = EVRPInstance(out_path)
    #         print(f"   ✔ 节点数: {len(inst.nodes)},  仓库: {inst.depot_ids}, 客户: {len(inst.customer_ids)}, CS: {len(inst.cs_ids)}")
    #     except Exception as e:
    #         print(f"   ✘ 读取失败: {e}")

    # print("\n全部文件已处理完毕！")





