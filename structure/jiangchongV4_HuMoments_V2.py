import csv
import numpy as np
from itertools import combinations
from scipy.spatial import ConvexHull, distance
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import random
import math
import cv2

from pylab import mpl

# mpl.rcParams["font.sans-serif"] = ["SimHei"]
# mpl.rcParams["axes.unicode_minus"] = False

def read_points(filename):
    """读取CSV文件中的点坐标和类型"""
    points = []  # 每个元素为(x, y, type)
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # 跳过标题行
        for row in reader:
            # 检查是否有足够的数据列
            if len(row) >= 3:
                x, y, point_type = float(row[0]), float(row[1]), row[2]
                points.append((x, y, point_type))
    return points


# 在原有代码中添加一个检查点距离的函数
def any_too_close(points, min_distance=0.7):
    """
    检查点集中任意两点是否小于最小距离
    :param points: 点坐标列表 [(x1, y1), (x2, y2), ...]
    :param min_distance: 最小允许距离
    :return: 如果存在任意两点距离小于min_distance则返回True，否则返回False
    """
    min_sq = min_distance ** 2
    n = len(points)
    for i in range(n):
        for j in range(i+1, n):
            dx = points[i][0] - points[j][0]
            dy = points[i][1] - points[j][1]
            if dx*dx + dy*dy < min_sq:
                return True
    return False

def normalize_hull(hull_points):
    """归一化凸包顶点：平移、极角排序、四舍五入"""
    # 转换为列表并找到基准点
    hull_points = [tuple(point) for point in hull_points]
    base_point = min(hull_points, key=lambda p: (p[0], p[1]))

    # 计算相对坐标并排除基准点
    relative_points = []
    for point in hull_points:
        if point == base_point:
            continue
        dx = point[0] - base_point[0]
        dy = point[1] - base_point[1]
        relative_points.append((dx, dy))

    # 按极角排序（逆时针）
    relative_sorted = sorted(relative_points, key=lambda p: np.arctan2(p[1], p[0]))

    # 添加基准点（0,0）并四舍五入
    normalized = [(0.0, 0.0)] + relative_sorted
    rounded = [(round(p[0], 3), round(p[1], 3)) for p in normalized]

    return tuple(rounded)


def create_output_dir(base_dir, num):
    """创建指定num的输出目录"""
    output_dir = os.path.join(base_dir, f"num_{num}")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def plot_selected_points(points, highlight_points, title, save_path):
    """绘制所有点，并高亮显示选中的点"""
    plt.figure(figsize=(10, 10))

    # 绘制所有点（根据类型着色）
    colors = {'top': 'red', 'bridge': 'blue', 'hollow': 'green'}
    for p_type in set(p[2] for p in points):
        x = [p[0] for p in points if p[2] == p_type]
        y = [p[1] for p in points if p[2] == p_type]
        plt.scatter(x, y, c=colors[p_type], alpha=0.7, s=60, label=f'{p_type} points')

    # 高亮显示选中的点
    for i, point in enumerate(highlight_points):
        x, y, p_type = point
        plt.scatter(x, y, c='gold', s=200, marker='*', edgecolors='black',
                    label=f'Selected {p_type}' if i == 0 else "")
        plt.text(x, y, f"{p_type}\n({x:.2f}, {y:.2f})",
                 fontsize=12, ha='center', va='bottom',
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    # 设置图表元素
    plt.title(title, fontsize=16)
    plt.xlabel('X Coordinate', fontsize=12)
    plt.ylabel('Y Coordinate', fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.axis('equal')

    # 保存结果
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_single_pair(points, pair, title, save_path):
    """绘制单个点对的可视化结果"""
    p1, p2, dist = pair

    plt.figure(figsize=(10, 10))

    # 绘制所有点（根据类型着色）
    colors = {'top': 'red', 'bridge': 'blue', 'hollow': 'green'}
    for p_type in set(p[2] for p in points):
        x = [p[0] for p in points if p[2] == p_type]
        y = [p[1] for p in points if p[2] == p_type]
        plt.scatter(x, y, c=colors[p_type], alpha=0.7, s=60, label=f'{p_type} points')

    # 绘制点对
    for i, p in enumerate([p1, p2]):
        x, y, p_type = p
        plt.scatter(x, y, c='cyan' if i == 0 else 'magenta',
                    s=150, marker='s', edgecolors='black',
                    label=f'{p_type} point' if i == 0 else "")
        plt.text(x, y, f"{p_type}\n({x:.2f}, {y:.2f})",
                 fontsize=12, ha='center', va='bottom',
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    # 绘制连接线
    plt.plot([p1[0], p2[0]], [p1[1], p2[1]], 'k-', linewidth=2, alpha=0.7)

    # 计算中点位置并添加距离标签
    mid_x = (p1[0] + p2[0]) / 2
    mid_y = (p1[1] + p2[1]) / 2
    plt.text(mid_x, mid_y, f"Distance: {dist:.3f}",
             fontsize=14, ha='center', va='center', weight='bold',
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='black'))

    # 设置图表元素
    plt.title(title, fontsize=16)
    plt.xlabel('X Coordinate', fontsize=12)
    plt.ylabel('Y Coordinate', fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.axis('equal')

    # 保存结果
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def process_num1(points, output_dir):
    """处理num=1的情况：每种类型取一点"""
    type_points = {}
    unique_points = []

    # 收集每种类型的所有点
    for x, y, p_type in points:
        if p_type not in type_points:
            type_points[p_type] = []
        type_points[p_type].append((x, y, p_type))

    # 每种类型取一个点（取几何中心）
    for p_type, points_list in type_points.items():
        if points_list:
            # 计算集合中心
            center_x = sum(p[0] for p in points_list) / len(points_list)
            center_y = sum(p[1] for p in points_list) / len(points_list)

            # 找到最接近中心的点
            closest_point = min(points_list, key=lambda p: (p[0] - center_x) ** 2 + (p[1] - center_y) ** 2)
            unique_points.append(closest_point)

            # 创建子目录
            type_dir = os.path.join(output_dir, f"{p_type}_plots")
            os.makedirs(type_dir, exist_ok=True)

            # 绘制该类型的所有点并高亮选中点
            plot_path = os.path.join(type_dir, f'selected_{p_type}.png')
            plot_title = f"Selected {p_type} Point\nCoordinates: ({closest_point[0]:.3f}, {closest_point[1]:.3f})"
            plot_selected_points(points, [closest_point], plot_title, plot_path)

    # 保存结果
    result_path = os.path.join(output_dir, 'unique_points.csv')
    with open(result_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x', 'y', 'type'])
        writer.writerows(unique_points)

    # 绘制所有类型汇总图
    plot_path = os.path.join(output_dir, 'all_selected_points.png')
    plot_title = "All Selected Points"
    plot_selected_points(points, unique_points, plot_title, plot_path)

    return unique_points


def process_num2(points, output_dir,distance):
    """处理num=2的情况：随机选两点，按线段长度降重"""
    # 先过滤，确保有足够的点
    if len(points) < 2:
        return []

    # 创建点对图目录
    pairs_dir = os.path.join(output_dir, 'pairs_plots')
    os.makedirs(pairs_dir, exist_ok=True)

    # 生成所有两点组合（无序）
    combs = []
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            p1 = points[i]
            p2 = points[j]
            # 计算距离
            dist = np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
            # 精度保留到小数点后2位
            rounded_dist = round(dist, 2)
            # 只保留距离大于0的点对
            if rounded_dist > 0:
                combs.append((rounded_dist, p1, p2))

    # 按距离排序
    combs.sort(key=lambda x: x[0])

    # 使用字典进行降重：以距离为键，只保留第一个出现的点对
    unique_combs_dict = {}
    for dist, p1, p2 in combs:
        if dist not in unique_combs_dict and dist>distance:
            unique_combs_dict[dist] = (p1, p2, dist)

    # 转换为列表并保持距离顺序
    unique_combs = list(unique_combs_dict.values())

    # 保存结果
    result_path = os.path.join(output_dir, 'unique_pairs.csv')
    with open(result_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x1', 'y1', 'type1', 'x2', 'y2', 'type2', 'distance'])
        for p1, p2, dist in unique_combs:
            writer.writerow([p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], dist])

    # 为每个点对单独生成一张图，添加进度条
    print(f"开始为 {len(unique_combs)} 个点对生成可视化图...")
    for i, pair in enumerate(tqdm(unique_combs, desc="生成点对图")):
        plot_path = os.path.join(pairs_dir, f'pair_{i:04d}_dist_{pair[2]:.2f}.png')
        plot_title = f"点对#{i + 1} (距离: {pair[2]:.2f})"
        plot_single_pair(points, pair, plot_title, plot_path)

    return unique_combs

def plot_combination(all_points, comb, idx, output_dir, n):
    """绘制单个组合的可视化结果，包含凸包"""
    plt.figure(figsize=(10, 10))

    # 提取所有点的坐标
    all_xy = np.array([(x, y) for x, y, _ in all_points])

    # 当前组合的点
    comb_points = np.array([(x, y) for x, y, _ in comb])

    try:
        # 计算凸包
        hull = ConvexHull(comb_points)
        hull_points = comb_points[hull.vertices]

        # 绘制所有点
        colors = {'top': 'red', 'bridge': 'blue', 'hollow': 'green'}
        for p in all_points:
            plt.scatter(p[0], p[1], c=colors.get(p[2], 'gray'), alpha=0.5, s=20)

        # 绘制当前组合点
        for i, (x, y, t) in enumerate(comb):
            plt.scatter(x, y, c=colors[t], s=150, alpha=1.0)
            plt.text(x, y, f"{t[0].upper()}{i + 1}", fontsize=12, weight='bold',
                     bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

        # 绘制凸包（填充透明蓝色区域）
        hull_closed = np.vstack((hull_points, hull_points[0]))
        plt.fill(hull_closed[:, 0], hull_closed[:, 1],
                 'blue', alpha=0.2, edgecolor='blue', linewidth=3,
                 label=f'Convex Hull ({len(hull_points)} points)')

        # 添加标注
        centroid_x = np.mean(hull_points[:, 0])
        centroid_y = np.mean(hull_points[:, 1])
        plt.text(centroid_x, centroid_y, f"Convex Hull #{idx + 1}",
                 fontsize=14, ha='center', va='center', weight='bold',
                 bbox=dict(facecolor='white', alpha=0.9, edgecolor='blue'))

        # 计算和显示面积
        hull_area = ConvexHull(hull_points).volume  # 在2D中，volume即面积
        min_x = np.min(hull_points[:, 0])
        plt.text(min_x, centroid_y, f"Area: {hull_area:.2f}",
                 fontsize=12, ha='left', va='center')

        # 设置图表元素
        plt.title(f'Unique Combination #{idx + 1} (n={n})', fontsize=16)
        plt.xlabel('X Coordinate', fontsize=12)
        plt.ylabel('Y Coordinate', fontsize=12)
        plt.legend(loc='best')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.axis('equal')

    except Exception as e:
        print(f"绘图错误 (组合#{idx}): {e}")
        plt.title(f"错误: 组合#{idx + 1} (n={n})")

    plot_path = os.path.join(output_dir, f'comb_{n}_{idx:04d}.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()

def normalize_point_set(points):
    """
    归一化点集：移除顺序影响
    1. 按坐标排序点集
    2. 转换为可哈希的结构
    """
    # 1. 按坐标排序点集 (x先排序，y其次)
    sorted_indices = np.lexsort((
        [p[1] for p in points],  # 次要排序：y坐标
        [p[0] for p in points]  # 主要排序：x坐标
    ))
    sorted_points = [points[i] for i in sorted_indices]

    # 2. 创建精度归一化的可哈希表示
    hashed_set = tuple(
        (round(x, 6), round(y, 6), t)  # 保留6位小数精度
        for x, y, t in sorted_points
    )

    return hashed_set

from scipy.spatial import ConvexHull

def order_points_counterclockwise(points):
    """将点集按逆时针顺序排列"""
    # 计算几何中心
    center = np.mean(points, axis=0)

    # 计算每个点相对于中心的极角
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])

    # 按极角排序
    indices = np.argsort(angles)
    ordered_points = points[indices]

    return ordered_points


def generate_geometry_signature(ordered_points):
    """
    生成几何签名，用于唯一标识点集形成的形状
    """
    # 1. 计算中心
    centroid = np.mean(ordered_points, axis=0)

    # 2. 转换为相对于中心的坐标
    normalized_points = ordered_points - centroid

    # 3. 创建签名
    signature = []
    for point in normalized_points:
        # 计算到中心的距离和角度
        distance = np.linalg.norm(point)
        angle = np.arctan2(point[1], point[0])
        signature.append((round(distance, 6), round(angle, 6)))

    # 4. 转换为可哈希的元组
    return tuple(sorted(signature))


# 在get_hu_moments函数外部添加帮助函数
def are_types_similar(seq1, seq2):
    """判断两个类型序列是否表示相同的拓扑结构"""
    # 1. 如果是完全相同的序列（顺序一致）
    if seq1 == seq2:
        return True

    # 2. 检查是否为循环等价（旋转后的序列）
    if len(seq1) != len(seq2):
        return False

    # 尝试所有可能的旋转位置
    double_seq = seq1 + seq1
    for i in range(len(seq1)):
        if tuple(double_seq[i:i + len(seq1)]) == seq2:
            return True

    # 3. 检查是否仅起点不同但拓扑相同
    if set(seq1) == set(seq2):
        # 统计每种类型的数量
        count1 = {}
        for t in seq1:
            count1[t] = count1.get(t, 0) + 1
        count2 = {}
        for t in seq2:
            count2[t] = count2.get(t, 0) + 1

        # 类型分布相同
        if count1 == count2:
            # 检查相邻关系是否相同（拓扑结构）
            # 将类型序列转换为连接关系图
            def build_graph(seq):
                graph = {}
                for i in range(len(seq)):
                    prev = seq[i - 1] if i > 0 else None
                    curr = seq[i]
                    next = seq[i + 1] if i < len(seq) - 1 else None

                    if curr not in graph:
                        graph[curr] = set()
                    if prev and prev != curr:
                        graph[curr].add(prev)
                    if next and next != curr:
                        graph[curr].add(next)
                return graph

            graph1 = build_graph(seq1)
            graph2 = build_graph(seq2)

            if graph1 == graph2:
                return True

    return False

def polygon_to_binary_image(polygon_points, scale_factor=100, padding=20):
    """
    将多边形转换为二值图像
    参数:
        polygon_points: 按逆时针顺序排列的多边形顶点
    """
    # 1. 将点缩放到整数坐标
    scaled_points = polygon_points * scale_factor
    min_x, min_y = np.min(scaled_points, axis=0)
    max_x, max_y = np.max(scaled_points, axis=0)

    # 2. 计算图像大小
    width = int(max_x - min_x + 2 * padding)
    height = int(max_y - min_y + 2 * padding)

    # 3. 创建空白图像
    binary_image = np.zeros((height, width), dtype=np.uint8)

    # 4. 调整坐标以留出padding
    adjusted_points = scaled_points - [min_x - padding, min_y - padding]
    int_points = adjusted_points.astype(np.int32).reshape((-1, 1, 2))

    # 5. 填充多边形
    cv2.fillPoly(binary_image, [int_points], color=1)

    # 6. 计算原点位置（用于逆变换）
    origin_x = min_x - padding
    origin_y = min_y - padding

    # 7. 计算多边形面积（原始坐标）
    polygon_area = cv2.contourArea(int_points) / (scale_factor ** 2)

    return binary_image, origin_x, origin_y, polygon_area

def get_hu_moments(points, output_dir, n, min_distance=0.9, visualize=True, max_visualize=50,
                   scale_factor=100, padding=20, show_lines=True, show_convex_hull=True,visualize_duplicates=True, max_duplicates=100):
    """V2版本：使用边界点集计算Hu矩进行降重"""
    # 检查n值合理性
    if n < 3:
        print(f"错误: n值({n})必须大于等于3")
        return []

    # 准备点数据
    point_coords = np.array([(x, y) for x, y, _ in points])
    type_info = [t for _, _, t in points]

    # 1. 预处理：生成所有组合并过滤
    point_sets_seen = set()
    unique_comb_indices = []
    filtered_comb_points = []

    total_combs = math.comb(len(points), n)
    print(f"预处理 (V2): 在计算Hu矩前过滤重复点集 (共 {total_combs} 个组合)")

    combs = combinations(range(len(points)), n)
    pbar = tqdm(total=total_combs, desc="点集预处理")

    hu_tolerances = [0.0001, 0.0001, 0.0001, 0.5, 1.0, 1.5, 2.0]

    for comb_idx, comb_indices in enumerate(combs):
        pbar.update(1)
        # 获取当前组合的点
        comb_points = [points[i] for i in comb_indices]
        comb_coords = np.array([(x, y) for x, y, _ in comb_points])
        comb_types = tuple(p[2] for p in comb_points)  # 提取类型元组

        # 1. 检查点距是否过近
        if any_too_close(comb_coords, min_distance=min_distance):
            continue

        try:
            # 2. 使用凸包算法获取边界点
            hull = ConvexHull(comb_coords)
            boundary_indices = hull.vertices
            boundary_points = comb_coords[boundary_indices]
            boundary_types = tuple(comb_types[i] for i in boundary_indices)  # 边界点类型

            # 3. 对边界点进行逆时针排序
            ordered_boundary = order_points_counterclockwise(boundary_points)
            # 获取排序后的类型序列
            sorted_types = []
            for point in ordered_boundary:
                # 找到在原始点集中的索引
                idx = np.where((comb_coords[:, 0] == point[0]) & (comb_coords[:, 1] == point[1]))[0][0]
                sorted_types.append(comb_types[idx])
            sorted_types = tuple(sorted_types)

            # 4. 归一化表示并去重 (包含类型信息)
            normalized = []
            for point in ordered_boundary:
                normalized.append((round(point[0], 6), round(point[1], 6)))
            normalized_tuple = (tuple(normalized), sorted_types)  # 包含坐标和类型信息

            if normalized_tuple in point_sets_seen:
                continue

            point_sets_seen.add(normalized_tuple)
            unique_comb_indices.append(comb_indices)
            filtered_comb_points.append(comb_points)

        except Exception as e:
            # 处理异常情况（如点共线）
            # 如果无法计算凸包，直接使用原始点集并排序
            try:
                ordered_points = order_points_counterclockwise(comb_coords)
                # 提取排序后的类型序列
                sorted_types = []
                for point in ordered_points:
                    # 找到在原始点集中的索引
                    idx = np.where((comb_coords[:, 0] == point[0]) & (comb_coords[:, 1] == point[1]))[0][0]
                    sorted_types.append(comb_types[idx])
                sorted_types = tuple(sorted_types)

                normalized = []
                for point in ordered_points:
                    normalized.append((round(point[0], 6), round(point[1], 6)))
                normalized_tuple = (tuple(normalized), sorted_types)  # 包含坐标和类型信息

                if normalized_tuple in point_sets_seen:
                    continue

                point_sets_seen.add(normalized_tuple)
                unique_comb_indices.append(comb_indices)
                filtered_comb_points.append(comb_points)
            except:
                continue

    pbar.close()

    # 统计过滤结果
    filtered_count = len(unique_comb_indices)
    reduction = total_combs - filtered_count
    print(f"V2预处理结果: 过滤后剩余 {filtered_count} 个边界点集组合")
    print(f"减少计算量: {reduction} 组合 ({reduction / total_combs * 100:.2f}%)")

    # 2. 处理唯一的边界几何
    shape_signatures = {}
    reduced_combs = []  # 存储最终保留的组合

    # 准备可视化目录
    unique_vis_dir = os.path.join(output_dir, '唯一形状可视化')
    duplicate_vis_dir = os.path.join(output_dir, '重复对可视化')
    binary_dir = os.path.join(output_dir, '二值图像')

    if visualize:
        os.makedirs(unique_vis_dir, exist_ok=True)
    if visualize_duplicates:
        os.makedirs(duplicate_vis_dir, exist_ok=True)
    os.makedirs(binary_dir, exist_ok=True)

    # 可视化计数器
    unique_vis_count = 0
    duplicate_vis_count = 0

    pbar = tqdm(total=filtered_count, desc=f"处理 {n}点组合")

    for geometry_idx, comb_points in enumerate(filtered_comb_points):
        pbar.update(1)
        comb_coords = np.array([(x, y) for x, y, _ in comb_points])
        point_types = [t for _, _, t in comb_points]
        comb_types = tuple(p[2] for p in comb_points)  # 当前组合的类型元组

        # 1. 获取边界点
        try:
            hull = ConvexHull(comb_coords)
            boundary_indices = hull.vertices
            boundary_points = comb_coords[boundary_indices]
            ordered_boundary = order_points_counterclockwise(boundary_points)
        except:
            ordered_boundary = order_points_counterclockwise(comb_coords)

        # 2. 将多边形转换为二值图像
        try:
            # 将点缩放到整数坐标
            scaled_points = ordered_boundary * scale_factor
            min_x, min_y = np.min(scaled_points, axis=0)
            max_x, max_y = np.max(scaled_points, axis=0)

            # 计算图像大小
            width = int(max_x - min_x + 2 * padding)
            height = int(max_y - min_y + 2 * padding)

            # 创建空白图像
            binary_image = np.zeros((height, width), dtype=np.uint8)

            # 调整坐标以留出padding
            adjusted_points = scaled_points - [min_x - padding, min_y - padding]
            int_points = adjusted_points.astype(np.int32).reshape((-1, 1, 2))

            # 填充多边形
            cv2.fillPoly(binary_image, [int_points], color=1)

            # 保存二值图像
            binary_path = os.path.join(binary_dir, f"组合_{geometry_idx:06d}.png")
            cv2.imwrite(binary_path, binary_image * 255)

            # 计算Hu矩 - 使用原始值
            moments = cv2.moments(binary_image)
            hu_moments = cv2.HuMoments(moments).flatten()
            hu_signature = hu_moments.tolist()
        except Exception as e:
            print(f"组合 {geometry_idx} 处理失败: {str(e)}")
            # 即使处理失败也添加到结果中
            reduced_combs.append(comb_points)
            continue

        # 3. 检查形状是否唯一 (增加类型检查)
        is_unique = True
        duplicate_idx = None
        duplicate_hum = None

        # 提取当前点集的边界点类型序列
        try:
            # 获取边界点类型
            boundary_types = []
            for point in ordered_boundary:
                # 找到在组合中的索引
                idx = np.where((comb_coords[:, 0] == point[0]) & (comb_coords[:, 1] == point[1]))[0]
                if len(idx) > 0:
                    boundary_types.append(comb_points[idx[0]][2])
            boundary_type_seq = tuple(boundary_types)
        except:
            # 如果无法获取边界点类型，使用整个点集类型
            boundary_type_seq = comb_types

        # 与已有形状比较
        for existing_signature, existing_record in shape_signatures.items():
            # 条件1: Hu矩相似性检查 (使用分量容差)
            hu_similar = True
            for i in range(7):
                # 计算相对差异
                abs_diff = abs(hu_signature[i] - existing_signature[i])
                # 避免除零错误
                base_val = max(abs(hu_signature[i]), abs(existing_signature[i]), 1e-5)
                rel_diff = abs_diff / base_val

                if rel_diff > hu_tolerances[i]:
                    hu_similar = False
                    break

            # 条件2: 类型序列检查 (确保点类型相同)
            type_similar = are_types_similar(boundary_type_seq, existing_record['type_seq'])

            # 两个条件都满足才认为是重复形状
            if hu_similar and type_similar:
                is_unique = False
                duplicate_idx = existing_record['index']
                duplicate_hum = existing_signature
                break

        if is_unique:
            # 4. 添加到结果
            reduced_combs.append(comb_points)

            # 存储形状记录 (包含类型序列)
            shape_signatures[tuple(hu_signature)] = {
                'index': geometry_idx,
                'type_seq': boundary_type_seq,  # 存储边界点类型序列
                'hu_signature': hu_signature
            }

            # 5. 可视化唯一形状
            if visualize and unique_vis_count < max_visualize:
                plot_path = os.path.join(unique_vis_dir, f"形状_{geometry_idx:06d}.png")

                fig, ax = plt.subplots(figsize=(10, 10))

                # 绘制所有点
                ax.scatter(comb_coords[:, 0], comb_coords[:, 1],
                           c='blue', s=50, alpha=0.6, label='所有点')

                # 绘制凸包边界
                if 'boundary_points' in locals():
                    ax.plot(boundary_points[:, 0], boundary_points[:, 1], 'ro', markersize=8, label='边界点')
                    ax.plot(boundary_points[:, 0], boundary_points[:, 1], 'r-', linewidth=2, alpha=0.5)

                    # 连接边界点形成多边形
                    polygon_points = np.vstack([boundary_points, boundary_points[0]])
                    ax.plot(polygon_points[:, 0], polygon_points[:, 1], 'g--', linewidth=1.5, label='多边形')

                # 标注点的类型
                for i, (x, y) in enumerate(comb_coords):
                    ax.text(x, y, point_types[i], fontsize=12, ha='center', va='center')

                ax.set_title(f"唯一形状 #{geometry_idx} (n={n})")
                ax.legend()
                ax.grid(True, linestyle='--', alpha=0.3)
                ax.axis('equal')

                plt.savefig(plot_path, dpi=150)
                plt.close(fig)

                unique_vis_count += 1
        else:
            # 6. 可视化重复对
            if visualize_duplicates and duplicate_vis_count < max_duplicates:
                plot_path = os.path.join(duplicate_vis_dir, f"重复对_{geometry_idx:06d}.png")

                # 获取已有的组合点
                existing_comb = filtered_comb_points[duplicate_idx]

                # 绘制重复对
                plot_duplicate_pair(points, comb_points, existing_comb,
                                    plot_path, geometry_idx, n, hu_signature,
                                    duplicate_hum)

                duplicate_vis_count += 1

    pbar.close()

    # 保存结果到CSV文件
    result_path = os.path.join(output_dir, f'hu_moments_组合_n{n}.csv')
    with open(result_path, 'w', newline='') as f:
        writer = csv.writer(f)
        # 写入标题行
        headers = []
        for i in range(n):
            headers.extend([f'x{i + 1}', f'y{i + 1}', f'type{i + 1}'])
        writer.writerow(headers)

        # 写入数据
        for comb in reduced_combs:
            row = []
            for point in comb:
                row.extend([point[0], point[1], point[2]])
            writer.writerow(row)

    print(f"处理完成: 共生成 {len(reduced_combs)} 个唯一几何形状")
    print(f"输出保存到: {result_path}")

    # 报告可视化数量
    if visualize:
        print(f"已可视化 {unique_vis_count} 个唯一形状")
    if visualize_duplicates:
        print(f"已可视化 {duplicate_vis_count} 个重复对")

    return reduced_combs


def plot_duplicate_pair(all_points, current_comb, existing_comb, output_path, pair_idx, n, hu_signature,duplicate_hum):
    """在完整点集背景下绘制重复结构对（图例使用英文）"""
    plt.figure(figsize=(14, 10))

    # 1. 获取当前组合的边界点
    current_coords = np.array([(x, y) for x, y, _ in current_comb])
    current_points = order_points_counterclockwise(current_coords)

    # 2. 获取已有组合的边界点
    existing_coords = np.array([(x, y) for x, y, _ in existing_comb])
    existing_points = order_points_counterclockwise(existing_coords)

    # 3. 创建子图
    ax = plt.gca()

    # 4. 绘制所有背景点（淡化）
    colors = {'top': 'red', 'bridge': 'blue', 'hollow': 'green'}
    for p in all_points:
        x, y, t = p
        # 排除当前和已有组合的点
        if p not in current_comb and p not in existing_comb:
            ax.scatter(x, y, c=colors.get(t, 'gray'), alpha=0.1, s=30, marker='.')

    # 5. 绘制当前组合的多边形（图例使用英文）
    current_color = '#FF6B6B'  # 淡红色

    # 连接边界点形成完整多边形
    current_polygon = np.vstack([current_points, current_points[0]])

    # 绘制多边形边界（使用英文标签）
    ax.plot(current_polygon[:, 0], current_polygon[:, 1], '--',
            color=current_color, linewidth=2.5, alpha=0.8, label='Current')

    # 标记多边形顶点
    for i, (x, y) in enumerate(current_points):
        ax.scatter(x, y, c=current_color, s=180, edgecolors='black',
                   linewidths=1.5, zorder=10)
        # 添加点索引（英文）
        ax.text(x, y, str(i+1), fontsize=10, ha='center', va='center',
                color='black', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    # 6. 绘制已有组合的多边形（图例使用英文）
    existing_color = '#4D96FF'  # 淡蓝色

    # 连接边界点形成完整多边形
    existing_polygon = np.vstack([existing_points, existing_points[0]])

    # 绘制多边形边界（使用英文标签）
    ax.plot(existing_polygon[:, 0], existing_polygon[:, 1], '-.',
            color=existing_color, linewidth=2.5, alpha=0.8, label='Existing')

    # 标记多边形顶点
    for i, (x, y) in enumerate(existing_points):
        ax.scatter(x, y, c=existing_color, s=180, edgecolors='black',
                   linewidths=1.5, zorder=10)
        # 添加点索引（英文）
        ax.text(x, y, str(i+1), fontsize=10, ha='center', va='center',
                color='black', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    # 7. 添加标题（中文）
    plt.title(f"Repetitive structure pair #{pair_idx + 1} (n={n})", fontsize=18)

    # 8. 添加信息框（中文）
    info_text = (
        f"current points: {len(current_points)}\n"
        f"existing points: {len(existing_points)}\n"
        f"current Hu sign: {hu_signature}\n"
        f"existing Hu sign: {duplicate_hum}\n"
    )
    plt.figtext(0.5, 0.01, info_text,
                ha="center", fontsize=12,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))

    # 9. 设置图元素（坐标轴标签使用中文）
    plt.xlabel('X Coordinate', fontsize=12)
    plt.ylabel('Y Coordinate', fontsize=12)
    plt.legend(loc='best')  # 图例使用英文
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.axis('equal')

    # 10. 保存结果
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_duplicate_on_background(all_points, current_comb, existing_comb, output_path, pair_idx, n):
    """在完整点集背景上绘制重复结构对"""
    plt.figure(figsize=(14, 10))

    # 提取所有点坐标
    all_coords = np.array([(x, y) for x, y, _ in all_points])

    # 绘制所有原始点（根据类型着色）
    colors = {'top': 'red', 'bridge': 'blue', 'hollow': 'green'}

    # 绘制所有点（作为背景）
    for p in all_points:
        plt.scatter(p[0], p[1], c=colors.get(p[2], 'gray'), alpha=0.3, s=30, marker='.')

    # 当前组合的点
    current_points = np.array([(x, y) for x, y, _ in current_comb])
    current_types = [t for _, _, t in current_comb]

    # 现有组合的点
    existing_points = np.array([(x, y) for x, y, _ in existing_comb])
    existing_types = [t for _, _, t in existing_comb]

    # 绘制当前组合的点（红色）并添加标签
    for i, (x, y) in enumerate(current_points):
        plt.scatter(x, y, c='red', s=180, edgecolors='black', linewidths=1.5, zorder=10)
        plt.text(x, y, f"{current_types[i][0]}", fontsize=12, ha='center', va='center',
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='red'), weight='bold')

    # 绘制现有组合的点（蓝色）并添加标签
    for i, (x, y) in enumerate(existing_points):
        plt.scatter(x, y, c='blue', s=180, edgecolors='black', linewidths=1.5, zorder=10)
        plt.text(x, y, f"{existing_types[i][0]}", fontsize=12, ha='center', va='center',
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='blue'), weight='bold')

    # 计算并绘制当前组合的凸包
    try:
        if len(current_points) >= 3:
            hull_current = ConvexHull(current_points)
            for simplex in hull_current.simplices:
                plt.plot(current_points[simplex, 0], current_points[simplex, 1],
                         'r--', linewidth=2.5, alpha=0.7, label='Current Hull' if simplex[0] == 0 else "")
    except:
        pass

    # 计算并绘制现有组合的凸包
    try:
        if len(existing_points) >= 3:
            hull_existing = ConvexHull(existing_points)
            for simplex in hull_existing.simplices:
                plt.plot(existing_points[simplex, 0], existing_points[simplex, 1],
                         'b-.', linewidth=2.5, alpha=0.7, label='Existing Hull' if simplex[0] == 0 else "")
    except:
        pass

    # 添加图例和标题
    plt.title(f'Repetitive structure pair #{pair_idx + 1} (n={n})', fontsize=18)
    plt.xlabel('X Coordinate', fontsize=14)
    plt.ylabel('Y Coordinate', fontsize=14)
    plt.legend(loc='best')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.axis('equal')

    # 添加说明文本
    plt.figtext(0.5, 0.01,
                "red:current(Repetitive structure)\nbule:Existing(Similar structure)",
                ha="center", fontsize=12, bbox=dict(facecolor='white', alpha=0.8))

    # 保存结果
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

# def is_hu_similar(sig1, sig2, tolerance):
#     """比较两个Hu矩签名是否相似"""
#     return np.sum(np.abs(np.array(sig1) - np.array(sig2))) < tolerance

def is_hu_similar(sig1, sig2, tolerances):
    """比较两个Hu矩签名是否相似，使用分量独立容差"""
    # tolerances: [t1, t2, ..., t7]
    for i in range(7):
        if abs(sig1[i] - sig2[i]) > tolerances[i]:
            return False
    return True

if __name__ == '__main__':
    # 参数配置
    input_file = 'coordinates_new.csv'  # 输入的CSV文件路径
    base_output_dir = 'results_HuM_distance0.9_new_hollow'  # 输出基础目录
    num = 7 # 设置要处理的num值
    distance = 0.9

    # 读取数据点
    points = read_points(input_file)
    print(f"Loaded {len(points)} points with types: {set(p[2] for p in points)}")

    # 创建输出目录
    output_dir = create_output_dir(base_output_dir, num)
    print(f"Output directory: {os.path.abspath(output_dir)}")

    # 根据不同num值选择处理方式
    if num == 1:
        results = process_num1(points, output_dir)
        print(f"num={num}: Found {len(results)} unique points (one per type)")

    elif num == 2:
        results = process_num2(points, output_dir,distance)
        print(f"num={num}: Found {len(results)} unique point pairs with distinct distances")

    else:  # n>=3
        results = get_hu_moments(points, output_dir, num,distance)
        print(f"num={num}: Found {len(results)} unique combinations based on convex hull")

    print(f"Processing complete. Results saved to: {os.path.abspath(output_dir)}")