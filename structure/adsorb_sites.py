#生成某个晶胞所有吸附点位的吸附结构数据，保存为extxyz文件
from ase.io import read, write
from ase.data import covalent_radii
import numpy as np
from ase import Atoms
from ase.visualize import view
from scipy.spatial import Delaunay
from ase.build import fcc111, add_adsorbate, surface , bulk
import argparse
import copy
import os
import sys
import io
import matplotlib.pyplot as plt
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# surfaceArr = [(1,0,0),(1,1,1),(1,1,0),(0,1,0),(1,0,1),(0,1,1),(0,0,1),(2,1,1),(2,0,1),(1,0,2)]
surfaceArr = [(1,0,1)]

num = 0

#  得到矩阵中每一列最大的值
def get_max_value(martix):
  '''
  得到矩阵中每一列最大的值
  '''
  res_list=[]
  for j in range(len(martix[0])):
    one_list=[]
    for i in range(len(martix)):
      one_list.append(float(martix[i][j]))
    res_list.append(str(max(one_list)))
  return res_list

def is_array_in_2d_array(array, target):
    print('target',target)
    for subarray in array:
        if np.array_equal(np.array(target), np.array(subarray)):
            return True
    return False

def get_hollow(atoms,atop_surf):
    myPos = atoms.get_positions()
    zmax = float(get_max_value(myPos)[2])
    hollow_surf = copy.deepcopy(atoms)
    new_array = [item[:2] for item in atop_surf.get_positions()]

    hollowList = [
        i for i in range(len(atoms))\
        if not is_array_in_2d_array(new_array,myPos[i][:2])
    ]

    del hollow_surf[[i for i in range(len(hollow_surf)) if i not in hollowList]]

    view(hollow_surf)
    hollow_ext = np.array([item[:2] for item in hollow_surf.get_positions()])
    print(hollow_ext)
    hollow_ext = np.unique(hollow_ext,axis=0)
    print(hollow_ext)
    hollow_ext =  np.hstack((hollow_ext, np.array([[zmax]] * len(hollow_ext))))
    print(hollow_ext)

    return hollow_ext



def get_surface_atmos(atoms):
    view(atoms)
    myPos = atoms.get_positions()
    zmax = float(get_max_value(myPos)[2])
    surfList = [
        i for i in range(len(atoms))\
        if zmax-1 < myPos[i][2] < zmax+1
    ]

    surf = copy.deepcopy(atoms)
    hollow_surf = copy.deepcopy(atoms)

    del surf[[i for i in range(len(surf)) if i not in surfList]]

    # hollow = get_hollow(atoms,surf)

    atop = surf.get_positions()

    pos_ext = surf.get_positions()

    # 获取晶胞参数（用于周期性处理）
    cell = atoms.get_cell()
    cell_2d = cell[:2, :2]  # 只取xy平面的基矢

    # 扩胞处理：在x和y方向各复制一圈（3×3超胞）
    expanded_pos = []
    for dx in [-1, 0, 1]:
        # for dy in [-1, 0, 1]:
        # shift = dx * cell[0] + dy * cell[1]
        shift = dx * cell[0]
        # 只添加xy平面的平移，z保持不变
        shifted_pos = pos_ext.copy()
        shifted_pos[:, :2] += shift[:2]
        expanded_pos.append(shifted_pos)

    expanded_pos = np.vstack(expanded_pos)

    # 在扩胞后的结构上进行Delaunay三角剖分
    tri = Delaunay(expanded_pos[:, :2])

    # 计算hollow位点（锐角三角形的重心）
    hollow = []
    for simplex in tri.simplices:
        A, B, C = expanded_pos[simplex]

        # 计算三个边的向量（二维）
        AB = B[:2] - A[:2]
        AC = C[:2] - A[:2]
        BC = C[:2] - B[:2]

        # 计算三个角的余弦值
        cos_angle_A = np.dot(AB, AC) / (np.linalg.norm(AB) * np.linalg.norm(AC))
        cos_angle_B = np.dot(-AB, BC) / (np.linalg.norm(AB) * np.linalg.norm(BC))
        cos_angle_C = np.dot(-AC, -BC) / (np.linalg.norm(AC) * np.linalg.norm(BC))

        # 判断是否为锐角三角形（所有角余弦值>0）
        if cos_angle_A > 0 and cos_angle_B > 0 and cos_angle_C > 0:
            centroid = (A + B + C) / 3
            centroid[2] = zmax  # 保持表面高度
            hollow.append(centroid)

    # 将hollow位点映射回原始晶胞
    if len(hollow) > 0:
        hollow = np.array(hollow)
        # 转换为分数坐标
        inv_cell_2d = np.linalg.inv(cell_2d)
        fractional = np.dot(hollow[:, :2], inv_cell_2d)

        # 取小数部分（映射回[0,1)区间）
        fractional = fractional % 1
        fractional[fractional >= 0.999] = 0  # 处理边界情况

        # 转换回笛卡尔坐标
        cartesian = np.dot(fractional, cell_2d)
        hollow[:, :2] = cartesian
    else:
        hollow = np.array([])

    # 去重处理（考虑浮点误差）
    if len(hollow) > 0:
        # 使用np.round处理浮点误差
        rounded = np.round(hollow[:, :2], decimals=6)
        _, unique_indices = np.unique(rounded, axis=0, return_index=True)
        hollow = hollow[unique_indices]

    tri = Delaunay(pos_ext[:, :2])
    pos_nodes = pos_ext[tri.simplices]
    bridge = []
    for simplex in tri.simplices:
        # 获取三角形三个顶点
        A, B, C = pos_ext[simplex]

        # 计算三个边的向量（二维）
        AB = B[:2] - A[:2]
        AC = C[:2] - A[:2]
        BC = C[:2] - B[:2]

        # 计算三个角的余弦值
        cos_angle_A = np.dot(AB, AC) / (np.linalg.norm(AB) * np.linalg.norm(AC))
        cos_angle_B = np.dot(-AB, BC) / (np.linalg.norm(AB) * np.linalg.norm(BC))
        cos_angle_C = np.dot(-AC, -BC) / (np.linalg.norm(AC) * np.linalg.norm(BC))

        # 判断是否为锐角三角形（所有角余弦值>0，即角度<90度）
        if cos_angle_A > 0 and cos_angle_B > 0 and cos_angle_C > 0:
            # 计算三角形重心（三维坐标，z取表面高度）
            print('111')
            centroid = (A + B + C) / 3
            # centroid[2] = zmax  # 保持表面高度
            bridge.append((A+B) / 2)
            bridge.append((A+C) / 2)
            bridge.append((B+C) / 2)
    # hollow = np.array([t.sum(axis=0) / 3 for t in pos_nodes])
    bridge = np.array(bridge)

    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)
    ax.triplot(pos_ext[:, 0], pos_ext[:, 1], triangles=tri.simplices, color='grey', )
    ax.plot(pos_ext[:, 0], pos_ext[:, 1], 'ob', label='Atop')
    ax.plot(bridge[:, 0], bridge[:, 1], 'or', label='Bridge')
    ax.plot(hollow[:, 0], hollow[:, 1], 'ok', label='Hollow')
    plt.legend(loc='lower left')
    plt.axis('scaled')

    cell_param = surf.get_cell()
    ax.set_xlim([cell_param[1][0], cell_param[0][0]])
    ax.set_ylim([cell_param[0][1], cell_param[1][1]])

    plt.savefig('ads.png', bbox_inches="tight", transparent=True)

    write('surf.png', surf)

    import pandas as pd
    # 提取 x, y 坐标
    bridge_xy = bridge[:, :2]

    hollow_xy = hollow[:, :2]
    pos_ext_xy = pos_ext[:, :2]
    print(len(bridge_xy),len(hollow_xy),len(pos_ext_xy))

    # 创建标签数组
    top_labels = np.array(['top'] * len(pos_ext_xy))
    hollow_labels = np.array(['hollow'] * len(hollow_xy))
    bridge_labels = np.array(['bridge'] * len(bridge_xy))

    # 汇总所有坐标和标签到一个数据结构
    all_coordinates = np.vstack([pos_ext_xy, hollow_xy, bridge_xy])
    all_types = np.concatenate([top_labels, hollow_labels, bridge_labels])

    # 创建 DataFrame
    df = pd.DataFrame({
        'x': all_coordinates[:, 0],
        'y': all_coordinates[:, 1],
        'type': all_types
    })

    # 保存到 CSV 文件
    df.to_csv('coordinates_new.csv', index=False)
    return atop,hollow,bridge

def produceData(metalPath,surfaceItem,metalName):

    global num

    metal_surface = read(metalPath,format='xsd')
    # metal_surface = surface(metal,surfaceItem,4) #切面
    # metal_surface = metal_surface * (2,2,1) #扩胞
    # metal_surface.center(vacuum=15, axis=2) #添加真空层

    view(metal_surface)

    print(metal_surface.get_positions())

    atop, hollow, bridge = get_surface_atmos(metal_surface)


def filep(filePath):
    for root, dirs, files in os.walk(filePath):
        for file in files:
            path = os.path.join(root, file)
            metalName = file.split('.')[0]
            for surfaceItem in surfaceArr:
                produceData(path, surfaceItem,metalName)
    #
    # savetxt(metalName)


def savetxt(metalName):
    global num
    # 定义保存数据文件的路径和文件名
    # file_path = "data.txt"
    filename = './' + metalName + '.txt'
    # 定义要写入文件的内容
    content = ""

    for i in range(0, num):
        content += f"random{i},frame{i}\n"

    # 将数据写入文件
    with open(filename, "w") as f:
        f.write(content)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--filePath', type=str, default = None)
    args = parser.parse_args()
    if os.path.isdir(args.filePath):
        print(f"{args.filePath} 是一个文件夹")
        filep(args.filePath)
    elif os.path.isfile(args.filePath):
        print(f"{args.filePath} 是一个文件")
        file = args.filePath
        metalName = file.split('/')[-1]
        metalName = metalName.split('.')[0]
        print(file,metalName)
        for surfaceItem in surfaceArr:
            produceData(file, surfaceItem, metalName)
        savetxt(metalName)


