# 2. bayesian_probability.py
import numpy as np

def calculate_bayesian_probability(landslide_data, factor_data, factor_classes):
    """
    计算贝叶斯概率(BP)
    :param landslide_data: 滑坡点数据
    :param factor_data: 因子数据
    :param factor_classes: 因子分类
    :return: BP值
    """
    bp_values = {}
    total_landslides = len(landslide_data)
    total_area = len(factor_data)
    
    # 先验概率P(A): 研究区域内发生滑坡的概率
    p_landslide = total_landslides / total_area
    
    for class_name, class_range in factor_classes.items():
        # 计算条件子类区域B
        class_mask = (factor_data >= class_range[0]) & (factor_data < class_range[1])
        class_area = np.sum(class_mask)
        
        # 计算P(B): 条件子类区域B的面积比例
        p_class = class_area / total_area
        
        # 计算P(B|A): 在滑坡发生的条件下，属于条件子类区域B的概率
        class_landslide_mask = class_mask & (landslide_data == 1)  # 假设landslide_data中1表示滑坡
        p_class_given_landslide = np.sum(class_landslide_mask) / total_landslides if total_landslides > 0 else 0
        
        # 计算贝叶斯概率P(A|B)
        p_landslide_given_class = (p_class_given_landslide * p_landslide) / p_class if p_class > 0 else 0
        
        bp_values[class_name] = p_landslide_given_class
    
    return bp_values