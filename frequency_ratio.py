# 1. frequency_ratio.py
import numpy as np
import pandas as pd

def calculate_frequency_ratio(landslide_data, factor_data, factor_classes):
    """
    计算频率比(FR)
    :param landslide_data: 滑坡点数据
    :param factor_data: 因子数据
    :param factor_classes: 因子分类
    :return: FR值
    """
    fr_values = {}
    
    for class_name, class_range in factor_classes.items():
        # 计算该类别的面积比例
        total_area = len(factor_data)
        class_area = len(factor_data[(factor_data >= class_range[0]) & (factor_data < class_range[1])])
        area_ratio = class_area / total_area
        
        # 计算该类别的滑坡点比例
        class_landslides = len(landslide_data[(landslide_data >= class_range[0]) & (landslide_data < class_range[1])])
        total_landslides = len(landslide_data)
        landslide_ratio = class_landslides / total_landslides if total_landslides > 0 else 0
        
        # 计算FR值
        fr = landslide_ratio / area_ratio if area_ratio > 0 else 0
        fr_values[class_name] = fr
    
    return fr_values