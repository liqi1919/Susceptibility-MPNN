# 6. main.py
"""
主程序，演示如何使用上述算法
"""
import pandas as pd
import numpy as np
from frequency_ratio import calculate_frequency_ratio
from bayesian_probability import calculate_bayesian_probability
from random_forest_model import LandslideRandomForest
from logistic_regression_model import LandslideLogisticRegression
from mpnn_model import MPNNModel

def main():
    # 示例数据加载（实际应用中应替换为真实数据）
    # 假设我们有11个环境因子和滑坡标签数据
    # 这里使用随机数据作为示例
    np.random.seed(42)
    n_samples = 1000
    n_features = 11
    
    # 生成示例数据
    X = np.random.rand(n_samples, n_features)
    y = np.random.randint(0, 2, n_samples)
    
    # 假设前500个样本是滑坡点
    landslide_data = X[:500, 0]  # 以第一个因子为例
    
    # 1. 计算频率比(FR)
    factor_classes = {
        'class1': [0, 0.2],
        'class2': [0.2, 0.4],
        'class3': [0.4, 0.6],
        'class4': [0.6, 0.8],
        'class5': [0.8, 1.0]
    }
    
    fr_values = calculate_frequency_ratio(landslide_data, X[:, 0], factor_classes)
    print("Frequency Ratio Values:", fr_values)
    
    # 2. 计算贝叶斯概率(BP)
    bp_values = calculate_bayesian_probability(landslide_data, X[:, 0], factor_classes)
    print("Bayesian Probability Values:", bp_values)
    
    # 3. 训练随机森林模型
    rf_model = LandslideRandomForest()
    rf_accuracy, rf_auc = rf_model.train(X, y)
    rf_importance = rf_model.get_feature_importance([f'factor_{i}' for i in range(n_features)])
    print("Random Forest Feature Importance:", rf_importance)
    
    # 4. 训练逻辑回归模型
    lr_model = LandslideLogisticRegression()
    lr_accuracy, lr_auc = lr_model.train(X, y)
    lr_coefficients = lr_model.get_feature_coefficients([f'factor_{i}' for i in range(n_features)])
    print("Logistic Regression Coefficients:", lr_coefficients)
    
    # 5. 训练MPNN模型
    mpnn_model = MPNNModel(input_dim=n_features)
    history = mpnn_model.train(X, y, epochs=50, batch_size=32)
    mpnn_evaluation = mpnn_model.evaluate(X, y)
    print("MPNN Evaluation:", mpnn_evaluation)
    
    # 比较模型性能
    print("\nModel Performance Comparison:")
    print(f"Random Forest - Accuracy: {rf_accuracy:.4f}, AUC: {rf_auc:.4f}")
    print(f"Logistic Regression - Accuracy: {lr_accuracy:.4f}, AUC: {lr_auc:.4f}")
    print(f"MPNN - Loss: {mpnn_evaluation[0]:.4f}, Accuracy: {mpnn_evaluation[1]:.4f}, AUC: {mpnn_evaluation[2]:.4f}")

if __name__ == "__main__":
    main()