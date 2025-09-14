# 3. random_forest_model.py
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np

class LandslideRandomForest:
    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, 
            random_state=random_state
        )
    
    def train(self, X, y):
        """
        训练随机森林模型
        :param X: 特征数据
        :param y: 标签数据
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        self.model.fit(X_train, y_train)
        
        # 评估模型
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        
        print(f"Random Forest Accuracy: {accuracy:.4f}")
        print(f"Random Forest AUC: {auc:.4f}")
        
        return accuracy, auc
    
    def predict(self, X):
        """
        预测滑坡易发性
        :param X: 特征数据
        :return: 预测概率
        """
        return self.model.predict_proba(X)[:, 1]
    
    def get_feature_importance(self, feature_names):
        """
        获取特征重要性
        :param feature_names: 特征名称列表
        :return: 特征重要性字典
        """
        importances = self.model.feature_importances_
        return dict(zip(feature_names, importances))