# 4. logistic_regression_model.py
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

class LandslideLogisticRegression:
    def __init__(self, random_state=42):
        self.model = LogisticRegression(random_state=random_state)
        self.scaler = StandardScaler()
    
    def train(self, X, y):
        """
        训练逻辑回归模型
        :param X: 特征数据
        :param y: 标签数据
        """
        # 标准化数据
        X_scaled = self.scaler.fit_transform(X)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42
        )
        
        self.model.fit(X_train, y_train)
        
        # 评估模型
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        
        print(f"Logistic Regression Accuracy: {accuracy:.4f}")
        print(f"Logistic Regression AUC: {auc:.4f}")
        
        return accuracy, auc
    
    def predict(self, X):
        """
        预测滑坡易发性
        :param X: 特征数据
        :return: 预测概率
        """
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]
    
    def get_feature_coefficients(self, feature_names):
        """
        获取特征系数
        :param feature_names: 特征名称列表
        :return: 特征系数字典
        """
        coefficients = self.model.coef_[0]
        return dict(zip(feature_names, coefficients))