# 5. mpnn_model.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization
from sklearn.preprocessing import StandardScaler

class MPNNModel:
    def __init__(self, input_dim, hidden_units=[64, 32], dropout_rate=0.2):
        self.input_dim = input_dim
        self.hidden_units = hidden_units
        self.dropout_rate = dropout_rate
        self.model = self._build_model()
        self.scaler = StandardScaler()
    
    def _build_model(self):
        """
        构建MPNN模型
        """
        # 输入层
        inputs = Input(shape=(self.input_dim,))
        
        # 隐藏层
        x = inputs
        for units in self.hidden_units:
            x = Dense(units, activation='relu')(x)
            x = BatchNormalization()(x)
            x = Dropout(self.dropout_rate)(x)
        
        # 输出层
        outputs = Dense(1, activation='sigmoid')(x)
        
        # 构建模型
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC()]
        )
        
        return model
    
    def train(self, X, y, epochs=100, batch_size=32, validation_split=0.2):
        """
        训练MPNN模型
        :param X: 特征数据
        :param y: 标签数据
        :param epochs: 训练轮数
        :param batch_size: 批次大小
        :param validation_split: 验证集比例
        """
        # 标准化数据
        X_scaled = self.scaler.fit_transform(X)
        
        # 训练模型
        history = self.model.fit(
            X_scaled, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
        
        return history
    
    def predict(self, X):
        """
        预测滑坡易发性
        :param X: 特征数据
        :return: 预测概率
        """
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled).flatten()
    
    def evaluate(self, X, y):
        """
        评估模型性能
        :param X: 特征数据
        :param y: 标签数据
        :return: 评估结果
        """
        X_scaled = self.scaler.transform(X)
        return self.model.evaluate(X_scaled, y, verbose=0)