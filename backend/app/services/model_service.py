import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import json
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
from .data_provider import DataService
from app.models.lstm import LSTMModel

class ModelService:
    def __init__(self):
        self.data_service = DataService()
        self.models = {} 
        self.lookback = 10 
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data')
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            
        self.cache_file = os.path.join(self.data_dir, 'predictions.json')
        self.prediction_cache = self._load_cache()

    def _load_cache(self):
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return {}
        return {}

    def _save_cache(self):
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.prediction_cache, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Failed to save prediction cache: {e}")

    def prepare_sequences(self, data_X, data_y, lookback):
        X, y = [], []
        for i in range(len(data_X) - lookback):
            X.append(data_X[i:(i + lookback)])
            y.append(data_y[i + lookback])
        return np.array(X), np.array(y)

    def train_sector_model(self, sector_name: str, save_csv=True):
        """
        使用多变量 LSTM 训练模型
        """
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
        
        # print(f"Fetching history for {sector_name}...") # 减少日志输出
        df = self.data_service.get_sector_history(sector_name, start_date, end_date)
        
        if df.empty or len(df) < 60:
            return {"status": "error", "message": "Insufficient data"}
            
        feature_cols = ['涨跌幅', '成交量', '换手率']
        target_col = ['涨跌幅']
        
        for col in feature_cols:
             if col not in df.columns:
                 feature_cols = ['涨跌幅']
                 break
        
        df_clean = df[feature_cols].fillna(method='ffill').fillna(0)
        
        if save_csv:
            try:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                safe_name = sector_name.replace("/", "_").replace("\\", "_")
                file_path = os.path.join(self.data_dir, f"{safe_name}_train_{timestamp}.csv")
                save_df = df_clean.copy()
                if '日期' in df.columns:
                    save_df.insert(0, '日期', df['日期'])
                save_df.to_csv(file_path, index=False, encoding='utf-8-sig')
            except Exception as e:
                pass

        scaler_X = MinMaxScaler(feature_range=(-1, 1))
        X_scaled = scaler_X.fit_transform(df_clean.values)
        
        scaler_y = MinMaxScaler(feature_range=(-1, 1))
        y_scaled = scaler_y.fit_transform(df[target_col].values.reshape(-1, 1))
        
        X_seq, y_seq = self.prepare_sequences(X_scaled, y_scaled, self.lookback)
        
        if len(X_seq) < 10:
             return {"status": "error", "message": "Insufficient sequences"}

        X_tensor = torch.FloatTensor(X_seq).to(self.device)
        y_tensor = torch.FloatTensor(y_seq).to(self.device)
        
        input_dim = len(feature_cols)
        model = LSTMModel(input_dim=input_dim, hidden_dim=64, output_dim=1, num_layers=2).to(self.device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # 快速训练模式减少 Epochs
        epochs = 30
        model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = model(X_tensor)
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()
        
        self.models[sector_name] = {
            'model': model,
            'scaler_X': scaler_X,
            'scaler_y': scaler_y,
            'features': feature_cols,
            'last_data': df[feature_cols].tail(self.lookback).fillna(method='ffill').fillna(0) # 缓存最后一段数据用于预测
        }
        
        return {"status": "success"}

    def predict_next_move(self, sector_name: str, days=1):
        """
        预测未来 N 天的累计涨跌幅
        """
        if sector_name not in self.models:
            res = self.train_sector_model(sector_name, save_csv=False)
            if res['status'] != 'success':
                return None
        
        model_info = self.models[sector_name]
        model = model_info['model']
        scaler_X = model_info['scaler_X']
        scaler_y = model_info['scaler_y']
        
        # 使用缓存的最后一段数据开始预测
        current_input = model_info['last_data'].values
        
        cumulative_change = 0
        
        # 递归预测
        model.eval()
        with torch.no_grad():
            for _ in range(days):
                # 归一化输入
                input_scaled = scaler_X.transform(current_input)
                input_tensor = torch.FloatTensor(input_scaled).unsqueeze(0).to(self.device)
                
                # 预测
                pred_scaled = model(input_tensor)
                pred_val = scaler_y.inverse_transform(pred_scaled.cpu().numpy())[0][0]
                
                cumulative_change += pred_val
                
                # 更新输入序列：移除最早的一天，加入预测的一天
                # 注意：这里我们只能假设成交量和换手率保持均值或者简单延续，因为我们只预测了涨跌幅
                # 这是一个简化的递归预测
                new_row = current_input[-1].copy()
                new_row[0] = pred_val # 更新涨跌幅
                
                current_input = np.vstack([current_input[1:], new_row])
        
        return float(cumulative_change)

    def update_all_predictions(self):
        """
        全量更新：获取所有热门板块，逐个训练并预测
        """
        print("Starting batch prediction update...")
        try:
            # 1. 获取所有板块列表
            df = self.data_service.get_realtime_sector_performance()
            if df.empty:
                return {"status": "error", "message": "Failed to fetch sector list"}
            
            sectors = df['板块名称'].tolist()
            
            # 取消数量限制，跑全量 (注意：这可能需要较长时间)
            # 建议前端增加进度提示或分批处理
            target_sectors = sectors 
            
            results = {}
            for i, sector in enumerate(target_sectors):
                print(f"[{i+1}/{len(target_sectors)}] Processing {sector}...")
                try:
                    pred_1d = self.predict_next_move(sector, days=1)
                    pred_5d = self.predict_next_move(sector, days=5)
                    
                    if pred_1d is not None:
                        results[sector] = {
                            "next_day": round(pred_1d, 2),
                            "next_week": round(pred_5d, 2),
                            "updated_at": datetime.now().strftime("%H:%M")
                        }
                except Exception as e:
                    print(f"Skipping {sector} due to error: {e}")
                    continue
            
            # 更新缓存
            self.prediction_cache = results
            self._save_cache()
            print("Batch update completed.")
            return {"status": "success", "count": len(results)}
            
        except Exception as e:
            print(f"Batch update failed: {e}")
            return {"status": "error", "message": str(e)}

    def get_cached_prediction(self, sector_name):
        return self.prediction_cache.get(sector_name, {})
