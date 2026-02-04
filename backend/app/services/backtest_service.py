import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from .data_provider import DataService
from .model_service import ModelService
from app.models.lstm import LSTMModel

class BacktestService:
    def __init__(self):
        self.data_service = DataService()
        self.model_service = ModelService() 
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lookback = 10

    def run_backtest(self, sector_name: str, months=3):
        # 1. 获取数据
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=months*30 + 100)).strftime("%Y%m%d") # 多取一些用于训练
        
        df = self.data_service.get_sector_history(sector_name, start_date, end_date)
        if df.empty or len(df) < 50:
            return {"status": "error", "message": "Insufficient data for backtest"}

        # 2. 划分训练集和测试集
        # 确定回测起始点
        backtest_start_date = (datetime.now() - timedelta(days=months*30)).strftime("%Y-%m-%d")
        df['日期'] = pd.to_datetime(df['日期'])
        df = df.sort_values('日期')
        
        # 找到切分点
        mask = df['日期'] >= backtest_start_date
        if not mask.any():
             return {"status": "error", "message": "Date range error"}
             
        split_idx = df[mask].index[0]
        
        if split_idx < 50: # 确保有足够训练数据
            return {"status": "error", "message": "Not enough data before backtest period"}
            
        feature_cols = ['涨跌幅', '成交量', '换手率']
        target_col = ['涨跌幅']
        
        for col in feature_cols:
             if col not in df.columns:
                 feature_cols = ['涨跌幅']
                 break
                 
        df_clean = df[feature_cols].fillna(method='ffill').fillna(0)
        
        # 训练集准备
        scaler_X = MinMaxScaler(feature_range=(-1, 1))
        scaler_y = MinMaxScaler(feature_range=(-1, 1))
        
        train_data = df_clean.iloc[:split_idx]
        X_train_raw = train_data.values
        y_train_raw = train_data[target_col].values
        
        scaler_X.fit(X_train_raw)
        scaler_y.fit(y_train_raw)
        
        X_train_scaled = scaler_X.transform(X_train_raw)
        y_train_scaled = scaler_y.transform(y_train_raw)
        
        X_train, y_train = self.model_service.prepare_sequences(X_train_scaled, y_train_scaled, self.lookback)
        
        # 训练模型
        input_dim = len(feature_cols)
        model = LSTMModel(input_dim=input_dim, hidden_dim=64, output_dim=1, num_layers=2).to(self.device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        y_tensor = torch.FloatTensor(y_train).to(self.device)
        
        model.train()
        for epoch in range(30): # 快速训练
            optimizer.zero_grad()
            outputs = model(X_tensor)
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()
            
        # 3. 开始回测
        model.eval()
        
        initial_capital = 100000
        cash = initial_capital
        position = 0 # 0: 空仓, 1: 持仓
        equity_curve = []
        dates = []
        
        trades = []  # 记录具体的交易
        total_trades = 0 
        
        full_data = df_clean.values
        # 全量数据的 scaler transform 用于回测输入
        # 注意：这里有轻微的未来数据泄露风险(scaler使用了全量数据的统计特性吗？不，上面 scaler 只 fit 了 train_data)
        # 所以我们需要用 scaler_X 对测试集部分进行 transform
        
        # 遍历回测区间
        test_indices = range(split_idx, len(df))
        
        for i in test_indices:
            current_date_obj = df.iloc[i]['日期']
            date_str = current_date_obj.strftime("%Y-%m-%d")
            actual_change = df.iloc[i]['涨跌幅']
            
            # 准备输入数据 (过去 lookback 天)
            if i - self.lookback < 0: continue
            
            input_seq = full_data[i-self.lookback:i]
            # 归一化
            input_scaled = scaler_X.transform(input_seq)
            input_tensor = torch.FloatTensor(input_scaled).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                pred_scaled = model(input_tensor)
                pred = scaler_y.inverse_transform(pred_scaled.cpu().numpy())[0][0]
                
            # 策略逻辑：预测上涨 > 0.5% 买入/持有，否则 卖出/空仓
            signal = 1 if pred > 0.2 else 0 # 阈值调低一点
            
            # 执行交易逻辑
            # 假设：以开盘价买入/卖出，或者近似以收盘价结算当日盈亏
            # 简化模型：我们基于“预测今日涨跌”，如果在开盘前预测，那么我们实际上是享受当天的涨跌幅
            
            if signal == 1:
                if position == 0:
                    position = 1
                    trades.append({
                        "type": "BUY",
                        "date": date_str,
                        "price_change": actual_change,
                        "reason": f"Pred: +{pred:.2f}%"
                    })
                    total_trades += 1
            else:
                if position == 1:
                    position = 0
                    trades.append({
                        "type": "SELL",
                        "date": date_str,
                        "price_change": actual_change,
                        "reason": f"Pred: {pred:.2f}%"
                    })
            
            # 结算当日净值
            if position == 1:
                cash = cash * (1 + actual_change/100)
                
            equity_curve.append(round(cash, 2))
            dates.append(date_str)
            
        total_return = (cash - initial_capital) / initial_capital * 100
        avg_holding_days = len(dates) / total_trades if total_trades > 0 else 0
        
        return {
            "status": "success",
            "metrics": {
                "total_return": f"{total_return:.2f}%",
                "win_rate": "N/A", 
                "total_trades": total_trades,
                "avg_holding_days": f"{avg_holding_days:.1f}",
                "final_equity": round(cash, 2)
            },
            "trades": trades,
            "chart_data": {
                "dates": dates,
                "equity_curve": equity_curve,
                "benchmark": self.calculate_benchmark(df.iloc[split_idx:])
            }
        }

    def calculate_benchmark(self, df_slice):
        # 简单买入持有策略
        initial = 100000
        curve = []
        current = initial
        for chg in df_slice['涨跌幅']:
            current = current * (1 + chg/100)
            curve.append(round(current, 2))
        return curve
