
import akshare as ak
import pandas as pd
from datetime import datetime, timedelta

def test_kline_fetch():
    print("Fetching sector list...")
    try:
        # 获取实时板块列表
        df_sectors = ak.stock_board_industry_name_em()
        if df_sectors.empty:
            print("Failed to fetch sector list.")
            return

        # 取前 20 个板块进行测试
        top_sectors = df_sectors.head(20)['板块名称'].tolist()
        print(f"Testing sectors: {top_sectors}")
        
        success_count = 0
        fail_count = 0
        
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")
        
        for sector in top_sectors:
            print(f"Fetching history for {sector}...")
            try:
                df_hist = ak.stock_board_industry_hist_em(symbol=sector, start_date=start_date, end_date=end_date, adjust="qfq")
                if not df_hist.empty:
                    print(f"  [OK] {sector}: {len(df_hist)} records")
                    success_count += 1
                else:
                    print(f"  [FAIL] {sector}: Empty DataFrame")
                    fail_count += 1
            except Exception as e:
                print(f"  [ERROR] {sector}: {e}")
                fail_count += 1
                
        print(f"\nTest Finished. Success: {success_count}, Fail: {fail_count}")

    except Exception as e:
        print(f"Critical error: {e}")

if __name__ == "__main__":
    test_kline_fetch()
