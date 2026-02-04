from app.services.data_provider import DataService
import pandas as pd

def test_kline():
    service = DataService()
    print("Fetching sector list...")
    df = service.get_realtime_sector_performance()
    if df.empty:
        print("Failed to get sector list")
        return

    sectors = df['板块名称'].tolist()
    print(f"Total sectors: {len(sectors)}")
    
    # Test top 5 and a few random ones
    test_sectors = sectors[:5]
    if len(sectors) > 20:
        test_sectors.append(sectors[20])
    
    print(f"Testing kline for: {test_sectors}")
    
    for sector in test_sectors:
        print(f"Fetching kline for {sector}...")
        kline = service.get_sector_kline(sector, period='daily', limit=10)
        if not kline:
            print(f"FAILED: {sector} - No data returned")
            # Try debugging get_sector_history specifically
            end_date = "20240101"
            start_date = "20231201"
            hist = service.get_sector_history(sector, start_date, end_date)
            if hist.empty:
                 print(f"  -> History API returned empty DataFrame for {sector}")
            else:
                 print(f"  -> History API returned data, but kline processing failed.")
        else:
            print(f"SUCCESS: {sector} - Got {len(kline)} records")

if __name__ == "__main__":
    test_kline()
