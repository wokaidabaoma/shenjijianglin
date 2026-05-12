import os
import sys
import pandas as pd

def show_parquet_head(file_path: str, num_rows: int = 10):
    """读取并打印 Parquet 文件的前 N 行"""
    # 这里保持使用参数变量 file_path，不要写死真实路径
    if not os.path.exists(file_path):
        print(f"错误: 找不到文件 {file_path}")
        return

    try:
        df = pd.read_parquet(file_path, engine='pyarrow')
        
        print(f"=== 文件: {file_path} ===")
        print(f"=== 预览前 {num_rows} 行 ===")
        
        pd.set_option('display.max_columns', None) 
        pd.set_option('display.width', 1000)
        
        print(df.head(num_rows))
        
    except Exception as e:
        print(f"读取失败: {e}")

if __name__ == "__main__":
    # 在最下面的调用处，把你的真实路径作为一个"字符串"（加双引号）赋给变量
    my_file = "/Users/anniecao/Desktop/各种离谱策略/mo-data/MO_Tick_Data/MOSnapshot_2024.07.03.parquet"
    
    # 调用函数
    show_parquet_head(my_file, 10)