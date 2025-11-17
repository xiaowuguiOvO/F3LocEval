import glob
import os

def find_stats_in_single_file(filepath, threshold=10.0):
    """
    辅助函数：打开一个指定的文本文件，完成两件事：
    1. 找出其中的最大值。
    2. 统计大于指定阈值 (threshold) 的数字数量。

    参数:
    filepath (str): 单个文本文件的路径。
    threshold (float): 用于计数的阈值 (例如 10.0)。

    返回:
    tuple: (local_max, count_greater_than_threshold)
           (该文件的最大值, 该文件大于阈值的数量)
    """
    local_max = float('-inf')  # 初始化为负无穷大
    count_greater_than_threshold = 0  # 初始化计数器

    try:
        with open(filepath, 'r') as f:
            for line_number, line in enumerate(f, 1):
                # 去除空白并按空格分割
                parts = line.strip().split()
                
                for part in parts:
                    try:
                        # 将字符串转换为浮点数
                        value = float(part)
                        
                        # 任务1: 检查最大值
                        if value > local_max:
                            local_max = value
                            
                        # 任务2: 检查是否大于阈值
                        if value > threshold:
                            count_greater_than_threshold += 1
                            
                    except ValueError:
                        # 跳过无效数据 (例如空字符串或非数字)
                        # print(f"警告: 在 {filepath} 第 {line_number} 行跳过无效数据: '{part}'")
                        pass 

    except FileNotFoundError:
        print(f"错误: 文件未找到 - '{filepath}'")
    except Exception as e:
        print(f"读取 {filepath} 时发生错误: {e}")
    
    # 返回这个文件的最大值 和 大于阈值的计数
    return local_max, count_greater_than_threshold

def analyze_dataset_files(base_dir, filename_to_find, threshold=10.0):
    """
    遍历指定基础目录下的所有子文件夹，查找特定名称的文件，
    报告全局最大值，并统计所有文件中大于指定阈值的数字总数。

    参数:
    base_dir (str): 要搜索的基础目录 (例如 'datasets\gibson_f')
    filename_to_find (str): 要在每个子目录中查找的文件名 (例如 'depth40.txt')
    threshold (float): 用于计数的阈值。
    """
    
    # 1. 构建搜索模式
    pattern = os.path.join(base_dir, '**', filename_to_find)
    print(f"正在搜索模式: {pattern}\n")
    
    # 2. 查找所有匹配的文件
    file_list = glob.glob(pattern, recursive=True)
    
    if not file_list:
        print(f"错误: 在 '{base_dir}' 目录及其子目录中未找到任何名为 '{filename_to_find}' 的文件。")
        return

    print(f"找到了 {len(file_list)} 个匹配的文件。开始处理...")
    
    overall_max_value = float('-inf')
    max_file_path = None  # 记录最大值出现在哪个文件
    total_count_greater_than_threshold = 0 # 记录大于10的总数

    # 3. 遍历找到的每一个文件
    for i, filepath in enumerate(file_list, 1):
        # 打印进度 (end='\r' 会让下一行打印覆盖这一行，实现动态更新)
        print(f"  正在处理: ({i}/{len(file_list)}) {filepath}", end='\r')
        
        # 4. 获取当前文件的统计信息
        local_max, local_count = find_stats_in_single_file(filepath, threshold)
        
        # 5. 更新全局最大值
        if local_max > overall_max_value:
            overall_max_value = local_max
            max_file_path = filepath
            
        # 6. 累加总数
        total_count_greater_than_threshold += local_count

    # 7. 报告最终结果
    print("\n\n--- 搜索完成 ---") # 用两个换行符确保覆盖最后一行进度
    
    if max_file_path is None:
        print("找到了文件，但在所有文件中都没有找到有效的数字。")
    else:
        print(f"全局最大值是: {overall_max_value}")
        print(f"该值所在文件: {max_file_path}")
        
    print(f"大于 {threshold} 的数字总数为: {total_count_greater_than_threshold}")

# --- 执行脚本 ---

# 基础目录
base_directory = r'datasets\gibson_f'

# 目标文件名
target_filename = 'depth40.txt'

# 统计的阈值
threshold_value = 15.0

analyze_dataset_files(base_directory, target_filename, threshold_value)