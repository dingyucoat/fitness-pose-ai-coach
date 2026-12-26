import csv
import os

# 默认值
DEFAULT_DATE = "2026.6.11"
DEFAULT_WORKOUT = "深蹲"
DEFAULT_DURATION = 30
DEFAULT_POSTURE_SCORE = 80
DEFAULT_COMPLETED_COUNT = 20
DEFAULT_STATUS = "优秀"

# 状态评分映射
STATUS_MAP = {
    1: "较差",
    2: "一般",
    3: "良好",
    4: "优秀",
    5: "优秀"
}

def process_fitness_analysis(input_file, output_file):
    """处理 fitness analysis.csv 文件"""
    results = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 提取日期（从Timestamp字段）
            timestamp = row.get('Timestamp', '')
            if timestamp:
                date_part = timestamp.split(' ')[0]
                # 转换日期格式为 YYYY.MM.DD
                if '/' in date_part:
                    parts = date_part.split('/')
                    if len(parts) == 3:
                        # 输入格式为 YYYY/MM/DD
                        date = f"{parts[0]}.{parts[1].zfill(2)}.{parts[2].zfill(2)}"
                    else:
                        date = DEFAULT_DATE
                else:
                    date = DEFAULT_DATE
            else:
                date = DEFAULT_DATE
            
            # 提取运动类型（不知道项目的直接跳过）
            exercise = row.get('What form(s) of exercise do you currently participate in ?                        (Please select all that apply)', '')
            if not exercise or exercise == 'I don\'t really exercise':
                continue  # 不知道项目，跳过这条记录
            workout = exercise.split(';')[0]
            
            # 提取运动时长
            duration_str = row.get('How long do you spend exercising per day ?', '')
            if duration_str == '30 minutes':
                duration = 30
            elif duration_str == '1 hour':
                duration = 60
            elif duration_str == '2 hours':
                duration = 120
            elif duration_str == '2 hours and above':
                duration = 120
            elif duration_str == '3 hours and above':
                duration = 180
            else:
                duration = DEFAULT_DURATION
            
            # 提取健康自评分数并映射到状态
            health_rating = row.get('How healthy do you consider yourself?', '')
            try:
                health_score = int(health_rating)
                status = STATUS_MAP.get(health_score, DEFAULT_STATUS)
                posture_score = int(health_score * 20)  # 转换为100分制
            except:
                status = DEFAULT_STATUS
                posture_score = DEFAULT_POSTURE_SCORE
            
            # 完成运动个数（基于锻炼频率估算）
            frequency = row.get('How often do you exercise?', '')
            if frequency == 'Everyday':
                completed_count = 30
            elif frequency == '5 to 6 times a week':
                completed_count = 25
            elif frequency == '3 to 4 times a week':
                completed_count = 14
            elif frequency == '2 to 3 times a week':
                completed_count = 10
            elif frequency == '1 to 2 times a week':
                completed_count = 6
            else:
                completed_count = DEFAULT_COMPLETED_COUNT
            
            results.append({
                '训练日期': date,
                '训练项目': workout,
                '训练时长（分钟）': duration,
                '姿态评分': posture_score,
                '完成运动的个数': completed_count,
                '个人状态感受的评分': status
            })
    
    # 写入输出文件
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['训练日期', '训练项目', '训练时长（分钟）', '姿态评分', '完成运动的个数', '个人状态感受的评分'])
        writer.writeheader()
        writer.writerows(results)
    
    print(f"已处理 {len(results)} 条记录，输出到 {output_file}")

def process_gym_members(input_file, output_file):
    """处理 gym_members_data.csv 文件"""
    results = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 日期使用默认值（原文件没有日期字段）
            date = DEFAULT_DATE
            
            # 提取运动类型（不知道项目的直接跳过）
            workout = row.get('Workout_Type', '')
            if not workout:
                continue  # 不知道项目，跳过这条记录
            
            # 提取运动时长（小时转分钟）
            duration_str = row.get('Session_Duration (hours)', '')
            try:
                duration = int(float(duration_str) * 60)
            except:
                duration = DEFAULT_DURATION
            
            # 提取经验等级作为姿态评分参考
            exp_level = row.get('Experience_Level', '')
            try:
                exp_score = int(exp_level)
                posture_score = int(exp_score * 25 + 25)  # 转换为25-100分制
            except:
                posture_score = DEFAULT_POSTURE_SCORE
            
            # 完成运动个数（基于锻炼频率）
            frequency = row.get('Workout_Frequency (days/week)', '')
            try:
                freq_num = int(frequency)
                completed_count = freq_num * 4  # 假设每周频率
            except:
                completed_count = DEFAULT_COMPLETED_COUNT
            
            # 个人状态（基于BMI和体脂率估算）
            fat_percentage = row.get('Fat_Percentage', '')
            try:
                fat = float(fat_percentage)
                if fat < 20:
                    status = "优秀"
                elif fat < 28:
                    status = "良好"
                elif fat < 35:
                    status = "一般"
                else:
                    status = "较差"
            except:
                status = DEFAULT_STATUS
            
            results.append({
                '训练日期': date,
                '训练项目': workout,
                '训练时长（分钟）': duration,
                '姿态评分': posture_score,
                '完成运动的个数': completed_count,
                '个人状态感受的评分': status
            })
    
    # 写入输出文件
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['训练日期', '训练项目', '训练时长（分钟）', '姿态评分', '完成运动的个数', '个人状态感受的评分'])
        writer.writeheader()
        writer.writerows(results)
    
    print(f"已处理 {len(results)} 条记录，输出到 {output_file}")

if __name__ == "__main__":
    # 确保输出目录存在
    output_dir = "已处理的"
    os.makedirs(output_dir, exist_ok=True)
    
    # 处理第一个文件
    process_fitness_analysis("fitness analysis.csv", os.path.join(output_dir, "fitness_analysis_processed.csv"))
    
    # 处理第二个文件
    process_gym_members("gym_members_data.csv", os.path.join(output_dir, "gym_members_processed.csv"))
    
    print("处理完成！")
