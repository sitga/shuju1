# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime, timedelta
import random

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

def generate_charging_data(n_records=80000):
    np.random.seed(42)
    random.seed(42)
    
    areas = ['市中心', '郊区', '工业区']
    charger_types = ['快充', '慢充']
    payment_methods = ['微信', '支付宝', '银联', '充电卡']
    
    area_probs = [0.5, 0.3, 0.2]
    type_probs = [0.6, 0.4]
    payment_probs = [0.45, 0.35, 0.12, 0.08]
    
    n_stations = 50
    station_area_map = {i: np.random.choice(areas, p=area_probs) for i in range(1, n_stations + 1)}
    
    end_date = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    start_date = end_date - timedelta(days=90)
    
    data = []
    
    for _ in range(n_records):
        station_id = random.randint(1, n_stations)
        area = station_area_map[station_id]
        charger_type = np.random.choice(charger_types, p=type_probs)
        
        day_offset = random.randint(0, 89)
        base_date = start_date + timedelta(days=day_offset)
        weekday = base_date.weekday()
        
        if area == '市中心':
            if weekday < 5:
                hour_probs = np.zeros(24)
                hour_probs[7:10] = 0.15
                hour_probs[17:21] = 0.2
                hour_probs[10:17] = 0.08
                hour_probs[21:24] = 0.05
                hour_probs[0:7] = 0.01
            else:
                hour_probs = np.zeros(24)
                hour_probs[10:22] = 0.085
                hour_probs[0:10] = 0.01
                hour_probs[22:24] = 0.01
        elif area == '工业区':
            hour_probs = np.zeros(24)
            hour_probs[8:18] = 0.095
            hour_probs[0:8] = 0.005
            hour_probs[18:24] = 0.008
        else:
            hour_probs = np.ones(24) / 24
        
        hour_probs = hour_probs / hour_probs.sum()
        hour = int(np.random.choice(range(24), p=hour_probs))
        minute = random.randint(0, 59)
        
        start_time = base_date + timedelta(hours=hour, minutes=minute)
        
        if charger_type == '快充':
            duration_hours = np.random.normal(1.5, 0.5)
            duration_hours = max(0.3, min(4, duration_hours))
        else:
            duration_hours = np.random.normal(6, 2)
            duration_hours = max(2, min(12, duration_hours))
        
        end_time = start_time + timedelta(hours=duration_hours)
        
        if charger_type == '快充':
            power_per_hour = np.random.normal(60, 15)
        else:
            power_per_hour = np.random.normal(7, 2)
        power_per_hour = max(3, power_per_hour)
        
        energy = round(duration_hours * power_per_hour, 2)
        
        peak_hours = (7 <= hour < 10) or (17 <= hour < 21)
        if charger_type == '快充':
            price = 1.8 if peak_hours else 1.2
        else:
            price = 1.2 if peak_hours else 0.8
        
        fee = round(energy * price, 2)
        
        payment = np.random.choice(payment_methods, p=payment_probs)
        
        data.append({
            '站点ID': station_id,
            '站点区域': area,
            '充电桩类型': charger_type,
            '充电开始时间': start_time,
            '充电结束时间': end_time,
            '充电电量(kWh)': energy,
            '充电费用(元)': fee,
            '支付方式': payment
        })
    
    df = pd.DataFrame(data)
    
    n_missing = int(n_records * 0.01)
    missing_indices = random.sample(range(n_records), n_missing)
    for idx in missing_indices:
        col = random.choice(['充电电量(kWh)', '充电费用(元)'])
        df.loc[idx, col] = np.nan
    
    n_outliers = int(n_records * 0.005)
    outlier_indices = random.sample(range(n_records), n_outliers)
    for idx in outlier_indices:
        df.loc[idx, '充电结束时间'] = df.loc[idx, '充电开始时间'] + timedelta(hours=random.randint(25, 50))
    
    n_duplicates = int(n_records * 0.003)
    dup_indices = random.sample(range(n_records), n_duplicates)
    for idx in dup_indices:
        df.loc[len(df)] = df.loc[idx].copy()
    
    return df

def clean_data(df):
    initial_count = len(df)
    print(f"原始数据量: {initial_count} 条")
    
    df = df.drop_duplicates().copy()
    dup_count = initial_count - len(df)
    print(f"删除重复订单: {dup_count} 条")
    
    df['充电时长(小时)'] = (df['充电结束时间'] - df['充电开始时间']).dt.total_seconds() / 3600
    
    invalid_duration = (df['充电时长(小时)'] > 24) | (df['充电时长(小时)'] <= 0)
    df = df[~invalid_duration]
    print(f"删除充电时长异常订单: {invalid_duration.sum()} 条")
    
    invalid_fee = df['充电费用(元)'] < 0
    df = df[~invalid_fee]
    print(f"删除充电费用异常订单: {invalid_fee.sum()} 条")
    
    numeric_cols = ['充电电量(kWh)', '充电费用(元)', '充电时长(小时)']
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    print(f"填充缺失值完成")
    
    final_count = len(df)
    print(f"清洗后数据量: {final_count} 条 (保留 {final_count/initial_count*100:.2f}%)")
    
    return df

def analyze_trends(df):
    df['日期'] = df['充电开始时间'].dt.date
    df['小时'] = df['充电开始时间'].dt.hour
    df['星期'] = df['充电开始时间'].dt.dayofweek
    
    daily_stats = df.groupby('日期').agg({
        '充电电量(kWh)': 'sum',
        '充电费用(元)': 'sum',
        '站点ID': 'count'
    }).rename(columns={'站点ID': '订单量'}).reset_index()
    
    hourly_stats = df.groupby('小时').agg({
        '充电电量(kWh)': 'sum',
        '充电费用(元)': 'sum',
        '站点ID': 'count'
    }).rename(columns={'站点ID': '订单量'}).reset_index()
    
    top_hours = hourly_stats.nlargest(3, '订单量')['小时'].tolist()
    
    return daily_stats, hourly_stats, top_hours

def analyze_charger_performance(df):
    station_counts = df.groupby(['站点区域', '充电桩类型'])['站点ID'].nunique().reset_index(name='站点数量')
    
    performance = df.groupby(['站点区域', '充电桩类型']).agg({
        '充电电量(kWh)': 'sum',
        '充电费用(元)': 'sum',
        '充电时长(小时)': 'mean',
        '站点ID': 'count'
    }).rename(columns={'站点ID': '订单量'}).reset_index()
    
    performance = performance.merge(station_counts, on=['站点区域', '充电桩类型'])
    performance['平均单桩营收'] = round(performance['充电费用(元)'] / performance['站点数量'], 2)
    performance['平均充电时长'] = round(performance['充电时长(小时)'], 2)
    performance['利用率(%)'] = round(performance['充电时长(小时)'] / (90 * 24) * 100 / performance['站点数量'], 2)
    
    return performance

def analyze_payment_distribution(df):
    payment_dist = df['支付方式'].value_counts(normalize=True).reset_index()
    payment_dist.columns = ['支付方式', '占比']
    payment_dist['占比'] = (payment_dist['占比'] * 100).round(2)
    return payment_dist

def create_heatmap_matrix(df):
    df['星期'] = df['充电开始时间'].dt.dayofweek
    heatmap_data = df.groupby(['星期', '小时']).size().unstack(fill_value=0)
    heatmap_data.index = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    return heatmap_data

def plot_daily_trend(daily_stats, save_path='daily_trend.png'):
    recent_30 = daily_stats.tail(30)
    
    fig, ax1 = plt.subplots(figsize=(12, 6), dpi=300)
    
    ax1.plot(range(len(recent_30)), recent_30['充电电量(kWh)'], 'b-', linewidth=2, marker='o', markersize=4)
    ax1.set_xlabel('日期')
    ax1.set_ylabel('充电电量 (kWh)', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, alpha=0.3)
    
    xticks_pos = range(0, 30, 5)
    xticks_labels = [recent_30['日期'].iloc[i].strftime('%m-%d') for i in xticks_pos]
    ax1.set_xticks(xticks_pos)
    ax1.set_xticklabels(xticks_labels)
    
    ax2 = ax1.twinx()
    ax2.plot(range(len(recent_30)), recent_30['充电费用(元)'], 'r-', linewidth=2, marker='s', markersize=4)
    ax2.set_ylabel('营收 (元)', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    
    plt.title('近30天每日充电量与营收趋势', fontsize=14, pad=20)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, ['充电电量', '营收'], loc='upper left')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")

def plot_heatmap(heatmap_data, save_path='order_heatmap.png'):
    plt.figure(figsize=(12, 6), dpi=300)
    im = plt.imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto')
    
    plt.xticks(range(24), [f'{h}时' for h in range(24)], rotation=45)
    plt.yticks(range(7), heatmap_data.index)
    
    for i in range(7):
        for j in range(24):
            if heatmap_data.iloc[i, j] > heatmap_data.values.mean():
                plt.text(j, i, heatmap_data.iloc[i, j], ha='center', va='center', fontsize=6, color='white')
    
    plt.colorbar(im, label='订单量')
    plt.title('一周7天×24小时订单量热力图', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")

def plot_revenue_comparison(performance, save_path='revenue_comparison.png'):
    areas = performance['站点区域'].unique()
    charger_types = performance['充电桩类型'].unique()
    x = np.arange(len(areas))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    fast_data = performance[performance['充电桩类型'] == '快充']['平均单桩营收'].values
    slow_data = performance[performance['充电桩类型'] == '慢充']['平均单桩营收'].values
    
    rects1 = ax.bar(x - width/2, fast_data, width, label='快充', color='#FF6B6B')
    rects2 = ax.bar(x + width/2, slow_data, width, label='慢充', color='#4ECDC4')
    
    ax.set_xlabel('站点区域')
    ax.set_ylabel('平均单桩营收 (元)')
    ax.set_title('不同区域×充电桩类型的平均单桩营收', fontsize=14, pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(areas)
    ax.legend()
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height}', xy=(rect.get_x() + rect.get_width()/2, height),
                        xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=9)
    
    autolabel(rects1)
    autolabel(rects2)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")

def plot_payment_pie(payment_dist, save_path='payment_distribution.png'):
    plt.figure(figsize=(8, 8), dpi=300)
    
    colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99']
    wedges, texts, autotexts = plt.pie(
        payment_dist['占比'],
        labels=payment_dist['支付方式'],
        autopct='%1.1f%%',
        colors=colors,
        startangle=90
    )
    
    plt.setp(autotexts, size=10, weight='bold')
    plt.title('支付方式分布', fontsize=14, pad=20)
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {save_path}")

def print_statistics(daily_stats, hourly_stats, top_hours, performance, payment_dist):
    print("\n" + "="*60)
    print(" " * 20 + "关键统计指标")
    print("="*60)
    
    print(f"\n【总体运营概况】")
    print(f"总充电电量: {daily_stats['充电电量(kWh)'].sum():,.2f} kWh")
    print(f"总营收: {daily_stats['充电费用(元)'].sum():,.2f} 元")
    print(f"总订单量: {daily_stats['订单量'].sum():,} 单")
    print(f"日均充电电量: {daily_stats['充电电量(kWh)'].mean():,.2f} kWh")
    print(f"日均营收: {daily_stats['充电费用(元)'].mean():,.2f} 元")
    
    print(f"\n【充电高峰时段 (按小时订单量Top3)】")
    for i, hour in enumerate(top_hours, 1):
        orders = hourly_stats[hourly_stats['小时'] == hour]['订单量'].iloc[0]
        print(f"第{i}名: {hour:02d}:00-{hour+1:02d}:00，订单量 {orders:,} 单")
    
    print(f"\n【充电桩性能分析】")
    for _, row in performance.iterrows():
        print(f"{row['站点区域']}-{row['充电桩类型']}:")
        print(f"  平均单桩营收: {row['平均单桩营收']:.2f} 元")
        print(f"  平均充电时长: {row['平均充电时长']:.2f} 小时")
        print(f"  利用率: {row['利用率(%)']:.2f}%")
    
    print(f"\n【支付方式分布】")
    for _, row in payment_dist.iterrows():
        print(f"{row['支付方式']}: {row['占比']}%")
    
    print("\n" + "="*60)

def main():
    print("="*60)
    print(" " * 15 + "充电桩运营数据分析系统")
    print("="*60)
    
    print("\n[1/5] 正在生成模拟数据...")
    df = generate_charging_data(80000)
    
    print("\n[2/5] 正在清洗数据...")
    df = clean_data(df)
    
    print("\n[3/5] 正在进行统计分析...")
    daily_stats, hourly_stats, top_hours = analyze_trends(df)
    performance = analyze_charger_performance(df)
    payment_dist = analyze_payment_distribution(df)
    heatmap_data = create_heatmap_matrix(df)
    
    print("\n[4/5] 正在生成可视化图表...")
    plot_daily_trend(daily_stats)
    plot_heatmap(heatmap_data)
    plot_revenue_comparison(performance)
    plot_payment_pie(payment_dist)
    
    print("\n[5/5] 输出统计结果...")
    print_statistics(daily_stats, hourly_stats, top_hours, performance, payment_dist)
    
    print("\n分析完成！所有图表已保存为PNG格式。")

if __name__ == '__main__':
    main()
