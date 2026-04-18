# -*- coding: utf-8 -*-
"""
充电桩运营数据分析系统
功能：模拟充电桩运营数据、数据清洗、统计分析、可视化展示
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
random.seed(42)

STATION_AREAS = ['市中心', '郊区', '工业区']
CHARGER_TYPES = ['快充', '慢充']
PAYMENT_METHODS = ['微信支付', '支付宝', '银行卡', 'APP钱包']

NUM_STATIONS = 50
NUM_RECORDS = 80000
DAYS = 90

FAST_CHARGE_POWER = 60
SLOW_CHARGE_POWER = 7
FAST_CHARGE_PRICE = 1.2
SLOW_CHARGE_PRICE = 0.8


def generate_charger_data():
    """生成模拟充电桩运营数据"""
    print("=" * 60)
    print("开始生成模拟数据...")
    print("=" * 60)
    
    stations = []
    for i in range(NUM_STATIONS):
        area = random.choice(STATION_AREAS)
        charger_type = random.choice(CHARGER_TYPES)
        stations.append({
            'station_id': f'S{str(i+1).zfill(3)}',
            'station_area': area,
            'charger_type': charger_type
        })
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=DAYS)
    
    records = []
    for _ in range(NUM_RECORDS):
        station = random.choice(stations)
        
        charge_start = start_date + timedelta(
            days=random.randint(0, DAYS-1),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59)
        )
        
        if station['charger_type'] == '快充':
            charge_duration_hours = round(random.uniform(0.3, 2.0), 2)
            power = FAST_CHARGE_POWER
            price_per_kwh = FAST_CHARGE_PRICE
        else:
            charge_duration_hours = round(random.uniform(2.0, 10.0), 2)
            power = SLOW_CHARGE_POWER
            price_per_kwh = SLOW_CHARGE_PRICE
        
        charge_end = charge_start + timedelta(hours=charge_duration_hours)
        charge_kwh = round(power * charge_duration_hours * random.uniform(0.8, 1.0), 2)
        charge_fee = round(charge_kwh * price_per_kwh, 2)
        payment_method = random.choice(PAYMENT_METHODS)
        
        records.append({
            'order_id': f'O{str(len(records)+1).zfill(6)}',
            'station_id': station['station_id'],
            'station_area': station['station_area'],
            'charger_type': station['charger_type'],
            'charge_start_time': charge_start,
            'charge_end_time': charge_end,
            'charge_kwh': charge_kwh,
            'charge_fee': charge_fee,
            'payment_method': payment_method
        })
    
    df = pd.DataFrame(records)
    print(f"成功生成 {len(df)} 条运营数据")
    return df


def inject_dirty_data(df):
    """注入脏数据用于演示数据清洗功能"""
    print("\n注入脏数据用于演示清洗功能...")
    
    missing_indices = random.sample(range(len(df)), int(len(df) * 0.01))
    for idx in missing_indices:
        col = random.choice(['charge_kwh', 'charge_fee', 'payment_method'])
        df.loc[idx, col] = np.nan
    
    abnormal_indices = random.sample(range(len(df)), 50)
    for idx in abnormal_indices:
        abnormal_type = random.choice(['negative_fee', 'long_duration'])
        if abnormal_type == 'negative_fee':
            df.loc[idx, 'charge_fee'] = -abs(random.uniform(10, 100))
        else:
            df.loc[idx, 'charge_end_time'] = df.loc[idx, 'charge_start_time'] + timedelta(hours=random.randint(25, 48))
    
    duplicate_indices = random.sample(range(len(df)), 100)
    duplicates = df.loc[duplicate_indices].copy()
    df = pd.concat([df, duplicates], ignore_index=True)
    
    print(f"注入缺失值: {len(missing_indices)} 条")
    print(f"注入异常值: {len(abnormal_indices)} 条")
    print(f"注入重复数据: {len(duplicates)} 条")
    
    return df


def clean_data(df):
    """数据清洗：处理缺失值、异常值、重复订单"""
    print("\n" + "=" * 60)
    print("开始数据清洗...")
    print("=" * 60)
    
    original_count = len(df)
    print(f"原始数据量: {original_count} 条")
    
    missing_before = df.isnull().sum().sum()
    print(f"\n缺失值统计:")
    print(df.isnull().sum())
    
    df = df.dropna(subset=['charge_kwh', 'charge_fee', 'payment_method']).copy()
    print(f"\n删除缺失值后数据量: {len(df)} 条")
    
    df['charge_duration'] = (df['charge_end_time'] - df['charge_start_time']).dt.total_seconds() / 3600
    
    abnormal_duration = df[df['charge_duration'] > 24]
    abnormal_fee = df[df['charge_fee'] < 0]
    
    print(f"\n异常值统计:")
    print(f"  充电时长>24小时: {len(abnormal_duration)} 条")
    print(f"  充电费用<0: {len(abnormal_fee)} 条")
    
    df = df[(df['charge_duration'] <= 24) & (df['charge_fee'] >= 0)]
    print(f"删除异常值后数据量: {len(df)} 条")
    
    duplicates_before = df.duplicated(subset=['order_id']).sum()
    print(f"\n重复订单数: {duplicates_before} 条")
    df = df.drop_duplicates(subset=['order_id'], keep='first')
    print(f"删除重复后数据量: {len(df)} 条")
    
    print(f"\n数据清洗完成!")
    print(f"总共删除: {original_count - len(df)} 条记录")
    print(f"最终有效数据: {len(df)} 条")
    
    return df


def statistical_analysis(df):
    """统计分析：趋势分析、利用率、支付方式、高峰时段"""
    print("\n" + "=" * 60)
    print("统计分析结果")
    print("=" * 60)
    
    df['date'] = df['charge_start_time'].dt.date
    df['hour'] = df['charge_start_time'].dt.hour
    df['weekday'] = df['charge_start_time'].dt.dayofweek
    
    print("\n【1. 整体运营概况】")
    total_orders = len(df)
    total_kwh = df['charge_kwh'].sum()
    total_revenue = df['charge_fee'].sum()
    avg_duration = df['charge_duration'].mean()
    
    print(f"  总订单量: {total_orders:,} 单")
    print(f"  总充电量: {total_kwh:,.2f} kWh")
    print(f"  总营收: {total_revenue:,.2f} 元")
    print(f"  平均充电时长: {avg_duration:.2f} 小时")
    
    print("\n【2. 每日趋势统计】")
    daily_stats = df.groupby('date').agg({
        'order_id': 'count',
        'charge_kwh': 'sum',
        'charge_fee': 'sum'
    }).rename(columns={
        'order_id': 'order_count',
        'charge_kwh': 'total_kwh',
        'charge_fee': 'total_revenue'
    })
    
    print(f"  日均订单量: {daily_stats['order_count'].mean():.0f} 单")
    print(f"  日均充电量: {daily_stats['total_kwh'].mean():.2f} kWh")
    print(f"  日均营收: {daily_stats['total_revenue'].mean():.2f} 元")
    
    print("\n【3. 每小时订单分布】")
    hourly_orders = df.groupby('hour')['order_id'].count()
    print(f"  订单高峰时段 (Top3):")
    top3_hours = hourly_orders.nlargest(3)
    for hour, count in top3_hours.items():
        print(f"    {hour}:00 - {hour+1}:00: {count} 单")
    
    print("\n【4. 区域分析】")
    area_stats = df.groupby('station_area').agg({
        'order_id': 'count',
        'charge_kwh': 'sum',
        'charge_fee': 'sum',
        'charge_duration': 'mean'
    }).rename(columns={
        'order_id': 'order_count',
        'charge_kwh': 'total_kwh',
        'charge_fee': 'total_revenue',
        'charge_duration': 'avg_duration'
    })
    
    for area in STATION_AREAS:
        if area in area_stats.index:
            stats = area_stats.loc[area]
            print(f"\n  {area}:")
            print(f"    订单量: {stats['order_count']:,} 单")
            print(f"    充电量: {stats['total_kwh']:,.2f} kWh")
            print(f"    营收: {stats['total_revenue']:,.2f} 元")
            print(f"    平均充电时长: {stats['avg_duration']:.2f} 小时")
    
    print("\n【5. 充电桩类型分析】")
    type_stats = df.groupby('charger_type').agg({
        'order_id': 'count',
        'charge_kwh': 'sum',
        'charge_fee': 'sum',
        'charge_duration': 'mean'
    }).rename(columns={
        'order_id': 'order_count',
        'charge_kwh': 'total_kwh',
        'charge_fee': 'total_revenue',
        'charge_duration': 'avg_duration'
    })
    
    for charger_type in CHARGER_TYPES:
        if charger_type in type_stats.index:
            stats = type_stats.loc[charger_type]
            print(f"\n  {charger_type}:")
            print(f"    订单量: {stats['order_count']:,} 单")
            print(f"    充电量: {stats['total_kwh']:,.2f} kWh")
            print(f"    营收: {stats['total_revenue']:,.2f} 元")
            print(f"    平均充电时长: {stats['avg_duration']:.2f} 小时")
    
    print("\n【6. 区域×类型交叉分析】")
    cross_stats = df.groupby(['station_area', 'charger_type']).agg({
        'charge_fee': ['sum', 'count']
    })
    cross_stats.columns = ['total_revenue', 'order_count']
    
    station_counts = df.groupby(['station_area', 'charger_type'])['station_id'].nunique()
    cross_stats['station_count'] = station_counts
    cross_stats['revenue_per_station'] = cross_stats['total_revenue'] / cross_stats['station_count']
    
    print("\n  平均单桩营收:")
    for (area, charger_type), row in cross_stats.iterrows():
        print(f"    {area} - {charger_type}: {row['revenue_per_station']:,.2f} 元")
    
    print("\n【7. 支付方式分布】")
    payment_dist = df['payment_method'].value_counts()
    total_payments = payment_dist.sum()
    for method, count in payment_dist.items():
        percentage = count / total_payments * 100
        print(f"  {method}: {count:,} 单 ({percentage:.1f}%)")
    
    print("\n【8. 充电桩利用率估算】")
    total_hours = DAYS * 24
    station_hours = df.groupby('station_id')['charge_duration'].sum()
    utilization = station_hours / total_hours * 100
    
    print(f"  平均利用率: {utilization.mean():.1f}%")
    print(f"  最高利用率: {utilization.max():.1f}%")
    print(f"  最低利用率: {utilization.min():.1f}%")
    
    return df, daily_stats, hourly_orders, cross_stats, payment_dist


def create_visualizations(df, daily_stats, hourly_orders, cross_stats, payment_dist):
    """创建可视化图表"""
    print("\n" + "=" * 60)
    print("生成可视化图表...")
    print("=" * 60)
    
    df['date'] = df['charge_start_time'].dt.date
    df['hour'] = df['charge_start_time'].dt.hour
    df['weekday'] = df['charge_start_time'].dt.dayofweek
    
    fig, ax1 = plt.subplots(figsize=(14, 6))
    
    recent_dates = sorted(df['date'].unique())[-30:]
    recent_stats = daily_stats.loc[recent_dates]
    
    x = range(len(recent_stats))
    ax1.set_xlabel('日期', fontsize=12)
    ax1.set_ylabel('充电量 (kWh)', color='tab:blue', fontsize=12)
    line1 = ax1.plot(x, recent_stats['total_kwh'], 'b-', linewidth=2, marker='o', markersize=4, label='充电量')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.set_xticks(x[::3])
    ax1.set_xticklabels([str(d)[5:] for d in recent_stats.index[::3]], rotation=45)
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('营收 (元)', color='tab:red', fontsize=12)
    line2 = ax2.plot(x, recent_stats['total_revenue'], 'r-', linewidth=2, marker='s', markersize=4, label='营收')
    ax2.tick_params(axis='y', labelcolor='tab:red')
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', fontsize=10)
    
    plt.title('近30天每日充电量与营收趋势', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('chart_daily_trend.png', dpi=300, bbox_inches='tight')
    print("  已保存: chart_daily_trend.png")
    plt.close()
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    heatmap_data = df.groupby(['weekday', 'hour'])['order_id'].count().unstack(fill_value=0)
    heatmap_data.index = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    
    im = ax.imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto')
    
    ax.set_xticks(range(24))
    ax.set_xticklabels([f'{h}:00' for h in range(24)], rotation=45, ha='right')
    ax.set_yticks(range(7))
    ax.set_yticklabels(heatmap_data.index)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('订单量', fontsize=12)
    
    ax.set_xlabel('时间', fontsize=12)
    ax.set_ylabel('星期', fontsize=12)
    ax.set_title('一周7天×24小时订单量热力图', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('chart_heatmap.png', dpi=300, bbox_inches='tight')
    print("  已保存: chart_heatmap.png")
    plt.close()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    revenue_per_station = cross_stats['revenue_per_station'].unstack()
    
    x = np.arange(len(revenue_per_station.index))
    width = 0.35
    
    if '快充' in revenue_per_station.columns:
        bars1 = ax.bar(x - width/2, revenue_per_station['快充'], width, label='快充', color='#FF6B6B')
    if '慢充' in revenue_per_station.columns:
        bars2 = ax.bar(x + width/2, revenue_per_station['慢充'], width, label='慢充', color='#4ECDC4')
    
    ax.set_xlabel('站点区域', fontsize=12)
    ax.set_ylabel('平均单桩营收 (元)', fontsize=12)
    ax.set_title('不同区域×不同类型充电桩的平均单桩营收', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(revenue_per_station.index, fontsize=11)
    ax.legend(fontsize=11)
    
    for bars in [ax.containers[0] if ax.containers else []]:
        ax.bar_label(bars, fmt='%.0f', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('chart_revenue_by_area_type.png', dpi=300, bbox_inches='tight')
    print("  已保存: chart_revenue_by_area_type.png")
    plt.close()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    explode = (0.05, 0.05, 0.05, 0.05)
    
    wedges, texts, autotexts = ax.pie(
        payment_dist.values,
        labels=payment_dist.index,
        autopct='%1.1f%%',
        colors=colors[:len(payment_dist)],
        explode=explode[:len(payment_dist)],
        startangle=90,
        textprops={'fontsize': 12}
    )
    
    ax.set_title('支付方式分布', fontsize=14, fontweight='bold')
    
    legend_labels = [f'{method}: {count:,}单' for method, count in payment_dist.items()]
    ax.legend(wedges, legend_labels, title="支付方式", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1), fontsize=10)
    
    plt.tight_layout()
    plt.savefig('chart_payment_distribution.png', dpi=300, bbox_inches='tight')
    print("  已保存: chart_payment_distribution.png")
    plt.close()
    
    print("\n所有图表生成完成!")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("充电桩运营数据分析系统")
    print("=" * 60)
    
    df = generate_charger_data()
    
    df = inject_dirty_data(df)
    
    df = clean_data(df)
    
    df, daily_stats, hourly_orders, cross_stats, payment_dist = statistical_analysis(df)
    
    create_visualizations(df, daily_stats, hourly_orders, cross_stats, payment_dist)
    
    print("\n" + "=" * 60)
    print("分析完成!")
    print("=" * 60)
    print("\n生成的文件:")
    print("  - chart_daily_trend.png (近30天充电量与营收趋势)")
    print("  - chart_heatmap.png (一周订单量热力图)")
    print("  - chart_revenue_by_area_type.png (区域×类型单桩营收)")
    print("  - chart_payment_distribution.png (支付方式分布)")


if __name__ == '__main__':
    main()
