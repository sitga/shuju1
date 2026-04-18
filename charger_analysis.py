# -*- coding: utf-8 -*-
"""
充电桩运营数据分析系统
功能：模拟充电桩运营数据，进行数据清洗、统计分析和可视化
作者：数据分析系统
日期：2026-04-18
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import random
import os
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体（Windows系统）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子以确保结果可复现
np.random.seed(42)
random.seed(42)

# ==================== 配置参数 ====================
DATA_COUNT = 80000  # 数据条数
OUTPUT_DIR = 'output'  # 输出目录
DPI = 300  # 图表分辨率

# 站点配置
STATIONS = {
    '市中心': {'count': 15, 'fast_ratio': 0.7, 'base_price': 1.5},
    '郊区': {'count': 12, 'fast_ratio': 0.5, 'base_price': 1.2},
    '工业区': {'count': 8, 'fast_ratio': 0.8, 'base_price': 1.0}
}

# 充电桩类型配置
CHARGER_TYPES = {
    '快充': {'power': 60, 'price_factor': 1.2, 'min_duration': 20, 'max_duration': 90},
    '慢充': {'power': 7, 'price_factor': 0.8, 'min_duration': 120, 'max_duration': 480}
}

# 支付方式
PAYMENT_METHODS = ['微信支付', '支付宝', '银行卡', '会员卡']
PAYMENT_WEIGHTS = [0.45, 0.40, 0.10, 0.05]


def generate_station_id(area, station_num):
    """生成站点ID"""
    area_code = {'市中心': 'C', '郊区': 'S', '工业区': 'I'}
    return f"{area_code[area]}{station_num:03d}"


def generate_data():
    """
    生成模拟充电桩运营数据
    返回包含8万条记录的DataFrame
    """
    print("=" * 60)
    print("开始生成模拟数据...")
    print("=" * 60)

    data = []
    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 3, 31)
    date_range = (end_date - start_date).days + 1

    # 生成站点列表
    station_list = []
    for area, config in STATIONS.items():
        for i in range(1, config['count'] + 1):
            station_list.append({
                'station_id': generate_station_id(area, i),
                'area': area,
                'fast_ratio': config['fast_ratio'],
                'base_price': config['base_price']
            })

    for i in range(DATA_COUNT):
        # 随机选择站点
        station = random.choice(station_list)

        # 随机选择日期和时间
        random_days = random.randint(0, date_range - 1)
        random_hour = np.random.normal(14, 4)  # 正态分布，峰值在14点
        random_hour = max(0, min(23, random_hour))
        random_minute = random.randint(0, 59)

        start_time = start_date + timedelta(days=random_days, hours=int(random_hour), minutes=random_minute)

        # 根据站点配置选择充电桩类型
        charger_type = '快充' if random.random() < station['fast_ratio'] else '慢充'
        type_config = CHARGER_TYPES[charger_type]

        # 生成充电时长（分钟）
        duration = random.randint(type_config['min_duration'], type_config['max_duration'])

        # 计算结束时间
        end_time = start_time + timedelta(minutes=duration)

        # 计算充电电量 (kWh)
        # 考虑充电效率损耗
        efficiency = random.uniform(0.85, 0.95)
        power_kw = type_config['power']
        energy = (power_kw * (duration / 60) * efficiency)

        # 计算费用
        # 基础电价 + 服务费，考虑时段差异
        hour = start_time.hour
        if 8 <= hour < 10 or 18 <= hour < 22:  # 高峰时段
            time_factor = 1.3
        elif 23 <= hour or hour < 7:  # 低谷时段
            time_factor = 0.7
        else:  # 平段
            time_factor = 1.0

        unit_price = station['base_price'] * type_config['price_factor'] * time_factor
        fee = energy * unit_price

        # 支付方式
        payment = random.choices(PAYMENT_METHODS, weights=PAYMENT_WEIGHTS)[0]

        # 添加随机缺失值（约1%）
        if random.random() < 0.01:
            fee = np.nan
        if random.random() < 0.005:
            energy = np.nan

        data.append({
            '站点ID': station['station_id'],
            '站点区域': station['area'],
            '充电桩类型': charger_type,
            '充电开始时间': start_time,
            '充电结束时间': end_time,
            '充电电量_kWh': round(energy, 2),
            '充电费用_元': round(fee, 2),
            '支付方式': payment
        })

        # 每生成1万条打印进度
        if (i + 1) % 10000 == 0:
            print(f"已生成 {i + 1} / {DATA_COUNT} 条数据...")

    df = pd.DataFrame(data)
    print(f"\n数据生成完成！共生成 {len(df)} 条记录")
    return df


def clean_data(df):
    """
    数据清洗：处理缺失值、异常值、重复订单
    """
    print("\n" + "=" * 60)
    print("开始数据清洗...")
    print("=" * 60)

    original_count = len(df)
    print(f"原始数据量: {original_count} 条")

    # 1. 处理重复订单
    df = df.drop_duplicates(subset=['站点ID', '充电开始时间', '充电结束时间'])
    duplicate_removed = original_count - len(df)
    print(f"删除重复订单: {duplicate_removed} 条")

    # 2. 处理缺失值
    missing_count = df.isnull().sum().sum()
    print(f"缺失值数量: {missing_count} 个")

    # 删除关键字段缺失的记录
    df = df.dropna(subset=['充电电量_kWh', '充电费用_元'])

    # 3. 处理异常值
    # 计算充电时长（分钟）
    df['充电时长_分钟'] = (df['充电结束时间'] - df['充电开始时间']).dt.total_seconds() / 60

    # 异常值1: 充电时长 > 24小时 (1440分钟)
    long_charge = df[df['充电时长_分钟'] > 1440]
    print(f"充电时长超过24小时的异常记录: {len(long_charge)} 条")
    df = df[df['充电时长_分钟'] <= 1440]

    # 异常值2: 充电费用 < 0
    negative_fee = df[df['充电费用_元'] < 0]
    print(f"充电费用为负的异常记录: {len(negative_fee)} 条")
    df = df[df['充电费用_元'] >= 0]

    # 异常值3: 充电电量 <= 0
    zero_energy = df[df['充电电量_kWh'] <= 0]
    print(f"充电电量小于等于0的异常记录: {len(zero_energy)} 条")
    df = df[df['充电电量_kWh'] > 0]

    # 异常值4: 充电时长过短（小于5分钟）
    short_charge = df[df['充电时长_分钟'] < 5]
    print(f"充电时长小于5分钟的异常记录: {len(short_charge)} 条")
    df = df[df['充电时长_分钟'] >= 5]

    cleaned_count = len(df)
    print(f"\n清洗后数据量: {cleaned_count} 条")
    print(f"清洗比例: {(original_count - cleaned_count) / original_count * 100:.2f}%")

    return df


def statistical_analysis(df):
    """
    统计分析
    """
    print("\n" + "=" * 60)
    print("统计分析结果")
    print("=" * 60)

    # 添加日期和时间相关字段
    df['日期'] = df['充电开始时间'].dt.date
    df['小时'] = df['充电开始时间'].dt.hour
    df['星期'] = df['充电开始时间'].dt.dayofweek  # 0=周一, 6=周日
    df['星期名称'] = df['充电开始时间'].dt.day_name()

    # 1. 每日统计
    daily_stats = df.groupby('日期').agg({
        '充电电量_kWh': 'sum',
        '充电费用_元': 'sum',
        '站点ID': 'count'
    }).rename(columns={'站点ID': '订单量'})

    print("\n【每日统计概览】")
    print(f"总充电量: {df['充电电量_kWh'].sum():.2f} kWh")
    print(f"总营收: {df['充电费用_元'].sum():.2f} 元")
    print(f"总订单量: {len(df)} 单")
    print(f"日均充电量: {daily_stats['充电电量_kWh'].mean():.2f} kWh")
    print(f"日均营收: {daily_stats['充电费用_元'].mean():.2f} 元")
    print(f"日均订单量: {daily_stats['订单量'].mean():.2f} 单")

    # 2. 每小时统计
    hourly_stats = df.groupby('小时').agg({
        '站点ID': 'count',
        '充电电量_kWh': 'sum',
        '充电费用_元': 'sum'
    }).rename(columns={'站点ID': '订单量'})

    # 充电高峰时段识别（按小时订单量Top3）
    peak_hours = hourly_stats.nlargest(3, '订单量')
    print("\n【充电高峰时段 Top 3】")
    for idx, (hour, row) in enumerate(peak_hours.iterrows(), 1):
        print(f"  第{idx}名: {hour:02d}:00-{hour+1:02d}:00, 订单量: {row['订单量']} 单")

    # 3. 区域统计
    area_stats = df.groupby('站点区域').agg({
        '充电电量_kWh': ['sum', 'mean'],
        '充电费用_元': ['sum', 'mean'],
        '充电时长_分钟': 'mean',
        '站点ID': 'count'
    }).round(2)
    area_stats.columns = ['总充电量', '平均单次充电量', '总营收', '平均单次费用', '平均充电时长', '订单量']

    # 计算利用率（简化计算：假设每个站点有10个桩，每天运营14小时）
    total_days = (df['日期'].max() - df['日期'].min()).days + 1
    for area in STATIONS.keys():
        station_count = STATIONS[area]['count']
        total_slots = station_count * 10 * total_days * 14 * 60  # 总可用分钟数
        used_minutes = df[df['站点区域'] == area]['充电时长_分钟'].sum()
        utilization = (used_minutes / total_slots) * 100
        area_stats.loc[area, '利用率_%'] = round(utilization, 2)

    print("\n【区域统计】")
    print(area_stats)

    # 4. 充电桩类型统计
    type_stats = df.groupby('充电桩类型').agg({
        '充电电量_kWh': ['sum', 'mean'],
        '充电费用_元': ['sum', 'mean'],
        '充电时长_分钟': 'mean',
        '站点ID': 'count'
    }).round(2)
    type_stats.columns = ['总充电量', '平均单次充电量', '总营收', '平均单次费用', '平均充电时长', '订单量']
    print("\n【充电桩类型统计】")
    print(type_stats)

    # 5. 区域×类型交叉统计（平均单桩营收）
    area_type_revenue = df.groupby(['站点区域', '充电桩类型']).agg({
        '充电费用_元': 'sum',
        '站点ID': 'nunique'
    })
    area_type_revenue['平均单桩营收'] = (area_type_revenue['充电费用_元'] / area_type_revenue['站点ID']).round(2)
    print("\n【区域×类型平均单桩营收】")
    print(area_type_revenue['平均单桩营收'].unstack(fill_value=0))

    # 6. 支付方式分布
    payment_stats = df['支付方式'].value_counts()
    payment_pct = (df['支付方式'].value_counts(normalize=True) * 100).round(2)
    print("\n【支付方式分布】")
    for method, count in payment_stats.items():
        print(f"  {method}: {count} 单 ({payment_pct[method]}%)")

    return {
        'daily': daily_stats,
        'hourly': hourly_stats,
        'area': area_stats,
        'type': type_stats,
        'area_type_revenue': area_type_revenue,
        'payment': payment_stats
    }


def create_visualizations(df, stats):
    """
    创建可视化图表
    """
    print("\n" + "=" * 60)
    print("开始生成可视化图表...")
    print("=" * 60)

    # 创建输出目录
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"创建输出目录: {OUTPUT_DIR}")

    # 准备数据
    df['日期'] = pd.to_datetime(df['充电开始时间'].dt.date)
    df['小时'] = df['充电开始时间'].dt.hour
    df['星期'] = df['充电开始时间'].dt.dayofweek

    # 1. 折线图：近30天每日充电量+营收双Y轴趋势
    print("\n生成图表1: 每日充电量与营收趋势图...")

    # 取最近30天
    last_30_days = df['日期'].max() - timedelta(days=29)
    recent_data = df[df['日期'] >= last_30_days]

    daily_trend = recent_data.groupby('日期').agg({
        '充电电量_kWh': 'sum',
        '充电费用_元': 'sum'
    }).reset_index()

    fig, ax1 = plt.subplots(figsize=(14, 6))

    color1 = '#2E86AB'
    ax1.set_xlabel('日期', fontsize=12)
    ax1.set_ylabel('充电量 (kWh)', color=color1, fontsize=12)
    line1 = ax1.plot(daily_trend['日期'], daily_trend['充电电量_kWh'],
                     color=color1, linewidth=2, marker='o', markersize=4, label='充电量')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    color2 = '#A23B72'
    ax2.set_ylabel('营收 (元)', color=color2, fontsize=12)
    line2 = ax2.plot(daily_trend['日期'], daily_trend['充电费用_元'],
                     color=color2, linewidth=2, marker='s', markersize=4, label='营收')
    ax2.tick_params(axis='y', labelcolor=color2)

    # 设置x轴日期格式
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    # 合并图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left')

    plt.title('近30天每日充电量与营收趋势', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/daily_trend.png', dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {OUTPUT_DIR}/daily_trend.png")

    # 2. 热力图：一周7天×24小时的订单量矩阵
    print("\n生成图表2: 一周订单量热力图...")

    # 创建星期-小时订单量矩阵
    heatmap_data = df.groupby(['星期', '小时']).size().unstack(fill_value=0)

    # 星期名称映射
    day_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    heatmap_data.index = day_names

    fig, ax = plt.subplots(figsize=(16, 6))

    im = ax.imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto')

    # 设置坐标轴
    ax.set_xticks(range(24))
    ax.set_xticklabels([f'{h:02d}' for h in range(24)])
    ax.set_yticks(range(7))
    ax.set_yticklabels(day_names)

    ax.set_xlabel('小时', fontsize=12)
    ax.set_ylabel('星期', fontsize=12)
    ax.set_title('一周7天×24小时订单量热力图', fontsize=14, fontweight='bold')

    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('订单量', fontsize=12)

    # 在格子中显示数值
    for i in range(7):
        for j in range(24):
            text = ax.text(j, i, int(heatmap_data.iloc[i, j]),
                          ha='center', va='center', color='black', fontsize=6)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/heatmap.png', dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {OUTPUT_DIR}/heatmap.png")

    # 3. 分组柱状图：不同区域×不同类型充电桩的平均单桩营收
    print("\n生成图表3: 区域×类型平均单桩营收柱状图...")

    area_type_data = stats['area_type_revenue']['平均单桩营收'].unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(area_type_data.index))
    width = 0.35

    bars1 = ax.bar(x - width/2, area_type_data['快充'], width,
                   label='快充', color='#E63946', alpha=0.8)
    bars2 = ax.bar(x + width/2, area_type_data['慢充'], width,
                   label='慢充', color='#457B9D', alpha=0.8)

    ax.set_xlabel('区域', fontsize=12)
    ax.set_ylabel('平均单桩营收 (元)', fontsize=12)
    ax.set_title('不同区域×充电桩类型平均单桩营收', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(area_type_data.index)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # 在柱子上添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.0f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/area_type_revenue.png', dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {OUTPUT_DIR}/area_type_revenue.png")

    # 4. 饼图：支付方式分布
    print("\n生成图表4: 支付方式分布饼图...")

    payment_data = stats['payment']

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    explode = (0.05, 0.05, 0, 0)

    wedges, texts, autotexts = ax.pie(payment_data.values,
                                       labels=payment_data.index,
                                       autopct='%1.1f%%',
                                       startangle=90,
                                       colors=colors,
                                       explode=explode,
                                       shadow=True,
                                       textprops={'fontsize': 11})

    # 美化百分比文字
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')

    ax.set_title('支付方式分布', fontsize=14, fontweight='bold')

    # 添加图例
    ax.legend(wedges, [f'{label}: {count}单' for label, count in payment_data.items()],
              title="支付方式",
              loc="center left",
              bbox_to_anchor=(1, 0, 0.5, 1))

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/payment_distribution.png', dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {OUTPUT_DIR}/payment_distribution.png")

    print("\n所有图表生成完成！")


def main():
    """
    主函数
    """
    print("\n" + "=" * 60)
    print("充电桩运营数据分析系统")
    print("=" * 60)

    # 1. 生成数据
    df = generate_data()

    # 2. 数据清洗
    df_cleaned = clean_data(df)

    # 3. 统计分析
    stats = statistical_analysis(df_cleaned)

    # 4. 可视化
    create_visualizations(df_cleaned, stats)

    print("\n" + "=" * 60)
    print("分析完成！")
    print(f"输出文件位置: {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 60)


if __name__ == '__main__':
    main()
