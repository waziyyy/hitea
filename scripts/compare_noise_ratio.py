#!/usr/bin/env python3
"""
掩码比例对比脚本（简化版）
用于测试不同掩码比例（0.0-1.0）下的性能指标，便于绘制图表

使用方法（只需一个参数：掩码比例步长）：
  python scripts/compare_noise_ratio.py 0.1    # 测试 0.0, 0.1, 0.2, ..., 1.0
  python scripts/compare_noise_ratio.py 0.2    # 测试 0.0, 0.2, 0.4, 0.6, 0.8, 1.0
  python scripts/compare_noise_ratio.py 0.05   # 测试 0.0, 0.05, 0.1, ..., 1.0

默认参数（基于 train_semantic_gat.py 的默认配置）：
  - data: icews_wiki
  - name_model: albert-base-v2
  - epochs: 40
  - device: cuda:0
  - 其他参数使用 train_semantic_gat.py 的默认值

输出：
- 结果保存到 result/<data>_noise_ratio_comparison.json 和 result/<data>_noise_ratio_comparison.csv
- 自动生成对比图表 result/<data>_noise_ratio_comparison_<timestamp>.png
"""

import argparse
import os
import json
import sys
import subprocess
import pandas as pd
from datetime import datetime
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # 使用非交互式后端
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def run_command(cmd, verbose=False):
    """运行命令并返回结果"""
    if verbose:
        print(f"\n{'='*80}")
        print(f"执行命令: {' '.join(cmd)}")
        print(f"{'='*80}\n")
    
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding='utf-8'
    )
    
    if verbose:
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
    
    return result


def parse_eval_output(output):
    """
    从评估输出中解析指标
    支持格式：
    - hits@[1, 5, 10] = [xx, xx, xx], mrr = x.xxx
    - accurate results: hits@[1, 5, 10] = [xx, xx, xx], mr = x.xxx, mrr = x.xxx
    - [评估-{language}] hits@[1, 5, 10] = [xx, xx, xx], mrr = x.xxx
    - [评估-平均] hits@[1, 5, 10] = [xx, xx, xx], mrr = x.xxx
    - dev hits@1/5/10=[xx, xx, xx] mrr=x.xxx
    """
    import re
    
    hits = None
    mrr = None
    mr = None
    
    # 匹配格式1: hits@[1, 5, 10] = [xx, xx, xx]
    hits_pattern1 = r'hits@\[1,\s*5,\s*10\]\s*=\s*\[([\d.]+),\s*([\d.]+),\s*([\d.]+)\]'
    hits_match = re.search(hits_pattern1, output)
    if hits_match:
        hits = [float(hits_match.group(1)), float(hits_match.group(2)), float(hits_match.group(3))]
    
    # 匹配格式2: dev hits@1/5/10=[xx, xx, xx] 或 hits@1/5/10=[xx, xx, xx]
    if hits is None:
        hits_pattern2 = r'hits@1/5/10\s*=\s*\[([\d.]+),\s*([\d.]+),\s*([\d.]+)\]'
        hits_match2 = re.search(hits_pattern2, output)
        if hits_match2:
            hits = [float(hits_match2.group(1)), float(hits_match2.group(2)), float(hits_match2.group(3))]
    
    # 匹配格式3: hits@1/5/10=xx.xx, xx.xx, xx.xx (没有方括号)
    if hits is None:
        hits_pattern3 = r'hits@1/5/10\s*=\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)'
        hits_match3 = re.search(hits_pattern3, output)
        if hits_match3:
            hits = [float(hits_match3.group(1)), float(hits_match3.group(2)), float(hits_match3.group(3))]
    
    # 匹配 mrr = x.xxx 或 mrr=x.xxx
    mrr_pattern = r'mrr\s*=\s*([\d.]+)'
    mrr_match = re.search(mrr_pattern, output, re.IGNORECASE)
    if mrr_match:
        mrr = float(mrr_match.group(1))
    
    # 匹配 mr = x.xxx (Mean Rank)
    mr_pattern = r'\bmr\s*=\s*([\d.]+)'
    mr_match = re.search(mr_pattern, output, re.IGNORECASE)
    if mr_match:
        mr = float(mr_match.group(1))
    
    # 如果hits为None但mrr不为None，说明可能数据收集不完整
    if hits is None and mrr is not None:
        # 尝试从日志中查找更多信息
        # 检查是否有其他格式的hits信息
        pass
    
    return {
        'hits@1': hits[0] if hits else None,
        'hits@5': hits[1] if hits else None,
        'hits@10': hits[2] if hits else None,
        'mrr': mrr,
        'mr': mr,
    }


def eval_with_noise_ratio(
    data,
    noise_ratio,
    checkpoint=None,
    name_model=None,
    name_language="en",
    device="cuda:0",
    eval_languages="en",
    candidate_mode="restricted",
    remove_url_prefix=False,
    verbose=False
):
    """
    使用指定掩码比例评估模型（通过加载checkpoint并重新加载带掩码的嵌入）
    
    注意：由于 train_semantic_gat.py 不支持 eval_only 模式，这里采用训练0个epoch的方式
    实际上会加载checkpoint并直接评估
    
    Args:
        data: 数据集名称
        noise_ratio: 掩码比例
        checkpoint: 模型checkpoint路径
        name_model: 名称模型标签
        name_language: 名称语言
        device: 设备
        eval_languages: 评估语言
        candidate_mode: 候选集模式
        remove_url_prefix: 是否去除URL前缀
        verbose: 是否打印详细输出
    
    Returns:
        评估指标字典
    """
    # 注意：由于train_semantic_gat.py不支持eval_only，我们采用变通方式：
    # 训练0个epoch（实际上只加载模型并评估一次）
    script_path = project_root / "scripts" / "train_semantic_gat.py"
    
    cmd = [
        sys.executable,
        str(script_path),
        "--data", data,
        "--device", device,
        "--epochs", "1",  # 最少1个epoch
        "--eval_interval", "1",  # 第一个epoch就评估
        "--name_model", name_model,
        "--name_language", name_language,
        "--add_noise",
        "--noise_ratio", str(noise_ratio),
        "--eval_languages", eval_languages,
        "--candidate_mode", candidate_mode,
        "--no_eval", "False",  # 确保评估
    ]
    
    if remove_url_prefix:
        cmd.append("--remove_url_prefix")
    
    # 如果提供了checkpoint，我们需要修改train_semantic_gat.py来支持加载checkpoint
    # 暂时不支持，提示用户使用训练模式
    if checkpoint:
        print(f"[警告] train_semantic_gat.py 目前不支持从checkpoint加载进行评估。")
        print(f"      评估模式将训练1个epoch并使用掩码嵌入进行评估。")
        print(f"      如需使用已训练的模型，请使用训练模式并设置较小的epochs。")
    
    result = run_command(cmd, verbose=verbose)
    
    # 解析输出
    full_output = result.stdout + result.stderr
    metrics = parse_eval_output(full_output)
    
    # 如果解析失败，打印调试信息
    if metrics.get('hits@1') is None and metrics.get('mrr') is not None:
        if verbose:
            print(f"[警告] 数据收集不完整：只解析到MRR={metrics.get('mrr')}，未找到hits@1/5/10")
            # 打印输出中的关键行以便调试
            lines = full_output.split('\n')
            relevant_lines = [line for line in lines if 'hits@' in line.lower() or 'mrr' in line.lower() or '评估' in line]
            if relevant_lines:
                print("[调试] 相关输出行:")
                for line in relevant_lines[:10]:  # 只显示前10行
                    print(f"  {line}")
    
    return metrics


def train_with_noise_ratio(
    data,
    noise_ratio,
    name_model,
    epochs=40,
    device="cuda:0",
    name_language="en",
    eval_languages="en",
    candidate_mode="restricted",
    remove_url_prefix=False,
    eval_interval=5,
    train_base_args=None,
    verbose=False
):
    """
    使用指定掩码比例训练模型并评估
    
    Args:
        data: 数据集名称
        noise_ratio: 掩码比例
        name_model: 名称模型标签
        epochs: 训练轮数
        device: 设备
        name_language: 名称语言
        eval_languages: 评估语言
        candidate_mode: 候选集模式
        remove_url_prefix: 是否去除URL前缀
        eval_interval: 评估间隔
        train_base_args: 额外的训练参数（字符串形式）
        verbose: 是否打印详细输出
    
    Returns:
        最佳评估指标字典
    """
    script_path = project_root / "scripts" / "train_semantic_gat.py"
    
    cmd = [
        sys.executable,
        str(script_path),
        "--data", data,
        "--device", device,
        "--epochs", str(epochs),
        "--name_model", name_model,
        "--name_language", name_language,
        "--add_noise",
        "--noise_ratio", str(noise_ratio),
        "--eval_languages", eval_languages,
        "--candidate_mode", candidate_mode,
        "--eval_interval", str(eval_interval),
    ]
    
    if remove_url_prefix:
        cmd.append("--remove_url_prefix")
    
    # 当掩码比例为1.0时，取消self_loop（名称信息全部被掩码，self_loop可能不合适）
    if noise_ratio >= 1.0:
        cmd.append("--no_self_loop")
    
    # 添加额外的训练参数
    if train_base_args:
        import shlex
        additional_args = shlex.split(train_base_args)
        cmd.extend(additional_args)
    
    result = run_command(cmd, verbose=verbose)
    
    # 解析输出，提取最佳指标
    # 查找 "best results: hits@[1, 5, 10] = [xx, xx, xx], mrr = x.xxx"
    metrics = parse_eval_output(result.stdout + result.stderr)
    
    # 尝试从输出中找到最佳指标
    import re
    best_pattern = r'best results:.*?hits@\[1,\s*5,\s*10\]\s*=\s*\[([\d.]+),\s*([\d.]+),\s*([\d.]+)\],\s*mrr\s*=\s*([\d.]+)'
    best_match = re.search(best_pattern, result.stdout + result.stderr, re.IGNORECASE)
    if best_match:
        metrics = {
            'hits@1': float(best_match.group(1)),
            'hits@5': float(best_match.group(2)),
            'hits@10': float(best_match.group(3)),
            'mrr': float(best_match.group(4)),
        }
    
    return metrics


def compare_noise_ratios(
    data,
    noise_ratios=None,
    checkpoint=None,
    name_model=None,
    name_language="en",
    device="cuda:0",
    eval_languages="en",
    candidate_mode="restricted",
    remove_url_prefix=False,
    epochs=None,
    eval_interval=5,
    train_base_args=None,
    verbose=False,
    output_dir=None,
    rerun_ratios=None,
    update_existing=False
):
    """
    对比不同掩码比例下的性能指标
    
    Args:
        data: 数据集名称
        noise_ratios: 掩码比例列表（如果为None，默认从0.0到1.0，步长0.1）
        checkpoint: 模型checkpoint路径（评估模式）
        name_model: 名称模型标签
        name_language: 名称语言
        device: 设备
        eval_languages: 评估语言
        candidate_mode: 候选集模式
        remove_url_prefix: 是否去除URL前缀
        epochs: 训练轮数（训练模式）
        eval_interval: 评估间隔（训练模式）
        train_base_args: 额外的训练参数（训练模式）
        verbose: 是否打印详细输出
        output_dir: 输出目录（默认: result/）
        rerun_ratios: 只运行指定的掩码比例列表（如果为None，运行所有noise_ratios）
        update_existing: 是否更新现有文件（True：加载最新文件，更新指定比例的数据；False：创建新文件）
    
    Returns:
        结果字典和DataFrame，以及CSV路径
    """
    if noise_ratios is None:
        noise_ratios = [round(i * 0.1, 1) for i in range(11)]  # [0.0, 0.1, ..., 1.0]
    
    # 如果指定了只运行某些比例，使用这些比例
    if rerun_ratios is not None:
        noise_ratios = rerun_ratios
    
    if output_dir is None:
        output_dir = project_root / "result"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 如果启用更新模式，查找并加载现有文件
    existing_json_path = None
    existing_csv_path = None
    existing_results = []
    
    if update_existing:
        # 查找最新的JSON文件
        pattern = f"{data}_noise_ratio_comparison_*.json"
        existing_files = list(output_dir.glob(pattern))
        
        if existing_files:
            # 按修改时间排序，获取最新的文件
            existing_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            existing_json_path = existing_files[0]
            existing_csv_path = existing_json_path.with_suffix('.csv')
            
            print(f"\n[更新模式] 找到现有文件:")
            print(f"  JSON: {existing_json_path}")
            print(f"  CSV:  {existing_csv_path}")
            
            # 加载现有数据
            with open(existing_json_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
                existing_results = existing_data.get('results', [])
            
            print(f"  现有数据点: {len(existing_results)} 个")
    
    # 准备结果列表
    results = existing_results.copy() if update_existing else []
    
    # 创建结果索引（按noise_ratio）
    results_dict = {r.get('noise_ratio'): r for r in results}
    
    print(f"\n{'='*80}")
    print(f"开始对比实验：掩码比例对比")
    print(f"数据集: {data}")
    print(f"掩码比例范围: {min(noise_ratios)} - {max(noise_ratios)}")
    print(f"模式: {'评估模式' if checkpoint else '训练模式'}")
    print(f"{'='*80}\n")
    
    for i, noise_ratio in enumerate(noise_ratios):
        print(f"\n[{i+1}/{len(noise_ratios)}] 测试掩码比例: {noise_ratio:.2f}")
        print(f"{'-'*80}")
        
        try:
            if checkpoint:
                # 评估模式
                metrics = eval_with_noise_ratio(
                    data=data,
                    noise_ratio=noise_ratio,
                    checkpoint=checkpoint,
                    name_model=name_model,
                    name_language=name_language,
                    device=device,
                    eval_languages=eval_languages,
                    candidate_mode=candidate_mode,
                    remove_url_prefix=remove_url_prefix,
                    verbose=verbose
                )
            else:
                # 训练模式
                if epochs is None:
                    raise ValueError("训练模式需要指定 --epochs 参数")
                
                metrics = train_with_noise_ratio(
                    data=data,
                    noise_ratio=noise_ratio,
                    name_model=name_model,
                    epochs=epochs,
                    device=device,
                    name_language=name_language,
                    eval_languages=eval_languages,
                    candidate_mode=candidate_mode,
                    remove_url_prefix=remove_url_prefix,
                    eval_interval=eval_interval,
                    train_base_args=train_base_args,
                    verbose=verbose
                )
            
            # 添加掩码比例信息
            metrics['noise_ratio'] = noise_ratio
            
            # 更新或添加结果
            if update_existing and noise_ratio in results_dict:
                # 更新现有数据
                results_dict[noise_ratio].update(metrics)
                print(f"✓ 更新完成 - hits@1: {metrics.get('hits@1', 'N/A')}, "
                      f"hits@5: {metrics.get('hits@5', 'N/A')}, "
                      f"hits@10: {metrics.get('hits@10', 'N/A')}, "
                      f"MRR: {metrics.get('mrr', 'N/A')}")
            else:
                # 添加新数据
                results_dict[noise_ratio] = metrics
                if not update_existing:
                    results.append(metrics)
                print(f"✓ 完成 - hits@1: {metrics.get('hits@1', 'N/A')}, "
                      f"hits@5: {metrics.get('hits@5', 'N/A')}, "
                      f"hits@10: {metrics.get('hits@10', 'N/A')}, "
                      f"MRR: {metrics.get('mrr', 'N/A')}")
            
        except Exception as e:
            print(f"✗ 失败: {str(e)}")
            if verbose:
                import traceback
                traceback.print_exc()
            error_metrics = {
                'noise_ratio': noise_ratio,
                'hits@1': None,
                'hits@5': None,
                'hits@10': None,
                'mrr': None,
                'error': str(e)
            }
            if update_existing:
                results_dict[noise_ratio] = error_metrics
            else:
                results.append(error_metrics)
    
    # 如果是更新模式，重新构建results列表（按noise_ratio排序）
    if update_existing:
        results = sorted(results_dict.values(), key=lambda x: x.get('noise_ratio', 0))
    
    # 创建DataFrame
    df = pd.DataFrame(results)
    
    # 保存结果（更新模式使用原文件名，否则创建新文件）
    if update_existing and existing_json_path and existing_csv_path:
        json_path = existing_json_path
        csv_path = existing_csv_path
        # 从原文件名中提取timestamp
        timestamp = existing_json_path.stem.split('_')[-1]
        print(f"\n[更新模式] 将覆盖现有文件")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = output_dir / f"{data}_noise_ratio_comparison_{timestamp}.json"
        csv_path = output_dir / f"{data}_noise_ratio_comparison_{timestamp}.csv"
    
    # 保存JSON（包含完整信息）
    result_dict = {
        'data': data,
        'timestamp': timestamp,
        'checkpoint': checkpoint,
        'name_model': name_model,
        'name_language': name_language,
        'eval_languages': eval_languages,
        'candidate_mode': candidate_mode,
        'results': results
    }
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=False)
    
    # 保存CSV（便于绘图）
    df.to_csv(csv_path, index=False, encoding='utf-8')
    
    print(f"\n{'='*80}")
    print(f"对比实验完成！")
    print(f"结果已保存:")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")
    print(f"{'='*80}\n")
    
    # 打印汇总统计
    print("\n汇总统计:")
    print(df.to_string(index=False))
    
    return result_dict, df, csv_path


def plot_noise_ratio_comparison(
    csv_path,
    output_path=None,
    metrics=['hits@1', 'hits@5', 'hits@10', 'mrr'],
    figsize=(10, 6)
):
    """
    绘制掩码比例对比图表
    
    Args:
        csv_path: CSV结果文件路径
        output_path: 输出图片路径（如果为None，自动生成）
        metrics: 要绘制的指标列表
        figsize: 图片大小
    """
    if not PLOTTING_AVAILABLE:
        print("[警告] matplotlib未安装，跳过绘图。请安装: pip install matplotlib")
        return
    
    df = pd.read_csv(csv_path)
    
    # 过滤掉有错误的行
    df = df[df['hits@1'].notna()]
    
    if len(df) == 0:
        print("[警告] 没有有效数据可绘制")
        return
    
    # 确保noise_ratio列存在
    if 'noise_ratio' not in df.columns:
        print("[错误] CSV文件中缺少 noise_ratio 列")
        return
    
    # 按noise_ratio排序
    df = df.sort_values('noise_ratio')
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for idx, metric in enumerate(metrics):
        if metric not in df.columns:
            continue
        
        ax = axes[idx] if idx < len(axes) else axes[0]
        
        # 绘制折线图
        ax.plot(
            df['noise_ratio'],
            df[metric],
            marker='o',
            linewidth=2,
            markersize=6,
            color=colors[idx % len(colors)],
            label=metric
        )
        
        # 设置标签和标题
        ax.set_xlabel('Noise Ratio (掩码比例)', fontsize=11)
        ax.set_ylabel(metric.upper(), fontsize=11)
        ax.set_title(f'{metric.upper()} vs Noise Ratio', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=10)
        
        # 设置x轴范围
        ax.set_xlim(-0.05, 1.05)
        
        # 添加数据点标注（只在关键点标注）
        if len(df) <= 11:  # 如果点不多，全部标注
            for _, row in df.iterrows():
                ax.annotate(
                    f"{row[metric]:.2f}",
                    (row['noise_ratio'], row[metric]),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha='center',
                    fontsize=8
                )
    
    # 隐藏多余的子图
    for idx in range(len(metrics), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    
    # 保存图片
    if output_path is None:
        csv_path_obj = Path(csv_path)
        output_path = csv_path_obj.parent / f"{csv_path_obj.stem}.png"
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n图表已保存: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="对比不同掩码比例下的性能指标（简化版：只接受掩码比例步长参数）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 使用默认步长0.1（测试0.0, 0.1, 0.2, ..., 1.0）
  python scripts/compare_noise_ratio.py 0.1

  # 使用步长0.2（测试0.0, 0.2, 0.4, 0.6, 0.8, 1.0）
  python scripts/compare_noise_ratio.py 0.2

  # 使用步长0.05（测试0.0, 0.05, 0.1, ..., 1.0）
  python scripts/compare_noise_ratio.py 0.05

默认参数（基于 train_semantic_gat.py 的默认配置）:
  - data: icews_wiki
  - name_model: albert-base-v2
  - epochs: 40
  - device: cuda:0
  - 其他参数使用 train_semantic_gat.py 的默认值
        """
    )
    
    # 掩码比例步长（位置参数）
    parser.add_argument(
        "noise_step",
        type=float,
        nargs='?',  # 改为可选，支持只运行特定比例
        default=None,
        help="掩码比例步长（0-1之间），例如 0.1 表示测试 0.0, 0.1, 0.2, ..., 1.0。如果不指定，必须使用 --only 参数"
    )
    
    # 只运行特定比例（用于重跑某个比例）
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="只运行指定的掩码比例（逗号分隔），例如 '1.0' 或 '0.5,0.8'。使用此参数时必须同时使用 --update 来覆盖现有数据"
    )
    
    # 更新模式（覆盖现有文件）
    parser.add_argument(
        "--update",
        action="store_true",
        help="更新模式：从现有文件加载数据，只更新指定比例的数据并覆盖原文件。需要与 --only 一起使用"
    )
    
    args = parser.parse_args()
    
    # 验证参数
    if args.noise_step is None and args.only is None:
        parser.error("必须指定 noise_step 或 --only 参数")
    
    if args.only is not None and not args.update:
        parser.error("使用 --only 参数时必须同时使用 --update 参数来更新现有数据")
    
    # 设置默认参数（基于 train_semantic_gat.py 的默认配置）
    data = "icews_wiki"
    name_model = "albert-base-v2"
    name_language = "en"
    device = "cuda:0"
    epochs = 40
    eval_interval = 5
    eval_languages = "en"
    candidate_mode = "restricted"
    remove_url_prefix = True  # 默认启用
    verbose = False
    output_dir = None
    checkpoint = None  # 训练模式
    train_base_args = None  # 使用 train_semantic_gat.py 的默认参数
    
    # 生成掩码比例列表
    rerun_ratios = None
    update_existing = args.update
    
    if args.only is not None:
        # 只运行指定的比例
        rerun_ratios = [float(x.strip()) for x in args.only.split(',')]
        noise_ratios = rerun_ratios  # 用于显示
        if not update_existing:
            print("[警告] 使用 --only 时应同时使用 --update 来更新现有数据")
    else:
        # 根据步长生成完整列表
        if args.noise_step <= 0 or args.noise_step > 1:
            parser.error(f"掩码比例步长必须在 (0, 1] 之间，当前值: {args.noise_step}")
        
        noise_ratios = []
        current = 0.0
        while current <= 1.0:
            noise_ratios.append(round(current, 2))
            current += args.noise_step
        # 确保包含1.0
        if noise_ratios[-1] != 1.0:
            noise_ratios.append(1.0)
    
    print(f"\n{'='*80}")
    print(f"掩码比例对比实验（简化模式）")
    print(f"{'='*80}")
    print(f"掩码比例步长: {args.noise_step}")
    print(f"测试比例: {noise_ratios}")
    print(f"数据集: {data}")
    print(f"名称模型: {name_model}")
    print(f"训练轮数: {epochs}")
    print(f"设备: {device}")
    print(f"{'='*80}\n")
    
    # 运行对比实验
    result_dict, df, csv_path = compare_noise_ratios(
        data=data,
        noise_ratios=noise_ratios,
        checkpoint=checkpoint,
        name_model=name_model,
        name_language=name_language,
        device=device,
        eval_languages=eval_languages,
        candidate_mode=candidate_mode,
        remove_url_prefix=remove_url_prefix,
        epochs=epochs,
        eval_interval=eval_interval,
        train_base_args=train_base_args,
        verbose=verbose,
        output_dir=output_dir
    )
    
    # 自动生成图表
    plot_noise_ratio_comparison(csv_path)


if __name__ == "__main__":
    main()

