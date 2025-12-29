#!/usr/bin/env python3
"""
对 main_SimpleHHEA.py 进行 tau 参数的网格搜索
使用 InfoNCE loss，其他参数使用默认值
"""

import argparse
import subprocess
import os
import sys
import json
from datetime import datetime
from pathlib import Path

def run_training(tau, data="icews_wiki", cuda=0, gradient_accumulation_steps=1, 
                 epochs=1500, save_checkpoint=True, checkpoint_dir=None, 
                 output_file=None):
    """
    运行一次训练
    
    Args:
        tau: InfoNCE loss 的温度参数
        data: 数据集名称
        cuda: GPU设备编号
        gradient_accumulation_steps: 梯度累积步数
        epochs: 训练轮数
        save_checkpoint: 是否保存checkpoint
        checkpoint_dir: checkpoint保存目录
        output_file: 结果输出文件
    
    Returns:
        dict: 包含训练结果的字典
    """
    # 构建命令
    cmd = [
        sys.executable, "main_SimpleHHEA.py",
        "--data", data,
        "--cuda", str(cuda),
        "--loss_type", "infonce",
        "--tau", str(tau),
        "--epochs", str(epochs),
    ]
    
    # 如果指定了梯度累积步数且不为1，则添加参数
    if gradient_accumulation_steps > 1:
        cmd.extend(["--gradient_accumulation_steps", str(gradient_accumulation_steps)])
    
    # 如果保存checkpoint
    if save_checkpoint:
        if checkpoint_dir is None:
            checkpoint_dir = f"checkpoints/tau_{tau:.3f}"
        cmd.extend(["--save_checkpoint", "--checkpoint_dir", checkpoint_dir])
    
    print(f"\n{'='*80}")
    print(f"开始训练: tau={tau}")
    print(f"命令: {' '.join(cmd)}")
    print(f"{'='*80}\n")
    
    # 运行训练
    try:
        result = subprocess.run(
            cmd,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            check=False
        )
        
        # 解析输出，提取最佳结果（取最后一次评估的最佳结果）
        import re
        best_mrr = 0.0
        best_acc = [0.0, 0.0, 0.0]
        
        # 从stdout中提取结果 - 收集所有best results行，取最后一个（即最终最佳结果）
        output_text = result.stdout + "\n" + result.stderr
        all_best_results = []
        
        for line in output_text.split('\n'):
            # 格式: //best results: hits@[1, 5, 10] = [0.xxx, 0.xxx, 0.xxx], mrr = 0.xxx//
            if '//best results:' in line or 'best results:' in line:
                try:
                    hits_match = re.search(r'hits@\[1, 5, 10\]\s*=\s*\[([\d.]+),\s*([\d.]+),\s*([\d.]+)\]', line)
                    mrr_match = re.search(r'mrr\s*=\s*([\d.]+)', line)
                    if hits_match and mrr_match:
                        acc = [float(hits_match.group(1)), float(hits_match.group(2)), float(hits_match.group(3))]
                        mrr = float(mrr_match.group(1))
                        all_best_results.append((acc, mrr))
                except Exception as e:
                    print(f"[警告] 解析结果时出错: {e}")
        
        # 取最后一个best results（即最终的最佳结果）
        if all_best_results:
            best_acc, best_mrr = all_best_results[-1]
            print(f"[信息] 从输出中找到 {len(all_best_results)} 次best results，使用最后一次: tau={tau}, MRR={best_mrr:.3f}")
        
        # 优先从result文件读取（因为那里保存的是最终的最佳结果）
        result_file = os.path.join("result", f"{data}_result_file_mlp.txt")
        if os.path.exists(result_file):
            try:
                with open(result_file, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    # 从后往前找最新的结果（包含当前tau值）
                    for line in reversed(lines):
                        # 检查是否包含tau信息（允许格式：tau: 0.07 或 tau:0.07）
                        tau_pattern = rf'tau[:\s]+{re.escape(str(tau))}'
                        if re.search(tau_pattern, line, re.IGNORECASE):
                            # 格式: best results: hits@[1, 5, 10] = [0.xxx, 0.xxx, 0.xxx], mrr = 0.xxx
                            hits_match = re.search(r'hits@\[1, 5, 10\]\s*=\s*\[([\d.]+),\s*([\d.]+),\s*([\d.]+)\]', line)
                            mrr_match = re.search(r'mrr\s*=\s*([\d.]+)', line)
                            if hits_match and mrr_match:
                                file_acc = [float(hits_match.group(1)), float(hits_match.group(2)), float(hits_match.group(3))]
                                file_mrr = float(mrr_match.group(1))
                                # 使用result文件中的结果（这是最终保存的最佳结果）
                                best_acc = file_acc
                                best_mrr = file_mrr
                                print(f"[信息] 从result文件读取最终最佳结果: tau={tau}, MRR={best_mrr:.3f}")
                                break
            except Exception as e:
                print(f"[警告] 读取result文件时出错: {e}")
        
        # 如果从result文件也没找到，使用从stdout提取的结果
        if best_mrr == 0.0 and all_best_results:
            best_acc, best_mrr = all_best_results[-1]
            print(f"[信息] 使用从输出中提取的最后一次best results: tau={tau}, MRR={best_mrr:.3f}")
        
        # 如果还是没找到，尝试从最后几行输出中查找
        if best_mrr == 0.0:
            # 查找所有包含hits@和mrr的行
            for line in output_text.split('\n')[-50:]:  # 只检查最后50行
                if 'hits@' in line and 'mrr' in line:
                    try:
                        hits_match = re.search(r'hits@\[1, 5, 10\]\s*=\s*\[([\d.]+),\s*([\d.]+),\s*([\d.]+)\]', line)
                        mrr_match = re.search(r'mrr\s*=\s*([\d.]+)', line)
                        if hits_match and mrr_match:
                            best_acc = [float(hits_match.group(1)), float(hits_match.group(2)), float(hits_match.group(3))]
                            best_mrr = float(mrr_match.group(1))
                            print(f"[信息] 从输出末尾提取结果: tau={tau}, MRR={best_mrr:.3f}")
                            break
                    except Exception:
                        continue
        
        # 检查是否成功
        success = result.returncode == 0
        
        # 如果失败，打印错误信息
        if not success:
            print(f"\n{'='*80}")
            print(f"[错误] 训练失败 (tau={tau})")
            print(f"返回码: {result.returncode}")
            print(f"{'='*80}")
            
            # 打印stderr（通常包含错误信息）
            if result.stderr:
                print("\n[STDERR 输出]:")
                print("-" * 80)
                # 只打印最后50行，避免输出过长
                stderr_lines = result.stderr.split('\n')
                if len(stderr_lines) > 50:
                    print("... (省略前面的输出) ...")
                    print("\n".join(stderr_lines[-50:]))
                else:
                    print(result.stderr)
                print("-" * 80)
            
            # 打印stdout的最后部分（可能包含有用的错误信息）
            if result.stdout:
                print("\n[STDOUT 最后部分]:")
                print("-" * 80)
                stdout_lines = result.stdout.split('\n')
                if len(stdout_lines) > 30:
                    print("... (省略前面的输出) ...")
                    print("\n".join(stdout_lines[-30:]))
                else:
                    print(result.stdout)
                print("-" * 80)
            
            print(f"{'='*80}\n")
        
        return {
            "tau": tau,
            "best_acc": best_acc,
            "best_mrr": best_mrr,
            "success": success,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode
        }
        
    except Exception as e:
        import traceback
        print(f"\n{'='*80}")
        print(f"[异常] 训练过程出错 (tau={tau}): {e}")
        print(f"{'='*80}")
        print("\n[异常堆栈]:")
        print("-" * 80)
        traceback.print_exc()
        print("-" * 80)
        print(f"{'='*80}\n")
        return {
            "tau": tau,
            "best_acc": [0.0, 0.0, 0.0],
            "best_mrr": 0.0,
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }


def grid_search_tau(tau_values, data="icews_wiki", cuda=0, gradient_accumulation_steps=1,
                    epochs=1500, save_checkpoint=True, checkpoint_base_dir="checkpoints",
                    output_file=None):
    """
    执行tau参数的网格搜索
    
    Args:
        tau_values: tau参数值列表
        data: 数据集名称
        cuda: GPU设备编号
        gradient_accumulation_steps: 梯度累积步数
        epochs: 训练轮数
        save_checkpoint: 是否保存checkpoint
        checkpoint_base_dir: checkpoint基础目录
        output_file: 结果输出文件
    """
    results = []
    
    print(f"\n{'='*80}")
    print(f"开始网格搜索: tau参数")
    print(f"数据集: {data}")
    print(f"tau值列表: {tau_values}")
    print(f"梯度累积步数: {gradient_accumulation_steps}")
    print(f"训练轮数: {epochs}")
    print(f"{'='*80}\n")
    
    for i, tau in enumerate(tau_values, 1):
        print(f"\n[{i}/{len(tau_values)}] 当前tau值: {tau}")
        
        checkpoint_dir = None
        if save_checkpoint:
            checkpoint_dir = os.path.join(checkpoint_base_dir, f"tau_{tau:.3f}")
        
        result = run_training(
            tau=tau,
            data=data,
            cuda=cuda,
            gradient_accumulation_steps=gradient_accumulation_steps,
            epochs=epochs,
            save_checkpoint=save_checkpoint,
            checkpoint_dir=checkpoint_dir
        )
        
        results.append(result)
        
        # 打印当前结果
        if result["success"]:
            print(f"\n[结果] tau={tau:.3f}: hits@[1,5,10]={result['best_acc']}, MRR={result['best_mrr']:.3f}")
        else:
            print(f"\n[失败] tau={tau:.3f}: 训练失败")
            # 打印错误信息
            if "error" in result:
                print(f"  错误: {result['error']}")
            if result.get("returncode") is not None:
                print(f"  返回码: {result['returncode']}")
            # 打印stderr的最后部分
            if result.get("stderr"):
                stderr_lines = result["stderr"].split('\n')
                if len(stderr_lines) > 20:
                    print(f"  [错误日志最后20行]:")
                    for line in stderr_lines[-20:]:
                        if line.strip():
                            print(f"    {line}")
                else:
                    print(f"  [错误日志]:")
                    for line in stderr_lines:
                        if line.strip():
                            print(f"    {line}")
    
    # 汇总结果
    print(f"\n{'='*80}")
    print("网格搜索完成！结果汇总:")
    print(f"{'='*80}\n")
    
    # 按MRR排序
    sorted_results = sorted([r for r in results if r["success"]], 
                           key=lambda x: x["best_mrr"], reverse=True)
    
    print(f"{'排名':<6} {'tau':<10} {'Hits@1':<10} {'Hits@5':<10} {'Hits@10':<10} {'MRR':<10} {'状态':<10}")
    print("-" * 80)
    
    for rank, result in enumerate(sorted_results, 1):
        print(f"{rank:<6} {result['tau']:<10.3f} {result['best_acc'][0]:<10.3f} "
              f"{result['best_acc'][1]:<10.3f} {result['best_acc'][2]:<10.3f} "
              f"{result['best_mrr']:<10.3f} {'成功':<10}")
    
    # 显示失败的结果
    failed_results = [r for r in results if not r["success"]]
    if failed_results:
        print("\n失败的结果:")
        for result in failed_results:
            print(f"  tau={result['tau']:.3f}: 训练失败")
    
    # 保存结果到JSON文件
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"grid_search_tau_{data}_{timestamp}.json"
    
    output_path = os.path.join("result", output_file)
    os.makedirs("result", exist_ok=True)
    
    summary = {
        "search_params": {
            "tau_values": tau_values,
            "data": data,
            "cuda": cuda,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "epochs": epochs,
        },
        "results": results,
        "best_result": sorted_results[0] if sorted_results else None,
        "timestamp": datetime.now().isoformat()
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n结果已保存到: {output_path}")
    
    # 打印最佳结果
    if sorted_results:
        best = sorted_results[0]
        print(f"\n{'='*80}")
        print("最佳结果:")
        print(f"  tau = {best['tau']:.3f}")
        print(f"  hits@[1, 5, 10] = {best['best_acc']}")
        print(f"  MRR = {best['best_mrr']:.3f}")
        print(f"{'='*80}\n")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="对 main_SimpleHHEA.py 进行 tau 参数的网格搜索"
    )
    parser.add_argument("--tau_values", type=str, default="0.01,0.03,0.05,0.07,0.1,0.15,0.2",
                        help="tau参数值列表，用逗号分隔（默认: 0.01,0.03,0.05,0.07,0.1,0.15,0.2）")
    parser.add_argument("--data", type=str, default="icews_wiki",
                        help="数据集名称（默认: icews_wiki）")
    parser.add_argument("--cuda", type=int, default=0,
                        help="GPU设备编号（默认: 0）")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4,
                        help="梯度累积步数（默认: 4）")
    parser.add_argument("--epochs", type=int, default=1500,
                        help="训练轮数（默认: 1500）")
    parser.add_argument("--no_save_checkpoint", action="store_true",
                        help="不保存checkpoint（默认保存）")
    parser.add_argument("--checkpoint_base_dir", type=str, default="checkpoints",
                        help="checkpoint基础目录（默认: checkpoints）")
    parser.add_argument("--output_file", type=str, default=None,
                        help="结果输出JSON文件名（默认: 自动生成）")
    
    args = parser.parse_args()
    
    # 解析tau值列表
    try:
        tau_values = [float(x.strip()) for x in args.tau_values.split(",")]
    except ValueError:
        print(f"错误: 无法解析tau值列表: {args.tau_values}")
        print("请使用逗号分隔的浮点数，例如: 0.01,0.05,0.1")
        sys.exit(1)
    
    if len(tau_values) == 0:
        print("错误: tau值列表为空")
        sys.exit(1)
    
    # 执行网格搜索
    grid_search_tau(
        tau_values=tau_values,
        data=args.data,
        cuda=args.cuda,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        epochs=args.epochs,
        save_checkpoint=not args.no_save_checkpoint,
        checkpoint_base_dir=args.checkpoint_base_dir,
        output_file=args.output_file
    )


if __name__ == "__main__":
    main()

