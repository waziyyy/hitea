import argparse
import itertools
import json
import os
import random
import subprocess
import sys
import time
from typing import List, Optional

# 不在主进程中导入torch，避免占用GPU显存
# 如果需要清理显存，可以在运行时动态导入
TORCH_AVAILABLE = False  # 默认不导入torch，避免占用显存


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _parse_list(arg: Optional[str], cast_fn):
    if not arg:
        return None
    out: List = []
    for x in arg.split(","):
        x = x.strip()
        if not x:
            continue
        out.append(cast_fn(x))
    return out if out else None


def _load_jsonl(path: str):
    if not path or (not os.path.exists(path)):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def _summarize_metrics(metrics_path: str):
    metrics = _load_jsonl(metrics_path)
    if not metrics:
        return {}
    best = max(metrics, key=lambda x: x.get("mrr", -1))
    last = metrics[-1]
    return {
        "best": {"epoch": best.get("epoch"), "mrr": best.get("mrr"), "hits": best.get("acc")},
        "last": {"epoch": last.get("epoch"), "mrr": last.get("mrr"), "hits": last.get("acc")},
    }


def _supports_edge_attr(conv_type: str) -> bool:
    """检查conv_type是否支持边属性"""
    return conv_type in ["gatv2", "transformer"]


def _build_cmd(args, cfg, run_dir):
    cmd = [
        sys.executable,
        "scripts/train_semantic_gat.py",
        "--data",
        args.data,
        "--device",
        args.device,
        "--epochs",
        str(args.epochs),
        "--lr",
        str(cfg["lr"]),
        "--batch_size",
        str(cfg["batch_size"]),
        "--tau",
        str(args.tau),
        "--heads",
        str(cfg["heads"]),
        "--hidden_dim",
        str(args.hidden_dim),
        "--dropout",
        str(cfg["dropout"]),
        "--eval_interval",
        str(args.eval_interval),
        "--conv_type",
        cfg["conv_type"],
        "--neighbor_hops",
        str(cfg["neighbor_hops"]),
    ]
    
    # 名称嵌入模型参数（必需）
    cmd.extend(["--name_model", args.name_model])
    cmd.extend(["--name_language", args.name_language])
    
    # 边属性：只有当conv_type支持且配置中指定使用边属性时才添加
    use_edge_attr = cfg.get("use_edge_attr", False)
    if use_edge_attr and _supports_edge_attr(cfg["conv_type"]):
        cmd.append("--use_edge_attr")
        if args.edge_attr_dim:
            cmd.extend(["--edge_attr_dim", str(args.edge_attr_dim)])
        if args.relation_model:
            cmd.extend(["--relation_model", args.relation_model])
    elif use_edge_attr and not _supports_edge_attr(cfg["conv_type"]):
        # 这种情况不应该发生（应该在build_search_space中过滤），但为了安全起见，打印警告
        print(f"[warn] conv_type={cfg['conv_type']} 不支持边属性，跳过 --use_edge_attr")
    
    if args.self_loop:
        cmd.append("--self_loop")
    if args.no_residual:
        cmd.append("--no_residual")
    if args.no_eval:
        cmd.append("--no_eval")
    if args.sup_only:
        cmd.append("--sup_only")
    if args.use_gau_gate:
        cmd.append("--use_gau_gate")
        if args.gate_hidden_dim is not None:
            cmd.extend(["--gate_hidden_dim", str(args.gate_hidden_dim)])
    if cfg["wd"] is not None:
        cmd.extend(["--wd", str(cfg["wd"])])
    
    # 混合精度训练
    if args.use_amp:
        cmd.append("--use_amp")
    
    # 梯度累积
    if args.gradient_accumulation_steps and args.gradient_accumulation_steps > 1:
        cmd.extend(["--gradient_accumulation_steps", str(args.gradient_accumulation_steps)])
    
    # 有向图（减少边数和显存占用）
    if args.use_directed:
        cmd.append("--use_directed")
    
    # 显存监控
    if args.monitor_memory:
        cmd.append("--monitor_memory")
    
    # 评估语言
    if args.eval_languages:
        cmd.extend(["--eval_languages", args.eval_languages])
    
    return cmd


def _tag_from_cfg(cfg, args):
    def _fmt(v):
        if isinstance(v, float):
            return str(v).replace(".", "p")
        return str(v)

    gau_suffix = "-gau" if args.use_gau_gate else ""
    edge_suffix = "-edge" if cfg.get("use_edge_attr", False) else ""
    parts = [
        f"conv-{cfg['conv_type']}{gau_suffix}{edge_suffix}",
        f"lr{_fmt(cfg['lr'])}",
        f"bs{_fmt(cfg['batch_size'])}",
        f"do{_fmt(cfg['dropout'])}",
        f"wd{_fmt(cfg['wd'])}",
        f"heads{_fmt(cfg['heads'])}",
        f"hop{_fmt(cfg['neighbor_hops'])}",
    ]
    if args.sup_only:
        parts.append("sup")
    return "_".join(parts)


def _clear_gpu_memory():
    """清理GPU显存（仅在需要时导入torch）"""
    # 不在主进程中导入torch，避免占用GPU显存
    # 子进程是独立的，不需要在主进程中清理
    # 强制垃圾回收即可
    import gc
    gc.collect()


def _wait_for_gpu_memory_release(device="cuda:0", max_wait_seconds=30, target_free_gb=None):
    """
    等待GPU显存释放
    
    Args:
        device: GPU设备，如 "cuda:0"
        max_wait_seconds: 最大等待时间（秒）
        target_free_gb: 目标空闲显存（GB），如果为None则不检查，只等待固定时间
    """
    try:
        import subprocess
        import re
        
        # 从设备字符串中提取GPU编号
        gpu_id = 0
        if ":" in device:
            gpu_id = int(device.split(":")[1])
        
        start_time = time.time()
        wait_interval = 2  # 每2秒检查一次
        
        while time.time() - start_time < max_wait_seconds:
            try:
                # 使用nvidia-smi检查显存使用情况
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "--id", str(gpu_id)],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                
                if result.returncode == 0:
                    free_memory_mb = int(result.stdout.strip())
                    free_memory_gb = free_memory_mb / 1024.0
                    
                    if target_free_gb is None:
                        # 如果没有指定目标，等待固定时间后返回
                        if time.time() - start_time >= wait_interval:
                            print(f"[显存检查] GPU {gpu_id} 空闲显存: {free_memory_gb:.2f} GB")
                            return
                    else:
                        # 如果指定了目标，检查是否达到目标
                        if free_memory_gb >= target_free_gb:
                            print(f"[显存检查] GPU {gpu_id} 显存已释放，空闲: {free_memory_gb:.2f} GB")
                            return
                        else:
                            elapsed = time.time() - start_time
                            print(f"[显存检查] GPU {gpu_id} 等待显存释放... (空闲: {free_memory_gb:.2f} GB / 目标: {target_free_gb:.2f} GB, 已等待: {elapsed:.1f}s)")
            except (subprocess.TimeoutExpired, ValueError, FileNotFoundError):
                # nvidia-smi不可用或出错，使用固定等待时间
                pass
            
            time.sleep(wait_interval)
        
        print(f"[显存检查] 等待超时（{max_wait_seconds}秒），继续执行下一个配置")
    except Exception as e:
        # 如果检查失败，使用固定等待时间
        print(f"[显存检查] 检查显存时出错: {e}，使用固定等待时间")
        time.sleep(5)


def _run_one(args, cfg, base_dir):
    tag = _tag_from_cfg(cfg, args)
    run_dir = ensure_dir(os.path.join(base_dir, tag))
    env = os.environ.copy()
    data = args.data
    log_file = os.path.join(run_dir, f"{data}_{tag}_train.log")
    env["GAT_TRAIN_LOG"] = log_file
    env["GAT_TRAIN_LOSS_JSONL"] = os.path.join(run_dir, f"{data}_{tag}_loss.jsonl")
    env["GAT_TRAIN_METRICS_JSONL"] = os.path.join(run_dir, f"{data}_{tag}_metrics.jsonl")

    # 在运行前清理显存（主进程的显存）
    # 注意：子进程是独立的，主进程清理显存不会影响子进程
    # 但可以确保主进程不会占用不必要的显存
    _clear_gpu_memory()
    # 等待GPU显存释放（从设备字符串中提取GPU编号）
    gpu_id = 0
    if ":" in args.device:
        try:
            gpu_id = int(args.device.split(":")[1])
        except:
            pass
    _wait_for_gpu_memory_release(args.device, max_wait_seconds=15, target_free_gb=None)

    cmd = _build_cmd(args, cfg, run_dir)
    print(f"[run] {tag}")
    print(f"      配置: conv_type={cfg['conv_type']}, batch_size={cfg['batch_size']}, use_edge_attr={cfg.get('use_edge_attr', False)}")
    print(f"      完整命令: {' '.join(cmd)}")
    print(f"      日志: {log_file}")
    start = time.time()
    
    # 执行命令并捕获输出
    # 确保在正确的工作目录中执行（项目根目录）
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        proc = subprocess.run(
            cmd, 
            env=env, 
            capture_output=True, 
            text=True,
            cwd=project_root,  # 确保在项目根目录执行
        )
        
        # 将输出写入日志文件
        with open(log_file, "w", encoding="utf-8") as log_f:
            log_f.write(f"命令: {' '.join(cmd)}\n")
            log_f.write(f"返回码: {proc.returncode}\n")
            log_f.write("=" * 80 + "\n")
            if proc.stdout:
                log_f.write("=== STDOUT ===\n")
                log_f.write(proc.stdout)
            if proc.stderr:
                log_f.write("\n=== STDERR ===\n")
                log_f.write(proc.stderr)
        
        proc_stdout = proc.stdout if proc.stdout else ""
        proc_stderr = proc.stderr if proc.stderr else ""
    except Exception as e:
        error_msg = f"执行命令时发生异常: {e}"
        print(f"[ERROR] {error_msg}")
        with open(log_file, "w", encoding="utf-8") as log_f:
            log_f.write(f"命令: {' '.join(cmd)}\n")
            log_f.write(f"错误: {error_msg}\n")
        return {
            "tag": tag,
            "cfg": cfg,
            "status": "error",
            "duration_sec": 0,
            "returncode": -1,
            "stdout_tail": [error_msg],
            "stderr_tail": [str(e)],
            "metrics": {},
            "loss_log": env["GAT_TRAIN_LOSS_JSONL"],
            "metrics_log": env["GAT_TRAIN_METRICS_JSONL"],
            "raw_log": log_file,
        }
    
    dur = time.time() - start

    metrics_summary = _summarize_metrics(env["GAT_TRAIN_METRICS_JSONL"])
    stdout_lines = proc_stdout.splitlines() if proc_stdout else []
    stderr_lines = proc_stderr.splitlines() if proc_stderr else []
    stdout_tail = stdout_lines[-10:] if len(stdout_lines) > 10 else stdout_lines
    stderr_tail = stderr_lines[-10:] if len(stderr_lines) > 10 else stderr_lines
    
    status = "ok" if proc.returncode == 0 else "fail"
    if proc.returncode != 0:
        print(f"[FAIL] {tag} 执行失败 (返回码: {proc.returncode})")
        if stdout_tail:
            print(f"       最后输出: {stdout_tail[-1]}")
        if stderr_tail:
            print(f"       错误信息: {stderr_tail[-1]}")
        print(f"       完整日志: {log_file}")
        # 失败后清理主进程的Python对象
        # 子进程的显存会在子进程结束时自动释放，但PyTorch的显存分配器可能会保留显存
        # 需要等待一段时间让GPU显存被释放
        _clear_gpu_memory()
        # 失败后等待GPU显存释放（等待更长时间）
        _wait_for_gpu_memory_release(args.device, max_wait_seconds=20, target_free_gb=None)
    else:
        print(f"[OK] {tag} 执行成功 (耗时: {dur:.1f}秒)")
        # 成功后也清理主进程的Python对象
        _clear_gpu_memory()
        # 成功后等待GPU显存释放（等待时间较短）
        _wait_for_gpu_memory_release(args.device, max_wait_seconds=10, target_free_gb=None)

    return {
        "tag": tag,
        "cfg": cfg,
        "status": status,
        "duration_sec": round(dur, 2),
        "returncode": proc.returncode,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
        "metrics": metrics_summary,
        "loss_log": env["GAT_TRAIN_LOSS_JSONL"],
        "metrics_log": env["GAT_TRAIN_METRICS_JSONL"],
        "raw_log": log_file,
    }


def build_search_space(args):
    # 解析use_edge_attr_list
    if args.use_edge_attr_list:
        use_edge_attr_values = []
        for x in args.use_edge_attr_list.split(","):
            x = x.strip().lower()
            if x in ("true", "1", "yes"):
                use_edge_attr_values.append(True)
            elif x in ("false", "0", "no"):
                use_edge_attr_values.append(False)
        use_edge_attr_list = use_edge_attr_values if use_edge_attr_values else [False]
    else:
        use_edge_attr_list = [False]
    
    space = {
        "lr": _parse_list(args.lr_list, float) or [args.lr],
        "dropout": _parse_list(args.dropout_list, float) or [args.dropout],
        "wd": _parse_list(args.wd_list, float) or [args.wd],
        "batch_size": _parse_list(args.batch_size_list, int) or [args.batch_size],
        "heads": _parse_list(args.heads_list, int) or [args.heads],
        "neighbor_hops": _parse_list(args.neighbor_hops_list, int) or [args.neighbor_hops],
        "conv_type": (_parse_list(args.conv_list, str) or ["gat", "gatv2", "transformer", "gated"]),
        "use_edge_attr": use_edge_attr_list,
    }
    keys = list(space.keys())
    values = [space[k] for k in keys]
    combos = [dict(zip(keys, prod)) for prod in itertools.product(*values)]
    
    # 过滤：如果conv_type不支持边属性，但配置中use_edge_attr=True，则移除该配置
    filtered_combos = []
    for cfg in combos:
        use_edge_attr = cfg.get("use_edge_attr", False)
        conv_type = cfg["conv_type"]
        if use_edge_attr and not _supports_edge_attr(conv_type):
            # 跳过不支持边属性的conv_type配置
            continue
        filtered_combos.append(cfg)
    
    if args.sample is not None and args.sample < len(filtered_combos):
        random.shuffle(filtered_combos)
        filtered_combos = filtered_combos[: args.sample]
    
    return filtered_combos


def main():
    parser = argparse.ArgumentParser(description="Grid/Random search for semantic GAT hyperparameters.")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--tau", type=float, default=0.07)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--self_loop", action="store_true")
    parser.add_argument("--no_residual", action="store_true")
    parser.add_argument("--no_eval", action="store_true")
    parser.add_argument("--sup_only", action="store_true", help="Use only sup_pairs (no expansion) when training.")
    parser.add_argument(
        "--use_gau_gate",
        action="store_true",
        help="Enable GAU gating in GraphEncoder for all runs.",
    )
    parser.add_argument(
        "--gate_hidden_dim",
        type=int,
        default=None,
        help="Hidden dim inside GAU gate (default: same as hidden_dim).",
    )

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--wd", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--neighbor_hops", type=int, default=1)

    parser.add_argument("--lr_list", type=str, default=None, help="e.g., 1e-3,5e-4")
    parser.add_argument("--dropout_list", type=str, default=None, help="e.g., 0.1,0.2")
    parser.add_argument("--wd_list", type=str, default=None, help="e.g., 0.0,1e-4")
    parser.add_argument("--batch_size_list", type=str, default=None, help="e.g., 512,1024")
    parser.add_argument("--heads_list", type=str, default=None, help="e.g., 2,4")
    parser.add_argument("--neighbor_hops_list", type=str, default=None, help="e.g., 1,2")
    parser.add_argument("--conv_list", type=str, default=None, help="e.g., gat,gatv2,transformer,gated (默认: 全部四种)")
    parser.add_argument(
        "--use_edge_attr_list",
        type=str,
        default=None,
        help="是否使用边属性的列表，e.g., true,false (默认: false)。注意：只有gatv2和transformer支持边属性",
    )
    parser.add_argument("--sample", type=int, default=None, help="Randomly sample N configs from the grid.")
    
    # 名称嵌入模型参数（必需）
    parser.add_argument(
        "--name_model",
        type=str,
        default=None,
        help="【必须指定】名称嵌入所用的预训练模型标签（与 process_name_embedding.py 的 --model 一致），例如 albert-base-v2, BAAI/bge-m3。",
    )
    parser.add_argument(
        "--name_language",
        type=str,
        default="en",
        help="名称嵌入的语言后缀（与 process_name_embedding.py 的 --language 一致），默认 en。",
    )
    
    # 边属性相关参数
    parser.add_argument(
        "--edge_attr_dim",
        type=int,
        default=32,
        help="边属性维度（仅在使用边属性时有效），默认 32。",
    )
    parser.add_argument(
        "--relation_model",
        type=str,
        default=None,
        help="关系嵌入模型标签（与 process_relation_embedding.py 的 --model 一致）。默认与 --name_model 相同。",
    )
    
    # 训练优化参数
    parser.add_argument(
        "--use_amp",
        action="store_true",
        help="启用混合精度训练 (FP16)，可以显著减少显存占用（约50%%），但可能略微影响数值精度。",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="梯度累积步数。当显存不足时，可以增大此值（如2或4）来减少显存占用，但会增加训练时间。",
    )
    parser.add_argument(
        "--use_directed",
        action="store_true",
        help="使用有向图（只存储原始方向），可以减少约一半的边数和显存占用。默认使用无向图（存储双向边）。",
    )
    parser.add_argument(
        "--monitor_memory",
        action="store_true",
        help="监控GPU显存使用情况（会在关键步骤打印显存占用）。",
    )
    parser.add_argument(
        "--eval_languages",
        type=str,
        default="en",
        help="评估语言，可选: en, zh, ko, 或 all（三种都评估）。多个语言用逗号分隔，如 'en,zh,ko'。默认 en",
    )

    parser.add_argument("--out_dir", type=str, default=None, help="Base dir for search results")
    args = parser.parse_args()

    # 检查必需参数
    if args.name_model is None:
        raise ValueError("必须指定 --name_model 参数，用于加载对应模型的名称嵌入。")

    random.seed(0)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base_dir = args.out_dir or os.path.join("exp_logs", "semantic_gat", args.data, f"tune_{timestamp}")
    ensure_dir(base_dir)

    combos = build_search_space(args)
    print(f"[search] total configs: {len(combos)}")
    print(f"[search] 支持的conv_type: gat, gatv2, transformer, gated")
    print(f"[search] 支持边属性的conv_type: gatv2, transformer")
    print(f"[search] 边属性配置: {args.use_edge_attr_list or 'false (默认)'}")
    print(f"[search] batch_size 配置: {args.batch_size_list or args.batch_size}")
    print(f"[search] 结果目录: {base_dir}")
    print(f"[search] 优化参数: use_amp={args.use_amp}, gradient_accumulation={args.gradient_accumulation_steps}, use_directed={args.use_directed}")
    print("=" * 80)
    results = []
    for i, cfg in enumerate(combos, 1):
        print(f"\n[{i}/{len(combos)}] 配置: {cfg}")
        res = _run_one(args, cfg, base_dir)
        results.append(res)
        print("-" * 80)

    # sort by best MRR descending
    def _score(item):
        m = item.get("metrics", {}).get("best", {})
        return m.get("mrr", -1)

    results_sorted = sorted(results, key=_score, reverse=True)
    out_json = os.path.join(base_dir, f"{args.data}_tune_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"configs": combos, "results": results_sorted}, f, ensure_ascii=False, indent=2)
    print(f"[done] saved results to {out_json}")

    # 统计成功和失败的数量
    success_count = sum(1 for r in results if r.get("status") == "ok")
    fail_count = sum(1 for r in results if r.get("status") == "fail")
    error_count = sum(1 for r in results if r.get("status") == "error")
    print(f"\n[总结] 总计: {len(results)}, 成功: {success_count}, 失败: {fail_count}, 错误: {error_count}")
    
    if fail_count > 0 or error_count > 0:
        print("\n失败的配置:")
        for r in results:
            if r.get("status") != "ok":
                print(f"  - {r['tag']}: {r.get('status')} (返回码: {r.get('returncode')})")
                print(f"    日志: {r.get('raw_log')}")
                if r.get("stdout_tail"):
                    print(f"    最后输出: {r['stdout_tail'][-1] if r['stdout_tail'] else 'N/A'}")
    
    print("\nTop-5 by best MRR:")
    for idx, r in enumerate(results_sorted[:5], 1):
        m = r.get("metrics", {}).get("best", {})
        status_icon = "✓" if r.get("status") == "ok" else "✗"
        print(f"{idx}. [{status_icon}] {r['tag']} | best_mrr={m.get('mrr', 'N/A')} hits={m.get('hits', 'N/A')}")
        print(f"   日志: {r.get('raw_log')}")


if __name__ == "__main__":
    main()

