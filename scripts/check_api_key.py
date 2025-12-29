#!/usr/bin/env python3
"""
检查DeepSeek API密钥是否有效
"""
import sys
import os
from deepseek_api import DeepSeekAPI

def main():
    # 从命令行参数或环境变量获取API密钥
    if len(sys.argv) > 1:
        api_key = sys.argv[1]
    else:
        api_key = os.getenv("DEEPSEEK_API_KEY")
    
    if not api_key:
        print("[error] 未提供API密钥")
        print("用法:")
        print("  python check_api_key.py <api_key>")
        print("  或设置环境变量: export DEEPSEEK_API_KEY=sk-...")
        sys.exit(1)
    
    print(f"正在验证API密钥: {api_key[:10]}...")
    
    try:
        # 创建API客户端（会自动验证密钥格式）
        client = DeepSeekAPI(api_key=api_key, validate_key=True)
        
        # 发送测试请求
        print("发送测试请求...")
        response = client.chat([
            {"role": "system", "content": "你是一个有用的助手。"},
            {"role": "user", "content": "请回复'API密钥有效'"}
        ])
        
        print(f"✓ API密钥有效！")
        print(f"测试响应: {response}")
        
    except ValueError as e:
        print(f"✗ API密钥验证失败: {e}")
        print("\n可能的原因：")
        print("  1. API密钥格式错误（应该以'sk-'开头）")
        print("  2. API密钥已过期")
        print("  3. 账户余额不足")
        print("  4. 使用了占位符密钥（如'YOUR_API_KEY'）")
        print("\n获取新密钥: https://platform.deepseek.com/")
        sys.exit(1)
    except Exception as e:
        print(f"✗ API调用失败: {e}")
        print("\n请检查：")
        print("  1. 网络连接是否正常")
        print("  2. API密钥是否正确")
        print("  3. DeepSeek服务是否可用")
        sys.exit(1)

if __name__ == "__main__":
    main()

