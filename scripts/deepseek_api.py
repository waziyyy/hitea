"""
DeepSeek API 调用工具 - 可复用的LLM调用函数
"""
import json
import time
from typing import List, Dict, Optional
import requests


class DeepSeekAPI:
    """
    DeepSeek API 封装类，提供可复用的LLM调用功能
    """
    
    API_BASE = "https://api.deepseek.com/v1"
    
    def __init__(self, api_key: str, model: str = "deepseek-chat", timeout: int = 60, validate_key: bool = True):
        """
        初始化DeepSeek API客户端
        
        Args:
            api_key: DeepSeek API密钥
            model: 模型名称（默认: deepseek-chat）
            timeout: 请求超时时间（秒）
            validate_key: 是否在初始化时验证密钥（默认: True）
        """
        # 检查密钥格式
        if not api_key or api_key.strip() == "":
            raise ValueError("API密钥不能为空")
        
        # 检查是否是占位符
        placeholder_keywords = ["YOUR_API_KEY", "your_api_key", "sk-xxxxxxxx", "sk-..."]
        if any(keyword in api_key for keyword in placeholder_keywords):
            raise ValueError(f"检测到占位符API密钥: {api_key[:20]}...\n"
                           f"请使用真实的DeepSeek API密钥。获取方式：\n"
                           f"1. 访问 https://platform.deepseek.com/\n"
                           f"2. 注册/登录账号\n"
                           f"3. 在API密钥页面创建新密钥\n"
                           f"4. 使用 --llm_api_key 参数传递，或设置环境变量 DEEPSEEK_API_KEY")
        
        # 检查密钥格式（DeepSeek密钥通常以sk-开头）
        if not api_key.startswith("sk-"):
            print(f"[warning] API密钥格式可能不正确（通常以'sk-'开头）: {api_key[:10]}...")
        
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        
        # 可选：在初始化时验证密钥（快速测试）
        if validate_key:
            try:
                self._validate_key()
            except Exception as e:
                print(f"[warning] API密钥验证失败: {e}")
                print(f"[info] 将继续尝试使用该密钥，如果后续调用失败，请检查密钥是否正确")
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_retries: int = 3,
        retry_delay: float = 1.0
    ) -> str:
        """
        调用DeepSeek Chat API
        
        Args:
            messages: 消息列表，格式：[{"role": "system/user/assistant", "content": "..."}]
            temperature: 温度参数（0.0-2.0），默认0.1
            max_retries: 最大重试次数
            retry_delay: 重试延迟（秒）
        
        Returns:
            API返回的文本内容
        
        Raises:
            requests.HTTPError: API调用失败
            ValueError: API密钥无效
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        
        last_error = None
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    f"{self.API_BASE}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout
                )
                
                # 检查响应状态
                if response.status_code == 401:
                    raise ValueError(f"API密钥无效或已过期 (401 Unauthorized). 请检查密钥: {self.api_key[:10]}...")
                elif response.status_code == 429:
                    # 速率限制，等待后重试
                    wait_time = retry_delay * (2 ** attempt)
                    print(f"[warning] 速率限制，等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                    continue
                elif response.status_code != 200:
                    response.raise_for_status()
                
                result = response.json()
                
                # 检查响应格式
                if "choices" not in result or len(result["choices"]) == 0:
                    raise ValueError("API响应格式错误：缺少choices字段")
                
                return result["choices"][0]["message"]["content"]
                
            except requests.exceptions.RequestException as e:
                last_error = e
                if attempt < max_retries - 1:
                    wait_time = retry_delay * (2 ** attempt)
                    print(f"[warning] API调用失败，{wait_time}秒后重试: {e}")
                    time.sleep(wait_time)
                else:
                    raise
        
        # 如果所有重试都失败
        raise last_error or Exception("API调用失败")
    
    def _validate_key(self):
        """
        快速验证API密钥是否有效（发送一个简单的测试请求）
        """
        try:
            test_response = requests.post(
                f"{self.API_BASE}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": "test"}],
                    "max_tokens": 5
                },
                timeout=10
            )
            
            if test_response.status_code == 401:
                raise ValueError("API密钥无效或已过期 (401 Unauthorized)")
            elif test_response.status_code != 200:
                # 其他错误不一定是密钥问题，只记录警告
                pass
        except requests.exceptions.RequestException:
            # 网络错误不影响验证，忽略
            pass
    
    def extract_json(self, text: str) -> Optional[Dict]:
        """
        从文本中提取JSON（支持代码块格式）
        
        Args:
            text: 包含JSON的文本
        
        Returns:
            解析后的JSON对象，失败返回None
        """
        try:
            # 尝试直接解析
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass
        
        # 尝试从代码块中提取
        if "```json" in text:
            json_str = text.split("```json")[1].split("```")[0].strip()
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass
        
        # 尝试从其他代码块格式提取
        if "```" in text:
            parts = text.split("```")
            for i, part in enumerate(parts):
                if i % 2 == 1:  # 代码块内容
                    try:
                        return json.loads(part.strip())
                    except json.JSONDecodeError:
                        continue
        
        return None


def call_deepseek(
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    model: str = "deepseek-chat",
    temperature: float = 0.1
) -> str:
    """
    简单的DeepSeek API调用函数（便捷接口）
    
    Args:
        api_key: DeepSeek API密钥
        system_prompt: 系统提示词
        user_prompt: 用户提示词
        model: 模型名称
        temperature: 温度参数
    
    Returns:
        API返回的文本内容
    
    Example:
        >>> api_key = "sk-..."
        >>> response = call_deepseek(
        ...     api_key=api_key,
        ...     system_prompt="你是一个助手",
        ...     user_prompt="你好"
        ... )
        >>> print(response)
    """
    client = DeepSeekAPI(api_key=api_key, model=model)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    return client.chat(messages=messages, temperature=temperature)


# 测试函数
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python deepseek_api.py <api_key>")
        print("示例: python deepseek_api.py sk-...")
        sys.exit(1)
    
    api_key = sys.argv[1]
    
    print("测试DeepSeek API连接...")
    try:
        client = DeepSeekAPI(api_key=api_key)
        response = client.chat([
            {"role": "system", "content": "你是一个有用的助手。"},
            {"role": "user", "content": "请回复'API连接成功'"}
        ])
        print(f"✓ API连接成功！")
        print(f"响应: {response}")
    except Exception as e:
        print(f"✗ API连接失败: {e}")
        sys.exit(1)

