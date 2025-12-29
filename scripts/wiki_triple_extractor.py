"""
使用DeepSeek LLM从Wikipedia文本中提取知识三元组
"""
import json
import os
import time
from typing import List, Dict, Optional
import requests

# 导入可复用的DeepSeek API
try:
    from deepseek_api import DeepSeekAPI
    DEEPSEEK_API_AVAILABLE = True
except ImportError:
    DEEPSEEK_API_AVAILABLE = False
    print("[warning] deepseek_api模块未找到，将使用内置实现")


class WikiTripleExtractor:
    """
    使用DeepSeek LLM从Wikipedia文本中提取知识三元组
    支持icews_wiki格式的关系类型
    """
    
    DEEPSEEK_API_BASE = "https://api.deepseek.com/v1"  # 保留作为降级选项
    
    def __init__(self, api_key: str, relation_map: Dict[int, str], max_retries: int = 3):
        """
        Args:
            api_key: DeepSeek API密钥
            relation_map: 关系ID到关系名称的映射（从rel_ids_2加载）
            max_retries: 最大重试次数
        """
        self.api_key = api_key
        self.relation_map = relation_map
        self.max_retries = max_retries
        # 构建反向映射：关系名称 -> 关系ID
        self.relation_name_to_id = {name: rel_id for rel_id, name in relation_map.items()}
        # 构建关系名称列表（用于Prompt）
        self.relation_names = sorted(list(relation_map.values()))
        self.system_prompt = self._build_system_prompt()
        
        # 使用可复用的DeepSeek API客户端
        if DEEPSEEK_API_AVAILABLE:
            # 初始化时不验证密钥（避免启动时延迟），在第一次调用时再验证
            self.api_client = DeepSeekAPI(api_key=api_key, model="deepseek-chat", validate_key=False)
        else:
            self.api_client = None
    
    def _build_system_prompt(self) -> str:
        """构建系统提示词"""
        relations_text = "\n".join([f"- {name}" for name in self.relation_names[:50]])  # 限制长度
        if len(self.relation_names) > 50:
            relations_text += f"\n... 还有 {len(self.relation_names) - 50} 个关系类型"
        
        return f"""你是一位专业的知识图谱构建专家。你的任务是从Wikipedia文本中提取知识三元组。

## 任务
从给定的Wikipedia页面文本中，提取关于实体的知识三元组（head, relation, tail）。

## 关系类型（严格限定）
你只能使用以下预定义的关系类型，共 {len(self.relation_names)} 种：

{relations_text}

**重要：** 关系类型必须完全匹配上述列表中的名称（大小写敏感）。

## 提取规则
1. **实体标准化**：使用完整的实体名称（如"Barack Obama"而非"Obama"）
2. **关系匹配**：关系类型必须严格使用上述列表中的值
3. **三元组格式**：每个三元组包含 (head, relation, tail)
   - head: 主实体（通常是页面标题或相关实体）
   - relation: 关系类型（必须来自上述列表）
   - tail: 目标实体或属性值
4. **只提取明确的事实**：只提取文本中明确陈述的事实，不要推断或假设
5. **避免重复**：相同的关系类型和实体对只提取一次

## 输出格式
输出必须是合法的JSON数组，每个元素包含：
```json
[
  {{
    "head": "实体名称",
    "relation": "关系类型（必须来自上述列表）",
    "tail": "目标实体或属性值"
  }}
]
```

## 示例
输入文本：
"Barack Obama is a politician. He was born in Hawaii. He served as the 44th President of the United States."

输出：
```json
[
  {{"head": "Barack Obama", "relation": "instance of", "tail": "politician"}},
  {{"head": "Barack Obama", "relation": "place of birth", "tail": "Hawaii"}},
  {{"head": "Barack Obama", "relation": "position held", "tail": "President of the United States"}}
]
```

## 注意事项
- 如果文本中没有找到符合上述关系类型的事实，返回空数组 []
- 不要添加任何解释性文字，只输出JSON
- 实体名称使用标准形式，避免缩写
- 如果关系类型不在列表中，跳过该三元组

现在，请根据上述规则处理用户提供的Wikipedia文本。"""
    
    def extract_triples(self, text: str, entity_name: str) -> List[Dict[str, str]]:
        """
        从文本中提取三元组
        
        Args:
            text: Wikipedia页面文本
            entity_name: 主实体名称（页面标题）
        
        Returns:
            三元组列表，每个元素包含 {"head": ..., "relation": ..., "tail": ...}
        """
        if not text or not text.strip():
            return []
        
        user_prompt = f"""Wikipedia页面标题：{entity_name}

页面文本内容：
{text}

请从上述文本中提取关于"{entity_name}"的知识三元组。只提取明确的事实，关系类型必须来自预定义列表。"""
        
        for attempt in range(self.max_retries):
            try:
                response = self._call_llm(user_prompt)
                triples = self._parse_response(response)
                # 验证和过滤三元组
                valid_triples = self._validate_triples(triples, entity_name)
                return valid_triples
            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)  # 指数退避
                    continue
                else:
                    print(f"[warning] LLM提取失败（{entity_name}）: {e}")
                    return []
        
        return []
    
    def _call_llm(self, user_prompt: str) -> str:
        """调用DeepSeek API"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # 使用可复用的API客户端（如果可用）
        if self.api_client:
            try:
                return self.api_client.chat(
                    messages=messages,
                    temperature=0.1,
                    max_retries=self.max_retries
                )
            except ValueError as e:
                # API密钥错误
                raise ValueError(f"DeepSeek API认证失败: {e}")
            except Exception as e:
                raise Exception(f"DeepSeek API调用失败: {e}")
        
        # 降级到内置实现
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": 0.1,
        }
        
        response = requests.post(
            f"{self.DEEPSEEK_API_BASE}/chat/completions",
            headers=headers,
            json=payload,
            timeout=60
        )
        
        if response.status_code == 401:
            raise ValueError(f"API密钥无效或已过期 (401 Unauthorized). 请检查密钥是否正确")
        
        response.raise_for_status()
        
        return response.json()["choices"][0]["message"]["content"]
    
    def _parse_response(self, response: str) -> List[Dict[str, str]]:
        """解析LLM响应"""
        try:
            # 尝试提取JSON
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                # 可能是其他代码块格式
                parts = response.split("```")
                for i, part in enumerate(parts):
                    if i % 2 == 1:  # 代码块内容
                        try:
                            json.loads(part.strip())
                            json_str = part.strip()
                            break
                        except:
                            continue
                else:
                    json_str = response.strip()
            else:
                json_str = response.strip()
            
            data = json.loads(json_str)
            
            # 转换为列表格式
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and "triples" in data:
                return data["triples"]
            else:
                return []
        
        except json.JSONDecodeError as e:
            print(f"[warning] JSON解析失败: {e}\n响应: {response[:200]}")
            return []
    
    def _validate_triples(self, triples: List[Dict[str, str]], entity_name: str) -> List[Dict[str, str]]:
        """
        验证和过滤三元组
        
        Args:
            triples: 原始三元组列表
            entity_name: 主实体名称
        
        Returns:
            验证后的三元组列表
        """
        valid_triples = []
        
        for triple in triples:
            # 检查必需字段
            if not all(key in triple for key in ["head", "relation", "tail"]):
                continue
            
            head = triple["head"].strip()
            relation = triple["relation"].strip()
            tail = triple["tail"].strip()
            
            # 验证关系类型是否在列表中
            if relation not in self.relation_name_to_id:
                # 尝试模糊匹配（忽略大小写）
                relation_lower = relation.lower()
                matched = False
                for rel_name in self.relation_names:
                    if rel_name.lower() == relation_lower:
                        relation = rel_name
                        matched = True
                        break
                
                if not matched:
                    continue  # 跳过不匹配的关系
            
            # 确保head是实体名称（或相关实体）
            if not head:
                head = entity_name
            
            # 确保tail不为空
            if not tail:
                continue
            
            valid_triples.append({
                "head": head,
                "relation": relation,
                "tail": tail
            })
        
        return valid_triples
    
    def get_relation_id(self, relation_name: str) -> Optional[int]:
        """获取关系ID"""
        return self.relation_name_to_id.get(relation_name)

