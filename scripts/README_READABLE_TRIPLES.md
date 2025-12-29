# 明文三元组输出功能

## 功能说明

代码现在会在生成ICEWS_WIKI格式三元组的同时，生成一个明文（human-readable）的JSON文件，方便直接评估实体质量。

## 输出文件

运行后会生成以下文件：
- `triples_2_{output_tag}`: ICEWS_WIKI格式的三元组（数字ID格式）
- `triples_2_{output_tag}_readable.json`: 明文三元组（JSON格式，包含实体名称和关系名称）

## JSON格式说明

明文三元组文件格式如下：

```json
[
  {
    "head": "Barack Obama",
    "relation": "occupation",
    "tail": "politician",
    "head_id": 26878,
    "relation_id": 272,
    "tail_id": 26879,
    "time_start": 324,
    "time_end": 324,
    "source_entity": "Barack Obama"
  },
  {
    "head": "Barack Obama",
    "relation": "country of citizenship",
    "tail": "United States",
    "head_id": 26878,
    "relation_id": 277,
    "tail_id": 26880,
    "time_start": 324,
    "time_end": 324,
    "source_entity": "Barack Obama",
    "note": "copied from original entity"
  }
]
```

### 字段说明

- `head`: 头实体名称（明文）
- `relation`: 关系名称（明文）
- `tail`: 尾实体名称（明文）
- `head_id`: 头实体ID（数字）
- `relation_id`: 关系ID（数字）
- `tail_id`: 尾实体ID（数字）
- `time_start`: 开始时间戳
- `time_end`: 结束时间戳
- `source_entity`: 这个三元组来自哪个干扰项实体
- `note`: 可选的注释（如"copied from original entity"或"generated from wiki links (fallback)"）

## 使用方法

### 查看明文三元组

```bash
# 直接查看JSON文件
cat data/icews_wiki/triples_2_distract_llm_test_readable.json | jq .

# 或者使用Python查看
python3 -c "
import json
with open('data/icews_wiki/triples_2_distract_llm_test_readable.json') as f:
    data = json.load(f)
    print(f'总三元组数: {len(data)}')
    for i, triple in enumerate(data[:5]):  # 显示前5个
        print(f'\n{i+1}. {triple[\"head\"]} --[{triple[\"relation\"]}]--> {triple[\"tail\"]}')
        print(f'   来源: {triple[\"source_entity\"]}')
"
```

### 评估质量

```python
import json

# 加载明文三元组
with open('data/icews_wiki/triples_2_distract_llm_test_readable.json') as f:
    triples = json.load(f)

# 按来源实体分组
from collections import defaultdict
by_source = defaultdict(list)
for triple in triples:
    by_source[triple['source_entity']].append(triple)

# 查看每个干扰项提取的三元组
for entity, entity_triples in list(by_source.items())[:5]:
    print(f"\n{entity}:")
    for t in entity_triples:
        print(f"  {t['head']} --[{t['relation']}]--> {t['tail']}")

# 统计关系类型分布
from collections import Counter
relations = [t['relation'] for t in triples]
print(f"\n关系类型分布（前10）:")
for rel, count in Counter(relations).most_common(10):
    print(f"  {rel}: {count}")
```

## 示例输出

运行测试后，可以看到类似的输出：

```
[done] 生成干扰实体 38 条，写入 data/icews_wiki/ent_ids_2_distract_llm_test
[done] 生成干扰三元组 34 条，写入 data/icews_wiki/triples_2_distract_llm_test
[done] 明文三元组 34 条，写入 data/icews_wiki/triples_2_distract_llm_test_readable.json（用于质量评估）
[done] 关系文件 data/icews_wiki/relation2id_distract_llm_test.txt / data/icews_wiki/rel_ids_2_distract_llm_test
```

现在您可以使用 `triples_2_{output_tag}_readable.json` 文件来直观地评估提取的三元组质量！




