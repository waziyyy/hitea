import os, json, re, time
import pandas as pd
import requests
from tqdm import tqdm

API_KEY = os.getenv('DEEPSEEK_API_KEY')
if not API_KEY:
    raise SystemExit('DEEPSEEK_API_KEY not set')

BASE = 'data/icews_wiki'
LANGS = ['zh','ko']

ent2 = pd.read_table(f'{BASE}/ent_ids_2', header=None, names=['id','en'])
zh = pd.read_table(f'{BASE}/ent_ids_2_zh', header=None, names=['id','name'])
ko = pd.read_table(f'{BASE}/ent_ids_2_ko', header=None, names=['id','name'])
zh = zh.set_index('id')
ko = ko.set_index('id')

ref = pd.read_table(f'{BASE}/ref_pairs', header=None, names=['kg1','kg2']).dropna(subset=['kg2'])
kg2_ids = ref['kg2'].astype(int).unique()

# Build English titles (strip url, keep last segment)
def title_from_en(s: str):
    if isinstance(s,float):
        return ''
    if 'wikipedia.org/wiki/' in s:
        s = s.split('/wiki/')[-1]
    s = s.replace('_',' ')
    # drop anchor
    s = s.split('#')[0]
    return s

en_map = ent2.set_index('id')['en']

missing = {}
for lang, df in [('zh', zh), ('ko', ko)]:
    series = df.loc[kg2_ids]['name']
    mask = series.str.startswith('http')
    miss_ids = series[mask].index.tolist()
    missing[lang] = miss_ids

print('Missing counts (ref set):', {k: len(v) for k,v in missing.items()})

headers = {
    'Authorization': f'Bearer {API_KEY}',
    'Content-Type': 'application/json'
}
url = 'https://api.deepseek.com/v1/chat/completions'

cache = {}

out = {lang: df['name'].copy() for lang, df in [('zh', zh), ('ko', ko)]}

# simple cache to avoid duplicate titles
for lang in LANGS:
    for eid in tqdm(missing[lang], desc=f'translating {lang}'):
        en_name = en_map.get(eid, '')
        title = title_from_en(en_name)
        if not title:
            continue
        key = (lang, title)
        if key in cache:
            translated = cache[key]
        else:
            prompt = f"Translate the following English Wikipedia title into {'Simplified Chinese' if lang=='zh' else 'Korean'} entity name. Output only the name, no explanations.\nTitle: {title}"
            data = {
                'model': 'deepseek-chat',
                'messages': [
                    {'role':'system','content':'You are a precise translator.'},
                    {'role':'user','content': prompt}
                ],
                'temperature': 0.2,
                'max_tokens': 64
            }
            for attempt in range(3):
                try:
                    resp = requests.post(url, headers=headers, json=data, timeout=20)
                    if resp.status_code == 429:
                        time.sleep(2**attempt)
                        continue
                    resp.raise_for_status()
                    js = resp.json()
                    translated = js['choices'][0]['message']['content'].strip()
                    cache[key] = translated
                    break
                except Exception as e:
                    if attempt==2:
                        translated = en_name
            time.sleep(0.15)
        out[lang].loc[eid] = translated

# write new files
for lang in LANGS:
    out[lang].loc[:] = out[lang].loc[:].fillna(ent2.set_index('id')['en'])
    out_path = f'{BASE}/ent_ids_2_{lang}_mt'
    out[lang].reset_index().to_csv(out_path, sep='\t', header=False, index=False)
    print(f'written {out_path}, lines {len(out[lang])}')
