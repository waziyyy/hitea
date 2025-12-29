import os, time, requests, pandas as pd
from tqdm import tqdm

API_KEY = os.getenv('DEEPSEEK_API_KEY')
if not API_KEY:
    raise SystemExit('DEEPSEEK_API_KEY not set')
BASE='data/icews_wiki'
langs=['zh','ko']

headers={'Authorization':f'Bearer {API_KEY}','Content-Type':'application/json'}
url='https://api.deepseek.com/v1/chat/completions'

def translate(text, lang):
    prompt=f"Translate the following English relation label into {'Simplified Chinese' if lang=='zh' else 'Korean'}. Output only the translated phrase, no punctuation or explanation.\nLabel: {text}"
    data={
        'model':'deepseek-chat',
        'messages':[{'role':'system','content':'You are a precise translator.'}, {'role':'user','content':prompt}],
        'temperature':0.2,
        'max_tokens':64
    }
    for attempt in range(3):
        try:
            r=requests.post(url,headers=headers,json=data,timeout=12)
            if r.status_code==429:
                time.sleep(2**attempt)
                continue
            r.raise_for_status()
            return r.json()['choices'][0]['message']['content'].strip()
        except Exception:
            if attempt==2:
                return text
            time.sleep(1)

for file in ['rel_ids_1','rel_ids_2']:
    rel=pd.read_table(f'{BASE}/{file}', header=None, names=['id','label'])
    for lang in langs:
        out=rel.copy()
        out['label']= [translate(l, lang) for l in tqdm(out['label'], desc=f'{file}-{lang}')]
        out.to_csv(f'{BASE}/{file}_{lang}_mt', sep='\t', header=False, index=False)
        print(f'written {BASE}/{file}_{lang}_mt')
