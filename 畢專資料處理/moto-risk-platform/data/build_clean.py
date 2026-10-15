"""
[Pipeline 步驟①] 重建 clean_moto_accidents.csv

從 raw/raw_109~113.csv 產出機車事故清洗檔。

定義 (重要): 「機車事故」= 該事故【任一當事人】是機車 (車種 C01-C05)。
  → 不是只看主要當事人(序號1)。舊定義只留序號1會漏掉約 43% 的「機車被撞」事故
    (機車常是序號2的受害方), 對「提醒騎士哪裡危險」的目標是錯的。
車種只保留 C (機車): 事故集合仍是定義2, 但每列只保留機車當事人 (丟掉碰撞對象的汽車列)。
保留當事人序號 (moto 若為序號2 代表被撞的受害方)。
注意: 這只影響 clean 檔的列, 不影響事故層級分析結果 (下游會 drop_duplicates(accident_id)
     去重成事故層級, 事故集合與座標不變)。

年度欄位差異處理:
  raw_111: 安全帽 取代 保護裝置 (不需要, 忽略)
  raw_113: 道路照明設備 取代 光線、缺 旅次目的 → 光線設為 NaN
           (113 只當 Label 年、不取特徵, 故不影響)

輸出: cleaned/clean_moto_accidents.csv
"""
import pandas as pd
import numpy as np
import os

YEARS = [109, 110, 111, 112, 113]

# 代碼 → 文字 對照 (寫死, 使腳本可獨立重跑; 抽自政府資料代碼)
CODE_MAPS = {
    '車種': {'C03': '機車-普通重型', 'C04': '機車-普通輕型',
             'C01': '機車-大型重型(550C.C.以上)', 'C02': '機車-大型重型(250-550C.C.)',
             'C05': '機車-小型輕型'},
    '天候': {'8.0': '晴', '7.0': '陰', '6.0': '雨', '1.0': '暴風',
             '3.0': '風沙', '9.0': '其他/不明', '5.0': '雪'},
    '光線': {'3.0': '夜間(或隧道)有照明', '1.0': '日間自然光線', '2.0': '晨或暮光',
             '4.0': '夜間(或隧道)無照明', '5.0': '不明'},
    '道路類別': {'5.0': '市區道路', '7.0': '專用道路', '6.0': '村里道路',
                 '8.0': '其他', '3.0': '縣道', '4.0': '鄉道'},
    '路面狀況2': {'5.0': '乾燥', '4.0': '濕潤', '2.0': '油滑', '3.0': '泥濘', '1.0': '冰雪'},
    '事故位置': {'2.0': '交岔路口附近', '1.0': '交岔路口內', '9.0': '慢車道', '3.0': '機車待轉區',
                 '11.0': '機車專用道', '8.0': '一般車道', '12.0': '機車優先道', '22.0': '其他',
                 '13.0': '路肩、路緣', '20.0': '人行道', '5.0': '交通島(含槽化線)', '18.0': '行人穿越道',
                 '4.0': '機車停等區', '10.0': '公車專用道', '17.0': '環道匝道', '19.0': '穿越道附近',
                 '16.0': '直線匝道', '15.0': '減速車道', '14.0': '加速車道'},
    '受傷程度': {'2.0': '受傷', '3.0': '未受傷', '4.0': '2-30日內死亡', '5.0': '不明', '1.0': '24小時內死亡'},
}
PAIRS = {'車種': '車種_文字', '天候': '天候_文字', '光線': '光線_文字', '道路類別': '道路類別_文字',
         '路面狀況2': '路面狀況2_文字', '事故位置': '事故位置_文字', '受傷程度': '受傷程度_文字'}

KEEP = ['發生年度', '發生月', '發生日', '發生時-Hours', '發生分', '區序', '肇事地點',
        '死亡人數', '2-30日死亡人數', '受傷人數', '當事人序號', '車種', '天候', '光線',
        '道路類別', '速限-速度限制', '道路型態', '事故位置', '路面狀況2', '事故類型及型態',
        '受傷程度', '座標-X', '座標-Y']


def is_moto(series):
    return series.astype(str).str.match(r'C0[1-5]')


def main():
    all_rows = []
    for y in YEARS:
        r = pd.read_csv(f'raw/raw_{y}.csv', encoding='utf-8-sig', low_memory=False)
        # 年度欄位對齊
        if '光線' not in r.columns:            # raw_113: 道路照明設備 取代, 設 NaN
            r['光線'] = np.nan
        for c in KEEP:
            if c not in r.columns:
                r[c] = np.nan
        # 事故分群: 當事人序號==1 為一件事故的起點
        r['grp'] = (r['當事人序號'] == 1).cumsum()
        # 定義2: 該事故任一當事人是機車
        moto_grps = set(r.loc[is_moto(r['車種']), 'grp'])
        sub = r[r['grp'].isin(moto_grps)].copy()
        sub['accident_id'] = str(y) + '-' + sub['grp'].astype(str).str.zfill(6)
        sub['當事人為機車'] = is_moto(sub['車種']).astype(int)
        # 只保留機車(車種 C)的當事人列; 事故集合仍是定義2(任一當事人是機車),
        # 故「機車被撞」的事故仍在, 只是丟掉碰撞對象(汽車等)的列。
        sub = sub[sub['當事人為機車'] == 1]
        all_rows.append(sub[KEEP + ['accident_id', '當事人為機車']])
        print(f'raw_{y}: 機車事故(定義2)={len(moto_grps)}  機車當事人列數={len(sub)}')

    df = pd.concat(all_rows, ignore_index=True)

    # 衍生欄位
    df['西元年'] = df['發生年度'].astype(int) + 1911
    df['死亡總數'] = (pd.to_numeric(df['死亡人數'], errors='coerce').fillna(0)
                      + pd.to_numeric(df['2-30日死亡人數'], errors='coerce').fillna(0))
    df['是否死亡事故'] = (df['死亡總數'] > 0).astype(int)

    # 代碼 → 文字
    for code, txt in PAIRS.items():
        df[txt] = df[code].astype(str).map(CODE_MAPS[code])

    os.makedirs('cleaned', exist_ok=True)
    df.to_csv('cleaned/clean_moto_accidents.csv', index=False, encoding='utf-8-sig')
    print(f'\n完成 → cleaned/clean_moto_accidents.csv')
    print(f'  當事人總列數: {len(df)}   不重複事故數: {df["accident_id"].nunique()}')


if __name__ == '__main__':
    main()
