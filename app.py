import os
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="音樂推薦系統", page_icon="🎵", layout="centered")

# 修正：隱藏頂部白條 + 全部文字與表格清楚顯示（午夜紫羅蘭風）
st.markdown("""
    <style>
    /* 1. 讓頂部原本那條白色列變透明 */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }

    /* 2. 整個網站漸層背景 */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e, #16213e, #4a1c6b);
        color: #FFFFFF;
    }

    /* 3. 所有標題與一般文字強制設為白色 */
    h1, h2, h3, p, span, label, div[data-testid="stMarkdownContainer"] {
        color: #FFFFFF !important;
    }

    /* 4. 輸入框文字與底色（白底黑字最清楚） */
    div[data-baseweb="input"] input {
        color: #111111 !important;
        background-color: #FFFFFF !important;
    }

    /* 5. 按鈕樣式 */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #7b2ff7, #f107a3);
        color: #FFFFFF !important;
        border: none;
        border-radius: 20px;
        font-weight: bold;
        padding: 0.5rem 1.5rem;
    }
    div.stButton > button:first-child:hover {
        opacity: 0.9;
    }

    /* 6. st.info 提示框（改成深色半透明底 + 白字） */
    div[data-testid="stAlert"] {
        background-color: rgba(255, 255, 255, 0.12) !important;
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        color: #FFFFFF !important;
    }

    /* 7. st.table 表格（半透明深色底 + 白字 + 淡框線） */
    table {
        background-color: rgba(0, 0, 0, 0.35) !important;
        color: #FFFFFF !important;
        border-radius: 10px;
        overflow: hidden;
    }
    thead tr th {
        background-color: rgba(123, 47, 247, 0.45) !important;
        color: #FFFFFF !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.2) !important;
    }
    tbody tr td, tbody tr th {
        color: #FFFFFF !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.15) !important;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🎵 音樂推薦系統")

genre_map = {
    'pop': '流行 (pop)', 'rock': '搖滾 (rock)', 'hip-hop': '嘻哈 (hip-hop)',
    'r-n-b': '節奏藍調 (r-n-b)', 'jazz': '爵士 (jazz)', 'classical': '古典 (classical)',
    'electronic': '電子 (electronic)', 'dance': '舞曲 (dance)', 'indie': '獨立 (indie)',
    'metal': '金屬 (metal)', 'country': '鄉村 (country)', 'blues': '藍調 (blues)',
    'reggae': '雷鬼 (reggae)', 'mandopop': '華語流行 (mandopop)',
    'cantopop': '粵語流行 (cantopop)', 'k-pop': '韓流 (k-pop)', 'j-pop': '日流 (j-pop)',
}

@st.cache_data
def load_data():
    csv_path = os.path.join(os.path.dirname(__file__), 'dataset.csv')
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset=['track_name', 'artists']).reset_index(drop=True)
    features = ['danceability', 'energy', 'loudness', 'speechiness',
                'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']
    X_scaled = StandardScaler().fit_transform(df[features].fillna(0))
    return df, X_scaled

df, X_scaled = load_data()

song_input = st.text_input("輸入歌名或歌手關鍵字", placeholder="例如：Shape of You、Ed Sheeran、Jay Chou")

if st.button("推薦 5 首類似歌曲", type="primary") and song_input:
    matches = df[
        df['track_name'].str.contains(song_input, case=False, na=False) |
        df['artists'].str.contains(song_input, case=False, na=False)
    ]
    if matches.empty:
        st.warning("找不到這首歌或這位歌手，換個關鍵字試試看！")
    else:
        idx = matches.sort_values(by='popularity', ascending=False).index[0]
        target = df.loc[idx]
        genre_zh = genre_map.get(target['track_genre'], target['track_genre'])

        st.info(f"基準歌曲：**{target['track_name']}** — {target['artists']}（{genre_zh}）")

        mask = (df['popularity'] >= 50) & (df.index != idx) & (df['track_genre'] == target['track_genre'])
        cand_indices = df[mask].index
        if len(cand_indices) < 5:
            cand_indices = df[df.index != idx].index

        scores = cosine_similarity(X_scaled[idx:idx+1], X_scaled[cand_indices])[0]
        sorted_pos = scores.argsort()[::-1]

        selected_indices, selected_scores, seen_artists = [], [], set()
        for pos in sorted_pos:
            curr_idx = cand_indices[pos]
            artist = df.loc[curr_idx, 'artists']
            if artist not in seen_artists:
                seen_artists.add(artist)
                selected_indices.append(curr_idx)
                selected_scores.append(f"{scores[pos] * 100:.2f}%")
            if len(selected_indices) == 5:
                break

        result = df.iloc[selected_indices][['track_name', 'artists', 'track_genre']].copy()
        result['track_genre'] = result['track_genre'].map(lambda g: genre_map.get(g, g))
        result['相似度'] = selected_scores
        result = result.rename(columns={
            'track_name': '歌名',
            'artists': '歌手',
            'track_genre': '曲風'
        }).reset_index(drop=True)
        result.index += 1

        st.table(result)
