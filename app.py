import os
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="音樂推薦系統", page_icon="🎵", layout="centered")

# 樣式：透明頂部列 + 午夜紫羅蘭漸層 + 清楚白字與半透明表格
st.markdown("""
    <style>
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }
    .stApp {
        background: linear-gradient(135deg, #1a1a2e, #16213e, #4a1c6b);
        color: #FFFFFF;
    }
    h1, h2, h3, p, span, label, div[data-testid="stMarkdownContainer"] {
        color: #FFFFFF !important;
    }
    div[data-baseweb="input"] input {
        color: #111111 !important;
        background-color: #FFFFFF !important;
    }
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
    /* st.warning 等提示框統一深色底 + 清楚純白字 */
    div[data-testid="stAlert"],
    div[data-testid="stAlertContainer"] {
        background-color: rgba(15, 18, 35, 0.85) !important;
        border: 1px solid #9d4edd !important;
        border-radius: 12px !important;
    }
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] strong,
    div[data-testid="stAlert"] span,
    div[data-testid="stAlert"] div {
        color: #FFFFFF !important;
    }
    /* 表格樣式 */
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

# 常見華語/粵語歌手英文名 → 中文名對照表
artist_map = {
    'Jay Chou': '周杰倫', 'JJ Lin': '林俊傑', 'Mayday': '五月天',
    'Eason Chan': '陳奕迅', 'G.E.M.': '鄧紫棋', 'Eric Chou': '周興哲',
    'Jolin Tsai': '蔡依林', 'Hebe Tien': '田馥甄', 'S.H.E': 'S.H.E',
    'A-Lin': 'A-Lin', 'Jam Hsiao': '蕭敬騰', 'Yoga Lin': '林宥嘉',
    'Weibird': '韋禮安', 'Ronghao Li': '李榮浩', 'Joker Xue': '薛之謙',
    'Waa Wei': '魏如萱', 'Sodagreen': '蘇打綠', 'Crowd Lu': '盧廣仲',
    'Namewee': '黃明志', 'Leehom Wang': '王力宏', 'David Tao': '陶喆',
    'Rainie Yang': '楊丞琳', 'Cyndi Wang': '王心凌', 'Angela Zhang': '張韶涵',
    'Show Lo': '羅志祥', 'A-Mei': '張惠妹', 'Tanya Chua': '蔡健雅',
    'Wakin Chau': '周華健', 'Fish Leong': '梁靜茹', 'Stefanie Sun': '孫燕姿',
    'Elva Hsiao': '蕭亞軒', 'J.Sheon': 'J.Sheon', 'OZI': 'ØZI',
    'Accusefive': '告五人', 'EggPlantEgg': '茄子蛋', 'No Party For Cao Dong': '草東沒有派對',
    'Hins Cheung': '張敬軒', 'Joey Yung': '容祖兒', 'Miriam Yeung': '楊千嬅',
    'Leo Ku': '古巨基', 'Hacken Lee': '李克勤', 'Jacky Cheung': '張學友',
    'Andy Lau': '劉德華', 'Leslie Cheung': '張國榮', 'Faye Wong': '王菲',
    'Gary Chaw': '曹格', 'Pets Tseng': '曾沛慈', 'Cheer Chen': '陳綺貞',
}

def translate_artists(artist_str):
    """將資料集裡的英文歌手名轉成中文（支援合唱歌手用分號隔開）"""
    if pd.isna(artist_str):
        return ""
    parts = [p.strip() for p in str(artist_str).split(';')]
    translated = [artist_map.get(p, p) for p in parts]
    return '、'.join(translated)

reverse_artist_map = {zh: en for en, zh in artist_map.items()}

@st.cache_data
def load_data():
    csv_path = os.path.join(os.path.dirname(__file__), 'dataset.csv')
    df = pd.read_csv(csv_path)
    # 自訂 K-pop 熱門 50 首歌單（數值為依曲風估計之音訊特徵）
    custom_songs = pd.DataFrame([
        {'track_name': 'SWIM', 'artists': 'BTS', 'track_genre': 'k-pop', 'popularity': 98, 'danceability': 0.74, 'energy': 0.78, 'loudness': -4.8, 'speechiness': 0.06, 'acousticness': 0.08, 'instrumentalness': 0.0, 'liveness': 0.14, 'valence': 0.68, 'tempo': 118},
        {'track_name': 'Golden', 'artists': 'HUNTR/X', 'track_genre': 'k-pop', 'popularity': 96, 'danceability': 0.72, 'energy': 0.85, 'loudness': -4.2, 'speechiness': 0.07, 'acousticness': 0.05, 'instrumentalness': 0.0, 'liveness': 0.18, 'valence': 0.75, 'tempo': 126},
        {'track_name': 'APT.', 'artists': 'ROSÉ;Bruno Mars', 'track_genre': 'k-pop', 'popularity': 97, 'danceability': 0.78, 'energy': 0.82, 'loudness': -4.5, 'speechiness': 0.12, 'acousticness': 0.03, 'instrumentalness': 0.0, 'liveness': 0.22, 'valence': 0.88, 'tempo': 149},
        {'track_name': 'Body to Body', 'artists': 'BTS', 'track_genre': 'k-pop', 'popularity': 94, 'danceability': 0.80, 'energy': 0.76, 'loudness': -5.0, 'speechiness': 0.08, 'acousticness': 0.06, 'instrumentalness': 0.0, 'liveness': 0.12, 'valence': 0.70, 'tempo': 112},
        {'track_name': 'NORMAL', 'artists': 'BTS', 'track_genre': 'k-pop', 'popularity': 93, 'danceability': 0.68, 'energy': 0.65, 'loudness': -6.0, 'speechiness': 0.05, 'acousticness': 0.20, 'instrumentalness': 0.0, 'liveness': 0.11, 'valence': 0.52, 'tempo': 105},
        {'track_name': 'Hooligan', 'artists': 'BTS', 'track_genre': 'k-pop', 'popularity': 92, 'danceability': 0.76, 'energy': 0.88, 'loudness': -3.9, 'speechiness': 0.15, 'acousticness': 0.02, 'instrumentalness': 0.0, 'liveness': 0.20, 'valence': 0.64, 'tempo': 130},
        {'track_name': 'Seven', 'artists': 'Jung Kook', 'track_genre': 'k-pop', 'popularity': 95, 'danceability': 0.80, 'energy': 0.83, 'loudness': -4.1, 'speechiness': 0.04, 'acousticness': 0.31, 'instrumentalness': 0.0, 'liveness': 0.09, 'valence': 0.89, 'tempo': 125},
        {'track_name': '404 (New Era)', 'artists': 'KiiiKiii', 'track_genre': 'k-pop', 'popularity': 88, 'danceability': 0.82, 'energy': 0.80, 'loudness': -4.6, 'speechiness': 0.09, 'acousticness': 0.04, 'instrumentalness': 0.0, 'liveness': 0.13, 'valence': 0.77, 'tempo': 128},
        {'track_name': 'BAD', 'artists': 'ATEEZ', 'track_genre': 'k-pop', 'popularity': 89, 'danceability': 0.70, 'energy': 0.92, 'loudness': -3.5, 'speechiness': 0.14, 'acousticness': 0.01, 'instrumentalness': 0.0, 'liveness': 0.25, 'valence': 0.58, 'tempo': 138},
        {'track_name': 'NEON', 'artists': 'A2O LITE', 'track_genre': 'k-pop', 'popularity': 84, 'danceability': 0.79, 'energy': 0.84, 'loudness': -4.3, 'speechiness': 0.06, 'acousticness': 0.03, 'instrumentalness': 0.0, 'liveness': 0.14, 'valence': 0.71, 'tempo': 124},
        {'track_name': 'LEMONADE', 'artists': 'aespa', 'track_genre': 'k-pop', 'popularity': 91, 'danceability': 0.75, 'energy': 0.89, 'loudness': -3.8, 'speechiness': 0.11, 'acousticness': 0.02, 'instrumentalness': 0.0, 'liveness': 0.16, 'valence': 0.66, 'tempo': 132},
        {'track_name': 'BANG BANG', 'artists': 'IVE', 'track_genre': 'k-pop', 'popularity': 90, 'danceability': 0.81, 'energy': 0.86, 'loudness': -4.0, 'speechiness': 0.08, 'acousticness': 0.04, 'instrumentalness': 0.0, 'liveness': 0.15, 'valence': 0.79, 'tempo': 126},
        {'track_name': 'Rude!', 'artists': 'Hearts2Hearts', 'track_genre': 'k-pop', 'popularity': 87, 'danceability': 0.77, 'energy': 0.79, 'loudness': -4.7, 'speechiness': 0.07, 'acousticness': 0.09, 'instrumentalness': 0.0, 'liveness': 0.12, 'valence': 0.74, 'tempo': 120},
        {'track_name': 'Crescendo', 'artists': 'NMIXX', 'track_genre': 'k-pop', 'popularity': 86, 'danceability': 0.71, 'energy': 0.87, 'loudness': -3.9, 'speechiness': 0.10, 'acousticness': 0.03, 'instrumentalness': 0.0, 'liveness': 0.17, 'valence': 0.62, 'tempo': 135},
        {'track_name': 'Metronome', 'artists': 'izna', 'track_genre': 'k-pop', 'popularity': 85, 'danceability': 0.76, 'energy': 0.75, 'loudness': -5.1, 'speechiness': 0.05, 'acousticness': 0.11, 'instrumentalness': 0.0, 'liveness': 0.10, 'valence': 0.60, 'tempo': 116},
        {'track_name': 'Animal', 'artists': 'KATSEYE', 'track_genre': 'k-pop', 'popularity': 88, 'danceability': 0.83, 'energy': 0.85, 'loudness': -4.2, 'speechiness': 0.09, 'acousticness': 0.03, 'instrumentalness': 0.0, 'liveness': 0.14, 'valence': 0.73, 'tempo': 124},
        {'track_name': 'PINKY UP', 'artists': 'KATSEYE', 'track_genre': 'k-pop', 'popularity': 87, 'danceability': 0.84, 'energy': 0.81, 'loudness': -4.5, 'speechiness': 0.10, 'acousticness': 0.05, 'instrumentalness': 0.0, 'liveness': 0.12, 'valence': 0.82, 'tempo': 118},
        {'track_name': 'REDRED', 'artists': 'CORTIS', 'track_genre': 'k-pop', 'popularity': 86, 'danceability': 0.73, 'energy': 0.88, 'loudness': -3.7, 'speechiness': 0.13, 'acousticness': 0.02, 'instrumentalness': 0.0, 'liveness': 0.19, 'valence': 0.55, 'tempo': 140},
        {'track_name': 'Mention Me (From The Movie "GOAT")', 'artists': 'CORTIS', 'track_genre': 'k-pop', 'popularity': 85, 'danceability': 0.70, 'energy': 0.82, 'loudness': -4.4, 'speechiness': 0.08, 'acousticness': 0.06, 'instrumentalness': 0.0, 'liveness': 0.15, 'valence': 0.65, 'tempo': 122},
        {'track_name': 'GO!', 'artists': 'CORTIS', 'track_genre': 'k-pop', 'popularity': 87, 'danceability': 0.78, 'energy': 0.90, 'loudness': -3.6, 'speechiness': 0.12, 'acousticness': 0.01, 'instrumentalness': 0.0, 'liveness': 0.21, 'valence': 0.76, 'tempo': 136},
        {'track_name': 'Gabriela', 'artists': 'KATSEYE', 'track_genre': 'k-pop', 'popularity': 86, 'danceability': 0.79, 'energy': 0.74, 'loudness': -5.2, 'speechiness': 0.06, 'acousticness': 0.14, 'instrumentalness': 0.0, 'liveness': 0.11, 'valence': 0.70, 'tempo': 108},
        {'track_name': "Moonwalkin'", 'artists': 'LNGSHOT', 'track_genre': 'k-pop', 'popularity': 83, 'danceability': 0.85, 'energy': 0.77, 'loudness': -4.9, 'speechiness': 0.07, 'acousticness': 0.07, 'instrumentalness': 0.0, 'liveness': 0.13, 'valence': 0.78, 'tempo': 115},
        {'track_name': 'Caution', 'artists': 'NMIXX;Anderson .Paak', 'track_genre': 'k-pop', 'popularity': 85, 'danceability': 0.77, 'energy': 0.76, 'loudness': -5.0, 'speechiness': 0.09, 'acousticness': 0.10, 'instrumentalness': 0.0, 'liveness': 0.16, 'valence': 0.72, 'tempo': 110},
        {'track_name': 'Do It', 'artists': 'Stray Kids', 'track_genre': 'k-pop', 'popularity': 91, 'danceability': 0.74, 'energy': 0.93, 'loudness': -3.4, 'speechiness': 0.18, 'acousticness': 0.01, 'instrumentalness': 0.0, 'liveness': 0.24, 'valence': 0.61, 'tempo': 142},
        {'track_name': 'What You Want', 'artists': 'CORTIS', 'track_genre': 'k-pop', 'popularity': 84, 'danceability': 0.76, 'energy': 0.78, 'loudness': -4.8, 'speechiness': 0.08, 'acousticness': 0.06, 'instrumentalness': 0.0, 'liveness': 0.12, 'valence': 0.67, 'tempo': 119},
        {'track_name': 'JUMP', 'artists': 'BLACKPINK', 'track_genre': 'k-pop', 'popularity': 94, 'danceability': 0.80, 'energy': 0.91, 'loudness': -3.5, 'speechiness': 0.11, 'acousticness': 0.02, 'instrumentalness': 0.0, 'liveness': 0.22, 'valence': 0.74, 'tempo': 134},
        {'track_name': 'Adrenaline', 'artists': 'ATEEZ', 'track_genre': 'k-pop', 'popularity': 88, 'danceability': 0.72, 'energy': 0.94, 'loudness': -3.2, 'speechiness': 0.15, 'acousticness': 0.01, 'instrumentalness': 0.0, 'liveness': 0.26, 'valence': 0.60, 'tempo': 145},
        {'track_name': 'Knife', 'artists': 'ENHYPEN', 'track_genre': 'k-pop', 'popularity': 89, 'danceability': 0.73, 'energy': 0.83, 'loudness': -4.3, 'speechiness': 0.09, 'acousticness': 0.04, 'instrumentalness': 0.0, 'liveness': 0.14, 'valence': 0.48, 'tempo': 127},
        {'track_name': 'Crown', 'artists': 'EXO', 'track_genre': 'k-pop', 'popularity': 90, 'danceability': 0.71, 'energy': 0.84, 'loudness': -4.1, 'speechiness': 0.07, 'acousticness': 0.05, 'instrumentalness': 0.0, 'liveness': 0.16, 'valence': 0.63, 'tempo': 121},
        {'track_name': "It's Me", 'artists': 'ILLIT', 'track_genre': 'k-pop', 'popularity': 89, 'danceability': 0.82, 'energy': 0.78, 'loudness': -4.6, 'speechiness': 0.06, 'acousticness': 0.08, 'instrumentalness': 0.0, 'liveness': 0.11, 'valence': 0.86, 'tempo': 123},
        {'track_name': 'like JENNIE', 'artists': 'JENNIE', 'track_genre': 'k-pop', 'popularity': 93, 'danceability': 0.84, 'energy': 0.80, 'loudness': -4.4, 'speechiness': 0.14, 'acousticness': 0.03, 'instrumentalness': 0.0, 'liveness': 0.13, 'valence': 0.71, 'tempo': 126},
        {'track_name': 'NOT CUTE ANYMORE', 'artists': 'ILLIT', 'track_genre': 'k-pop', 'popularity': 88, 'danceability': 0.79, 'energy': 0.82, 'loudness': -4.3, 'speechiness': 0.08, 'acousticness': 0.05, 'instrumentalness': 0.0, 'liveness': 0.14, 'valence': 0.80, 'tempo': 129},
        {'track_name': 'CEREMONY', 'artists': 'Stray Kids', 'track_genre': 'k-pop', 'popularity': 90, 'danceability': 0.72, 'energy': 0.90, 'loudness': -3.6, 'speechiness': 0.16, 'acousticness': 0.02, 'instrumentalness': 0.0, 'liveness': 0.23, 'valence': 0.62, 'tempo': 137},
        {'track_name': 'SPAGHETTI', 'artists': 'LE SSERAFIM;j-hope', 'track_genre': 'k-pop', 'popularity': 92, 'danceability': 0.86, 'energy': 0.84, 'loudness': -4.1, 'speechiness': 0.12, 'acousticness': 0.02, 'instrumentalness': 0.0, 'liveness': 0.15, 'valence': 0.85, 'tempo': 125},
        {'track_name': 'Keychain', 'artists': 'aespa;Anderson .Paak', 'track_genre': 'k-pop', 'popularity': 89, 'danceability': 0.78, 'energy': 0.79, 'loudness': -4.7, 'speechiness': 0.09, 'acousticness': 0.07, 'instrumentalness': 0.0, 'liveness': 0.14, 'valence': 0.74, 'tempo': 114},
        {'track_name': 'HOME SWEET HOME (feat. TAEYANG & DAESUNG)', 'artists': 'G-DRAGON', 'track_genre': 'k-pop', 'popularity': 92, 'danceability': 0.69, 'energy': 0.81, 'loudness': -4.4, 'speechiness': 0.10, 'acousticness': 0.08, 'instrumentalness': 0.0, 'liveness': 0.20, 'valence': 0.59, 'tempo': 128},
        {'track_name': 'jellyous', 'artists': 'ILLIT', 'track_genre': 'k-pop', 'popularity': 87, 'danceability': 0.81, 'energy': 0.75, 'loudness': -4.9, 'speechiness': 0.05, 'acousticness': 0.12, 'instrumentalness': 0.0, 'liveness': 0.10, 'valence': 0.83, 'tempo': 117},
        {'track_name': 'Blue Valentine', 'artists': 'NMIXX', 'track_genre': 'k-pop', 'popularity': 86, 'danceability': 0.64, 'energy': 0.62, 'loudness': -6.2, 'speechiness': 0.04, 'acousticness': 0.28, 'instrumentalness': 0.0, 'liveness': 0.11, 'valence': 0.38, 'tempo': 98},
        {'track_name': 'Rich Man', 'artists': 'aespa', 'track_genre': 'k-pop', 'popularity': 90, 'danceability': 0.77, 'energy': 0.86, 'loudness': -4.0, 'speechiness': 0.11, 'acousticness': 0.02, 'instrumentalness': 0.0, 'liveness': 0.15, 'valence': 0.68, 'tempo': 130},
        {'track_name': 'EYES CLOSED', 'artists': 'JISOO;ZAYN', 'track_genre': 'k-pop', 'popularity': 91, 'danceability': 0.62, 'energy': 0.58, 'loudness': -6.5, 'speechiness': 0.04, 'acousticness': 0.34, 'instrumentalness': 0.0, 'liveness': 0.10, 'valence': 0.42, 'tempo': 94},
        {'track_name': 'REBEL HEART', 'artists': 'IVE', 'track_genre': 'k-pop', 'popularity': 92, 'danceability': 0.73, 'energy': 0.84, 'loudness': -4.2, 'speechiness': 0.06, 'acousticness': 0.05, 'instrumentalness': 0.0, 'liveness': 0.17, 'valence': 0.72, 'tempo': 124},
        {'track_name': 'In Your Fantasy', 'artists': 'ATEEZ', 'track_genre': 'k-pop', 'popularity': 87, 'danceability': 0.75, 'energy': 0.80, 'loudness': -4.6, 'speechiness': 0.08, 'acousticness': 0.06, 'instrumentalness': 0.0, 'liveness': 0.13, 'valence': 0.56, 'tempo': 116},
        {'track_name': 'Bad Desire (With or Without You)', 'artists': 'ENHYPEN', 'track_genre': 'k-pop', 'popularity': 88, 'danceability': 0.71, 'energy': 0.79, 'loudness': -4.7, 'speechiness': 0.07, 'acousticness': 0.09, 'instrumentalness': 0.0, 'liveness': 0.12, 'valence': 0.46, 'tempo': 120},
        {'track_name': "Killin' It Girl", 'artists': 'j-hope;GloRilla', 'track_genre': 'k-pop', 'popularity': 89, 'danceability': 0.82, 'energy': 0.85, 'loudness': -4.1, 'speechiness': 0.19, 'acousticness': 0.02, 'instrumentalness': 0.0, 'liveness': 0.16, 'valence': 0.73, 'tempo': 122},
        {'track_name': 'THIS IS FOR', 'artists': 'TWICE', 'track_genre': 'k-pop', 'popularity': 90, 'danceability': 0.80, 'energy': 0.83, 'loudness': -4.3, 'speechiness': 0.07, 'acousticness': 0.05, 'instrumentalness': 0.0, 'liveness': 0.14, 'valence': 0.84, 'tempo': 124},
        {'track_name': 'Internet Girl', 'artists': 'KATSEYE', 'track_genre': 'k-pop', 'popularity': 85, 'danceability': 0.81, 'energy': 0.79, 'loudness': -4.6, 'speechiness': 0.08, 'acousticness': 0.04, 'instrumentalness': 0.0, 'liveness': 0.11, 'valence': 0.77, 'tempo': 126},
        {'track_name': 'FaSHioN', 'artists': 'CORTIS', 'track_genre': 'k-pop', 'popularity': 84, 'danceability': 0.78, 'energy': 0.81, 'loudness': -4.5, 'speechiness': 0.10, 'acousticness': 0.03, 'instrumentalness': 0.0, 'liveness': 0.13, 'valence': 0.70, 'tempo': 121},
        {'track_name': 'FAMOUS', 'artists': 'ALLDAY PROJECT', 'track_genre': 'k-pop', 'popularity': 85, 'danceability': 0.77, 'energy': 0.84, 'loudness': -4.2, 'speechiness': 0.11, 'acousticness': 0.03, 'instrumentalness': 0.0, 'liveness': 0.15, 'valence': 0.75, 'tempo': 128},
        {'track_name': 'Gnarly', 'artists': 'KATSEYE', 'track_genre': 'k-pop', 'popularity': 88, 'danceability': 0.83, 'energy': 0.88, 'loudness': -3.8, 'speechiness': 0.13, 'acousticness': 0.02, 'instrumentalness': 0.0, 'liveness': 0.18, 'valence': 0.71, 'tempo': 133},
        {'track_name': 'HANDS UP', 'artists': 'MEOVV', 'track_genre': 'k-pop', 'popularity': 87, 'danceability': 0.79, 'energy': 0.87, 'loudness': -3.9, 'speechiness': 0.10, 'acousticness': 0.02, 'instrumentalness': 0.0, 'liveness': 0.19, 'valence': 0.76, 'tempo': 130},
    ])
    df = pd.concat([df, custom_songs], ignore_index=True)
    # 近幾年爆紅華語歌（2025–2026 榜單精選；特徵值為依曲風估計之近似值）
    custom_mandopop = pd.DataFrame([
        {'track_name': '幸福在歌唱', 'artists': 'A-Lin', 'track_genre': 'mandopop', 'popularity': 95, 'danceability': 0.52, 'energy': 0.58, 'loudness': -6.2, 'speechiness': 0.03, 'acousticness': 0.42, 'instrumentalness': 0.0, 'liveness': 0.14, 'valence': 0.55, 'tempo': 124},
        {'track_name': '甲乙丙丁 Strangers - 你我怎麼兩清', 'artists': '李佳薇', 'track_genre': 'mandopop', 'popularity': 94, 'danceability': 0.46, 'energy': 0.62, 'loudness': -5.8, 'speechiness': 0.03, 'acousticness': 0.35, 'instrumentalness': 0.0, 'liveness': 0.12, 'valence': 0.28, 'tempo': 130},
        {'track_name': '再見的時候', 'artists': '洪佩瑜', 'track_genre': 'mandopop', 'popularity': 92, 'danceability': 0.44, 'energy': 0.45, 'loudness': -7.4, 'speechiness': 0.03, 'acousticness': 0.60, 'instrumentalness': 0.0, 'liveness': 0.11, 'valence': 0.32, 'tempo': 78},
        {'track_name': '沒有人像我一樣', 'artists': '宇宙人', 'track_genre': 'mandopop', 'popularity': 91, 'danceability': 0.64, 'energy': 0.72, 'loudness': -5.4, 'speechiness': 0.04, 'acousticness': 0.18, 'instrumentalness': 0.0, 'liveness': 0.16, 'valence': 0.62, 'tempo': 122},
        {'track_name': '我對緣分小心翼翼', 'artists': '林俊傑', 'track_genre': 'mandopop', 'popularity': 93, 'danceability': 0.48, 'energy': 0.50, 'loudness': -6.5, 'speechiness': 0.03, 'acousticness': 0.48, 'instrumentalness': 0.0, 'liveness': 0.10, 'valence': 0.36, 'tempo': 128},
        {'track_name': '那天下雨了', 'artists': '周杰倫', 'track_genre': 'mandopop', 'popularity': 96, 'danceability': 0.54, 'energy': 0.52, 'loudness': -6.3, 'speechiness': 0.04, 'acousticness': 0.40, 'instrumentalness': 0.0, 'liveness': 0.12, 'valence': 0.35, 'tempo': 118},
        {'track_name': 'I Do', 'artists': '周杰倫', 'track_genre': 'mandopop', 'popularity': 94, 'danceability': 0.62, 'energy': 0.60, 'loudness': -5.9, 'speechiness': 0.04, 'acousticness': 0.32, 'instrumentalness': 0.0, 'liveness': 0.13, 'valence': 0.74, 'tempo': 110},
        {'track_name': '太陽之子', 'artists': '周杰倫', 'track_genre': 'mandopop', 'popularity': 90, 'danceability': 0.66, 'energy': 0.74, 'loudness': -5.2, 'speechiness': 0.06, 'acousticness': 0.15, 'instrumentalness': 0.0, 'liveness': 0.15, 'valence': 0.68, 'tempo': 126},
        {'track_name': '愛琴海', 'artists': '周杰倫', 'track_genre': 'mandopop', 'popularity': 91, 'danceability': 0.60, 'energy': 0.56, 'loudness': -6.1, 'speechiness': 0.03, 'acousticness': 0.38, 'instrumentalness': 0.0, 'liveness': 0.11, 'valence': 0.65, 'tempo': 102},
        {'track_name': '你沒等我去的舊金山', 'artists': '派偉俊、陳華', 'track_genre': 'mandopop', 'popularity': 90, 'danceability': 0.58, 'energy': 0.55, 'loudness': -6.0, 'speechiness': 0.05, 'acousticness': 0.34, 'instrumentalness': 0.0, 'liveness': 0.12, 'valence': 0.42, 'tempo': 96},
        {'track_name': '單程票', 'artists': '派偉俊', 'track_genre': 'mandopop', 'popularity': 88, 'danceability': 0.68, 'energy': 0.66, 'loudness': -5.6, 'speechiness': 0.06, 'acousticness': 0.22, 'instrumentalness': 0.0, 'liveness': 0.14, 'valence': 0.58, 'tempo': 114},
        {'track_name': '陪你到這', 'artists': '陳華', 'track_genre': 'mandopop', 'popularity': 89, 'danceability': 0.49, 'energy': 0.48, 'loudness': -6.8, 'speechiness': 0.03, 'acousticness': 0.52, 'instrumentalness': 0.0, 'liveness': 0.10, 'valence': 0.30, 'tempo': 84},
        {'track_name': '減傷', 'artists': '陳華', 'track_genre': 'mandopop', 'popularity': 87, 'danceability': 0.51, 'energy': 0.46, 'loudness': -7.0, 'speechiness': 0.03, 'acousticness': 0.55, 'instrumentalness': 0.0, 'liveness': 0.11, 'valence': 0.29, 'tempo': 88},
        {'track_name': '布拉格廣場 (JOLIN Version)', 'artists': '蔡依林', 'track_genre': 'mandopop', 'popularity': 92, 'danceability': 0.76, 'energy': 0.78, 'loudness': -4.9, 'speechiness': 0.08, 'acousticness': 0.10, 'instrumentalness': 0.0, 'liveness': 0.15, 'valence': 0.72, 'tempo': 122},
        {'track_name': '不在乎', 'artists': 'icyball 冰球樂團', 'track_genre': 'mandopop', 'popularity': 88, 'danceability': 0.74, 'energy': 0.70, 'loudness': -5.5, 'speechiness': 0.05, 'acousticness': 0.14, 'instrumentalness': 0.0, 'liveness': 0.14, 'valence': 0.66, 'tempo': 116},
        {'track_name': '你就是我無可替代', 'artists': '八三夭', 'track_genre': 'mandopop', 'popularity': 89, 'danceability': 0.62, 'energy': 0.84, 'loudness': -4.6, 'speechiness': 0.05, 'acousticness': 0.08, 'instrumentalness': 0.0, 'liveness': 0.18, 'valence': 0.70, 'tempo': 132},
        {'track_name': '沒有翅膀的人', 'artists': '八三夭', 'track_genre': 'mandopop', 'popularity': 86, 'danceability': 0.58, 'energy': 0.80, 'loudness': -4.8, 'speechiness': 0.04, 'acousticness': 0.12, 'instrumentalness': 0.0, 'liveness': 0.16, 'valence': 0.56, 'tempo': 128},
        {'track_name': 'All For You', 'artists': '周興哲', 'track_genre': 'mandopop', 'popularity': 90, 'danceability': 0.56, 'energy': 0.60, 'loudness': -6.0, 'speechiness': 0.04, 'acousticness': 0.36, 'instrumentalness': 0.0, 'liveness': 0.12, 'valence': 0.54, 'tempo': 112},
        {'track_name': '繞路', 'artists': 'A-Lin', 'track_genre': 'mandopop', 'popularity': 88, 'danceability': 0.45, 'energy': 0.54, 'loudness': -6.4, 'speechiness': 0.03, 'acousticness': 0.44, 'instrumentalness': 0.0, 'liveness': 0.11, 'valence': 0.34, 'tempo': 92},
        {'track_name': '最痛的遺憾', 'artists': '丁噹', 'track_genre': 'mandopop', 'popularity': 87, 'danceability': 0.44, 'energy': 0.58, 'loudness': -6.1, 'speechiness': 0.03, 'acousticness': 0.40, 'instrumentalness': 0.0, 'liveness': 0.13, 'valence': 0.26, 'tempo': 126},
        {'track_name': '反鎖', 'artists': '韋禮安', 'track_genre': 'mandopop', 'popularity': 86, 'danceability': 0.55, 'energy': 0.52, 'loudness': -6.3, 'speechiness': 0.04, 'acousticness': 0.38, 'instrumentalness': 0.0, 'liveness': 0.12, 'valence': 0.40, 'tempo': 104},
        {'track_name': '我以為我們會結婚', 'artists': 'DIOR 大穎、郭家瑋', 'track_genre': 'mandopop', 'popularity': 91, 'danceability': 0.47, 'energy': 0.44, 'loudness': -7.2, 'speechiness': 0.03, 'acousticness': 0.58, 'instrumentalness': 0.0, 'liveness': 0.10, 'valence': 0.25, 'tempo': 80},
        {'track_name': '海嶼你', 'artists': '馬也Crabbit', 'track_genre': 'mandopop', 'popularity': 90, 'danceability': 0.52, 'energy': 0.48, 'loudness': -6.7, 'speechiness': 0.03, 'acousticness': 0.50, 'instrumentalness': 0.0, 'liveness': 0.11, 'valence': 0.38, 'tempo': 94},
        {'track_name': '玻璃', 'artists': 'Gareth.T', 'track_genre': 'mandopop', 'popularity': 89, 'danceability': 0.65, 'energy': 0.54, 'loudness': -6.2, 'speechiness': 0.05, 'acousticness': 0.28, 'instrumentalness': 0.0, 'liveness': 0.12, 'valence': 0.48, 'tempo': 106},
        {'track_name': '今天的我', 'artists': '滅火器', 'track_genre': 'mandopop', 'popularity': 87, 'danceability': 0.56, 'energy': 0.86, 'loudness': -4.5, 'speechiness': 0.05, 'acousticness': 0.06, 'instrumentalness': 0.0, 'liveness': 0.20, 'valence': 0.72, 'tempo': 136},
    ])
    df = pd.concat([df, custom_mandopop], ignore_index=True)
    df = df.drop_duplicates(subset=['track_name', 'artists']).reset_index(drop=True)
    features = ['danceability', 'energy', 'loudness', 'speechiness',
                'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']
    X_scaled = StandardScaler().fit_transform(df[features].fillna(0))
    return df, X_scaled

df, X_scaled = load_data()
df['artists_zh'] = df['artists'].apply(translate_artists)

song_input = st.text_input("輸入歌名或歌手關鍵字", placeholder="例如：Shape of You、周杰倫、林俊傑")

if st.button("推薦 5 首類似歌曲", type="primary") and song_input:
    search_key = reverse_artist_map.get(song_input.strip(), song_input.strip())
    matches = df[
        df['track_name'].str.contains(song_input, case=False, na=False) |
        df['artists'].str.contains(search_key, case=False, na=False) |
        df['artists_zh'].str.contains(song_input, case=False, na=False)
    ]
    if matches.empty:
        st.warning("找不到這首歌或這位歌手，換個關鍵字試試看！")
    else:
        idx = matches.sort_values(by='popularity', ascending=False).index[0]
        target = df.loc[idx]
        genre_zh = genre_map.get(target['track_genre'], target['track_genre'])

        # 參考歌曲：深色底 + 粉紫左邊框 + 清楚純白字
        st.markdown(f"""
            <div style="
                background-color: rgba(15, 18, 35, 0.85);
                border-left: 5px solid #f107a3;
                padding: 14px 18px;
                border-radius: 10px;
                margin: 12px 0 18px 0;
                color: #FFFFFF;
                font-size: 16px;
            ">
                <span style="color: #c77dff; font-weight: bold;">參考歌曲：</span>
                <strong style="color: #FFFFFF;">{target['track_name']}</strong>
                <span style="color: #E0E0E0;"> — {target['artists_zh']}（{genre_zh}）</span>
            </div>
        """, unsafe_allow_html=True)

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

        result = df.iloc[selected_indices][['track_name', 'artists_zh', 'track_genre']].copy()
        result['track_genre'] = result['track_genre'].map(lambda g: genre_map.get(g, g))
        result['相似度'] = selected_scores
        result = result.rename(columns={
            'track_name': '歌名',
            'artists_zh': '歌手',
            'track_genre': '曲風'
        }).reset_index(drop=True)
        result.index += 1

        st.table(result)
else:
    # 還沒搜尋時顯示三張玻璃感資訊卡
    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    card_style = (
        "background: rgba(255, 255, 255, 0.08);"
        "border: 1px solid rgba(255, 255, 255, 0.16);"
        "border-radius: 14px;"
        "padding: 18px 12px;"
        "text-align: center;"
    )
    with c1:
        st.markdown(f"<div style='{card_style}'><div style='font-size: 24px; font-weight: bold; color: #f107a3;'>{len(df):,}</div><div style='font-size: 13px; color: #d8c8f0; margin-top: 4px;'>首收錄歌曲</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div style='{card_style}'><div style='font-size: 24px; font-weight: bold; color: #c77dff;'>{df['track_genre'].nunique()} 種</div><div style='font-size: 13px; color: #d8c8f0; margin-top: 4px;'>音樂曲風</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div style='{card_style}'><div style='font-size: 24px; font-weight: bold; color: #72efdd;'>相似度</div><div style='font-size: 13px; color: #d8c8f0; margin-top: 4px;'>即時比對計算</div></div>", unsafe_allow_html=True)
