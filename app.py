import os
import tempfile
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import librosa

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
    .stTextInput input {
        background-color: rgba(255, 255, 255, 0.85) !important;
        color: #000000 !important;
        border: 1px solid rgba(255, 255, 255, 0.3) !important;
        border-radius: 12px !important;
        padding: 12px 16px !important;
    }
    .stTextInput input::placeholder {
        color: rgba(0, 0, 0, 0.5) !important;
    }
    .stTextInput input:focus {
        border-color: #c084fc !important;
        box-shadow: 0 0 0 2px rgba(192, 132, 252, 0.35) !important;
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
    custom_path = os.path.join(os.path.dirname(__file__), 'custom_songs.csv')
    if os.path.exists(custom_path):
        df = pd.concat([df, pd.read_csv(custom_path)], ignore_index=True)
    df = df.drop_duplicates(subset=['track_name', 'artists']).reset_index(drop=True)
    features = ['danceability', 'energy', 'loudness', 'speechiness',
                'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']
    X_scaled = StandardScaler().fit_transform(df[features].fillna(0))
    return df, X_scaled

@st.cache_resource
def load_whisper_model():
    from faster_whisper import WhisperModel
    # 使用最小、最快的 tiny 模型，CPU int8 模式節省記憶體
    return WhisperModel("tiny", device="cpu", compute_type="int8")

df, X_scaled = load_data()
df['artists_zh'] = df['artists'].apply(translate_artists)

with st.expander("🎧 進階功能：上傳音檔自動辨別語言、曲風並推薦"):
    uploaded_file = st.file_uploader("上傳 .mp3 或 .wav 音檔（建議 10~30 秒含人聲片段）", type=["mp3", "wav"])
    if uploaded_file is not None:
        st.audio(uploaded_file)
        if st.button("開始分析音檔曲風"):
            with st.spinner("正在辨識語言與解析 9 項音訊特徵..."):
                # --- 步驟 1：使用 faster-whisper tiny 聽音辨識語言 ---
                lang_to_genre = {
                    'ja': ['j-pop'],
                    'ko': ['k-pop'],
                    'zh': ['mandopop', 'cantopop'],
                }
                lang_names = {
                    'ja': '日文 (j-pop)',
                    'ko': '韓文 (k-pop)',
                    'zh': '中文 (mandopop / cantopop)',
                    'en': '英文',
                }
                detected_lang = None
                detected_lang_name = "未鎖定（依純音訊特徵比對）"
                tmp_path = None
                try:
                    whisper_model = load_whisper_model()
                    ext = os.path.splitext(uploaded_file.name)[1] or ".mp3"
                    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                        uploaded_file.seek(0)
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    # 關掉 vad_filter，避免音樂伴奏把人聲濾掉
                    _, info = whisper_model.transcribe(
                        tmp_path,
                        beam_size=1,
                        vad_filter=False,
                        condition_on_previous_text=False
                    )
                    prob_pct = info.language_probability * 100
                    if info.language in lang_to_genre and info.language_probability >= 0.25:
                        detected_lang = lang_to_genre[info.language]
                        detected_lang_name = f"{lang_names[info.language]}（信心度 {prob_pct:.0f}%）"
                    else:
                        detected_lang_name = f"偵測為 {info.language}（信心度 {prob_pct:.0f}%，採全主流曲風比對）"
                except Exception as e:
                    st.error(f"語音辨識錯誤：{e}")
                    detected_lang = None
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)

                # --- 步驟 2：讀取音檔並抽出 9 項音訊特徵（對齊 dataset.csv）---
                uploaded_file.seek(0)
                try:
                    y, sr = librosa.load(uploaded_file, offset=20, duration=30)
                except Exception:
                    uploaded_file.seek(0)
                    y, sr = librosa.load(uploaded_file, duration=30)

                # 1) Tempo (BPM)
                onset_env = librosa.onset.onset_strength(y=y, sr=sr)
                tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
                tempo = float(np.atleast_1d(tempo)[0])

                # 2) Energy (能量感)
                rms = librosa.feature.rms(y=y)[0]
                energy = float(np.clip(np.mean(rms) * 4.0, 0, 1))

                # 3) Loudness (響度 dB)
                loudness = float(np.clip(librosa.amplitude_to_db(rms, ref=1.0).mean() + 10, -40, 0))

                # 4) Acousticness (原聲度：過零率與頻譜重心越低越偏向原聲樂器)
                zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
                centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
                centroid_norm = np.clip(centroid / (sr / 2), 0, 1)
                acousticness = float(np.clip(1.0 - (zcr * 5.0 + centroid_norm * 1.2), 0, 1))

                # 5) Danceability (舞曲感：節拍明顯度 + BPM 落在 95~135 區間加分)
                beat_regularity = np.clip(np.std(onset_env) / (np.mean(onset_env) + 1e-6), 0, 2) / 2.0
                bpm_score = 1.0 - min(abs(tempo - 118) / 80.0, 1.0)
                danceability = float(np.clip(0.55 * beat_regularity + 0.45 * bpm_score, 0, 1))

                # 6) Speechiness (語音感：過零率偏高且動態起伏大)
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
                speechiness = float(np.clip(zcr * 3.0 + np.std(mfcc[1]) / 300.0, 0, 1))

                # 7) Instrumentalness (器樂度：看諧波/打擊樂能量比例估算)
                y_harm, y_perc = librosa.effects.hpss(y)
                harm_ratio = float(np.mean(np.abs(y_harm)) / (np.mean(np.abs(y_harm)) + np.mean(np.abs(y_perc)) + 1e-6))
                instrumentalness = float(np.clip((harm_ratio - 0.55) * 1.5, 0, 1))

                # 8) Liveness (現場感：頻譜平坦度越高代表背景殘響/群眾底噪越明顯)
                flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
                liveness = float(np.clip(flatness * 8.0, 0, 1))

                # 9) Valence (情緒正負向：頻譜越明亮、節奏越快越偏正向)
                chroma = librosa.feature.chroma_stft(y=y, sr=sr)
                valence = float(np.clip(0.5 * centroid_norm + 0.3 * bpm_score + 0.2 * np.std(np.mean(chroma, axis=1)), 0, 1))

                # --- 步驟 3：篩選對應語言或主流曲風曲庫，計算餘弦相似度 ---
                audio_feats = [
                    'danceability', 'energy', 'loudness', 'speechiness',
                    'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
                ]
                main_genres = [
                    'pop', 'rock', 'hip-hop', 'r-n-b', 'electronic', 'dance',
                    'indie', 'jazz', 'classical', 'metal', 'country',
                    'mandopop', 'cantopop', 'k-pop', 'j-pop'
                ]
                if detected_lang:
                    sub_df = df[df['track_genre'].isin(detected_lang)].reset_index(drop=True)
                else:
                    sub_df = df[(df['track_genre'].isin(main_genres)) & (df['popularity'] >= 40)].reset_index(drop=True)
                if len(sub_df) < 10:
                    sub_df = df.copy().reset_index(drop=True)

                scaler_audio = StandardScaler()
                X_audio = scaler_audio.fit_transform(sub_df[audio_feats].fillna(0))
                user_vec = scaler_audio.transform([[
                    danceability, energy, loudness, speechiness,
                    acousticness, instrumentalness, liveness, valence, tempo
                ]])

                sim_scores = cosine_similarity(user_vec, X_audio)[0]
                top_idx = sim_scores.argsort()[::-1][:60]

                # 統計前 60 首的 Top 3 曲風比例
                top_genres = sub_df.iloc[top_idx]['track_genre'].value_counts()
                top3 = top_genres.head(3)
                pred_genre = top3.index[0]
                pred_genre_zh = genre_map.get(pred_genre, pred_genre)

                top3_text = " ｜ ".join([
                    f"{genre_map.get(g, g)} ({cnt/len(top_idx)*100:.0f}%)"
                    for g, cnt in top3.items()
                ])

                st.markdown(f"""
                    <div style="
                        background-color: rgba(15, 18, 35, 0.85);
                        border-left: 5px solid #72efdd;
                        padding: 14px 18px;
                        border-radius: 10px;
                        margin: 12px 0;
                        color: #FFFFFF;
                    ">
                        <div style="font-size: 18px; font-weight: bold;">
                            🎯 最可能曲風：<span style="color: #72efdd;">{pred_genre_zh}</span>
                        </div>
                        <div style="font-size: 13px; color: #ffd166; margin-top: 6px;">
                            🌐 AI 語音偵測：{detected_lang_name}
                        </div>
                        <div style="font-size: 13px; color: #f3e8ff; margin-top: 4px;">
                            📊 前三名機率：{top3_text}
                        </div>
                        <div style="font-size: 12px; color: #b8a8d8; margin-top: 8px; line-height: 1.6;">
                            BPM：{tempo:.1f} ｜ 舞曲感：{danceability:.2f} ｜ 能量：{energy:.2f} ｜ 響度：{loudness:.1f} dB<br>
                            語音感：{speechiness:.2f} ｜ 原聲度：{acousticness:.2f} ｜ 器樂度：{instrumentalness:.2f} ｜ 現場感：{liveness:.2f} ｜ 情緒：{valence:.2f}
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                # 列出最像的 5 首歌
                rec_idx, rec_scores, seen = [], [], set()
                for idx_i in top_idx:
                    artist = sub_df.loc[idx_i, 'artists']
                    if artist not in seen:
                        seen.add(artist)
                        rec_idx.append(idx_i)
                        rec_scores.append(f"{sim_scores[idx_i] * 100:.2f}%")
                    if len(rec_idx) == 5:
                        break

                audio_res = sub_df.iloc[rec_idx][['track_name', 'artists_zh', 'track_genre']].copy()
                audio_res['track_genre'] = audio_res['track_genre'].map(lambda g: genre_map.get(g, g))
                audio_res['相似度'] = rec_scores
                audio_res = audio_res.rename(columns={
                    'track_name': '歌名', 'artists_zh': '歌手', 'track_genre': '曲風'
                }).reset_index(drop=True)
                audio_res.index += 1
                st.table(audio_res)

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
    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    # 左邊放熱門歌曲（占 3 份寬），右邊放小小的支援熱門曲風（占 1 份寬）
    main_col, side_col = st.columns([3, 1], gap="medium")

    with main_col:
        st.markdown("<div style='margin-bottom: 10px; font-size: 15px; font-weight: bold; color: #e0d4f7;'>🔥 不知道搜什麼？試試這些熱門歌曲</div>", unsafe_allow_html=True)
        top_songs = df.sort_values(by='popularity', ascending=False).drop_duplicates(subset=['artists_zh']).head(8)
        col_l, col_r = st.columns(2)
        song_card_style = (
            "background: rgba(15, 18, 35, 0.55);"
            "border: 1px solid rgba(255, 255, 255, 0.12);"
            "border-left: 3px solid #c77dff;"
            "border-radius: 10px;"
            "padding: 10px 12px;"
            "margin-bottom: 10px;"
        )
        for i, (_, row) in enumerate(top_songs.iterrows()):
            g_name = genre_map.get(row['track_genre'], row['track_genre'])
            html = (
                f"<div style='{song_card_style}'>"
                f"<div style='font-size: 14px; font-weight: bold; color: #FFFFFF;'>{row['track_name']}</div>"
                f"<div style='font-size: 11px; color: #cfc2e8; margin-top: 2px;'>{row['artists_zh']} · {g_name}</div>"
                f"</div>"
            )
            if i % 2 == 0:
                col_l.markdown(html, unsafe_allow_html=True)
            else:
                col_r.markdown(html, unsafe_allow_html=True)

    with side_col:
        st.markdown("<div style='margin-bottom: 10px; font-size: 13px; font-weight: bold; color: #e0d4f7;'>🎧 支援熱門曲風</div>", unsafe_allow_html=True)
        tag_genres = ['mandopop', 'k-pop', 'j-pop', 'pop', 'hip-hop', 'r-n-b', 'rock', 'indie']
        tags_html = "".join([
            f"<span style='display:inline-block; background:rgba(199,125,255,0.16); border:1px solid rgba(199,125,255,0.35); color:#f3e8ff; border-radius:16px; padding:3px 9px; margin:3px 4px 3px 0; font-size:11px;'>{genre_map.get(g, g)}</span>"
            for g in tag_genres
        ])
        st.markdown(f"<div style='background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.1); border-radius:12px; padding:10px;'>{tags_html}</div>", unsafe_allow_html=True)

    # 底部小說明
    st.markdown("""
        <div style='margin-top: 20px; padding: 12px 16px; background: rgba(255,255,255,0.04); border-radius: 10px; font-size: 12px; color: #b8a8d8; text-align: center;'>
             推薦原理：依據舞曲感、能量、響度、語音感、原聲度、節奏速度 等特徵，即時計算相似度。
        </div>
    """, unsafe_allow_html=True)
