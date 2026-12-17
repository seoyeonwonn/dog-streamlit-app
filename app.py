import io
import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ==========================================
# 1. 페이지 기본 설정 & 파스텔 톤 UI 스타일
# ==========================================
st.set_page_config(
    page_title="멍멍 유치원 - AI 강아지 분류기",
    page_icon="🐶",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Gaegu:wght@400;700&family=Noto+Sans+KR:wght@400;500;700&display=swap');

    .stApp {
        background-color: #FAF9F6;
        font-family: 'Noto Sans KR', sans-serif;
    }

    h1, h2, h3 {
        font-family: 'Gaegu', 'Noto Sans KR', sans-serif !important;
        color: #3A4A5E;
    }

    .hero-banner {
        background: linear-gradient(135deg, #E3F2FD 0%, #FFF0F5 55%, #E8F5E9 100%);
        border: 2px solid #D6E6F2;
        border-radius: 20px;
        padding: 24px 28px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
    }

    .result-card {
        background-color: #EAF6FF;
        border: 2px solid #BFE0F7;
        border-radius: 18px;
        padding: 22px;
        margin-top: 10px;
        box-shadow: 0 4px 10px rgba(100, 160, 220, 0.08);
    }

    .info-card {
        background-color: #FFFFFF;
        border: 1px solid #EAE6DF;
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 12px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.03);
    }

    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        background-color: #FCE4EC;
        color: #AD1457;
        margin-right: 6px;
        margin-bottom: 6px;
    }

    .badge-blue {
        background-color: #E3F2FD;
        color: #1565C0;
    }

    .badge-green {
        background-color: #E8F5E9;
        color: #2E7D32;
    }

    .prob-bar-wrap {
        background-color: #EEF2F6;
        border-radius: 10px;
        height: 18px;
        width: 100%;
        overflow: hidden;
        margin: 6px 0 12px 0;
    }

    .prob-bar-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 0.4s ease;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. 상수 & 모델 관련 설정
# ==========================================
DEFAULT_MODEL_PATHS = ["Dog_model.pkcls", "model.pkcls"]
FEATURE_COUNT = 16
DEFAULT_FEATURE_NAMES = [f"n{i}" for i in range(FEATURE_COUNT)]

# 클래스 번호/이름별 강아지 안내 문구 (원하는 품종명으로 자유롭게 수정 가능)
DEFAULT_CLASS_GUIDE = {
    0: {"emoji": "🐕", "name": "클래스 0", "desc": "모델이 0번 그룹으로 분류했어요."},
    1: {"emoji": "🐩", "name": "클래스 1", "desc": "모델이 1번 그룹으로 분류했어요."},
    2: {"emoji": "🐶", "name": "클래스 2", "desc": "모델이 2번 그룹으로 분류했어요."},
    3: {"emoji": "🐾", "name": "클래스 3", "desc": "모델이 3번 그룹으로 분류했어요."},
    4: {"emoji": "🦴", "name": "클래스 4", "desc": "모델이 4번 그룹으로 분류했어요."},
    5: {"emoji": "🎀", "name": "클래스 5", "desc": "모델이 5번 그룹으로 분류했어요."},
    6: {"emoji": "🌈", "name": "클래스 6", "desc": "모델이 6번 그룹으로 분류했어요."},
    7: {"emoji": "💛", "name": "클래스 7", "desc": "모델이 7번 그룹으로 분류했어요."},
    8: {"emoji": "🍀", "name": "클래스 8", "desc": "모델이 8번 그룹으로 분류했어요."},
    9: {"emoji": "⭐", "name": "클래스 9", "desc": "모델이 9번 그룹으로 분류했어요."},
}

# 세션 상태 초기화 (예측 히스토리 & 랜덤 예시값)
if "history" not in st.session_state:
    st.session_state.history = []

if "preset_values" not in st.session_state:
    st.session_state.preset_values = [0.0] * FEATURE_COUNT


# ==========================================
# 3. 모델 로드 및 예측 함수
# ==========================================
@st.cache_resource
def load_orange_or_sklearn_model(model_source):
    """Orange3 .pkcls 모델 또는 scikit-learn 모델에서 예측기와 메타정보를 추출합니다."""
    if isinstance(model_source, (str, Path)):
        with open(model_source, "rb") as f:
            raw_obj = pickle.load(f)
    else:
        raw_obj = pickle.load(model_source)

    skl_model = raw_obj.skl_model if hasattr(raw_obj, "skl_model") and raw_obj.skl_model is not None else raw_obj

    # 도메인 정보(변수명, 클래스명) 추출 시도
    feature_names = None
    class_names = None
    if hasattr(raw_obj, "domain") and raw_obj.domain is not None:
        try:
            if raw_obj.domain.attributes:
                feature_names = [attr.name for attr in raw_obj.domain.attributes]
            if raw_obj.domain.class_var and hasattr(raw_obj.domain.class_var, "values"):
                class_names = list(raw_obj.domain.class_var.values)
        except Exception:
            pass

    n_features = getattr(skl_model, "n_features_in_", FEATURE_COUNT)
    if not feature_names or len(feature_names) != n_features:
        feature_names = [f"n{i}" for i in range(n_features)]

    raw_classes = getattr(skl_model, "classes_", list(range(len(DEFAULT_CLASS_GUIDE))))
    if not class_names or len(class_names) != len(raw_classes):
        class_names = [str(c) for c in raw_classes]

    return {
        "model": skl_model,
        "feature_names": feature_names,
        "class_names": class_names,
        "raw_classes": list(raw_classes),
        "n_features": n_features,
    }


def predict_array(bundle, X: np.ndarray):
    model = bundle["model"]
    class_names = bundle["class_names"]
    preds = model.predict(X)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
    else:
        # 확률 지원이 없는 경우 one-hot 형태로 처리
        probs = np.zeros((len(X), len(class_names)))
        for idx, p in enumerate(preds):
            if p in bundle["raw_classes"]:
                probs[idx, bundle["raw_classes"].index(p)] = 1.0

    pred_labels = []
    for p in preds:
        if p in bundle["raw_classes"]:
            pred_labels.append(class_names[bundle["raw_classes"].index(p)])
        else:
            pred_labels.append(str(p))

    return pred_labels, probs


def extract_image_features_16(image: Image.Image) -> np.ndarray:
    """
    업로드한 강아지 이미지를 16개 수치 특성으로 요약합니다.
    (주의: Orange3의 Image Embedding과 동일한 벡터를 쓰려면 CSV 또는 임베딩 벡터 입력 탭을 사용하세요.)
    """
    img = ImageOps.exif_transpose(image).convert("RGB").resize((64, 64))
    arr = np.asarray(img, dtype=np.float32) / 255.0

    # RGB 채널별 평균/표준편차/중앙값/25%/75% 분위수 등으로 16개 특성 구성
    feats = [
        arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean(),
        arr[:, :, 0].std(), arr[:, :, 1].std(), arr[:, :, 2].std(),
        np.median(arr[:, :, 0]), np.median(arr[:, :, 1]), np.median(arr[:, :, 2]),
        np.percentile(arr[:, :, 0], 25), np.percentile(arr[:, :, 1], 25), np.percentile(arr[:, :, 2], 25),
        np.percentile(arr[:, :, 0], 75), np.percentile(arr[:, :, 1], 75), np.percentile(arr[:, :, 2], 75),
        arr.mean(),
    ]
    return np.array(feats, dtype=np.float32)


def render_top_k_bars(class_names, prob_row, custom_labels, top_k=5):
    order = np.argsort(prob_row)[::-1][:top_k]
    colors = ["#42A5F5", "#66BB6A", "#FFA726", "#AB47BC", "#26C6DA"]

    for rank, idx in enumerate(order):
        label = custom_labels.get(idx, class_names[idx])
        pct = float(prob_row[idx]) * 100
        color = colors[rank % len(colors)]
        st.markdown(
            f"""
            <div style="margin-bottom: 4px; font-weight: 500;">
                {rank + 1}위 · {label} <span style="float: right; color: #546E7A;">{pct:.2f}%</span>
            </div>
            <div class="prob-bar-wrap">
                <div class="prob-bar-fill" style="width: {min(max(pct, 1), 100):.1f}%; background-color: {color};"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def add_history_entry(mode: str, label: str, confidence: float, memo: str = ""):
    st.session_state.history.insert(
        0,
        {
            "시간": datetime.now().strftime("%H:%M:%S"),
            "입력방식": mode,
            "예측결과": label,
            "신뢰도(%)": round(confidence * 100, 2),
            "메모": memo,
        },
    )


# ==========================================
# 4. 상단 헤더 배너
# ==========================================
st.markdown(
    """
    <div class="hero-banner">
        <h1 style="margin: 0;">🐶 멍멍 유치원 AI 분류 웹앱</h1>
        <p style="margin: 8px 0 0 0; color: #4A5568; font-size: 1.05rem;">
            오렌지3(Orange3)에서 학습한 로지스틱 회귀 모델(<b>Dog_model.pkcls</b>)로
            분류 결과, Top-5 확률 그래프, CSV 일괄 예측, 예측 기록 관리까지 한 번에 확인해 보세요!
        </p>
        <div style="margin-top: 12px;">
            <span class="badge">Orange3 Model</span>
            <span class="badge badge-blue">Logistic Regression</span>
            <span class="badge badge-green">GitHub & Streamlit Cloud Ready</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 5. 사이드바 (모델 로드, 정보, 클래스 이름 매핑)
# ==========================================
bundle = None
with st.sidebar:
    st.header("⚙️ 모델 불러오기")
    uploaded_model = st.file_uploader(
        "모델 파일 업로드 (.pkcls / .pkl)",
        type=["pkcls", "pkl", "pickle"],
        help="GitHub에 Dog_model.pkcls 또는 model.pkcls를 같이 올려두면 자동으로 불러옵니다.",
    )

    found_path = next((p for p in DEFAULT_MODEL_PATHS if Path(p).exists()), None)

    try:
        if uploaded_model is not None:
            bundle = load_orange_or_sklearn_model(uploaded_model)
            st.success("업로드한 모델을 불러왔어요!")
        elif found_path is not None:
            bundle = load_orange_or_sklearn_model(found_path)
            st.success(f"기본 모델({found_path})을 불러왔어요!")
        else:
            st.warning(
                "폴더에 Dog_model.pkcls 파일이 아직 없어요. "
                "위에서 직접 업로드하거나 같은 폴더에 넣어주세요."
            )
    except Exception as e:
        st.error(f"모델 로드 중 오류가 발생했어요: {e}")

    if bundle is not None:
        st.divider()
        st.subheader("📊 모델 요약")
        col_a, col_b = st.columns(2)
        col_a.metric("입력 변수 수", f"{bundle['n_features']}개")
        col_b.metric("클래스 수", f"{len(bundle['class_names'])}개")
        st.caption(f"모델 타입: `{type(bundle['model']).__name__}`")

        with st.expander("🏷️ 클래스 이름(품종) 직접 꾸미기"):
            st.caption("0~9 숫자 대신 원하는 강아지 품종 이름을 적으면 결과 화면에 바로 반영돼요.")
            custom_labels = {}
            for i, cname in enumerate(bundle["class_names"]):
                custom_labels[i] = st.text_input(
                    f"클래스 {cname}",
                    value=cname,
                    key=f"cls_label_{i}",
                )
    else:
        custom_labels = {}

# ==========================================
# 6. 메인 탭 구성 (4개 탭 풀버전)
# ==========================================
if bundle is not None:
    feature_names = bundle["feature_names"]
    class_names = bundle["class_names"]
    n_features = bundle["n_features"]

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "✍️ 직접 값 입력 예측",
            "🖼️ 이미지 업로드 체험",
            "📂 CSV 일괄 예측",
            "🗂️ 예측 기록 & 모델 정보",
        ]
    )

    # ------------------------------------------
    # 탭 1: 단일 데이터 입력 예측
    # ------------------------------------------
    with tab1:
        st.subheader("변수(n0 ~ n15) 입력하고 예측하기")

        btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 2])
        with btn_col1:
            if st.button("🎲 랜덤 예시 값 채우기", use_container_width=True):
                st.session_state.preset_values = list(np.round(np.random.uniform(0.0, 1.0, n_features), 4))
                st.rerun()
        with btn_col2:
            if st.button("🧹 0으로 초기화", use_container_width=True):
                st.session_state.preset_values = [0.0] * n_features
                st.rerun()

        # 입력값 길이가 모델과 다르면 보정
        if len(st.session_state.preset_values) != n_features:
            st.session_state.preset_values = [0.0] * n_features

        input_vals = []
        cols = st.columns(4)
        for i, fname in enumerate(feature_names):
            with cols[i % 4]:
                val = st.number_input(
                    label=fname,
                    value=float(st.session_state.preset_values[i]),
                    step=0.05,
                    format="%.4f",
                    key=f"num_{fname}_{i}",
                )
                input_vals.append(val)

        if st.button("✨ 예측 실행하기", type="primary", use_container_width=True):
            X = np.array([input_vals], dtype=np.float32)
            pred_labels, probs = predict_array(bundle, X)
            prob_row = probs[0]
            best_idx = int(np.argmax(prob_row))
            best_label = custom_labels.get(best_idx, pred_labels[0])
            best_conf = float(prob_row[best_idx])

            add_history_entry("직접 입력", best_label, best_conf, "수치 변수 입력 예측")

            res_left, res_right = st.columns([1, 1.2])
            with res_left:
                st.markdown(
                    f"""
                    <div class="result-card">
                        <h3 style="margin-top: 0;">🎯 예측 결과</h3>
                        <div style="font-size: 2rem; font-weight: 700; color: #1565C0; margin: 10px 0;">
                            🐶 {best_label}
                        </div>
                        <p style="font-size: 1.05rem; margin-bottom: 0;">
                            확신도(확률): <b>{best_conf * 100:.2f}%</b>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with res_right:
                st.markdown("#### 📊 상위 클래스별 확률 (Top 5)")
                render_top_k_bars(class_names, prob_row, custom_labels, top_k=min(5, len(class_names)))

            with st.expander("전체 클래스 확률 표 & 막대 그래프 보기"):
                chart_df = pd.DataFrame(
                    {
                        "클래스": [custom_labels.get(i, class_names[i]) for i in range(len(class_names))],
                        "확률(%)": np.round(prob_row * 100, 2),
                    }
                ).sort_values("확률(%)", ascending=False)
                st.bar_chart(chart_df.set_index("클래스"))
                st.dataframe(chart_df, use_container_width=True, hide_index=True)

    # ------------------------------------------
    # 탭 2: 이미지 업로드 체험
    # ------------------------------------------
    with tab2:
        st.subheader("강아지 사진 업로드로 체험하기")
        st.info(
            "안내: 업로드하신 Dog_model.pkcls는 16개의 숫자 특성(n0~n15)을 입력받는 로지스틱 회귀 모델이에요. "
            "사진을 올리면 16개의 색상·명암 통계 특성으로 변환해 체험해 볼 수 있습니다."
        )

        uploaded_img = st.file_uploader(
            "강아지 사진 선택 (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )

        if uploaded_img is not None:
            image = Image.open(uploaded_img)
            img_col, pred_col = st.columns([1, 1.2])

            with img_col:
                st.image(image, caption=f"업로드한 사진: {uploaded_img.name}", use_container_width=True)

            with pred_col:
                if st.button("🔍 사진으로 예측해 보기", type="primary", use_container_width=True):
                    feats = extract_image_features_16(image)
                    if len(feats) != n_features:
                        feats = np.resize(feats, n_features)
                    pred_labels, probs = predict_array(bundle, feats.reshape(1, -1))
                    prob_row = probs[0]
                    best_idx = int(np.argmax(prob_row))
                    best_label = custom_labels.get(best_idx, pred_labels[0])
                    best_conf = float(prob_row[best_idx])

                    add_history_entry("이미지 업로드", best_label, best_conf, uploaded_img.name)

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <h3 style="margin-top: 0;">🐾 예측 결과</h3>
                            <div style="font-size: 1.9rem; font-weight: 700; color: #AD1457;">
                                {best_label}
                            </div>
                            <p style="margin-bottom: 0;">확률: <b>{best_conf * 100:.2f}%</b></p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown("#### 상위 확률")
                    render_top_k_bars(class_names, prob_row, custom_labels, top_k=min(5, len(class_names)))

                    with st.expander("이미지에서 추출된 16개 특성 값 보기"):
                        feat_df = pd.DataFrame({"변수": feature_names, "값": np.round(feats, 4)})
                        st.dataframe(feat_df.T, use_container_width=True)

    # ------------------------------------------
    # 탭 3: CSV 일괄 예측
    # ------------------------------------------
    with tab3:
        st.subheader("CSV 파일로 여러 데이터 한 번에 예측")

        sample_rows = pd.DataFrame(
            np.round(np.random.uniform(0.0, 1.0, (5, n_features)), 4),
            columns=feature_names,
        )
        st.download_button(
            label="📥 테스트용 샘플 CSV 다운로드 (5행)",
            data=sample_rows.to_csv(index=False).encode("utf-8-sig"),
            file_name="sample_input_data.csv",
            mime="text/csv",
        )

        uploaded_csv = st.file_uploader("예측할 CSV 파일 업로드", type=["csv"])
        if uploaded_csv is not None:
            df_in = pd.read_csv(uploaded_csv)
            missing = [c for c in feature_names if c not in df_in.columns]

            if missing:
                st.error(f"CSV 파일에 다음 열이 없습니다: {', '.join(missing)}")
            else:
                X_batch = df_in[feature_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy()
                pred_labels, probs = predict_array(bundle, X_batch)

                out_df = df_in.copy()
                display_labels = [
                    custom_labels.get(int(np.argmax(probs[i])), pred_labels[i])
                    for i in range(len(pred_labels))
                ]
                out_df["예측_결과"] = display_labels
                out_df["최고확률(%)"] = np.round(np.max(probs, axis=1) * 100, 2)

                for i, cname in enumerate(class_names):
                    col_name = f"확률_{custom_labels.get(i, cname)}"
                    out_df[col_name] = np.round(probs[:, i], 4)

                st.success(f"총 {len(out_df)}개 데이터의 예측을 완료했어요!")
                st.dataframe(out_df, use_container_width=True)

                st.markdown("#### 📈 예측 결과 분포")
                dist_df = out_df["예측_결과"].value_counts().rename_axis("클래스").reset_index(name="개수")
                st.bar_chart(dist_df.set_index("클래스"))

                st.download_button(
                    label="💾 예측 결과 CSV 다운로드",
                    data=out_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="prediction_results.csv",
                    mime="text/csv",
                )

    # ------------------------------------------
    # 탭 4: 예측 기록 & 모델 정보
    # ------------------------------------------
    with tab4:
        col_h1, col_h2 = st.columns([3, 1])
        with col_h1:
            st.subheader("🗂️ 이번 세션 예측 기록")
        with col_h2:
            if st.button("기록 모두 지우기", use_container_width=True):
                st.session_state.history = []
                st.rerun()

        if st.session_state.history:
            hist_df = pd.DataFrame(st.session_state.history)
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
            st.download_button(
                label="📥 예측 기록 CSV 다운로드",
                data=hist_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="prediction_history.csv",
                mime="text/csv",
            )
        else:
            st.write("아직 예측 기록이 없어요. 첫 예측을 실행하면 여기에 차곡차곡 쌓입니다!")

        st.divider()
        st.subheader("🔬 모델 가중치(계수) 정보")
        model = bundle["model"]
        if hasattr(model, "coef_"):
            coef_arr = np.asarray(model.coef_)
            st.write(f"로지스틱 회귀 계수 행렬 크기: `{coef_arr.shape[0]} 클래스 × {coef_arr.shape[1]} 변수`")
            coef_df = pd.DataFrame(
                np.round(coef_arr, 4),
                index=[custom_labels.get(i, class_names[i]) for i in range(coef_arr.shape[0])],
                columns=feature_names[: coef_arr.shape[1]],
            )
            st.dataframe(coef_df, use_container_width=True)
        else:
            st.write("이 모델은 선형 계수(coef_)를 제공하지 않습니다.")
else:
    st.markdown(
        """
        <div class="info-card">
            <h3>👋 시작하는 방법</h3>
            <ol>
                <li>왼쪽 사이드바에서 오렌지3 모델 파일(<b>Dog_model.pkcls</b>)을 업로드하거나,</li>
                <li><code>app.py</code>와 같은 폴더(GitHub 저장소)에 <b>Dog_model.pkcls</b> 파일을 함께 넣어주세요.</li>
                <li>모델이 로드되면 4개의 탭(직접 값 입력 / 이미지 체험 / CSV 일괄 예측 / 예측 기록 & 모델 정보)이 모두 열립니다!</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
