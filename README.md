# 🐶 멍멍 유치원 AI 분류기 (Orange3 + Streamlit)

오렌지3(Orange3)에서 학습한 로지스틱 회귀 모델(`Dog_model.pkcls`)을 Streamlit 웹앱으로 실행하고 GitHub / Streamlit Cloud에 배포하기 위한 프로젝트입니다.

## 폴더 구성
- `app.py`: Streamlit 웹앱 메인 코드 (직접 값 입력, 이미지 체험, CSV 일괄 예측, Top-5 확률 그래프, 예측 기록, 모델 계수 확인)
- `requirements.txt`: 필요한 파이썬 패키지 목록
- `Dog_model.pkcls`: 오렌지3에서 저장한 모델 파일 (직접 추가)

## 실행 방법
```bash
pip install -r requirements.txt
streamlit run app.py
```
