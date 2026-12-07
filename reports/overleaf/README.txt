Overleaf 업로드용 LaTeX 프로젝트 (한국데이터정보과학회지 예시 양식)

파일
- main.tex             본문 (reports/example 의 양식을 따름)
- kdiss_tabfig1.sty 등  예시에 들어 있던 양식 파일 그대로
- figures/intro_trend.pdf   Figure 1.1 (fdroid/src/plot_intro_trend.py)
- figures/study_design.pdf  Figure 2.1 (fdroid/src/plot_study_design.py)
- figures/monthly_auc.pdf  Figure 3.1 (fdroid/src/plot_monthly_auc.py로 생성)

올리기
1. Overleaf → New Project → Upload Project → zip 선택
2. Compiler: pdfLaTeX (Overleaf 기본값, 예시와 같음) → Recompile
3. [이름], [Name] 을 바꾼다 (\heading, \author, 영문 초록 주석)
