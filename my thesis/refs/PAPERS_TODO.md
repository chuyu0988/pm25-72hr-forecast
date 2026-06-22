# 待找論文清單 (PAPERS_TODO) — 給「找文獻」對話

> 任務：找到下列 PDF，存進 `my thesis/refs/`，並回填 BibTeX 到模板 `refs.bib`。
> ★=寫公式需要看原始算式（最重要）；其餘=引用即可，不必逐式。
> 用途欄標的 §x 對應 `../CHAPTER_PLAN.md` 章節。

> ✅ 2026-06-22：全部 BibTeX 已回填 `Thesis_template__CN_/refs.bib`（cite key 見各條）。PDF 仍待補入本資料夾。

## ★ 必找（需要算式）
- [x] **DeepONet** — Lu, Jin, Pang, Zhang, Karniadakis (2021), "Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators", *Nature Machine Intelligence* 3, 218–229. DOI:10.1038/s42256-021-00302-5
  - 用途：branch–trunk 內積算子分解公式 → §2.1、§3.3。cite key=`deeponet`
- [x] **FEDONet（Fourier-Embedded DeepONet）** — Sojitra, Dhingra, San (2025), "FEDONet: Fourier-Embedded DeepONet for Spectrally Accurate Operator Learning", **arXiv:2509.12344**（Univ. of Tennessee；preprint，非期刊）。
  - 用途：可學 Fourier 時間 trunk 編碼公式 → §2.1、§3.3.2。cite key=`fedonet`
- [x] **NCU CNN-BASE** — Lee, Cheng, Chien, Lin, Sun (2024), "Enhancing real-time PM2.5 forecasts: A hybrid approach of WRF-CMAQ model and CNN algorithm", *Atmospheric Environment* 338, 120835. DOI:10.1016/j.atmosenv.2024.120835
  - **已有**：`NCU_paper.pdf`（本資料夾）。用途：指標 Eq.5–11、CNN 架構、SOTA 6.88。cite key=`lee2024`
- [x] **FPCA（稀疏/PACE）** — Yao, Müller & Wang (2005), "Functional data analysis for sparse longitudinal data", *JASA* 100(470), 577–590（fdapace 的方法依據）。
  - 搭配教科書 Ramsay & Silverman (2005), *Functional Data Analysis*, 2nd ed., Springer。
  - 用途：FPCA 分解與缺值補值公式 → §2.2、§3.2。cite key=`yao2005` / `ramsay2005`

## 引用即可（不需逐式）
- [x] **DKL** — Wilson, Hu, Salakhutdinov, Xing (2016), "Deep Kernel Learning", *AISTATS*, PMLR 51:370–378。→ §1.1 DKL 一句。cite key=`dkl`
- [x] **Entity embeddings** — Guo & Berkhahn (2016), "Entity Embeddings of Categorical Variables", arXiv:1604.06737。→ §3.3.3 station embedding 依據（選用）。cite key=`entityembed`
- [x] **FAM** — Müller & Yao (2008), "Functional Additive Models", *JASA* 103(484), 1534–1544。→ §4.2 baseline inline。cite key=`fam2008`
- [x] **FLM** — 含於 Ramsay & Silverman 教科書（function-on-function 線性）。→ §4.2 baseline inline。cite key=`ramsay2005`
- [x] **CAMS 產品** — Inness et al. (2019), "The CAMS reanalysis of atmospheric composition", *ACP* 19, 3515–3556. DOI:10.5194/acp-19-3515-2019。→ 資料引用。cite key=`cams2019`
- [x] **台灣 AQI 標準** — 環境部（MOENV）空氣品質指標 PM2.5 24h 分級（15.4/35.4/54.4）。官網文件，非期刊。→ §3.6。cite key=`moenv_aqi`

## 完成後
- PDF 放 `my thesis/refs/`；BibTeX 加進 `my thesis/Thesis_template__CN_/refs.bib`。
- 公式進論文一律改寫成 `../NOTATION.md` 的統一符號，不抄原 paper 符號。
