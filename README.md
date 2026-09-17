# MVTools WebGPU Frame Interpolator

在 Chromium 瀏覽器中使用 WebGPU 即時補幀的實驗性擴充套件。目前提供穩定的 **MVT_LQ 固定配置**與實驗性的 **DIS WGSL Alpha**，在本機 GPU 完成運動估計與中間幀合成，不需要 AI 模型或雲端服務。

> 目前仍是開發／測試版本。它不是原生 MVTools DLL、VapourSynth 外掛或完整 MVTools API 的直接封裝，而是針對瀏覽器 WebGPU 管線所做的固定配置行為移植。

## 功能

- 全 WebGPU 運算：影像金字塔、雙向區塊匹配、Recalculate、遮擋遮罩與 BlockFPS 合成。
- 可在 Popup 選擇 MVT_LQ（穩定）或 DIS WGSL Alpha（實驗）補幀引擎。
- 啟用後以真實雙向 MVT 工作量測速，自動選擇 100%、50% 或 25% 運動分析尺寸。
- 中間幀永遠以原影片解析度合成；降低分析倍率不會降低輸出解析度。
- 播放中連續超出來源幀時間預算時會自動降一級，長時間有充足餘裕時才嘗試升級。
- 無模型補幀，不需要下載 ONNX、RIFE 或 TensorRT 模型。
- 補幀目標：來源 ×2、60 FPS、120 FPS 與 24–240 FPS 自訂值。
- 運動分析品質：穩定模式與精確模式。
- 所有模式將輸出畫面保存在獨立貼圖，等 GPU 完成後由單一呈現迴圈按媒體時間戳顯示。
- x2 保留原始幀與 midpoint；60／120／自訂按固定輸出時間格計算每張畫面的插值比例，自動模式依刷新回呼估計更新率（初始 60 FPS）。
- 影片解析度變更時自動重建 WebGPU 資源。
- 可選擇常駐效能資訊，或僅在嚴重掉幀／錯誤時顯示。

## MVT_LQ 配置

目前 WGSL 管線針對下列固定行為實作：

- Super：`pel=1`、`hpad=16`、`vpad=16`、`rfilter=2`、YUV420 chroma。
- Analyse：32×32 block、雙向多層搜尋、true motion penalties。
- Recalculate：16×16 block、雙向向量細化。
- BlockFPS：mode 3、雙向遮擋遮罩、scene-change fallback。

詳細參數位於 [`src/core/mvtools-wgsl/mvt-lq-profile.ts`](src/core/mvtools-wgsl/mvt-lq-profile.ts)。

## DIS WGSL Alpha

第一階段已實作獨立的 WebGPU 管線：低解析度亮度圖、梯度、8×8 patch inverse search、稀疏光流稠密化，以及原解析度中間幀 warp。穩定品質使用短邊約 180 像素的光流圖，精確品質使用約 252 像素。

目前仍是 Alpha，尚未完成 WinNative Vulkan DIS 的多層金字塔、空間傳播與 variational refinement，因此不能視為 WinNative DIS 的完整等價移植。切換引擎或品質時會重新建立 WebGPU 管線。

## 安裝

### 從 Releases 下載（推薦）

一般使用者可直接安裝已編譯的版本，**不需要 Node.js，也不需要自行編譯**。請使用支援 WebGPU 的 Chrome 或 Edge，以及可用的 GPU 與驅動程式。

1. 前往 [最新 Release](https://github.com/sos19941015/MVTools-WebGPU-Frame-Interpolator/releases/latest)。
2. 在 **Assets** 下載 `MVTools-WebGPU-Frame-Interpolator-v版本號.zip`，例如 `MVTools-WebGPU-Frame-Interpolator-v0.6.0.zip`。請選擇此安裝包，而非 GitHub 自動提供的 `Source code (zip)` 或 `Source code (tar.gz)`。
3. 將 ZIP 解壓縮到固定保留的資料夾。
4. 開啟 `chrome://extensions` 或 `edge://extensions`，啟用「開發人員模式」。
5. 選擇「載入未封裝項目」，選取解壓縮後**直接包含 `manifest.json` 的資料夾**。
6. 開啟或重新整理影片頁面，點擊影片左側的「✨ WebGPU 補幀」。

更新時，將新版安裝包解壓縮並覆蓋到原本載入的資料夾，在擴充套件頁面按「重新載入」，再重新整理影片頁面。瀏覽器會持續使用此資料夾，安裝後請保留它。

### 從原始碼編譯

需要修改程式或自行建置時，才使用此方式。

需求：

- Node.js 18 或更新版本。
- 支援 WebGPU 的最新版 Chrome 或 Edge。
- 可用的獨立或內建 GPU 與近期驅動程式。

```bash
npm install
npm run build:chrome
```

接著：

1. 開啟 `chrome://extensions` 或 `edge://extensions`。
2. 啟用「開發人員模式」。
3. 選擇「載入未封裝項目」。
4. 選取專案中的 `dist-chrome` 目錄。
5. 開啟影片頁面，點擊影片左側的「✨ WebGPU 補幀」。

修改程式後必須重新執行 build、在擴充套件頁面按重新載入，並完整刷新影片頁面。

## 使用模式

| 模式 | 行為 | 適用情境 |
| --- | --- | --- |
| 來源 ×2 | 每組來源幀合成一張 midpoint | 最低合成負載 |
| 60 FPS | 依媒體時間格預算中間相位 | 一般 60 Hz 播放環境 |
| 120 FPS | 預算更多中間相位 | 高更新率螢幕與高效能 GPU |
| 自訂 | 24–240 FPS | 測試指定輸出節奏 |

Popup 中另有：

- **顯示效能資訊**：讓影片左側狀態列常駐。
- **異常時自動顯示**：嚴重掉幀或執行錯誤時暫時顯示狀態列。

未開啟常駐資訊時，狀態列會在啟用後顯示約三秒；滑鼠移入影片或點擊按鈕可再次顯示。

## 狀態列

範例：

```text
MVT_LQ WGSL 補幀中 · 48 FPS · target 48 · src 24.0 · analyse 50% 640×360 · flow 18 ms · synth 2 ms · cache 1 · skip 0
```

- `FPS`：實際提交的畫面切換數。
- `target`：選定的目標幀率。
- `src`：瀏覽器回報的來源幀率。
- `analyse`：目前的光流分析倍率與尺寸；輸出畫面仍維持來源解析度。50%／25% 檔使用亮度估算向量，最終合成仍使用完整 YUV 色彩。
- `flow`：運動分析提交的完成延遲；GPU 排隊時也會包含等待時間。
- `synth`：快取中間幀的提交完成延遲。
- `cache`：目前來源區間已建立的中間相位數。
- `skip`：診斷週期內因工作佇列飽和而略過的來源幀數。
- 所有模式顯示 `orig`、`mid`：診斷週期內提交的原始幀／合成幀數；`mid` 包含所有插值比例，不只 50% midpoint。`miss` 是來不及呈現而略過的已就緒画面數，目標超過螢幕刷新率時也會增加。這些是提交統計，不是螢幕實際掃描出的不同畫面數。
- 緩衝延遲約兩個來源幀（24 FPS 約 83 ms），音訊不延遲。48 FPS 在 60 Hz 螢幕上仍無法讓每張畫面維持完全相同的刷新次數。
- 輸出貼圖依需求配置，通常上限 192 MiB，超高解析度至少保留四張貼圖；預算不足會計入 `skip`。此預算不含運動分析等其他 GPU 資源。

## 開發與驗證

```bash
npx tsc --noEmit
npm run build:chrome
npx webpack --config webpack.synthetic.config.js
```

`tests/` 包含：

- 合成移動場景測試。
- DIS WGSL synthetic runtime 測試頁。
- Super／Analyse／Recalculate／BlockFPS 的 golden-data 比對頁面。
- 管線 benchmark。
- 產生 VapourSynth MVTools v29 golden data 的 Python 工具。

瀏覽器 WebGPU 無法可靠地在一般無 GPU 的 headless CI 中執行，因此 shader runtime 與視覺節奏仍需在實際瀏覽器／GPU 上驗證。

## 已知限制

- DRM／EME 保護影片通常無法被擴充套件複製到 WebGPU texture。
- 部分跨來源影片會受到 CORS 限制；相容模式也無法繞過伺服器或 DRM 政策。
- 高解析度、120 FPS 或精確分析模式可能超出 GPU 即時預算。
- 網站更換影片元素或解析度時，畫面可能短暫回到原始影片等待管線重建。
- 這是 MVT_LQ 固定配置移植，不包含 MVTools 的所有參數、格式與濾鏡。
- DIS WGSL 目前是第一階段 Alpha，快速大位移、遮擋及新露出區域仍可能出現錯誤光流或鬼影。

## 專案結構

```text
src/core/mvt-lq-renderer.ts       WebGPU 管線、媒體時鐘與呈現排程
src/core/mvtools-wgsl/            MVT_LQ WGSL passes
src/core/dis-renderer.ts          DIS 媒體時鐘與呈現排程
src/core/dis-wgsl/                實驗性 DIS WGSL passes
src/core/video-enhancer.ts        影片生命週期與錯誤復原
src/core/overlay-manager.ts       Canvas、按鈕與狀態列
src/ui/popup/                     幀率、品質與狀態列設定
tests/                            合成、golden-data 與 benchmark 測試
```

## 來源與授權

- 本 repository 與組合後的擴充套件依 [GPL-2.0-or-later](LICENSE) 發布。
- 擴充套件基板源自 [chenmozhijin/Anime4K-WebExtension](https://github.com/chenmozhijin/Anime4K-WebExtension)，其原始部分的 MIT 授權文字保留於 [LICENSE-MIT](LICENSE-MIT)。
- 運動估計與 BlockFPS 行為參考 [pinterf/mvtools](https://github.com/pinterf/mvtools) 與 VapourSynth MVTools；`src/core/mvtools-wgsl/` 中標示 `SPDX-License-Identifier: GPL-2.0-or-later` 的檔案依 GPL-2.0-or-later 發布。
- DIS WGSL 依 Till Kroeger 等人的 DIS 論文與開源參考實作設計；GPU 管線結構亦參考 [WinNative](https://github.com/WinNative-Emu/WinNative) 對 DIS 階段的公開說明。目前的 Alpha WGSL 是本專案獨立撰寫，尚不是其 Vulkan shaders 的逐行移植。
- 使用與散布時請同時保留 repository 內的授權聲明及各上游專案聲明。

## 致謝

- [pinterf/mvtools](https://github.com/pinterf/mvtools)
- [dubhater/vapoursynth-mvtools](https://github.com/dubhater/vapoursynth-mvtools)
- [hooke007/mpv_PlayKit](https://github.com/hooke007/mpv_PlayKit)
- [chenmozhijin/Anime4K-WebExtension](https://github.com/chenmozhijin/Anime4K-WebExtension)
- [WinNative-Emu/WinNative](https://github.com/WinNative-Emu/WinNative)
- [tikroeger/OF_DIS](https://github.com/tikroeger/OF_DIS)
- OpenCV `DISOpticalFlow`
