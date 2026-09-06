# MVTools WebGPU Frame Interpolator

在 Chromium 瀏覽器中使用 WebGPU 即時補幀的實驗性擴充套件。專案將 VapourSynth MVTools 的 **MVT_LQ 固定配置**改寫為 WGSL compute shaders，在本機 GPU 完成運動估計、遮罩建立與中間幀合成，不需要 AI 模型或雲端服務。

> 目前仍是開發／測試版本。它不是原生 MVTools DLL、VapourSynth 外掛或完整 MVTools API 的直接封裝，而是針對瀏覽器 WebGPU 管線所做的固定配置行為移植。

## 功能

- 全 WebGPU 運算：影像金字塔、雙向區塊匹配、Recalculate、遮擋遮罩與 BlockFPS 合成。
- 原影片解析度輸入與合成，不先縮小影片畫面。
- 無模型補幀，不需要下載 ONNX、RIFE 或 TensorRT 模型。
- 補幀目標：來源 ×2、60 FPS、120 FPS 與 24–240 FPS 自訂值。
- 運動分析品質：穩定模式與精確模式。
- 動畫拍數感知：保守偵測一拍二／一拍三的重複曝光幀，並以不同原畫之間的完整持續時間補幀。
- x2 模式依來源幀時間鎖相，依序呈現原始幀與 midpoint。
- 固定 FPS 模式預先快取所需相位，避免每次畫面刷新重算 BlockFPS。
- 影片解析度變更時自動重建 WebGPU 資源。
- 可選擇常駐效能資訊，或僅在嚴重掉幀／錯誤時顯示。

## MVT_LQ 配置

目前 WGSL 管線針對下列固定行為實作：

- Super：`pel=1`、`hpad=16`、`vpad=16`、`rfilter=2`、YUV420 chroma。
- Analyse：32×32 block、雙向多層搜尋、true motion penalties。
- Recalculate：16×16 block、雙向向量細化。
- BlockFPS：mode 3、雙向遮擋遮罩、scene-change fallback。

詳細參數位於 [`src/core/mvtools-wgsl/mvt-lq-profile.ts`](src/core/mvtools-wgsl/mvt-lq-profile.ts)。

## 安裝

### 從原始碼編譯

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
5. 開啟影片頁面，點擊影片左側的「✨ MVTools 補幀」。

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
MVT_LQ WGSL 補幀中 · 60 FPS · target 60 · src 24.0 · flow 5 ms · synth 1 ms · cache 4 · hold x2 · dup 12 · skip 0
```

- `FPS`：實際提交的畫面切換數。
- `target`：選定的目標幀率。
- `src`：瀏覽器回報的來源幀率。
- `flow`：運動分析提交的完成延遲；GPU 排隊時也會包含等待時間。
- `synth`：快取中間幀的提交完成延遲。
- `cache`：目前來源區間已建立的中間相位數。
- `hold`：最近兩張不同原畫跨越的來源拍數；`x2`／`x3` 分別表示偵測到一拍二／一拍三。
- `dup`：診斷週期內辨識並合併的重複曝光幀數。
- `skip`：診斷週期內因工作佇列飽和而略過的來源幀數。

## 開發與驗證

```bash
npx tsc --noEmit
npm run build:chrome
npx webpack --config webpack.synthetic.config.js
```

`tests/` 包含：

- 合成移動場景測試。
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

## 專案結構

```text
src/core/mvt-lq-renderer.ts       WebGPU 管線、媒體時鐘與呈現排程
src/core/mvtools-wgsl/            MVT_LQ WGSL passes
src/core/video-enhancer.ts        影片生命週期與錯誤復原
src/core/overlay-manager.ts       Canvas、按鈕與狀態列
src/ui/popup/                     幀率、品質與狀態列設定
tests/                            合成、golden-data 與 benchmark 測試
```

## 來源與授權

- 本 repository 與組合後的擴充套件依 [GPL-2.0-or-later](LICENSE) 發布。
- 擴充套件基板源自 [chenmozhijin/Anime4K-WebExtension](https://github.com/chenmozhijin/Anime4K-WebExtension)，其原始部分的 MIT 授權文字保留於 [LICENSE-MIT](LICENSE-MIT)。
- 運動估計與 BlockFPS 行為參考 [pinterf/mvtools](https://github.com/pinterf/mvtools) 與 VapourSynth MVTools；`src/core/mvtools-wgsl/` 中標示 `SPDX-License-Identifier: GPL-2.0-or-later` 的檔案依 GPL-2.0-or-later 發布。
- 使用與散布時請同時保留 repository 內的授權聲明及各上游專案聲明。

## 致謝

- [pinterf/mvtools](https://github.com/pinterf/mvtools)
- [dubhater/vapoursynth-mvtools](https://github.com/dubhater/vapoursynth-mvtools)
- [hooke007/mpv_PlayKit](https://github.com/hooke007/mpv_PlayKit)
- [chenmozhijin/Anime4K-WebExtension](https://github.com/chenmozhijin/Anime4K-WebExtension)
