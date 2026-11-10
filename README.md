# open-svpflow WASM Frame Interpolator

實驗性的 Chromium 擴充套件：在瀏覽器端透過 [open-svpflow](https://github.com/Z1xus/open-svpflow) 的 WASM API，分析相鄰影片畫面並產生中間幀。

## 架構

`HTMLVideoElement` → YUV420 擷取 → `WasmSuper` / `WasmAnalyser` / `WasmSmoother` → Canvas 顯示。

核心程式碼位於 `src/core/open-svpflow-renderer.ts`；上游原始碼以 Git submodule 保存在 `vendor/open-svpflow`。舊的運動估計 shader、測試資料與替代引擎均已移除。

## 建置

需要 Rust、`wasm32-unknown-unknown` target、[wasm-pack](https://rustwasm.github.io/wasm-pack/installer/) 和 Node.js。

```sh
npm install
git submodule update --init --recursive
git -C vendor/open-svpflow apply ../../patches/open-svpflow-single-thread.patch
npm run build:chrome
```

`build:chrome` 會先由 `vendor/open-svpflow/crates/svpflow-wasm` 產生 `src/wasm/open_svpflow_bg.wasm`，再建立可在 Chrome 載入的 `dist-chrome` 目錄。

## 現況與限制

- 補幀核心是 open-svpflow，不包含舊引擎的程式碼或資料。
- 此初版 WASM adapter 走 CPU render fallback；它保留 open-svpflow 的雙向向量與遮罩式演算法，但尚未接上 `WasmSmoother.prepare_gpu()` 所提供的 WebGPU render job。因此它用來驗證整合與畫質，不應承諾高解析度即時效能。
- 首次取得子模組後套用上方補丁，讓 WASM 在擴充套件的 Worker 中以單執行緒執行，不依賴共享記憶體。建置會啟用 SIMD128。
- 跨來源或 DRM/EME 影片可能無法擷取畫面。
- 影片解析度必須為偶數，且至少 32×32。

## 授權

本整合程式碼與 `vendor/open-svpflow` 採 Apache-2.0；詳見上游專案的 `LICENSE`。
