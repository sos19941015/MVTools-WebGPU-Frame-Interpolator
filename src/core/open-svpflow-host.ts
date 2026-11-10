window.addEventListener('message', function connect(event) {
  const port = event.ports[0];
  if (window.parent === window || event.source !== window.parent ||
      event.data !== 'open-svpflow:connect' || !port) return;
  window.removeEventListener('message', connect);
  try {
    const worker = new Worker(new URL(
      /* webpackChunkName: "open-svpflow-worker" */ './open-svpflow-worker.ts', import.meta.url,
    ));
    port.onmessage = ({ data }) => {
      if (data?.type === 'init') worker.postMessage(data);
      if (data?.type === 'frame' && data.rgba instanceof ArrayBuffer) {
        worker.postMessage(data, [data.rgba]);
      }
    };
    worker.onmessage = ({ data }) => {
      port.postMessage(data, data.rgba instanceof ArrayBuffer ? [data.rgba] : []);
    };
    worker.onerror = event => port.postMessage({ type: 'error', message: event.message });
    window.addEventListener('pagehide', () => worker.terminate(), { once: true });
  } catch (error) {
    port.postMessage({ type: 'error', message: String(error) });
  }
});
