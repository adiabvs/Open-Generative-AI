// Client adapter for the free, keyless Hugging Face video provider.
//
// The model picker exposes models whose ids start with "hf-". Their requests
// are routed to the local Next.js /api/free-video route instead of Muapi, so
// no Muapi API key or credits are needed.

const IS_HTTP_BROWSER =
  typeof window !== 'undefined' && window.location?.protocol?.startsWith('http');

// Electron (file://) has no same-origin /api, so point at the local web app.
const FREE_VIDEO_ENDPOINT = IS_HTTP_BROWSER
  ? '/api/free-video'
  : 'http://localhost:3000/api/free-video';

const POLL_INTERVAL_MS = 2000;
const MAX_POLLS = 900; // ~30 minutes
// The long model generates several clips one after another, then stitches
// them, so it needs a much larger window.
const LONG_MAX_POLLS = 2700; // ~90 minutes
const LONG_MODEL_PREFIX = 'hf-ltx2.5-30s';
const FREE_MODEL_PREFIX = 'hf-';
const HF_TOKEN_STORAGE_KEY = 'oga_huggingface_token';

// Sentinel stored by the shell in place of a Muapi key when the user chooses
// free mode. Keep this in sync with components/freeMode.mjs.
export const FREE_MODE_KEY = 'free-huggingface-mode';

export function isFreeModeKey(value) {
  return value === FREE_MODE_KEY;
}

export function isFreeVideoModel(modelId) {
  return typeof modelId === 'string' && modelId.startsWith(FREE_MODEL_PREFIX);
}

// The optional Hugging Face token lives in localStorage so the user can paste
// it once in the API-key screen. It only unlocks extra free ZeroGPU quota.
export function readStoredHfToken() {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return '';
    return window.localStorage.getItem(HF_TOKEN_STORAGE_KEY) || '';
  } catch {
    return '';
  }
}

const wait = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

async function readJson(response, fallbackMessage) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const message =
      payload?.error || payload?.message || `${fallbackMessage} (${response.status})`;
    throw new Error(message);
  }
  return payload;
}

export async function generateFreeVideo(params) {
  const submitResponse = await fetch(FREE_VIDEO_ENDPOINT, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: params.model,
      prompt: params.prompt,
      aspect_ratio: params.aspect_ratio,
      resolution: params.resolution,
      duration: params.duration,
      auto_len: params.auto_len,
      steps: params.steps,
      negative_prompt: params.negative_prompt,
      seed: params.seed,
      hf_token: params.hf_token || readStoredHfToken() || undefined,
    }),
  });

  const submit = await readJson(submitResponse, 'Could not start free video generation.');
  const requestId = submit?.request_id;
  if (!requestId) throw new Error('Free video generation did not return a request id.');

  if (typeof params.onRequestId === 'function') params.onRequestId(requestId);

  const maxPolls =
    typeof params.model === 'string' && params.model.startsWith(LONG_MODEL_PREFIX)
      ? LONG_MAX_POLLS
      : MAX_POLLS;

  for (let attempt = 0; attempt < maxPolls; attempt += 1) {
    await wait(POLL_INTERVAL_MS);

    let pollResponse;
    try {
      pollResponse = await fetch(
        `${FREE_VIDEO_ENDPOINT}?request_id=${encodeURIComponent(requestId)}`,
        { cache: 'no-store' },
      );
    } catch (error) {
      if (attempt === MAX_POLLS - 1) throw error;
      continue;
    }

    const data = await readJson(pollResponse, 'Could not check free video generation.');

    if (typeof params.onProgress === 'function') params.onProgress(data);

    if (data.status === 'completed' && data.url) {
      return {
        request_id: requestId,
        url: data.url,
        model: params.model,
        free: true,
        duration: data.duration,
        warning: data.warning,
      };
    }
    if (data.status === 'failed') {
      throw new Error(data.error || 'Free video generation failed.');
    }
  }

  throw new Error(
    'Free video generation timed out. The Hugging Face queue may be busy — try again in a few minutes.',
  );
}

// Removes one or more locally persisted free-video files. The server only
// accepts plain /free-videos/<name>.mp4 URLs, so this is safe to call with
// whatever a history entry happens to contain.
export async function deleteFreeVideos(urls) {
  const list = (Array.isArray(urls) ? urls : [urls])
    .map((url) => String(url || ''))
    .filter((url) => url.startsWith('/free-videos/'));
  if (list.length === 0) return 0;

  const response = await fetch(FREE_VIDEO_ENDPOINT, {
    method: 'DELETE',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ urls: list }),
  });
  const data = await readJson(response, 'Could not delete the video file.');
  return Number(data?.deleted) || 0;
}
